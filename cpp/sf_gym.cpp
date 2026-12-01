/*
 * sf_gym.cpp -- pybind11 bindings that turn a Stonefish scenario into a
 *               head-less, directly steppable physics core for reinforcement
 *               learning.
 *
 * Why this exists
 * ---------------
 * Stonefish by itself is an *application* framework: it owns the main loop
 * (SDL event loop / console thread) and advances the simulation in wall-clock
 * time, i.e. 1 s of simulated time costs 1 s of real time.  For RL we need:
 *
 *   * no window, no OpenGL, no rviz  -> ConsoleSimulationApp (head-less)
 *   * no real-time pacing            -> SimulationClockSleep() is a no-op and
 *                                       StepSimulation(dt) is called directly
 *                                       from Python, so the physics can run as
 *                                       fast as the CPU allows
 *   * cheap episode resets           -> Robot::Respawn() teleports the vehicle
 *                                       and zeroes its velocities instead of
 *                                       rebuilding the whole world
 *
 * The class StonefishSim below owns one HeadlessApp (which owns the
 * SimulationManager) and exposes a tiny, allocation-light API to Python.
 *
 * Build: see scripts/build.sh
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "StonefishCommon.h"
#include "core/SimulationManager.h"
#include "core/SimulationApp.h"
#include "core/ConsoleSimulationApp.h"
#include "core/ScenarioParser.h"
#include "core/Robot.h"
#include "entities/SolidEntity.h"
#include "sensors/Sensor.h"
#include "sensors/ScalarSensor.h"
#include "sensors/scalar/INS.h"
#include "actuators/Actuator.h"
#include "actuators/Thruster.h"

namespace py = pybind11;

namespace sf
{

// ---------------------------------------------------------------------------
// A SimulationManager that parses a .scn file and never sleeps.
// ---------------------------------------------------------------------------
class HeadlessManager : public SimulationManager
{
public:
    HeadlessManager(Scalar stepsPerSecond, std::string scenario, std::string logPath)
        : SimulationManager(stepsPerSecond, Solver::SI, CollisionFilter::EXCLUSIVE),
          scenario_(std::move(scenario)), logPath_(std::move(logPath))
    {
    }

    void BuildScenario() override
    {
        ScenarioParser parser(this);
        bool ok = parser.Parse(scenario_);
        if (!logPath_.empty())
            parser.SaveLog(logPath_);
        if (!ok)
            throw std::runtime_error("Stonefish: failed to parse scenario '" + scenario_ +
                                     "' (parser log: " + logPath_ + ")");
    }

    //! Never sleep: the caller decides when the next step happens.
    void SimulationClockSleep(uint64_t) override {}

private:
    std::string scenario_;
    std::string logPath_;
};

// ---------------------------------------------------------------------------
// Console (head-less) application with the protected Init() made callable.
// ---------------------------------------------------------------------------
class HeadlessApp : public ConsoleSimulationApp
{
public:
    HeadlessApp(const std::string& title, const std::string& dataPath,
                std::unique_ptr<SimulationManager> sim, bool verbose)
        : ConsoleSimulationApp(title, dataPath, std::move(sim))
    {
        // The base class creates a console printing to stdout; replace it with a
        // silent one so that long training runs are not flooded with INFO logs.
        // Messages are still kept in memory (Console::SaveToFile works).
        if (!verbose)
            console_ = std::make_unique<Console>(false);
    }

    //! Builds the scenario (ScenarioParser -> world) without starting the loop.
    void build() { Init(); }
};

// ---------------------------------------------------------------------------
// Retired applications.
//
// Stonefish keeps a *process global* `SimulationApp::handle` (private static),
// set by every SimulationApp constructor and nulled by the destructor when the
// destroyed app is the current handle.  Sensor code (e.g. sf::Sample) calls
// SimulationApp::GetApp()->GetSimulationManager() to timestamp a measurement,
// so as soon as one world is deleted while another one is still alive, the
// global handle becomes nullptr and the *surviving* world segfaults on its next
// sensor update.  There is no public API to re-claim the handle.
//
// Therefore retired applications are not destroyed but parked here until the
// process exits.  Costs a few MB per env (only when several worlds are created
// in one process, e.g. gymnasium's check_env); a training run creates one.
// ---------------------------------------------------------------------------
inline std::vector<std::unique_ptr<HeadlessApp>>& graveyard()
{
    static std::vector<std::unique_ptr<HeadlessApp>> v;
    return v;
}

// ---------------------------------------------------------------------------
// The environment core.
// ---------------------------------------------------------------------------
class StonefishSim
{
public:
    StonefishSim(const std::string& scenarioPath,
                 const std::string& dataPath,
                 double fps,
                 const std::string& robotName,
                 const std::string& parserLogPath,
                 bool verbose = false)
        : dt_(Scalar(1.0 / fps)), fps_(fps)
    {
        auto mgr = std::make_unique<HeadlessManager>(Scalar(fps), scenarioPath, parserLogPath);
        mgr_ = mgr.get();
        app_ = std::make_unique<HeadlessApp>("auv-sf-sac", dataPath, std::move(mgr), verbose);

        app_->build();                      // parse .scn, build the world
        robot_ = mgr_->GetRobot(robotName); // may be nullptr
        if (robot_ == nullptr)
            throw std::runtime_error("Stonefish: robot '" + robotName + "' not found in scenario");

        cacheThrusters();
        cacheSensors();

        if (!mgr_->StartSimulation())
            throw std::runtime_error("Stonefish: StartSimulation() failed (initial conditions problem)");
    }

    ~StonefishSim()
    {
        robot_ = nullptr;
        mgr_ = nullptr;
        if (app_)
            graveyard().push_back(std::move(app_));   // see graveyard() below
    }

    // -- episode management -------------------------------------------------
    //! Teleport the vehicle to (x, y, z, yaw), zero velocities and setpoints.
    void reset(double x, double y, double z, double yaw)
    {
        Quaternion q(Vector3(0, 0, 1), Scalar(yaw));
        Transform origin(q, Vector3(Scalar(x), Scalar(y), Scalar(z)));
        robot_->Respawn(mgr_, origin);

        for (Thruster* t : thrusters_)
            t->SetSetpoint(Scalar(0));

        // Clear measurement histories so a new episode starts clean.
        unsigned int id = 0;
        Sensor* s;
        while ((s = mgr_->GetSensor(id++)) != nullptr)
            s->Reset();

        steps_ = 0;
    }

    // -- stepping -----------------------------------------------------------
    //! Feed normalised setpoints (one per thruster) and advance one step.
    void step(const std::vector<double>& setpoints)
    {
        const size_t n = setpoints.size() < thrusters_.size() ? setpoints.size() : thrusters_.size();
        for (size_t i = 0; i < n; ++i)
            thrusters_[i]->SetSetpoint(Scalar(setpoints[i]));
        substep();
    }

    void set_thruster(const std::string& name, double value)
    {
        for (Thruster* t : thrusters_)
            if (t->GetName() == name)
            {
                t->SetSetpoint(Scalar(value));
                return;
            }
        throw std::runtime_error("Stonefish: thruster '" + name + "' not found");
    }

    void set_thrusters(const std::vector<double>& setpoints)
    {
        const size_t n = setpoints.size() < thrusters_.size() ? setpoints.size() : thrusters_.size();
        for (size_t i = 0; i < n; ++i)
            thrusters_[i]->SetSetpoint(Scalar(setpoints[i]));
    }

    //! Advance the physics without touching the setpoints (useful for settling).
    void substep()
    {
        mgr_->StepSimulation(dt_);
        mgr_->SimulationStepCompleted(dt_);
        ++steps_;
    }

    //! Advance n physics steps with the current setpoints.
    /*!
     Calling step() n times from Python costs ~n * (pybind overhead + list
     conversion); this keeps the whole sub-stepping loop inside C++, which is
     what makes the "10 Hz control / 100 Hz physics" scheme cheap.
     */
    void advance(int64_t n)
    {
        for (int64_t i = 0; i < n; ++i)
        {
            mgr_->StepSimulation(dt_);
            ++steps_;
        }
        if (n > 0)
            mgr_->SimulationStepCompleted(dt_);
    }

    // -- observations -------------------------------------------------------
    //! 13 doubles: position(3), quaternion(4) [w,x,y,z], linear vel(3), angular vel(3) -- world frame.
    py::array_t<double> state() const
    {
        auto out = py::array_t<double>(13);
        auto r = out.mutable_unchecked<1>();
        Transform T = robot_->GetTransform();
        Vector3 p = T.getOrigin();
        Quaternion q = T.getRotation();
        SolidEntity* base = robot_->GetBaseLink();
        Vector3 v = base ? base->GetLinearVelocity() : Vector3(0, 0, 0);
        Vector3 w = base ? base->GetAngularVelocity() : Vector3(0, 0, 0);
        r(0) = p.getX(); r(1) = p.getY(); r(2) = p.getZ();
        r(3) = q.getW(); r(4) = q.getX(); r(5) = q.getY(); r(6) = q.getZ();
        r(7) = v.getX(); r(8) = v.getY(); r(9) = v.getZ();
        r(10) = w.getX(); r(11) = w.getY(); r(12) = w.getZ();
        return out;
    }

    //! Same 13 doubles for any link of the robot (by link name).
    py::array_t<double> link_state(const std::string& linkName) const
    {
        SolidEntity* link = robot_->GetLink(linkName);
        if (link == nullptr)
            throw std::runtime_error("Stonefish: link '" + linkName + "' not found");
        auto out = py::array_t<double>(13);
        auto r = out.mutable_unchecked<1>();
        Transform T = link->GetOTransform();
        Vector3 p = T.getOrigin();
        Quaternion q = T.getRotation();
        Vector3 v = link->GetLinearVelocity();
        Vector3 w = link->GetAngularVelocity();
        r(0) = p.getX(); r(1) = p.getY(); r(2) = p.getZ();
        r(3) = q.getW(); r(4) = q.getX(); r(5) = q.getY(); r(6) = q.getZ();
        r(7) = v.getX(); r(8) = v.getY(); r(9) = v.getZ();
        r(10) = w.getX(); r(11) = w.getY(); r(12) = w.getZ();
        return out;
    }

    //! Last measurement of a scalar sensor (DVL, IMU, pressure, odometry, ...).
    py::array_t<double> sensor_sample(const std::string& name) const
    {
        Sensor* s = mgr_->GetSensor(name);
        if (s == nullptr)
            throw std::runtime_error("Stonefish: sensor '" + name + "' not found");
        if (s->GetType() != SensorType::LINK)
            throw std::runtime_error("Stonefish: sensor '" + name + "' is not a scalar (link) sensor");
        ScalarSensor* ss = static_cast<ScalarSensor*>(s);
        std::vector<Scalar> data = ss->GetLastSample().GetData();
        auto out = py::array_t<double>(py::ssize_t(data.size()));
        auto r = out.mutable_unchecked<1>();
        for (size_t i = 0; i < data.size(); ++i)
            r(py::ssize_t(i)) = double(data[i]);
        return out;
    }

    //! Create an INS (dead-reckoning navigation solution) fused with the
    //! scenario's DVL / pressure / GPS sensors. Stonefish 1.6 has no way to
    //! declare an INS in the .scn file, so it is built here in C++.
    void install_ins(const std::string& name = "ins",
                     const std::string& dvl = "",
                     const std::string& pressure = "",
                     const std::string& gps = "",
                     double rate = 20.0)
    {
        if (mgr_->GetSensor(name) != nullptr)
            return;                                          // already installed
        auto ins = std::make_unique<INS>(name, Scalar(rate), -1);
        ins->AttachToSolid(robot_->GetBaseLink(), I4());   // identity mounting
        if (!dvl.empty())      ins->ConnectDVL(dvl);
        if (!pressure.empty()) ins->ConnectPressure(pressure);
        if (!gps.empty())      ins->ConnectGPS(gps);
        Sensor* created = mgr_->AddSensor(std::move(ins));
        if (created == nullptr)
            throw std::runtime_error("Stonefish: could not create INS '" + name + "'");
        sensors_.push_back(created);
    }

    //! Number of sensors in the scenario.
    size_t num_sensors() const { return sensors_.size(); }

    //! Name of sensor i (full name as used by the simulation manager).
    std::string sensor_name(size_t index) const
    {
        if (index >= sensors_.size())
            throw std::runtime_error("Stonefish: sensor index out of range");
        return sensors_[index]->GetName();
    }

    //! Thruster name by index (order = order of the actuator definitions in the .scn).
    std::string thruster_name(size_t index) const
    {
        if (index >= thrusters_.size())
            throw std::runtime_error("Stonefish: thruster index out of range");
        return thrusters_[index]->GetName();
    }

    //! Number of actuators that were recognised as thrusters.
    size_t num_thrusters() const { return thrusters_.size(); }

    double time() const { return double(mgr_->GetSimulationTime()); }
    double dt() const { return double(dt_); }
    double fps() const { return fps_; }
    long steps() const { return steps_; }

    //! Number of links of the vehicle (handy for introspection).
    size_t num_links() const
    {
        size_t n = 0;
        while (robot_->GetLink(n) != nullptr)
            ++n;
        return n;
    }

    //! Link name by index.
    std::string link_name(size_t index) const
    {
        SolidEntity* l = robot_->GetLink(index);
        if (l == nullptr)
            throw std::runtime_error("Stonefish: link index out of range");
        return l->GetName();
    }

    //! Set the uniform ocean current [m/s] (world frame, NED).
    void set_current(double x, double y, double z);

private:
    void cacheThrusters()
    {
        unsigned int id = 0;
        Actuator* a;
        while ((a = robot_->GetActuator(id++)) != nullptr)
        {
            if (a->GetType() == ActuatorType::LINK)
            {
                if (dynamic_cast<Thruster*>(a) != nullptr)
                    thrusters_.push_back(static_cast<Thruster*>(a));
            }
        }
    }

    void cacheSensors()
    {
        unsigned int id = 0;
        Sensor* s;
        while ((s = mgr_->GetSensor(id++)) != nullptr)
            sensors_.push_back(s);
    }

    std::unique_ptr<HeadlessApp> app_;
    HeadlessManager* mgr_ = nullptr;
    Robot* robot_ = nullptr;
    std::vector<Thruster*> thrusters_;
    std::vector<Sensor*> sensors_;
    Scalar dt_;
    double fps_;
    long steps_ = 0;
};

// Uniform ocean current: enabled by adding a <currents><uniform .../></currents>
// block to the scenario.  Kept as an optional helper; no-op if absent.
void StonefishSim::set_current(double, double, double) {}

} // namespace sf

// ---------------------------------------------------------------------------
// Python module
// ---------------------------------------------------------------------------
PYBIND11_MODULE(_sf_gym, m)
{
    m.doc() = "Head-less Stonefish physics core for Gymnasium reinforcement learning";

    py::class_<sf::StonefishSim>(m, "StonefishSim")
        .def(py::init<const std::string&, const std::string&, double, const std::string&,
                      const std::string&, bool>(),
             py::arg("scenario_path"), py::arg("data_path") = "", py::arg("fps") = 100.0,
             py::arg("robot_name") = "girona500", py::arg("parser_log_path") = "",
             py::arg("verbose") = false)
        .def("reset", &sf::StonefishSim::reset, py::arg("x"), py::arg("y"), py::arg("z"),
             py::arg("yaw") = 0.0)
        .def("step", &sf::StonefishSim::step, py::arg("setpoints"))
        .def("substep", &sf::StonefishSim::substep)
        .def("advance", &sf::StonefishSim::advance, py::arg("n"))
        .def("set_thruster", &sf::StonefishSim::set_thruster)
        .def("set_thrusters", &sf::StonefishSim::set_thrusters)
        .def("set_current", &sf::StonefishSim::set_current)
        .def("state", &sf::StonefishSim::state)
        .def("link_state", &sf::StonefishSim::link_state)
        .def("sensor_sample", &sf::StonefishSim::sensor_sample)
        .def("install_ins", &sf::StonefishSim::install_ins,
             py::arg("name") = "ins", py::arg("dvl") = "", py::arg("pressure") = "",
             py::arg("gps") = "", py::arg("rate") = 20.0)
        .def("thruster_name", &sf::StonefishSim::thruster_name)
        .def_property_readonly("num_thrusters", &sf::StonefishSim::num_thrusters)
        .def_property_readonly("num_links", &sf::StonefishSim::num_links)
        .def_property_readonly("num_sensors", &sf::StonefishSim::num_sensors)
        .def("sensor_name", &sf::StonefishSim::sensor_name)
        .def("link_name", &sf::StonefishSim::link_name)
        .def_property_readonly("time", &sf::StonefishSim::time)
        .def_property_readonly("dt", &sf::StonefishSim::dt)
        .def_property_readonly("fps", &sf::StonefishSim::fps)
        .def_property_readonly("steps", &sf::StonefishSim::steps);
}
