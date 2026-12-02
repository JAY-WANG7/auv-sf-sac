"""Stonefish 物理层 —— 围绕 C++ 扩展 `_sf_gym` 的薄封装。

职责只有三件事，别的都交给 env.py：

1. **把"归一化动作"翻译成 4 个推进器的 setpoint**（纵向两桨 + 垂向两桨），并补偿实测
   定出来的两个非线性：航速死区、差动 → 转向率的饱和；
2. **深度保持**（配平到近中性后仍有 −0.09 m/s 的残余爬升，靠垂向两桨的 PID 压住）；
3. **读 Stonefish 的传感器**并把世界系速度换算成体轴 (u, v, r) 与深度/航向。

平台是**欠驱动**的：横向推进器 `ThrusterSway` 已经从场景里删掉，水平面 3 自由度只剩
"纵向合力 + 差动偏航力矩"两个输入，横向速度 v 只能由转向耦合产生（满差动时 ≈ −0.16 m/s）。
垂向两桨不占动作维度，只由内部 PID 驱动（相当于真实 AUV 的深度自动驾驶仪）。

实测标定（`scenarios/girona500_underactuated.scn`，fps = 100，深度 20 m，见 `scripts/calibrate.py`）：

    纵向 setpoint -> 稳态航速        差动 d -> 转向率 r（巡航 sp 0.73）
    0.15 -> 0.025 m/s                0.15 -> 0.093 rad/s
    0.25 -> 0.077 m/s                0.29 -> 0.168 rad/s
    0.35 -> 0.154 m/s                0.45 -> 0.196 rad/s
    0.45 -> 0.234 m/s                0.60 -> 0.210 rad/s
    0.60 -> 0.360 m/s
    0.75 -> 0.467 m/s
    1.00 -> 0.633 m/s

两个结论直接决定了下面的实现：

* **纵向有明显死区**：setpoint < 0.45 时推力抵不过阻力。若把动作线性映到 setpoint，
  一半动作空间是废的。所以先把动作映成"期望航速"，再用上表的反函数取 setpoint。
* **偏航链路是饱和的**：差动 0.15 就拿到 44% 的转向率，最后 25% 要 2–3 倍差动还要掉速
  40%。所以偏航动作也查表（`_YAW_CMD/_YAW_DIFF`），把它抹平成 `|a_N| ∝ 转向率`。
* **真实的转向权限**（0.21 rad/s）只有自己写的 6-DOF 模型（~0.4 rad/s）的一半，这正是
  `auv-sim-sac` 的 dr_weak 档想覆盖的情形；现在不用猜，训练就在这个权限上做。
"""

from __future__ import annotations

import math
import os
from pathlib import Path as _FsPath

import numpy as np

__all__ = ["StonefishAUV", "U_MAX", "DEFAULT_SCENARIO", "SPEED_TABLE"]

# --------------------------------------------------------------------------- #
# 资源定位
# --------------------------------------------------------------------------- #
_PKG = _FsPath(__file__).resolve().parent
_ROOT = _PKG.parent
DEFAULT_SCENARIO = _ROOT / "scenarios" / "girona500_underactuated.scn"

# 实测：满推力稳态航速 [m/s]
U_MAX = 0.633
# (setpoint, 稳态航速) —— 单调表，用于死区补偿取反
# 数据来自 scripts/calibrate.py 的 A 段（欠驱动版：4 推进器、中性浮力配平）
SPEED_TABLE = (
    (0.00, 0.000),
    (0.10, 0.010),
    (0.15, 0.025),
    (0.20, 0.048),
    (0.25, 0.077),
    (0.30, 0.117),
    (0.35, 0.154),
    (0.45, 0.234),
    (0.60, 0.360),
    (0.75, 0.467),
    (1.00, 0.633),
)

_DT_MAX_SETPOINT = 1.0          # 偏航差动上限（原始 setpoint 空间，标定用）
R_MAX = 0.21                    # [rad/s] 巡航航速、满偏航指令下的稳态转向率（实测量）
# 差动推力 → 转向率是强非线性的：巡航时 d=0.15 就拿到 44% 的转向率，最后 25% 需要
# 2–3 倍的差动。这里直接存实测的反查表，把动作空间抹平成"|a_N| ∝ 转向率"。
_YAW_CMD = (0.0, 0.25, 0.50, 0.75, 1.0)
_YAW_DIFF = (0.0, 0.09, 0.17, 0.27, 0.55)   # 对应 sp_fwd = 0.73 时的差动量
_YAW_DIFF_REF = 0.73                        # 上表对应的巡航 setpoint
_HEAVE_DEADBAND = 0.22          # 垂向推进器死区（|setpoint| 低于此值几乎不出力）


def _speed_to_setpoint(u: float) -> float:
    """把期望航速 [m/s] 映射成纵向推进器 setpoint 的绝对值（含死区补偿）。"""
    u = float(np.clip(u, 0.0, U_MAX))
    sp_tab = np.array([s for s, _ in SPEED_TABLE])
    u_tab = np.array([v for _, v in SPEED_TABLE])
    return float(np.interp(u, u_tab, sp_tab))


def _setpoint_to_speed(sp: float) -> float:
    """setpoint -> 稳态航速（正向），用于标定脚本与自检。"""
    sp_tab = np.array([s for s, _ in SPEED_TABLE])
    u_tab = np.array([v for _, v in SPEED_TABLE])
    return float(np.interp(abs(sp), sp_tab, u_tab))


def _quaternion_yaw(w: float, x: float, y: float, z: float) -> float:
    """四元数 -> 偏航角（绕 z 轴，NED 下顺时针为正）。"""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class StonefishAUV:
    """一艘 Girona500 + 内部深度 PD 的"半被控"对象。

    典型用法::

        auv = StonefishAUV()
        auv.reset(x=0.0, y=0.0, depth=20.0, psi=0.0)
        for _ in range(10):          # 0.1 s 控制周期 = 10 个物理步
            auv.command(thrust_cmd=0.3, yaw_cmd=0.0)
            auv.step()
        print(auv.state())

    `thrust_cmd` / `yaw_cmd` 都是 [-1, 1]，语义与 auv-sim-sac 的 2 维动作一致：
    thrust_cmd = +1 → 满速前进（0.63 m/s），0 → 巡航速度（0.45 m/s），-1 → 停车；
    yaw_cmd = ±1 → 满差动（实测约 0.23 rad/s）。
    """

    def __init__(self,
                 scenario: str | os.PathLike | None = None,
                 fps: float = 100.0,
                 robot_name: str = "girona500",
                 data_path: str | os.PathLike | None = None,
                 parser_log: str | os.PathLike | None = None,
                 depth_kp: float = 1.50,
                 depth_kd: float = 2.00,
                 depth_ki: float = 0.40,
                 ins_rate: float = 20.0,
                 u_cruise: float = 0.45,
                 verbose: bool = False):
        from ._sf_gym import StonefishSim   # 延迟导入：没编译时报错更清楚

        self.scenario = str(scenario or DEFAULT_SCENARIO)
        if not os.path.isfile(self.scenario):
            raise FileNotFoundError(f"找不到场景文件: {self.scenario}")
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.u_cruise = float(u_cruise)
        self.depth_kp = float(depth_kp)
        self.depth_kd = float(depth_kd)
        self.depth_ki = float(depth_ki)
        self.target_depth = 20.0
        self._depth_integ = 0.0
        self.ins_rate = float(ins_rate)

        self.sim = StonefishSim(
            self.scenario,
            str(data_path) if data_path else "",
            self.fps,
            robot_name,
            str(parser_log) if parser_log else "",
            bool(verbose),
        )
        self._thruster_index = {self.sim.thruster_name(i): i
                                for i in range(self.sim.num_thrusters)}
        self.n_thrusters = self.sim.num_thrusters
        self._cmd = np.zeros(self.n_thrusters)
        # 推进器按名字解析，缺哪个就禁用哪一路（横向推进器已被物理删除）
        def _idx(suffix):
            for name, i in self._thruster_index.items():
                if name.endswith("/" + suffix):
                    return i
            return -1
        self._i_port = _idx("ThrusterSurgePort")
        self._i_stbd = _idx("ThrusterSurgeStarboard")
        self._i_hb = _idx("ThrusterHeaveBow")
        self._i_hs = _idx("ThrusterHeaveStern")
        if self._i_port < 0 or self._i_stbd < 0:
            raise RuntimeError("场景里缺少纵向推进器 ThrusterSurgePort/Starboard")

        # 惯导（Stonefish 1.6 无法在 .scn 里声明 INS，只能在 C++ 里装）
        self._sensor_names = {self.sim.sensor_name(i) for i in range(self.sim.num_sensors)}
        robot = robot_name
        self.has_ins = False
        if any(n.endswith("/dvl") for n in self._sensor_names):
            try:
                self.sim.install_ins(
                    f"{robot}/ins",
                    f"{robot}/dvl" if f"{robot}/dvl" in self._sensor_names else "",
                    f"{robot}/pressure" if f"{robot}/pressure" in self._sensor_names else "",
                    f"{robot}/gps" if f"{robot}/gps" in self._sensor_names else "",
                    self.ins_rate)
                self.has_ins = f"{robot}/ins" in {
                    self.sim.sensor_name(i) for i in range(self.sim.num_sensors)}
            except Exception as exc:              # 无 DVL 的场景不装惯导
                if verbose:
                    print(f"[StonefishAUV] INS 未安装: {exc}")
        self._sensor_names = {self.sim.sensor_name(i) for i in range(self.sim.num_sensors)}

        if verbose:
            print(f"[StonefishAUV] {self.scenario} @ {self.fps:g} Hz, "
                  f"{self.n_thrusters} thrusters, dt={self.dt*1e3:.1f} ms")

    # ------------------------------------------------------------------ #
    # 状态
    # ------------------------------------------------------------------ #
    def state(self) -> dict:
        """返回世界系与体轴系状态（单次 C++ 调用 + 纯 Python 三角运算）。"""
        s = self.sim.state()
        w, x, y, z = s[3], s[4], s[5], s[6]
        psi = _quaternion_yaw(w, x, y, z)
        vx, vy, vz = s[7], s[8], s[9]
        c, sn = math.cos(psi), math.sin(psi)
        return {
            "x": float(s[0]), "y": float(s[1]), "depth": float(s[2]),
            "psi": psi,
            "u": float(c * vx + sn * vy),      # 纵向（体轴 +x）
            "v": float(-sn * vx + c * vy),     # 横向（体轴 +y，右舷）
            "r": float(s[12]),                 # 偏航角速度
            "vz": float(vz),                   # 世界系垂向速度（+z 向下）
            "quat": (float(w), float(x), float(y), float(z)),
        }

    # ------------------------------------------------------------------ #
    # 传感器（全部来自 Stonefish 的物理仿真，不是 Python 噪声模型）
    # ------------------------------------------------------------------ #
    def sensors(self) -> dict:
        """读一帧 Stonefish 传感器（DVL / 罗经 / 压力 / IMU / 惯导）。

        返回的 dict 里所有键都可能缺失（场景里没装该传感器），调用方需自行兜底。
        通道定义：
          dvl     = [vx, vy, vz, altitude, water_vx, water_vy, water_vz, status]  (体轴系, m/s, m)
          compass = [yaw]                                                         (rad, NED)
          pressure= [Pa]
          imu     = [roll, pitch, yaw, wx, wy, wz, ax, ay, az]
          ins     = [N, E, D, altitude, lat, lon, vx, vy, vz, roll, pitch, yaw, p, q, r, ax, ay, az]
        """
        out = {}
        for key, suffix in (("dvl", "/dvl"), ("compass", "/compass"),
                            ("pressure", "/pressure"), ("imu", "/imu_filter"),
                            ("ins", "/ins")):
            name = next((n for n in self._sensor_names if n.endswith(suffix)), None)
            if name is None:
                continue
            try:
                out[key] = self.sim.sensor_sample(name)
            except Exception:
                pass
        return out

    # ------------------------------------------------------------------ #
    # 控制
    # ------------------------------------------------------------------ #
    def command(self, thrust_cmd: float, yaw_cmd: float,
                depth_cmd: float | None = None,
                thrust_scale: float = 1.0, yaw_scale: float = 1.0) -> np.ndarray:
        """把 (推力, 偏航) 归一化指令翻译成 5 个推进器 setpoint（不推进物理）。

        推力映射保证 thrust_cmd=0 时航速约等于 u_cruise（而不是 0），
        这样策略的"零动作"就是巡航，学的是**残差**控制 —— 与 auv-sim-sac 一致。
        """
        st = self.state()
        depth_target = self.target_depth if depth_cmd is None else float(depth_cmd)

        t = float(np.clip(thrust_cmd, -1.0, 1.0))
        # +1 -> U_MAX, 0 -> u_cruise, -1 -> 0，两段都是线性的
        if t >= 0.0:
            u_des = self.u_cruise + t * (U_MAX - self.u_cruise)
        else:
            u_des = self.u_cruise * (1.0 + t)
        # 执行器权限缩放（域随机化用）：模拟螺旋桨结垢/电池电压下降，
        # 只改变"同样的指令换来多少速度/转向率"，不改变车体动力学本身。
        u_des = u_des * float(np.clip(thrust_scale, 0.05, 2.0))
        sp_fwd = _speed_to_setpoint(u_des)

        # 偏航指令 = **期望转向率**（|a_N| ∝ r）。差动曲线是标定出来的非线性反查表，
        # 再按当前推力大小等比例缩放（推得越快，可用的差动余量越大）。
        a_n = float(np.clip(yaw_cmd, -1.0, 1.0)) * float(np.clip(yaw_scale, 0.05, 2.0))
        a_n = float(np.clip(a_n, -1.0, 1.0))
        # 注意：差动量是**绝对 setpoint**，不能按 sp_fwd 等比缩放 —— 域随机化把推力权限
        # 压到 0.3 时 sp 只有 0.2，再乘个比例就几乎转不动了，策略会直接失控。
        d = float(np.interp(abs(a_n), _YAW_CMD, _YAW_DIFF))
        d = math.copysign(d, a_n) if a_n != 0.0 else 0.0
        d = float(np.clip(d, -1.0, 1.0))

        return self._apply(sp_fwd, d, depth_cmd=depth_target)

    def command_heading(self, thrust_cmd: float, psi_off: float,
                        psi_path: float = 0.0,
                        depth_cmd: float | None = None,
                        thrust_scale: float = 1.0,
                        kp: float = 3.0, kd: float = 1.0,
                        d_max: float | None = None) -> np.ndarray:
        """方案 D 的"航向语义"动作：策略只给**期望航向偏置**，差动由固定增益内环算。

            psi_des = psi_path + psi_off
            d       = kp * wrap(psi_des - psi) - kd * r

        与 `command()` 的区别只在"谁决定差动量"：这里由内环决定，策略学的是慢变量。
        物理上仍然是 2 个输入（纵向推力 + 偏航力矩），欠驱动约束不变。
        """
        from .paths import wrap_pi

        st = self.state()
        depth_target = self.target_depth if depth_cmd is None else float(depth_cmd)

        t = float(np.clip(thrust_cmd, -1.0, 1.0))
        if t >= 0.0:
            u_des = self.u_cruise + t * (U_MAX - self.u_cruise)
        else:
            u_des = self.u_cruise * (1.0 + t)
        u_des = u_des * float(np.clip(thrust_scale, 0.05, 2.0))
        sp_fwd = _speed_to_setpoint(u_des)

        psi_des = float(psi_path) + float(psi_off)
        err = wrap_pi(psi_des - st["psi"])
        d = kp * err - kd * st["r"]
        lim = float(d_max) if d_max is not None else float(_YAW_DIFF[-1])
        d = float(np.clip(d, -lim, lim))
        return self._apply(sp_fwd, d, depth_cmd=depth_target)

    # ------------------------------------------------------------------ #
    def _heave(self, depth_target: float) -> float:
        """深度辅助环（PID）：深度偏深（depth > target）要上浮 -> 正 setpoint（+1 = 上浮）。

        这不是策略的输出维度，只是让三自由度平面假设在物理上成立
        （相当于真实 AUV 的定深自动驾驶仪）。积分项用来吃掉配平误差与巡航俯仰带来的静差。
        """
        st = self.state()
        err = st["depth"] - float(depth_target)
        self._depth_integ = float(np.clip(self._depth_integ + err * self.dt, -3.0, 3.0))
        hv = (self.depth_kp * err + self.depth_kd * st["vz"]
              + self.depth_ki * self._depth_integ)
        hv = float(np.clip(hv, -1.0, 1.0))
        if abs(hv) > 1e-3:                       # 死区补偿：要么不出力，要么越过死区
            hv = math.copysign(_HEAVE_DEADBAND + (1.0 - _HEAVE_DEADBAND) * abs(hv), hv)
        return hv

    def _apply(self, sp_fwd: float, diff: float, depth_cmd: float | None = None) -> np.ndarray:
        """把 (正向前进 setpoint, 差动量) 落到推进器上，深度环自动接管垂向。"""
        depth_target = self.target_depth if depth_cmd is None else float(depth_cmd)
        hv = self._heave(depth_target)
        port = -(sp_fwd + diff)
        stbd = -(sp_fwd - diff)
        cmd = np.zeros(self.n_thrusters, dtype=np.float64)
        cmd[self._i_port] = port
        cmd[self._i_stbd] = stbd
        if self._i_hb >= 0:
            cmd[self._i_hb] = hv
        if self._i_hs >= 0:
            cmd[self._i_hs] = hv
        self.set_thrusters(np.clip(cmd, -1.0, 1.0))
        return self._cmd.copy()

    def set_thrusters(self, values) -> None:
        v = np.asarray(values, dtype=np.float64).ravel()
        self._cmd[:] = 0.0
        n = min(v.size, self.n_thrusters)
        self._cmd[:n] = v[:n]
        self.sim.set_thrusters([float(x) for x in self._cmd])

    # ------------------------------------------------------------------ #
    # 推进 / 复位
    # ------------------------------------------------------------------ #
    def step_many(self, n: int) -> None:
        """连续推进 n 个物理步（整段留在 C++ 里，省掉逐次 pybind 开销）。"""
        if n >= 1:
            self.sim.advance(int(n))

    def step(self) -> None:
        self.sim.substep()

    def run(self, seconds: float, thrust_cmd: float = 0.0, yaw_cmd: float = 0.0,
            depth_cmd: float | None = None, thrust_scale: float = 1.0,
            yaw_scale: float = 1.0) -> dict:
        """以当前指令推进 seconds 秒（控制周期内保持指令不变）。"""
        self.command(thrust_cmd, yaw_cmd, depth_cmd, thrust_scale, yaw_scale)
        for _ in range(max(int(round(seconds * self.fps)), 1)):
            self.step()
        return self.state()

    def reset(self, x: float = 0.0, y: float = 0.0, depth: float = 20.0,
              psi: float = 0.0, settle: float = 0.0) -> dict:
        """瞬移复位（Robot::Respawn，不重建世界）。depth 为正 = 水面以下。"""
        self.target_depth = float(depth)
        self._depth_integ = 0.0
        self.sim.reset(float(x), float(y), float(depth), float(psi))
        self._cmd[:] = 0.0
        if settle > 0.0:
            self.run(settle, 0.0, 0.0, depth)
        return self.state()

    # ------------------------------------------------------------------ #
    # 杂项
    # ------------------------------------------------------------------ #
    @property
    def time(self) -> float:
        return float(self.sim.time)

    def thruster_names(self):
        return [self.sim.thruster_name(i) for i in range(self.n_thrusters)]

    def __del__(self):
        # 保证 C++ 对象先于解释器退出被销毁（否则 SDL/日志可能报错）
        self.sim = None
