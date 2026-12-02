#!/usr/bin/python3
"""把 auv-sf-sac 训练出的策略接到 Stonefish 上闭环，并把三维结果发到 RViz。

这是 `auv-sim-sac/ros2/auv_track_node.py` 的"换引擎"版本：任务、航线、传感器噪声
和观测拼装完全沿用，但**动作 → 推进器**这一段改成从 `auv_sf_sac/sim.py` 导出的
同一套映射（期望航速反查 setpoint 表 + 死区补偿 + 深度 PD）。这一条不能省：
训练时用的是"速度指令"语义，如果部署端用"推力比例"语义，同一个观测对应的推力
就不一样，闭环表现和 docs/RESULTS.md 里的数字对不上，而且几乎查不出原因。

为什么节点跑在 /usr/bin/python3 上：ROS 2 Jazzy 的 rclpy 扩展是 CPython 3.12
编译的，训练用的 conda 环境是 3.10，加载不了。所以策略由 scripts/export_npz.py
导出成 .npz，这里用 numpy 前向（两层 MLP，与 torch 差 1e-6 量级）。

三个终端（详见 docs/DEPLOY_RVIZ.md）::

    # 1) Stonefish（带图形窗口，看 3D 场景）
    source /opt/ros/jazzy/setup.bash && source ~/ros2_sf/install/setup.bash
    ros2 run stonefish_ros2 stonefish_simulator ~/stonefish/Library \
        ~/ros2_sf/scenarios/girona500auv_demo.scn 100 1280 720 medium

    # 2) 策略节点（合成传感器 → 观测 → 动作 → thruster_setpoints + RViz markers）
    /usr/bin/python3 ros2/auv_sf_track_node.py --policy models/sf_sac_dr_300k.npz

    # 3) RViz
    rviz2 -d ros2/auv_sf_track.rviz
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import sys
import types
from collections import deque

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import Point, Quaternion, TransformStamped
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from std_msgs.msg import ColorRGBA, Float64MultiArray
    from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
    from visualization_msgs.msg import Marker, MarkerArray
except ImportError as _err:  # 最常见的原因：用了 conda 的 python
    sys.stderr.write(
        "\n[auv_sf_track_node] 无法导入 ROS 2 的 Python 模块：" + str(_err) + "\n"
        f"  当前解释器：{sys.executable}（Python {sys.version.split()[0]}）\n"
        "  ROS 2 Jazzy 的扩展模块是为 CPython 3.12 编译的，conda 环境（3.10）\n"
        "  只能看见 /opt/ros/jazzy 下的 .py 文件，加载不了 _rclpy_pybind11 的 .so。\n"
        "  正确做法：conda deactivate，然后用系统解释器跑：\n"
        "      /usr/bin/python3 ros2/auv_sf_track_node.py --policy ...\n")
    raise SystemExit(1)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, "auv_sf_sac")


def _load_light_modules():
    """按文件路径加载 auv_sf_sac 里**只有 numpy 依赖**的四个模块。

    不能直接 `import auv_sf_sac`：包的 __init__ 会连锁 import env.py → gymnasium、
    sim.py → _sf_gym.so，而系统 python 里这两样都没有（也不该有）。
    这里先注册一个空壳包，再逐个把子模块塞进 sys.modules，相对 import 就能工作。
    """
    if "auv_sf_sac" not in sys.modules:
        pkg = types.ModuleType("auv_sf_sac")
        pkg.__path__ = [PKG]
        sys.modules["auv_sf_sac"] = pkg
    for name in ("guidance", "paths", "sensors", "quality"):
        key = f"auv_sf_sac.{name}"
        if key in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(key, os.path.join(PKG, name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)


_load_light_modules()

from auv_sf_sac.guidance import Path  # noqa: E402
from auv_sf_sac.paths import DEFAULT_KINDS, PATH_LENGTH, make_path, wrap_pi  # noqa: E402
from auv_sf_sac.quality import SENSOR_QUALITY  # noqa: E402
from auv_sf_sac.sensors import SensorConfig, SensorModel  # noqa: E402


# ---------------------------------------------------------------------- #
class NpActor:
    """与 CleanRL 的 Actor 等价的前向（numpy 版），外加训练时的动作映射常量。"""

    def __init__(self, path: str):
        d = np.load(path)
        self.w1, self.b1 = d["fc1.weight"], d["fc1.bias"]
        self.w2, self.b2 = d["fc2.weight"], d["fc2.bias"]
        self.wm, self.bm = d["fc_mean.weight"], d["fc_mean.bias"]
        self.scale, self.bias = d["action_scale"], d["action_bias"]
        self.obs_dim = int(self.w1.shape[1])
        # 每帧维度：12 基础 + 3 lookahead(可选) + 2 LOS(可选) + 2 上一帧动作
        self.los_obs = bool(int(d["los_obs"])) if "los_obs" in d.files else False
        self.los_delta = float(d["los_delta"]) if "los_delta" in d.files else 4.0
        self.e_scale = float(d["e_scale"]) if "e_scale" in d.files else 10.0
        self.n_frame = (int(d["n_frame"]) if "n_frame" in d.files
                        else 12 + 3 + (2 if self.los_obs else 0) + 2)

        # 动作映射常量：与训练时 sim.py 里的完全一致
        self.u_cruise = float(d["u_cruise"])
        self.u_max = float(d["u_max"])
        self.speeds = np.asarray(d["speed_table_speed"], float)        # 稳态航速 [m/s]
        self.setpoints = np.asarray(d["speed_table_setpoint"], float)  # 对应原始 setpoint
        self.d_max = float(d["d_max_setpoint"])
        self.yaw_cmd_tab = np.asarray(d["yaw_cmd_table"], float)
        self.yaw_diff_tab = np.asarray(d["yaw_diff_table"], float)
        self.yaw_diff_ref = float(d["yaw_diff_ref"])
        self.heave_deadband = float(d["heave_deadband"])
        self.depth_kp = float(d["depth_kp"])
        self.depth_kd = float(d["depth_kd"])
        self.depth_ki = float(d["depth_ki"]) if "depth_ki" in d else 0.0
        # 动作语义标签：旧 npz 没有这个字段 → 力矩语义（行为与之前完全一致）
        self.yaw_mode = str(d["yaw_mode"]) if "yaw_mode" in d else "torque"
        self.kp_yaw = float(d["kp_yaw"]) if "kp_yaw" in d else 3.0
        self.kd_yaw = float(d["kd_yaw"]) if "kd_yaw" in d else 1.0
        self.psi_off_max = float(d["psi_off_max"]) if "psi_off_max" in d else 0.35
        self.sigma_obs = bool(int(d["sigma_obs"])) if "sigma_obs" in d else False

    def act(self, obs: np.ndarray) -> np.ndarray:
        h = np.maximum(obs.astype(np.float32) @ self.w1.T + self.b1, 0.0)
        h = np.maximum(h @ self.w2.T + self.b2, 0.0)
        mean = h @ self.wm.T + self.bm
        return np.tanh(mean) * self.scale + self.bias

    def speed_to_setpoint(self, u: float) -> float:
        """期望航速 → 原始 setpoint（np.interp 反查，含低速死区补偿）。"""
        return float(np.interp(u, self.speeds, self.setpoints))


def _heading_of(tan) -> float:
    return float(np.arctan2(tan[1], tan[0]))


def _rotate(pts: np.ndarray, th: float) -> np.ndarray:
    c, s = math.cos(th), math.sin(th)
    return pts @ np.array([[c, s], [-s, c]])   # == R(th) @ p，航向约定下成立


class AUVSFTrackNode(Node):
    def __init__(self, a, actor: NpActor):
        super().__init__("auv_sf_track")
        self.a = a
        self.actor = actor

        # ---- 传感器模型：与训练**同一份**质量档位与噪声参数 ----
        self.sensors = SensorModel(SensorConfig(seed=a.sensor_seed,
                                                **SENSOR_QUALITY[a.quality]))
        self.sensors.altitude = float(a.altitude)

        self.rng = np.random.default_rng(a.seed)

        self.pub = self.create_publisher(Float64MultiArray, a.setpoint_topic, 10)
        self.pub_mk = self.create_publisher(MarkerArray, a.marker_topic, 10)
        self.create_subscription(Odometry, a.odom_topic, self.on_odom, 10)

        # RViz：world_ned -> map 的静态变换（NED 的 z 向下，直接把 world_ned 当
        # Fixed Frame 会让整个世界在 RViz 里倒过来），Marker 全部画在 map 下
        self.static_br = StaticTransformBroadcaster(self)
        self._publish_map_tf()

        self.traj = []             # [(east, north, up)]，map 坐标系
        self._mk_n = 0
        self._mk_every = max(1, int(round(a.rate / 5.0)))   # 控制 10 Hz → 可视化 5 Hz

        self.path = None
        self.p0 = None
        self.psi0 = None
        self.frames = deque(maxlen=a.history)
        self.prev_a = np.zeros(2, np.float32)
        self.z = None

        # 传感器零阶保持状态
        self.psi_m = 0.0
        self.u_m = self.v_m = 0.0
        self.gyro_r = 0.0
        self.depth_m = 0.0
        self.dvl_valid = 1.0
        self.e_fix = self.s_fix = 0.0
        self.t_last_fix = 0.0
        self.dr = np.zeros(2)
        self.n_fix = 0
        self._acc = dict(dvl=0.0, depth=0.0, usbl=0.0)
        self.t = 0.0

        self.px = self.py = self.pz = 0.0
        self.w_down = 0.0
        # 横向误差 1-D 卡尔曼滤波（与 auv_sf_sac/env.py 的训练端逐行等价）
        self.e_kf = None
        self.p_kf = 4.0
        self.q_kf = 0.02
        self._depth_now = 0.0
        self._depth_integ = 0.0
        self.depth_target = None
        self.log_rows = []
        self._t_wait = -1.0
        self._last_odom_xy = None
        self._t_odom = None
        self._stale_warned = False

        self.create_timer(1.0 / a.rate, self.on_timer)
        self.get_logger().info(
            f"策略 {a.policy}：obs_dim={actor.obs_dim} u_cruise={actor.u_cruise:.2f} "
            f"u_max={actor.u_max:.2f} | 航线={a.path} 质量档={a.quality} 历史={a.history} "
            f"起始横向偏移={a.start_offset:+.1f} m")
        self.get_logger().info(
            f"推进器指令发往 {a.setpoint_topic}；三维标记 {a.marker_topic}（5 Hz），"
            f"静态 TF world_ned -> map 已发布 —— RViz 的 Fixed Frame 选 map")

    # ------------------------------------------------------------------ #
    def _publish_map_tf(self):
        t = TransformStamped()
        t.header.frame_id = "world_ned"
        t.child_frame_id = "map"
        t.transform.rotation = Quaternion(x=0.7071068, y=0.7071068, z=0.0, w=0.0)
        self.static_br.sendTransform(t)

    def on_odom(self, m):
        self._t_odom = self.get_clock().now()
        q = m.pose.pose.orientation
        yaw = float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y),
                               1.0 - 2.0 * (q.y * q.y + q.z * q.z)))
        p = m.pose.pose.position
        tw = m.twist.twist
        # 与 auvsim/env 的状态向量对齐：x 向北、y 向东、psi 自北顺时针、z 向下为深度
        self.z = np.array([p.x, p.y, yaw, tw.linear.x, tw.linear.y, tw.angular.z, 0.0], float)
        if self._last_odom_xy is not None and self.t > 1.0:
            d = math.hypot(float(p.x) - self._last_odom_xy[0], float(p.y) - self._last_odom_xy[1])
            if d > 2.0:
                self.get_logger().warn(
                    f"{self.a.odom_topic} 单步跳变 {d:.1f} m —— 很可能有多个 Stonefish "
                    f"实例同时在发布，请只保留一个（pgrep -f stonefish_simulator）")
        self._last_odom_xy = (float(p.x), float(p.y))
        self.px, self.py, self.pz = float(p.x), float(p.y), float(p.z)
        self.w_down = float(tw.linear.z)
        self.psi = float(yaw)
        self.r = float(tw.angular.z)

    # ------------------------------------------------------------------ #
    def _init_from_first_pose(self):
        """用机器人的开机位姿把"局部航线"搬进世界系。

        训练时航线是随机的、机器人出生在航线附近；仿真里机器人出生点是 .scn
        定的。做法：先在局部系里按训练同样的分布抽一条航线 + 出生点（s0、横向
        偏移、航向偏差），再求一个刚体变换把局部出生点对齐到真实开机位姿 ——
        于是初始横向误差/航向偏差正好等于我们指定的值。
        """
        kind = (str(self.rng.choice(DEFAULT_KINDS)) if self.a.path == "random"
                else self.a.path)
        local = make_path(kind, self.rng, self.a.length)

        s0 = float(self.rng.uniform(0.0, 5.0))
        p_l = local.point_at(s0)
        tan = local.tangent_at(s0)
        nrm = np.array([-tan[1], tan[0]])
        off = float(self.a.start_offset)
        pos_l = p_l + nrm * off      # e>0 = 在航线右侧（与 guidance 的法向约定一致）
        psi_l = _heading_of(tan) + math.radians(self.a.start_yaw_deg)

        x0, y0, psi0 = float(self.z[0]), float(self.z[1]), float(self.z[2])
        th = psi0 - psi_l
        pts = _rotate(local.pts - pos_l, th) + np.array([x0, y0])
        self.path = Path(pts, name=kind)

        self.p0 = np.array([x0, y0])
        # 自检：航线方向必须与"机器人开机航向"一致（差一个 start-yaw-deg）
        self.get_logger().info(
            f"航线几何自检：p(s0)={np.round(self.path.point_at(s0), 2).tolist()} "
            f"p(0)={np.round(self.path.pts[0], 2).tolist()} "
            f"p(L)={np.round(self.path.pts[-1], 2).tolist()} "
            f"航向(s0)={math.degrees(_heading_of(self.path.tangent_at(s0))):+.1f}° "
            f"局部s0={s0:.2f} 局部psi_l={math.degrees(psi_l):+.1f}° 旋转角="
            f"{math.degrees(th):+.1f}°")
        self.psi0 = psi0
        self.t = 0.0
        self._kind = kind
        self.get_logger().info(
            f"航线就位：{kind} L={self.path.length:.1f} m 起点 e={self.a.start_offset:+.2f} m "
            f"航向偏差={self.a.start_yaw_deg:+.1f}° 机器人 ({x0:+.1f}, {y0:+.1f}) "
            f"psi={math.degrees(psi0):+.1f}° depth={self.pz:.1f} m")
        if self.pz < 0.5:
            self.get_logger().warn(
                f"深度只有 {self.pz:.2f} m —— 车可能还在水面以上：Stonefish 的推进器在"
                f"空气中不出力（IsInsideFluid 判断）。请把 .scn 的 world_transform "
                f"z 改成正值（例如 20）再启动")

    def _sense(self, dt: float):
        """按各自速率采样传感器，未更新时零阶保持 —— 与 env.py 的 _sense 一致。"""
        cfg = self.sensors.cfg
        self.gyro_r = float(self.sensors.imu(self.z)["gyro_r"])
        self.psi_m = float(self.sensors.compass(self.z)["psi"])

        self._acc["dvl"] += dt
        if self._acc["dvl"] >= 1.0 / cfg.dvl_rate:
            self._acc["dvl"] -= 1.0 / cfg.dvl_rate
            d = self.sensors.dvl(self.z)
            self.dvl_valid = 1.0 if d["valid"] else 0.0
            if d["valid"]:
                self.u_m, self.v_m = float(d["u"]), float(d["v"])

        self._acc["depth"] += dt
        if self._acc["depth"] >= 1.0 / cfg.depth_rate:
            self._acc["depth"] -= 1.0 / cfg.depth_rate
            self.sensors.true_depth = float(self._depth_now)
            self.depth_m = float(self.sensors.depth(self.z)["depth"])

        self._acc["usbl"] += dt
        if self._acc["usbl"] >= 1.0 / cfg.usbl_rate:
            self._acc["usbl"] -= 1.0 / cfg.usbl_rate
            fix = self.sensors.usbl(self.t, self.z)
            if fix["valid"]:
                pr = self.path.project((fix["x"], fix["y"]), self.s_fix, window=10.0)
                z_e = float(pr["e"])
                self.e_fix, self.s_fix = z_e, float(pr["s"])
                self.t_last_fix = self.t
                r_var = max(0.8, 0.05) ** 2          # 部署默认 baseline 档 USBL 噪声 0.8 m
                if self.e_kf is None:
                    self.e_kf, self.p_kf = z_e, r_var
                else:
                    k_gain = self.p_kf / (self.p_kf + r_var)
                    self.e_kf += k_gain * (z_e - self.e_kf)
                    self.p_kf *= (1.0 - k_gain)
                self.dr[:] = 0.0
                self.n_fix += 1

        # 航位推算增量：实测航向 + DVL 速度积分，投影到上次定位点的路径坐标系
        c, s = math.cos(self.psi_m), math.sin(self.psi_m)
        d = np.array([c * self.u_m - s * self.v_m,
                      s * self.u_m + c * self.v_m]) * dt
        tan = self.path.tangent_at(self.s_fix)
        nrm = np.array([-tan[1], tan[0]])
        self.dr[0] += float(nrm @ d)
        self.dr[1] += float(tan @ d)

        # 卡尔曼预测（与 env 一致）：横向误差按推算增量前进，方差按航程累积
        if self.e_kf is None:
            self.e_kf = float(self.e_fix)
        else:
            self.e_kf += float(nrm @ d)
            self.p_kf += self.q_kf * abs(float(nrm @ d)) + 1e-4

    def _curvature(self, s: float, d: float = 0.5) -> float:
        L = self.path.length
        s0, s1 = max(s - d, 0.0), min(s + d, L)
        t0, t1 = self.path.tangent_at(s0), self.path.tangent_at(s1)
        ang = wrap_pi(_heading_of(t1) - _heading_of(t0))
        return ang / max(s1 - s0, 1e-6)

    def _frame(self) -> np.ndarray:
        L = max(self.path.length, 1e-6)
        e_raw = self.e_fix + self.dr[0]
        e_use = float(self.e_kf) if self.e_kf is not None else e_raw
        e_c = float(np.clip(e_use, -20.0, 20.0))
        s_c = float(np.clip(self.s_fix + self.dr[1], 0.0, L))
        age = float(min(max(self.t - self.t_last_fix, 0.0), 20.0))

        tan = self.path.tangent_at(s_c)
        dpsi = wrap_pi(_heading_of(tan) - self.psi_m)

        out = [math.sin(self.psi_m), math.cos(self.psi_m), self.gyro_r / 0.5,
               self.u_m / 2.0, self.v_m / 0.5, self.depth_m / 20.0, self.dvl_valid,
               e_c / self.actor.e_scale, math.sin(dpsi), math.cos(dpsi), s_c / L, age / 20.0]

        if self.a.lookahead:
            tan_l = self.path.tangent_at(min(s_c + 3.0, L))
            dpsi_l = wrap_pi(_heading_of(tan_l) - self.psi_m)
            out += [self._curvature(s_c) * 20.0, math.sin(dpsi_l), math.cos(dpsi_l)]

        if getattr(self.actor, "sigma_obs", False):
            out += [float(np.clip(math.sqrt(max(self.p_kf, 0.0)) / self.actor.e_scale, 0.0, 5.0))]

        if self.actor.los_obs:
            psi_path = _heading_of(tan)
            psi_los = psi_path - math.atan2(max(min(e_c, 20.0), -20.0), max(self.actor.los_delta, 0.5))
            dpsi_los = wrap_pi(psi_los - self.psi_m)
            out += [math.sin(dpsi_los), math.cos(dpsi_los)]

        out += [self.prev_a[0], self.prev_a[1]]
        return np.asarray(out, np.float32)

    # ------------------------------------------------------------------ #
    def _act_to_setpoints(self, a: np.ndarray):
        """动作 → 4 个归一化 setpoint。与 sim.py 的 StonefishAUV.command 逐行等价。"""
        t = float(np.clip(a[0], -1.0, 1.0)) * self.a.thrust_scale
        # +1 -> u_max, 0 -> u_cruise, -1 -> 停车（两段线性）
        if t >= 0.0:
            u_des = self.actor.u_cruise + t * (self.actor.u_max - self.actor.u_cruise)
        else:
            u_des = self.actor.u_cruise * (1.0 + t)
        sp_fwd = self.actor.speed_to_setpoint(u_des)

        # 偏航：两种语义
        if getattr(self.actor, "yaw_mode", "torque") == "heading":
            # 新语义：a1 → 期望航向偏置，内环 PD 转成差动量（与 sim.command_heading 逐行等价）
            psi_off = float(np.clip(a[1], -1.0, 1.0)) * self.actor.psi_off_max * self.a.yaw_scale
            psi_path = getattr(self, "_psi_path", 0.0)
            err = math.atan2(math.sin(psi_path + psi_off - self.psi),
                             math.cos(psi_path + psi_off - self.psi))
            d = self.actor.kp_yaw * err - self.actor.kd_yaw * self.r
            d = float(np.clip(d, -self.actor.yaw_diff_tab[-1], self.actor.yaw_diff_tab[-1]))
            a_n = None
        else:
            # 旧语义：|a_N| → 差动量走标定反查表（非线性补偿），让动作与转向率近似线性
            a_n = float(np.clip(np.clip(a[1], -1.0, 1.0) * self.a.yaw_scale, -1.0, 1.0))
            d = float(np.interp(abs(a_n), self.actor.yaw_cmd_tab, self.actor.yaw_diff_tab))
        # 反查表给的是绝对 setpoint，不随推力缩放（训练侧 sim.py 同款）：
        # 缩放会让推力权限低的回合里车几乎转不动
        if a_n is not None:
            d = math.copysign(d, a_n) if a_n != 0.0 else 0.0
        d = float(np.clip(d, -1.0, 1.0))

        port = -(sp_fwd + d)          # 负 setpoint = 前进推力
        stbd = -(sp_fwd - d)

        # 深度 PID：偏深要上浮 → 正 setpoint（Stonefish 实测 +1 = 上浮），再过死区。
        # 欠驱动版把横向推进器删掉了，垂向这一对只做定深辅助环，不占策略动作维度。
        err = self._depth_now - self.depth_target
        self._depth_integ = float(np.clip(self._depth_integ + err / max(self.a.rate, 1e-6), -3.0, 3.0))
        hv = (self.actor.depth_kp * err + self.actor.depth_kd * self.w_down
              + self.actor.depth_ki * self._depth_integ)
        hv = float(np.clip(hv, -1.0, 1.0))
        if abs(hv) > 1e-3:
            hv = math.copysign(self.actor.heave_deadband
                               + (1.0 - self.actor.heave_deadband) * abs(hv), hv)
        sp = np.array([port, stbd, hv, hv], float)   # 4 个推进器：无横向推进器
        return np.clip(sp, -1.0, 1.0), hv

    # ------------------------------------------------------------------ #
    def _check_alive(self):
        t = getattr(self, "_t_odom", None)
        if t is None:
            return
        gap = (self.get_clock().now() - t).nanoseconds / 1e9
        if gap > 3.0 and not self._stale_warned:
            self._stale_warned = True
            self.get_logger().warn(
                f"已经 {gap:.0f} s 没有新的 odometry —— 仿真大概率停住了。"
                "如果是图形版 stonefish_simulator，常见原因是它的 3D 窗口被 RViz "
                "遮住后 GL swap 阻塞（用 GUI=0 走 nogpu 版，就不会有这个问题）")
        elif gap < 1.0:
            self._stale_warned = False

    def on_timer(self):
        self._check_alive()
        if self.z is None:
            now = self.get_clock().now().nanoseconds * 1e-9
            if now - self._t_wait > 5.0:
                self._t_wait = now
                self.get_logger().warn(
                    f"还没有收到 {self.a.odom_topic}，等待中……请确认 Stonefish 已启动"
                    f"（ros2 topic echo {self.a.odom_topic} --once 应有输出）")
            return

        if self.path is None:
            self._init_from_first_pose()
            self.frames.clear()
            self._depth_now = self.pz
            self.depth_target = (self._depth_now if self.a.depth_target < 0
                                 else float(self.a.depth_target))
            pr = self.path.project((self.z[0], self.z[1]), 0.0, window=20.0)
            self.e_fix, self.s_fix = float(pr["e"]), float(pr["s"])
            self.t_last_fix = 0.0
            f0 = self._frame()
            for _ in range(self.a.history):
                self.frames.append(f0)
            return

        dt = 1.0 / self.a.rate
        self.t += dt
        self._depth_now = self.pz
        self._sense(dt)

        pr = self.path.project((self.z[0], self.z[1]), self.s_fix, window=10.0)
        e_true, s_true = float(pr["e"]), float(pr["s"])

        _tan = self.path.tangent_at(s_true)
        self._psi_path = float(math.atan2(_tan[1], _tan[0]))

        self.frames.append(self._frame())
        obs = np.concatenate(list(self.frames))
        act = self.actor.act(obs)
        self.prev_a = act.astype(np.float32)

        sp, hv = self._act_to_setpoints(act)
        msg = Float64MultiArray()
        msg.data = [float(v) for v in sp]
        self.pub.publish(msg)

        age = float(min(max(self.t - self.t_last_fix, 0.0), 20.0))
        pp = self.path.point_at(s_true)
        tan = self.path.tangent_at(s_true)
        self.log_rows.append((self.t, e_true, self.e_fix + self.dr[0], float(self.z[3]),
                              self.psi_m, float(act[0]), float(act[1]), sp[0], sp[1], hv,
                              age, self._depth_now, self.px, self.py,
                              float(pp[0]), float(pp[1]), float(math.atan2(tan[1], tan[0]))))
        if int(self.t * 10) % 50 == 0:
            self.get_logger().info(
                f"t={self.t:5.1f}s e_true={e_true:+.2f} e_hat={self.e_fix + self.dr[0]:+.2f} "
                f"s={s_true:5.1f}/{self.path.length:.0f} u={self.z[3]:+.2f} "
                f"depth={self._depth_now:5.2f} a=({act[0]:+.2f},{act[1]:+.2f}) "
                f"sp=({sp[0]:+.2f},{sp[1]:+.2f},{hv:+.2f}) age={age:.1f}")

        # 三维轨迹（map 系：x=东、y=北、z=−深度）与 RViz 刷新
        self.traj.append((self.py, self.px, -abs(float(self._depth_now))))
        self._mk_n += 1
        if self.a.markers and self._mk_n % self._mk_every == 0:
            self._publish_markers(e_true, s_true, act)

        # 终止判据与 env.py 一致：偏离 > off_track 判失败；到点判成功
        if abs(e_true) > self.a.max_err:
            self._finish(e_true, s_true, ok=False)
        elif s_true >= self.path.length - 2.0:
            self._finish(e_true, s_true, ok=True)
        elif self.t > self.a.duration:
            self._finish(e_true, s_true, ok=False, timeout=True)

    # --------------------------- RViz 可视化 --------------------------- #
    def _mk(self, ns, mid, mtype, rgba, sx=0.1, sy=None, sz=None):
        m = Marker()
        m.header.frame_id = self.a.frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type = ns, mid, mtype
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.color = rgba
        m.scale.x = float(sx)
        m.scale.y = float(sx if sy is None else sy)
        m.scale.z = float(sx if sz is None else sz)
        return m

    def _publish_markers(self, e_true, s_true, act):
        # 每帧用相同的 ns/id 覆盖发布，不用 DELETEALL（避免 5 Hz 闪烁）
        arr = MarkerArray()
        zv = -abs(float(self._depth_now))     # 全部画在同一深度平面上
        psi = float(self.z[2])

        # 1) 参考航线（绿）
        mp = self._mk("path", 0, Marker.LINE_STRIP,
                      ColorRGBA(r=0.10, g=0.90, b=0.35, a=0.95), 0.25)
        step = max(1, len(self.path.pts) // 400)
        for x, y in self.path.pts[::step]:
            mp.points.append(Point(x=float(y), y=float(x), z=zv))
        arr.markers.append(mp)

        # 2) 已航行轨迹（蓝）
        mt = self._mk("traj", 1, Marker.LINE_STRIP,
                      ColorRGBA(r=0.20, g=0.60, b=1.00, a=0.95), 0.18)
        for xm, ym, zm in self.traj:
            mt.points.append(Point(x=xm, y=ym, z=zm))
        arr.markers.append(mt)

        # 3) 车体（CUBE，近似壳体）+ 航向箭头（ARROW）
        ang = math.pi / 2.0 - psi           # NED 自北顺时针 -> map 自东逆时针
        qz, qw = math.sin(ang / 2.0), math.cos(ang / 2.0)
        mc = self._mk("hull", 2, Marker.CUBE,
                      ColorRGBA(r=0.95, g=0.55, b=0.15, a=0.85), 0.55, 0.34, 0.34)
        mc.pose.position = Point(x=self.py, y=self.px, z=zv)
        mc.pose.orientation.z, mc.pose.orientation.w = qz, qw
        arr.markers.append(mc)

        ma = self._mk("vehicle", 3, Marker.ARROW,
                      ColorRGBA(r=1.00, g=0.35, b=0.20, a=1.00), 1.6, 0.30, 0.36)
        ma.pose.position = Point(x=self.py, y=self.px, z=zv + 0.42)
        ma.pose.orientation.z, ma.pose.orientation.w = qz, qw
        arr.markers.append(ma)

        # 4) 横向偏差连线（车 → 航线最近点，黄）
        pn = self.path.point_at(s_true)
        me = self._mk("err", 4, Marker.LINE_LIST,
                      ColorRGBA(r=1.00, g=0.85, b=0.20, a=0.90), 0.08)
        me.points = [Point(x=self.py, y=self.px, z=zv),
                     Point(x=float(pn[1]), y=float(pn[0]), z=zv)]
        arr.markers.append(me)

        # 5) 文字面板
        txt = self._mk("info", 5, Marker.TEXT_VIEW_FACING,
                       ColorRGBA(r=1.00, g=1.00, b=1.00, a=1.00), 0.0, 0.0, 0.9)
        txt.pose.position = Point(x=self.py, y=self.px, z=zv + 1.8)
        txt.text = (f"e={e_true:+.2f} m\ns={s_true:.1f}/{self.path.length:.0f} m\n"
                    f"u={self.z[3]:.2f} m/s  depth={self._depth_now:.1f} m\n"
                    f"a=({act[0]:+.2f}, {act[1]:+.2f})")
        arr.markers.append(txt)

        self.pub_mk.publish(arr)

    # ------------------------------------------------------------------ #
    def _finish(self, e_true, s_true, ok: bool, timeout: bool = False):
        msg = Float64MultiArray()
        msg.data = [0.0] * 5
        self.pub.publish(msg)
        es = [r[1] for r in self.log_rows]
        if es:
            rms = float(np.sqrt(np.mean(np.square(es))))
            self.get_logger().info(
                f"{'成功' if ok else ('超时' if timeout else '偏出航道')}：{self.t:.1f} s，"
                f"s={s_true:.1f}/{self.path.length:.1f} m，横向 RMS={rms:.2f} m，"
                f"最大偏差={np.max(np.abs(es)):.2f} m，USBL 定位 {self.n_fix} 次")
            if self.a.csv:
                os.makedirs(os.path.dirname(os.path.abspath(self.a.csv)) or ".", exist_ok=True)
                with open(self.a.csv, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["t", "e_true", "e_hat", "u", "psi_m", "a0", "a1",
                                "sp_port", "sp_stbd", "sp_heave", "age", "depth", "x", "y",
                                "px", "py", "psi_path"])
                    w.writerows(self.log_rows)
                self.get_logger().info(f"轨迹写入 {self.a.csv}")
                # 参考航线单独存一份，方便用 matplotlib 复现 RViz 那张图
                if self.a.path_csv:
                    os.makedirs(os.path.dirname(os.path.abspath(self.a.path_csv)) or ".", exist_ok=True)
                    with open(self.a.path_csv, "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["x", "y"])
                        w.writerows(self.path.pts.tolist())
                    self.get_logger().info(f"参考航线写入 {self.a.path_csv}")
        raise SystemExit(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="scripts/export_npz.py 导出的 .npz")
    ap.add_argument("--path", default="line", choices=["line", "arc", "sine", "random"])
    ap.add_argument("--length", type=float, default=PATH_LENGTH)
    ap.add_argument("--start-offset", type=float, default=2.0, help="开局横向偏移 [m]")
    ap.add_argument("--start-yaw-deg", type=float, default=0.0, help="开局航向偏差 [deg]")
    ap.add_argument("--quality", default="baseline", choices=list(SENSOR_QUALITY))
    ap.add_argument("--sensor-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0, help="航线/起点抽样种子")
    ap.add_argument("--history", type=int, default=6)
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--los-obs", type=int, default=-1,
                    help="观测里是否含 LOS 制导误差；-1 = 由 npz 决定")
    ap.add_argument("--rate", type=float, default=10.0, help="决策频率 [Hz]")
    ap.add_argument("--duration", type=float, default=200.0)
    ap.add_argument("--max-err", type=float, default=10.0, help="横向偏差超过即判失败 [m]")
    ap.add_argument("--thrust-scale", type=float, default=1.0,
                    help="推力权限缩放（<1 模拟螺旋桨结垢/电池电压下降）")
    ap.add_argument("--yaw-scale", type=float, default=1.0, help="转向权限缩放")
    ap.add_argument("--depth-target", type=float, default=-1.0, help="负值 = 保持开局深度")
    ap.add_argument("--altitude", type=float, default=10.0, help="离底高度，决定 DVL 是否锁底")
    ap.add_argument("--odom-topic", default="/girona500/odometry")
    ap.add_argument("--setpoint-topic", default="/girona500/thruster_setpoints")
    ap.add_argument("--marker-topic", default="/auv_sf/markers")
    ap.add_argument("--frame", default="map", help="RViz Fixed Frame（由静态 TF 提供）")
    ap.add_argument("--markers", type=int, default=1)
    ap.add_argument("--csv", default="logs/ros_demo.csv")
    ap.add_argument("--path-csv", default="logs/ros_path.csv")
    a = ap.parse_args()

    actor = NpActor(a.policy)
    if a.los_obs >= 0:
        actor.los_obs = bool(a.los_obs)
        actor.n_frame = 12 + 3 + (2 if actor.los_obs else 0) + 2
    a.los_obs = int(actor.los_obs)   # 以后一律以 actor 为准
    n_frame = actor.n_frame
    if actor.obs_dim != n_frame * a.history:
        sys.stderr.write(f"[auv_sf_track_node] 观测维度不匹配：策略要 {actor.obs_dim}，"
                         f"history={a.history} × {n_frame} 维/帧 = {n_frame * a.history}\n")
        return 2

    rclpy.init()
    node = AUVSFTrackNode(a, actor)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
