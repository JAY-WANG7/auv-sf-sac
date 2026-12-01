"""Stonefish 物理层 —— 围绕 C++ 扩展 `_sf_gym` 的薄封装。

职责只有三件事，别的都交给 env.py：

1. **把"归一化动作"翻译成 5 个推进器的 setpoint**，并补偿实测定出来的死区；
2. **深度保持**（车体负浮力，不控就慢慢下沉；4 个垂直推进器做 PD）；
3. **把 Stonefish 的世界系状态换算成体轴速度** (u, v, r) 与深度/航向。

为什么动作不是直接给 5 个推进器：Girona500 的 5 个推进器是"2 纵向 + 2 垂向 +
1 横向"的过驱动构型，扩散到 5 维动作空间会让 SAC 多学 3 个几乎不用的维度，
而且横向推进器在跟踪任务里只会添乱。这里沿用 auv-sim-sac 的 2 维动作语义
[推力, 偏航]，把垂向交给内部 PD、横向固定 0，两个项目因此逐项可比。

实测标定（scenarios/girona500_train.scn，fps=100，深度 20 m，见 scripts/calibrate.py）：

    纵向 setpoint -> 稳态航速        偏航差动 d -> 稳态转向率 r
    0.15 -> 0.013 m/s                0.10 -> 0.053 rad/s
    0.25 -> 0.037 m/s                0.25 -> 0.125 rad/s
    0.32 -> 0.065 m/s                0.50 -> 0.221 rad/s
    0.50 -> 0.193 m/s                0.75 -> 0.244 rad/s
    0.75 -> 0.442 m/s                1.00 -> 0.305 rad/s
    1.00 -> 0.679 m/s

两个结论直接决定了下面的实现：

* **纵向有明显死区**：|setpoint| < 0.32 时推力抵不过阻力，几乎不动。若把动作
  线性映到 setpoint，一半动作空间是废的，策略学不到东西。所以先把动作映成
  "期望航速"，再用上表的反函数取 setpoint。
* **偏航权限只有自己写的 6-DOF 模型（N_max=3.0 → ~0.4 rad/s）的 1/1.5~1/8**，
  这也正是 auv-sim-sac 的 dr_weak 档要覆盖弱权限的原因；现在不再需要"猜"，
  因为训练就在这个权限上做。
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
DEFAULT_SCENARIO = _ROOT / "scenarios" / "girona500_train.scn"

# 实测：满推力稳态航速 [m/s]
U_MAX = 0.68
# (setpoint, 稳态航速) —— 单调表，用于死区补偿取反
SPEED_TABLE = (
    (0.00, 0.000),
    (0.15, 0.013),
    (0.25, 0.037),
    (0.32, 0.065),
    (0.50, 0.193),
    (0.75, 0.442),
    (1.00, 0.680),
)

_DT_MAX_SETPOINT = 1.0          # 偏航差动上限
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
    thrust_cmd = +1 → 满速前进（0.68 m/s），0 → 巡航速度的一半，-1 → 停车；
    yaw_cmd = ±1 → 满差动（约 0.30 rad/s）。
    """

    def __init__(self,
                 scenario: str | os.PathLike | None = None,
                 fps: float = 100.0,
                 robot_name: str = "girona500",
                 data_path: str | os.PathLike | None = None,
                 parser_log: str | os.PathLike | None = None,
                 depth_kp: float = 0.55,
                 depth_kd: float = 1.20,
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
        self.target_depth = 20.0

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

        d = float(np.clip(yaw_cmd, -1.0, 1.0)) * _DT_MAX_SETPOINT
        d *= float(np.clip(yaw_scale, 0.05, 2.0))
        # 负 setpoint = 前进，所以前进时两个纵向推进器都是负值
        port = -(sp_fwd + d)
        stbd = -(sp_fwd - d)

        # 深度 PD：深度偏深（depth > target）要上浮 -> 正 setpoint（实测 +1 = 上浮）
        err = st["depth"] - depth_target
        hv = self.depth_kp * err + self.depth_kd * st["vz"]
        hv = float(np.clip(hv, -1.0, 1.0))
        if abs(hv) > 1e-3:                       # 死区补偿：要么不出力，要么越过死区
            hv = math.copysign(_HEAVE_DEADBAND + (1.0 - _HEAVE_DEADBAND) * abs(hv), hv)

        cmd = np.array([port, stbd, hv, hv, 0.0], dtype=np.float64)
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
