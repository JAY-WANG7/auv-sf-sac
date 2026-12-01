"""从 Stonefish 里"读"传感器，而不是在 Python 里"造"传感器。

这一层和 auv-sim-sac 的 `sensors.py` 的分工正好相反：

* auv-sim-sac：真值 → Python 噪声模型 → 观测（物理是 Python 写的，噪声也是）。
* 本项目：Stonefish 物理引擎 → 真实传感器（DVL 四波束射线、压力、罗经、IMU、
  惯导解算）→ 本层只做**可靠性**加工（丢包、额外噪声、定位中断、可信度指标）。

也就是说：`dvl` 的 4 束射线是真的打到海底平面上的，`altitude` 是从回波时延算出来的；
`compass` 的噪声是传感器模型自己加的；`ins` 的 N/E 是 DVL+压力+GPS 的惯导积分（会漂）。
我们只在最外面补上"这帧数据能不能用"的判据，以及任务书要求的短时缺失。

Stonefish 1.6 没有 USBL / 声学定位传感器，所以"位置修正"只有两种来源：

* ``aid="ins"``  —— 直接用惯导解算的位置（会随 DVL 误差缓慢漂移，最贴近真实 AUV）；
* ``aid="usbl"`` —— 在惯导位置上加白噪声、按低频输出，等效于外部的 USBL 修正
  （**注意**：这是本项目对"不存在的那颗传感器"的建模，不是 Stonefish 提供的测量）。

两种都对外提供同一套接口，便于对照实验。
"""
from __future__ import annotations

import math

import numpy as np

from .quality import SENSOR_QUALITY
from .sensors import SensorConfig

__all__ = ["StonefishNav"]

_RHO = 1025.0          # 海水密度 [kg/m^3]，与场景里的 Ocean 一致
_G = 9.81


class StonefishNav:
    """把 Stonefish 传感器的一帧原始数据整理成环境要用的观测量。

    用法（每个控制步一次）::

        nav.update()                 # 读一帧原始数据 + 做可靠性加工
        psi = nav.compass()["psi"]
        u, v = nav.dvl()["u"], nav.dvl()["v"]
        depth = nav.depth()["depth"]
        fix = nav.usbl(t)            # 低频位置修正（可能无效）
    """

    def __init__(self, auv, quality: str = "baseline", seed: int = 0,
                 aid: str = "usbl", start_xy: tuple[float, float] = (0.0, 0.0)):
        if aid not in ("ins", "usbl", "none"):
            raise ValueError(f"aid 只能是 ins / usbl / none，收到 {aid!r}")
        self.auv = auv
        self.aid = aid
        self.quality = quality
        cfg = SensorConfig(seed=seed, **SENSOR_QUALITY[quality])
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.start_xy = (float(start_xy[0]), float(start_xy[1]))

        # 高频量：每步都更新（Stonefish 自己按 10~20 Hz 更新，这里做零阶保持）
        self._psi = 0.0
        self._gyro_r = 0.0
        self._u = 0.0
        self._v = 0.0
        self._w = 0.0
        self._depth = 20.0
        self._altitude = float("nan")
        self._dvl_valid = False
        self._dvl_age = 0.0            # 距上次有效 DVL 的时间 [s]
        self._n_fix = 0
        self.t_last_fix = -1e9
        self._pos = np.array(self.start_xy, dtype=float)   # 最近一次位置解 [m]
        self._raw_ok = False

    # ------------------------------------------------------------------ #
    def reset(self, start_xy: tuple[float, float] | None = None) -> None:
        if start_xy is not None:
            self.start_xy = (float(start_xy[0]), float(start_xy[1]))
        self._pos = np.array(self.start_xy, dtype=float)
        self._dvl_age = 0.0
        self._n_fix = 0
        self.t_last_fix = -1e9

    # ------------------------------------------------------------------ #
    def update(self) -> None:
        """读一帧 Stonefish 传感器，并做丢包/噪声等可靠性加工。"""
        raw = self.auv.sensors()
        self._raw_ok = "dvl" in raw

        # --- 罗经：Stonefish 直接给 NED 航向（rad） ---
        if "compass" in raw:
            psi = float(raw["compass"][0])
            psi += self.rng.normal(0.0, math.radians(self.cfg.compass_noise_deg))
            self._psi = _wrap(psi)
        elif "ins" in raw:
            self._psi = _wrap(float(raw["ins"][11]))

        # --- IMU：通道 5 是绕 z 的角速度 ---
        if "imu" in raw:
            self._gyro_r = float(raw["imu"][5]) + self.rng.normal(0.0, self.cfg.gyro_noise)

        # --- DVL：体轴系速度 + 底锁状态 ---
        if "dvl" in raw:
            d = raw["dvl"]
            status = int(round(float(d[7]))) if d.size > 7 else 3
            alt = float(d[3]) if d.size > 3 else float("nan")
            self._altitude = alt
            in_range = (self.cfg.dvl_min_alt <= alt <= self.cfg.dvl_max_alt)
            ping_ok = status in (0, 2) and in_range
            dropped = self.rng.random() < self.cfg.dvl_dropout
            self._dvl_valid = bool(ping_ok and not dropped)
            if self._dvl_valid:
                u = float(d[0]) * (1.0 + self.cfg.dvl_scale)
                v = float(d[1]) * (1.0 + self.cfg.dvl_scale)
                w = float(d[2]) * (1.0 + self.cfg.dvl_scale)
                noise = self.rng.normal(0.0, self.cfg.dvl_noise, size=3)
                self._u, self._v, self._w = u + noise[0], v + noise[1], w + noise[2]
                self._dvl_age = 0.0
            else:
                self._dvl_age += 1.0 / 10.0

        # --- 深度：惯导（压力已修正）优先，退化到压力换算 ---
        if "ins" in raw:
            self._depth = float(raw["ins"][2])
        elif "pressure" in raw:
            self._depth = float(raw["pressure"][0]) / (_RHO * _G)

        # --- 位置解 ---
        if self.aid == "ins" and "ins" in raw:
            self._pos = np.array([self.start_xy[0] + float(raw["ins"][0]),
                                  self.start_xy[1] + float(raw["ins"][1])])
        elif self.aid == "usbl" and "ins" in raw:
            self._pos = np.array([self.start_xy[0] + float(raw["ins"][0]),
                                  self.start_xy[1] + float(raw["ins"][1])])

    # ------------------------------------------------------------------ #
    # 给环境用的只读接口（保持与 auv-sim-sac 的 SensorModel 同名，便于对照）
    # ------------------------------------------------------------------ #
    def imu(self, _z=None) -> dict:
        return {"gyro_r": self._gyro_r, "gyro": self._gyro_r}

    def compass(self, _z=None) -> dict:
        return {"psi": self._psi}

    def dvl(self, _z=None) -> dict:
        return {"u": self._u, "v": self._v, "w": self._w,
                "valid": self._dvl_valid, "altitude": self._altitude,
                "age": self._dvl_age}

    def depth(self, _z=None) -> dict:
        return {"depth": self._depth, "altitude": self._altitude}

    def usbl(self, t: float, _z=None) -> dict:
        """低频位置修正：受 usbl_rate / blackout / 噪声 控制。"""
        if self.aid == "none":
            return {"valid": False, "x": 0.0, "y": 0.0}
        rate = float(self.cfg.usbl_rate)
        if rate <= 0.0:
            return {"valid": False, "x": 0.0, "y": 0.0}
        if (t - self.t_last_fix) < 1.0 / rate - 1e-9:
            return {"valid": False, "x": 0.0, "y": 0.0}
        for t0, t1 in self.cfg.usbl_blackout:
            if t0 <= t <= t1:
                return {"valid": False, "x": 0.0, "y": 0.0}
        self.t_last_fix = t
        self._n_fix += 1
        sigma = 0.0 if self.aid == "ins" else float(self.cfg.usbl_noise)
        noisy = self._pos + self.rng.normal(0.0, sigma, size=2) if sigma > 0 else self._pos
        return {"valid": True, "x": float(noisy[0]), "y": float(noisy[1])}

    # ------------------------------------------------------------------ #
    def quality_metrics(self) -> dict:
        """观测可信度指标（任务书要求"形成可信度指标供策略使用"）。"""
        return {
            "dvl_valid": 1.0 if self._dvl_valid else 0.0,
            "dvl_age": min(self._dvl_age, 10.0),
            "fix_age": min(max(0.0, self.t_last_fix + 1e9) if self.t_last_fix < -1e8
                           else 0.0, 1e6),
            "altitude": self._altitude,
            "n_fix": float(self._n_fix),
        }


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))
