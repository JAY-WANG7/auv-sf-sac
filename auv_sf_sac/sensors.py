"""传感器模型：IMU、DVL、罗盘、深度计、USBL/稀疏位置修正。

这一层的作用是把“真值”变成带噪声/偏置/丢包的“观测”，让你能：
1) 单独看每类传感器的噪声水平对估计的影响；
2) 给 EKF 喂数据，验证融合效果；
3) 给强化学习环境提供“观测可信度”特征（噪声等级、丢包标志、距离上次定位的时间）。

所有噪声都用 numpy 的 Generator 生成，给定 seed 即可复现。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SensorConfig:
    """默认值对应“中等质量”的一组成熟低成本传感器。"""

    # ---- IMU ----
    imu_rate: float = 100.0          # [Hz]
    gyro_noise: float = 0.008        # 角速度白噪声 [rad/s]（≈0.5 deg/s）
    gyro_bias0: float = 0.01         # 初始零偏 [rad/s]（≈0.6 deg/s）
    gyro_bias_walk: float = 2e-5     # 零偏随机游走 [rad/s/√s]
    accel_noise: float = 0.05        # 加速度噪声 [m/s²]
    accel_bias: float = 0.02         # 加速度零偏 [m/s²]

    # ---- DVL ----
    dvl_rate: float = 8.0            # [Hz]
    dvl_noise: float = 0.01          # 单轴速度噪声 [m/s]
    dvl_scale: float = 0.005         # 标度因数误差（0.5%，变成乘性偏差）
    dvl_dropout: float = 0.03        # 单帧丢失概率
    dvl_max_alt: float = 50.0        # 超过该高度就底跟踪失效
    dvl_min_alt: float = 0.5
    dvl_beams: int = 4

    # ---- 罗盘 / 磁力计 ----
    compass_rate: float = 10.0       # [Hz]
    compass_noise_deg: float = 1.5   # [deg]
    compass_bias_deg: float = 2.0    # 硬磁/安装偏差 [deg]

    # ---- 深度计（压力）----
    depth_rate: float = 5.0          # [Hz]
    depth_noise: float = 0.08        # [m]
    depth_bias: float = 0.1          # [m]

    # ---- USBL / 稀疏位置修正 ----
    usbl_rate: float = 1.0           # [Hz]
    usbl_noise: float = 1.5          # [m] 单轴
    usbl_outlier_prob: float = 0.0   # 野值概率
    usbl_outlier_scale: float = 8.0  # 野值放大倍数
    # 丢包区间 [(t0, t1), ...]，单位 s；用来模拟通信中断 / 超出作用距离
    usbl_blackout: tuple = ()

    seed: int = 0


def _deg(x):
    return np.deg2rad(x)


class SensorModel:
    """把真值状态变成观测。"""

    def __init__(self, cfg: SensorConfig | None = None):
        self.cfg = cfg or SensorConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.gyro_bias = float(self.rng.normal(0.0, self.cfg.gyro_bias0))
        self.accel_bias = self.rng.normal(0.0, self.cfg.accel_bias, size=2)
        self.compass_bias = _deg(self.cfg.compass_bias_deg)
        self.dvl_bias = self.rng.normal(0.0, 0.002, size=2)  # 小的固定偏差
        self.depth_bias = self.cfg.depth_bias
        self.altitude = 20.0   # 离底高度 [m]（由场景/地形决定，用于 DVL 有效性判断）
        self.true_depth = 20.0  # 真实深度 [m]（水平面 3 自由度模型里深度是给定值，不参与动力学）

    # ------------------------------------------------------------------ #
    def _blackout(self, t: float) -> bool:
        return any(t0 <= t < t1 for t0, t1 in self.cfg.usbl_blackout)

    # ------------------------------------------------------------------ #
    def imu(self, z, nu_dot=None) -> dict:
        """陀螺 + 加速度计。z 为真值状态向量（见 model.IDX）。

        nu_dot 若给出（[u̇, v̇, ṙ]），可得到更真实的比力：
            a_x = u̇ - v r - g sinθ  （水平面 θ=0，重力项为 0）
            a_y = v̇ + u r
        """
        cfg = self.cfg
        self.gyro_bias += self.rng.normal(0.0, cfg.gyro_bias_walk * np.sqrt(1.0 / cfg.imu_rate))
        r = z[5]
        gyro = r + self.gyro_bias + self.rng.normal(0.0, cfg.gyro_noise)

        u, v = z[3], z[4]
        if nu_dot is None:
            ax, ay = 0.0, u * r
        else:
            ax, ay = nu_dot[0] - v * r, nu_dot[1] + u * r
        acc = np.array([ax, ay]) + self.accel_bias + self.rng.normal(0.0, cfg.accel_noise, 2)
        return dict(gyro_r=float(gyro), accel=acc)

    # ------------------------------------------------------------------ #
    def dvl(self, z) -> dict:
        cfg = self.cfg
        u, v = z[3], z[4]
        valid = (cfg.dvl_min_alt < self.altitude < cfg.dvl_max_alt)
        if self.rng.random() < cfg.dvl_dropout:
            valid = False
        noise = self.rng.normal(0.0, cfg.dvl_noise, 2)
        vel = (1.0 + cfg.dvl_scale) * np.array([u, v]) + self.dvl_bias + noise
        return dict(u=float(vel[0]), v=float(vel[1]), valid=bool(valid),
                    altitude=float(self.altitude + self.rng.normal(0, 0.01)))

    # ------------------------------------------------------------------ #
    def compass(self, z) -> dict:
        cfg = self.cfg
        psi = z[2] + self.compass_bias + self.rng.normal(0.0, _deg(cfg.compass_noise_deg))
        return dict(psi=float(_wrap(psi)))

    # ------------------------------------------------------------------ #
    def depth(self, z) -> dict:
        cfg = self.cfg
        return dict(depth=float(self.true_depth + self.depth_bias
                                + self.rng.normal(0.0, cfg.depth_noise)))

    # ------------------------------------------------------------------ #
    def usbl(self, t, z) -> dict:
        cfg = self.cfg
        valid = not self._blackout(t)
        if self.rng.random() < cfg.usbl_outlier_prob:
            scale = cfg.usbl_outlier_scale
        else:
            scale = 1.0
        noise = self.rng.normal(0.0, cfg.usbl_noise * scale, 2)
        return dict(x=float(z[0] + noise[0]), y=float(z[1] + noise[1]), valid=bool(valid))


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
