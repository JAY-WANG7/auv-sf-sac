"""标准航线（直线 / 圆弧 / 正弦）与坐标约定 —— 与 auv-sim-sac 保持同一套几何。

坐标约定（NED 水平面）：平面 (x, y)，x 向北、y 向东；航向 ψ = atan2(ẏ, ẋ)，
自北顺时针为正 ⇒ "y 增大 = 向右 = 右转"。横向误差 e 取右法向：
**e > 0 表示艇在航线右侧**。

Stonefish 的 NED 世界与这套约定完全一致（x 北、y 东、z 向下），所以这里生成的
航线坐标可以直接喂给 Stonefish 的 x/y，不需要任何坐标变换 —— 这是选择 Stonefish
而不是自己写动力学的重要好处之一。

三种航线统一标称航程 PATH_LENGTH：奖励按步累加，若三种航线长度差一倍，同一策略
在长航线上的累计回报量级也差一倍，SAC 的 critic 要同时拟合几个不同尺度的目标，
收敛会变糊。
"""
from __future__ import annotations

import numpy as np

from .guidance import Path, arc_path, line_path, sine_path

PATH_LENGTH = 60.0          # [m] 标称前进距离
DEFAULT_KINDS = ("line", "arc", "sine")


def wrap_pi(a):
    """把角度折到 (-π, π]。"""
    return (float(a) + np.pi) % (2.0 * np.pi) - np.pi


def make_path(kind: str, rng, length: float = PATH_LENGTH, wide: bool = False) -> Path:
    """按 kind 生成一条航线。rng 需提供 uniform / choice（numpy Generator 即可）。

    wide=True 把几何分布放宽（圆弧 12~35 m、正弦幅 4~9 m / 波长 40~90 m），
    用于让策略见过更陡的曲率；是否真的训练这种航线还要过 env.py 里的
    "按平台权限做可达性过滤"，否则会出现"训练时就不可能跟上的航线"。
    """
    if kind == "line":
        y0 = float(rng.uniform(-5.0, 5.0))
        return line_path((0.0, y0), (length, y0))

    if kind == "arc":
        # 半径 18~30 m，弧长严格等于 length → 圆心角 span = length / r
        r = float(rng.uniform(*(12.0, 35.0) if wide else (18.0, 30.0)))
        span = length / r
        th0 = float(rng.choice([-np.pi / 2, np.pi / 2]))
        ccw = th0 < 0.0
        th1 = th0 + (span if ccw else -span)
        return arc_path((0.0, r), r, th0, th1, ccw=ccw)

    if kind == "sine":
        # 横向摆幅 4~8 m，波长 40~80 m（一个航程内 1~1.5 个波）
        amp = float(rng.uniform(*(4.0, 9.0) if wide else (4.0, 8.0)))
        wl = float(rng.uniform(*(40.0, 90.0) if wide else (40.0, 80.0)))
        base = float(rng.uniform(-4.0, 4.0))
        return sine_path((0.0, base), 0.0, length, amp, wl)

    raise ValueError(f"unknown path kind: {kind!r}")


__all__ = ["Path", "PATH_LENGTH", "DEFAULT_KINDS", "make_path", "wrap_pi"]
