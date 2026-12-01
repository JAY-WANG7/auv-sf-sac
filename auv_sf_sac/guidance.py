"""路径描述（直线 / 圆弧 / S 形）与 LOS 制导律。

坐标约定：平面 (x, y)，x 向北、y 向东；航向 ψ = atan2(ẏ, ẋ)，自北顺时针为正。
因此“y 增大 = 向右 = 右转”。横向误差 e 用左法向量的相反数定义：
**e > 0 表示艇在航线右侧**，e < 0 在左侧。

路径统一用“稠密采样折线 + 弧长参数 s”表示，这样：
* 三种路径共用一套投影（找最近点）和切线计算逻辑，不容易写错；
* 训练强化学习时可以直接让 s 作为进度观测；
* 换路径只需要换采样函数。
"""
from __future__ import annotations

import numpy as np


class Path:
    """由稠密折线点构造的几何路径。"""

    def __init__(self, pts: np.ndarray, name: str = "path"):
        pts = np.asarray(pts, float)
        assert pts.ndim == 2 and pts.shape[1] == 2 and len(pts) >= 2
        self.pts = pts
        self.name = name
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        seg = np.maximum(seg, 1e-9)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])
        # 每段切线，最后一段补齐
        t = np.diff(pts, axis=0) / seg[:, None]
        self.tan = np.vstack([t, t[-1:]])
        self.nrm = np.column_stack([-self.tan[:, 1], self.tan[:, 0]])  # 右法向（e>0 在航线右侧）

    # ------------------------------------------------------------------ #
    def point_at(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.searchsorted(self.s, s, side="right") - 1)
        i = min(max(i, 0), len(self.pts) - 2)
        ds = self.s[i + 1] - self.s[i]
        a = (s - self.s[i]) / max(ds, 1e-9)
        return self.pts[i] * (1 - a) + self.pts[i + 1] * a

    def tangent_at(self, s: float) -> np.ndarray:
        s = float(np.clip(s, 0.0, self.length))
        i = min(int(np.searchsorted(self.s, s, side="right") - 1), len(self.pts) - 1)
        return self.tan[max(i, 0)]

    # ------------------------------------------------------------------ #
    def project(self, p, s_prev: float | None = None, window: float = 6.0) -> dict:
        """把位置 p 投影到路径上。

        s_prev 给定时只在 [s_prev - window, s_prev + 2*window] 内搜索，
        既快又避免 S 形路径上跳到别的分支（“串线”）。
        """
        p = np.asarray(p, float)
        if s_prev is None:
            i0, i1 = 0, len(self.pts)
        else:
            lo = max(s_prev - window, 0.0)
            hi = min(s_prev + 2 * window, self.length)
            i0 = int(np.searchsorted(self.s, lo))
            i1 = int(np.searchsorted(self.s, hi)) + 1
            i0, i1 = max(i0, 0), min(i1, len(self.pts))

        seg = self.pts[i0:i1]
        d2 = np.sum((seg - p) ** 2, axis=1)
        k = int(np.argmin(d2))
        idx = i0 + k

        # 在相邻两段上做一次精确投影，得到亚采样精度
        best_s, best_d = self.s[idx], np.sqrt(d2[k])
        for j in (idx - 1, idx):
            if j < 0 or j >= len(self.pts) - 1:
                continue
            a, b = self.pts[j], self.pts[j + 1]
            ab = b - a
            L2 = float(ab @ ab)
            if L2 < 1e-12:
                continue
            tt = float(np.clip((p - a) @ ab / L2, 0.0, 1.0))
            q = a + tt * ab
            d = float(np.linalg.norm(p - q))
            if d < best_d:
                best_d, best_s = d, self.s[j] + tt * np.sqrt(L2)

        s = float(np.clip(best_s, 0.0, self.length))
        q = self.point_at(s)
        tan = self.tangent_at(s)
        nrm = np.array([-tan[1], tan[0]])
        e = float(nrm @ (p - q))          # 右正左负（y 向东为右）
        return dict(s=s, point=q, tangent=tan, normal=nrm, e=e,
                    psi_path=float(np.arctan2(tan[1], tan[0])))


# ---------------------------------------------------------------------- #
# 三种路径的采样构造器
# ---------------------------------------------------------------------- #
def line_path(p0, p1, ds: float = 0.05) -> Path:
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    n = max(int(L / ds), 2)
    u = (p1 - p0) / L
    return Path(p0 + np.outer(np.linspace(0, L, n), u), name="line")


def arc_path(center, radius: float, theta0: float, theta1: float,
             ds: float = 0.05, ccw: bool = True) -> Path:
    """圆心 center、半径 radius、角度从 theta0 到 theta1（弧度，(x,y) 平面内）。

    ccw=True 表示角度 θ 增大方向；在本坐标系下 θ 增大 = ψ 增大 = 右转。
    """
    n = max(int(abs(theta1 - theta0) * abs(radius) / ds), 2)
    th = np.linspace(theta0, theta1, n)
    c = np.asarray(center, float)
    pts = np.column_stack([c[0] + radius * np.cos(th), c[1] + radius * np.sin(th)])
    if not ccw:
        pts = pts[::-1]
    return Path(pts, name="arc")


def sine_path(p0, heading: float, length: float, amplitude: float,
              wavelength: float, ds: float = 0.02) -> Path:
    """沿 heading 方向前进 length，横向正弦摆动 amplitude、波长 wavelength。

    用弧长参数化，保证采样点等间隔（避免拐点处稀疏）。
    """
    p0 = np.asarray(p0, float)
    u = np.array([np.cos(heading), np.sin(heading)])
    n = np.array([-u[1], u[0]])
    s = np.arange(0.0, length + ds, ds)
    lat = amplitude * np.sin(2 * np.pi * s / wavelength)
    pts = p0 + np.outer(s, u) + np.outer(lat, n)
    return Path(pts, name="sine")


# ---------------------------------------------------------------------- #
# LOS 制导
# ---------------------------------------------------------------------- #
class LOSGuidance:
    """视线（Line-of-Sight）制导 + 积分项抗常值扰动（海流）。

        ψ_d = ψ_path + atan2( -(e + k_i ∫e dt), Δ )

    Δ 越小越“贴线”但振荡风险越大；k_i 用来吃掉恒定侧向流导致的稳态偏差。
    """

    def __init__(self, delta: float = 1.5, k_i: float = 0.02,
                 int_limit: float = 5.0, e_limit: float = 20.0):
        self.delta = delta
        self.k_i = k_i
        self.int_limit = int_limit
        self.e_limit = e_limit
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def heading_command(self, path: Path, p, s_prev, dt: float) -> dict:
        pr = path.project(p, s_prev)
        e = float(np.clip(pr["e"], -self.e_limit, self.e_limit))
        self.integral = float(np.clip(self.integral + e * dt,
                                      -self.int_limit, self.int_limit))
        corr = np.arctan2(-(e + self.k_i * self.integral), self.delta)
        psi_d = pr["psi_path"] + corr
        return dict(psi_d=float((psi_d + np.pi) % (2 * np.pi) - np.pi),
                    e=e, s=pr["s"], point=pr["point"], proj=pr)
