#!/usr/bin/env python3
"""方案 D 的两步验证（不训练，只验证"航向语义"这个动作空间是否成立）。

第一部分：内环阶跃响应
    给定期望偏置 psi_off = 5/10/20°，看车多久到位、超调多少、稳态误差多少。
    这一步决定 `Kp/Kd` 是否可用。

第二部分：静态偏置闭环
    2a 常数 psi_off = +10°，在直线航线上看横向误差以多快的速度收敛
       （预期横移速度 ≈ u·sin(10°)）。
    2b 用 LOS 律 psi_off = -atan(e/Δ) 做闭环，看 e 是否单调收敛到 0 ——
       **这一步成立，才说明"策略输出角度"能真正消掉横向误差**。

用法：
    env -u DISPLAY PYTHONPATH=. python scripts/yaw_loop_check.py            # 全部
    env -u DISPLAY PYTHONPATH=. python scripts/yaw_loop_check.py --only 1   # 只跑阶跃
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from auv_sf_sac.sim import StonefishAUV  # noqa: E402


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def step_response(auv: StonefishAUV, off_deg: float, seconds: float = 8.0,
                  kp: float = 3.0, kd: float = 1.0, rate: float = 10.0):
    """从 psi=0 出发，给恒定 psi_off，记录 psi(t)。"""
    auv.reset(x=0.0, y=0.0, depth=20.0, psi=0.0, settle=2.0)
    n_sub = int(round(auv.fps / rate))
    n = int(seconds * rate)
    target = math.radians(off_deg)
    psi_hist, r_hist = [], []
    for _ in range(n):
        auv.command_heading(thrust_cmd=0.0, psi_off=target, psi_path=0.0,
                            kp=kp, kd=kd)
        auv.step_many(n_sub)
        st = auv.state()
        psi_hist.append(wrap_pi(st["psi"]))
        r_hist.append(st["r"])
    psi = np.asarray(psi_hist)
    t = np.arange(1, len(psi) + 1) / rate
    # 上升时间：首次达到 90% 目标的时刻
    reached = np.nonzero(np.abs(psi) >= 0.9 * abs(target))[0]
    t_rise = float(t[reached[0]]) if reached.size else float("nan")
    overshoot = float((np.abs(psi).max() - abs(target)) / abs(target) * 100.0)
    final = float(psi[-1])
    return dict(target=target, t_rise=t_rise, overshoot=overshoot,
                final=final, err_deg=math.degrees(final - target),
                r_final=float(np.mean(r_hist[-5:])), psi=psi, t=t)


def static_offset(auv: StonefishAUV, off_deg: float, seconds: float = 40.0,
                  kp: float = 3.0, kd: float = 1.0, rate: float = 10.0):
    """沿 x 轴（y=0）的直线航线，初始 e=+3 m、航向与航线平行，看 e(t)。"""
    auv.reset(x=0.0, y=3.0, depth=20.0, psi=0.0, settle=2.0)
    n_sub = int(round(auv.fps / rate))
    off = math.radians(off_deg)
    e_hist, t_hist = [], []
    for k in range(int(seconds * rate)):
        auv.command_heading(thrust_cmd=0.0, psi_off=off, psi_path=0.0,
                            kp=kp, kd=kd)
        auv.step_many(n_sub)
        st = auv.state()
        e_hist.append(st["y"])
        t_hist.append((k + 1) / rate)
    return np.asarray(t_hist), np.asarray(e_hist)


def los_closed_loop(auv: StonefishAUV, delta: float = 4.0, seconds: float = 90.0,
                    kp: float = 3.0, kd: float = 1.0, rate: float = 10.0):
    """psi_off = -atan(e/delta) 的经典 LOS 闭环，看 e 是否单调收敛。"""
    auv.reset(x=0.0, y=3.0, depth=20.0, psi=0.0, settle=2.0)
    n_sub = int(round(auv.fps / rate))
    e_hist, t_hist = [], []
    for k in range(int(seconds * rate)):
        st = auv.state()
        e = st["y"]
        psi_off = -math.atan2(e, delta)
        auv.command_heading(thrust_cmd=0.0, psi_off=psi_off, psi_path=0.0,
                            kp=kp, kd=kd)
        auv.step_many(n_sub)
        e_hist.append(auv.state()["y"])
        t_hist.append((k + 1) / rate)
    return np.asarray(t_hist), np.asarray(e_hist)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["1", "2"], default=None)
    ap.add_argument("--kp", type=float, default=2.0)
    ap.add_argument("--kd", type=float, default=0.25)
    ap.add_argument("--scenario", default=None)
    args = ap.parse_args()

    auv = StonefishAUV(scenario=args.scenario) if args.scenario else StonefishAUV()
    print(f"场景：{auv.scenario}  "
          f"推进器 {auv.n_thrusters} 个  fps={auv.fps}  Kp={args.kp} Kd={args.kd}")

    if args.only in (None, "1"):
        print("\n=== 第一部分：内环阶跃响应（psi_off = 5/10/20°）===")
        print(f"{'目标':>6} {'上升(90%)':>10} {'超调':>8} {'稳态误差':>10} {'稳态 r':>10}")
        for off in (5.0, 10.0, 20.0):
            r = step_response(auv, off, kp=args.kp, kd=args.kd)
            print(f"{off:5.0f}° {r['t_rise']:9.1f}s {r['overshoot']:7.1f}% "
                  f"{r['err_deg']:+9.2f}° {r['r_final']:+9.3f} rad/s")

    if args.only in (None, "2"):
        print("\n=== 第二部分 2a：常数 psi_off=+10°（初始 e=+3 m）===")
        t, e = static_offset(auv, 10.0, seconds=30.0, kp=args.kp, kd=args.kd)
        drift = (e[-1] - e[0]) / (t[-1] - t[0])
        print(f"  e: {e[0]:+.2f} → {e[-1]:+.2f} m，平均漂移 {drift*1000:+.0f} mm/s "
              f"（理论 u·sin(10°) ≈ {0.45*math.sin(math.radians(10))*1000:.0f} mm/s）")
        print(f"  单调性：{'是' if np.all(np.diff(e) < 0.02) else '否'}")

        print("\n=== 第二部分 2b：LOS 闭环 psi_off=-atan(e/Δ)，Δ=4 m ===")
        t, e = los_closed_loop(auv, delta=4.0, seconds=90.0, kp=args.kp, kd=args.kd)
        settle = np.nonzero(np.abs(e) < 0.5)[0]
        t_settle = float(t[settle[0]]) if settle.size else float("nan")
        print(f"  e: {e[0]:+.2f} m → {e[-1]:+.2f} m；首次 |e|<0.5 m 用时 "
              f"{t_settle:.1f}s；|e| 最大 {np.abs(e).max():.2f} m（是否反向超调："
              f"{'是' if np.any(e < -0.3) else '否'}）")
        print(f"  末段平均 |e| = {np.abs(e[-200:]).mean():.2f} m")

    print("\n提示：Kp 太大 → 超调/振荡；Kd 太大 → 转向迟钝。目标 1 次轻微超调、1.5–2 s 稳定。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
