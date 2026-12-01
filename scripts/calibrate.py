"""纯 Python 侧的三张标定表（速度 / 转向 / 升沉）。

用来确认 .scn 里的推进器能力，以及验证 sim.py 里的反查表（SPEED_TABLE）、
偏航权限（_DT_MAX_SETPOINT）和深度 PD 是否可信。这些数字就是
`U_MAX / SPEED_TABLE / r_max=0.30` 的来源，**换场景换机器人后必须重跑**，
否则动作映射会偏。

    python scripts/calibrate.py            # 全部
    python scripts/calibrate.py --quick    # 只跑纵向

两个层次务必分清：
* 原始 setpoint（直接喂 5 个推进器，范围 ±1，负值 = 前进）—— sim.py 的
  SPEED_TABLE 用的是这个层次；
* command 层（sim.command(thrust_cmd, yaw_cmd) 的 2 维归一化动作）—— 策略
  实际看到的那个层次，它经过反查表 + 死区补偿，所以不是线性的。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auv_sf_sac.sim import StonefishAUV  # noqa: E402

DEPTH = 20.0


def _average(auv: StonefishAUV, seconds: float, sp_port: float, sp_stbd: float,
             keep_depth: bool = True) -> dict:
    """固定一对 surge setpoint 跑 seconds 秒，返回后半段平均值。"""
    auv.reset(x=0.0, y=0.0, depth=DEPTH, psi=0.0)
    n = int(seconds * auv.fps)
    acc = []
    for i in range(n):
        if keep_depth:
            # 直接用 sim.py 的深度辅助环（含积分与死区补偿），保证标定条件与训练一致
            auv._apply(-(sp_port + sp_stbd) / 2.0, (sp_stbd - sp_port) / 2.0, depth_cmd=DEPTH)
        else:
            auv.set_thrusters([sp_port, sp_stbd, 0.0, 0.0])
        auv.step()
        if i > n // 2:            # 只用后半段，避开起步瞬态
            acc.append(auv.state())
    return {k: float(np.mean([a[k] for a in acc])) for k in ("x", "u", "v", "r", "vz", "psi", "depth")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args()

    auv = StonefishAUV(scenario=args.scenario)

    print("== A. 原始 setpoint（两个 surge 同值，负值 = 前进）-> 稳态航速 ==")
    print(f"{'setpoint':>9} {'u [m/s]':>9} {'x [m]':>9}")
    rows = []
    for sp in (0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.60, 0.75, 1.0):
        st = _average(auv, args.seconds, -sp, -sp)
        rows.append((sp, st["u"]))
        print(f"{-sp:9.2f} {st['u']:9.3f} {st['x']:9.2f}")
    print("  -> 抄进 sim.py 的 SPEED_TABLE；U_MAX = max(u)")

    if args.quick:
        return

    print("\n== B. command 层（策略实际看到的 2 维动作）-> 稳态航速 ==")
    print(f"{'thrust_cmd':>11} {'yaw_cmd':>8} {'u [m/s]':>9} {'r [rad/s]':>10}")
    for t in (-1.0, -0.5, 0.0, 0.5, 1.0):
        auv.reset(x=0.0, y=0.0, depth=DEPTH, psi=0.0)
        n = int(args.seconds * auv.fps)
        acc = []
        for i in range(n):
            auv.command(t, 0.0, depth_cmd=DEPTH)
            auv.step()
            if i > n // 2:
                acc.append(auv.state())
        u = float(np.mean([a["u"] for a in acc]))
        r = float(np.mean([a["r"] for a in acc]))
        print(f"{t:11.2f} {0.0:8.2f} {u:9.3f} {r:+10.3f}")

    print("\n== C. 偏航：原始差动 d -> 转向率（标定反查表的来源） ==")
    print(f"{'d':>6} {'r [rad/s]':>10} {'u [m/s]':>9} {'横向速度 v':>11}")
    S_CRUISE = 0.78
    base = _average(auv, args.seconds, -S_CRUISE, -S_CRUISE)
    u0 = base["u"]
    for d in (0.0, 0.15, 0.29, 0.45, 0.60, 1.0):
        st = _average(auv, args.seconds, -(S_CRUISE + d), -(S_CRUISE - d))
        print(f"{d:6.2f} {st['r']:+10.3f} {st['u']:9.3f} {st['v']:+11.3f}")
    print(f"  -> 差动到 0.6 以上就饱和（{st['r']:+.3f} rad/s），u 掉到基线的 "
          f"{st['u']/max(u0, 1e-6):.0%}；sim.py 的 _YAW_DIFF 表就是这张表")

    print("\n== C2. 偏航动作 a_N（经反查表）-> 转向率：应该近似线性 ==")
    print(f"{'a_N':>6} {'r [rad/s]':>10} {'u [m/s]':>9}")
    for a_n in (0.0, 0.25, 0.5, 0.75, 1.0):
        auv.reset(x=0.0, y=0.0, depth=DEPTH, psi=0.0)
        for _ in range(int(args.seconds * auv.fps) // 10):
            auv.command(0.0, a_n, depth_cmd=DEPTH)
            auv.step_many(10)
        st = auv.state()
        print(f"{a_n:6.2f} {st['r']:+10.3f} {st['u']:9.3f}")
    print(f"  -> 满指令 {st['r']:+.3f} rad/s ≈ sim.R_MAX")

    print("\n== D. 垂向：heave setpoint -> 稳态垂速（+z 向下） ==")
    print(f"{'heave':>6} {'vz [m/s]':>10} {'10 s 上浮 [m]':>14}")
    for hv in (1.0, 0.5, 0.25, 0.0, -0.5, -1.0):
        auv.reset(x=0.0, y=0.0, depth=DEPTH, psi=0.0)
        n = int(10 * auv.fps)
        acc = []
        for i in range(n):
            auv.set_thrusters([0.0, 0.0, hv, hv])
            auv.step()
            if i > n // 2:
                acc.append(auv.state())
        vz = float(np.mean([a["vz"] for a in acc]))
        dz = float(np.mean([a["depth"] for a in acc])) - DEPTH
        print(f"{hv:6.2f} {vz:10.3f} {-dz:18.2f}")
    print("  -> 死区约 0.22：|heave| 低于它几乎不出力（sim.py 的 _HEAVE_DEADBAND）")

    print("\n== E. 无指令漂移（60 s 巡航 setpoint 0.45） ==")
    st = _average(auv, 60.0, -0.45, -0.45)
    print(f"平均横向速度 v = {st['v']:+.3f} m/s，平均偏航率 r = {st['r']:+.3f} rad/s "
          f"({np.rad2deg(st['r']):+.2f} deg/s)")
    print("  -> 推进器不一致带来的真实漂移；auv-sim-sac 里用 sway_bias 手工模拟过这个")

    print("\n== F. 深度 PD 性能（指令 20 -> 15 m，巡航推力） ==")
    auv.reset(x=0.0, y=0.0, depth=DEPTH, psi=0.0)
    for i in range(int(20 * auv.fps)):
        auv.command(0.0, 0.0, depth_cmd=15.0)
        auv.step()
        if i in (0, 50, 100, 200, 400):
            print(f"  t={i/auv.fps:5.1f} s  depth={auv.state()['depth']:.2f} m")


if __name__ == "__main__":
    main()
