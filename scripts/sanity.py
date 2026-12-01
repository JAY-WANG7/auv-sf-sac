"""经典 LOS + PD 基线：不看训练，先回答"这个环境本身能飞吗"。

用真值状态（env.z）做制导，跑线/弧/正弦三类航线，输出横向 RMS、成功率、
平均航速、平均深度。数字用来做两件事：

1. 判断环境是不是物理可信（RMS 应在 0.5 m 量级，而不是 0.05 或 5）；
2. 作为 SAC 的对照基线 —— 学出来的策略 RMS 明显低于它才算"学到东西"。

    python scripts/sanity.py                 # 无域随机化
    python scripts/sanity.py --dr            # 开域随机化（考验收敛）
    python scripts/sanity.py --episodes 20
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auv_sf_sac.env import AUVSFTrackEnv  # noqa: E402


def wrap_pi(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def run_episode(env: AUVSFTrackEnv, k_psi: float, k_r: float, k_u: float) -> dict:
    obs, info = env.reset()
    e_hist, u_hist, d_hist = [], [], []
    success = False
    while True:
        x, y, psi, u, v, r, _ = env.z
        tan = env.path.tangent_at(env.s_true)
        psi_path = float(np.arctan2(tan[1], tan[0]))
        psi_ref = psi_path - float(np.arctan2(env.e_true, max(env.los_delta, 0.5)))
        a_T = float(np.clip(k_u * (env.u_cruise - u), -1.0, 1.0))
        a_N = float(np.clip(k_psi * wrap_pi(psi_ref - psi) - k_r * r, -1.0, 1.0))
        obs, rew, term, trunc, info = env.step([a_T, a_N])
        e_hist.append(info["e"])
        u_hist.append(info["u"])
        d_hist.append(info["depth"])
        if term or trunc:
            success = bool(info.get("success", False))
            break
    e = np.asarray(e_hist)
    return dict(kind=info["kind"], rms=float(np.sqrt(np.mean(e ** 2))),
                mae=float(np.mean(np.abs(e))), e_max=float(np.max(np.abs(e))),
                u=float(np.mean(u_hist)), depth=float(np.mean(d_hist)),
                secs=float(env.t), success=success)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=9)
    ap.add_argument("--dr", action="store_true")
    ap.add_argument("--k-psi", type=float, default=1.6)
    ap.add_argument("--k-r", type=float, default=0.8)
    ap.add_argument("--k-u", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env = AUVSFTrackEnv(use_dr=args.dr, random_start=True, max_time=200.0)
    rows = []
    for i in range(args.episodes):
        env.reset(seed=args.seed + i)
        rows.append(run_episode(env, args.k_psi, args.k_r, args.k_u))
    env.close()

    print(f"LOS+PD 基线（{'开' if args.dr else '关'}域随机化，{len(rows)} 回合）")
    print(f"{'kind':>6} {'RMS e':>8} {'MAE e':>8} {'|e|max':>8} "
          f"{'u':>6} {'depth':>7} {'t':>7} {'成功':>5}")
    for kind in sorted({r["kind"] for r in rows}):
        sub = [r for r in rows if r["kind"] == kind]
        print(f"{kind:>6} {np.mean([r['rms'] for r in sub]):8.2f} "
              f"{np.mean([r['mae'] for r in sub]):8.2f} "
              f"{np.mean([r['e_max'] for r in sub]):8.2f} "
              f"{np.mean([r['u'] for r in sub]):6.3f} "
              f"{np.mean([r['depth'] for r in sub]):7.2f} "
              f"{np.mean([r['secs'] for r in sub]):7.1f} "
              f"{np.mean([r['success'] for r in sub]):5.0%}")
    allrms = float(np.mean([r["rms"] for r in rows]))
    print(f"\n总体 RMS = {allrms:.2f} m，成功率 = {np.mean([r['success'] for r in rows]):.0%}")


if __name__ == "__main__":
    main()
