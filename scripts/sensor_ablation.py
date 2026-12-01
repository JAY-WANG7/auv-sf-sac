#!/usr/bin/env python3
"""感知降级消融：同一策略在不同"定位修正"条件下的表现。

任务书要求策略对**感知不确定性**鲁棒，所以这里把定位来源分三档跑同一批航线：

* ``usbl`` —— 惯导 + 低频外部修正（默认训练条件）
* ``ins``  —— 只用惯导解算的位置（长时间会漂）
* ``none`` —— 不做位置修正，只有 DVL + 罗经的航位推算

另外可以叠加 ``--quality degraded/severe``（DVL 丢包率、罗经噪声、定位中断一起变差）。

用法::

    /usr/bin/python3 scripts/sensor_ablation.py --model runs/xxx/a.cleanrl_model
    /usr/bin/python3 scripts/sensor_ablation.py --model ... --aids usbl,ins,none --episodes 12
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from auv_sf_sac.env import AUVSFTrackEnv                      # noqa: E402
from scripts.eval import load_actor, act                       # noqa: E402


def run_episode(env, actor, seed):
    obs, _ = env.reset(seed=seed)
    es, done = [], False
    while not done:
        obs, r, term, trunc, info = env.step(act(actor, obs))
        es.append(abs(info["e"]))
        done = term or trunc
    e = np.asarray(es)
    return dict(kind=info["kind"], rms=float(np.sqrt(np.mean(e ** 2))),
                emax=float(e.max()), ok=float(bool(info.get("success", 0))), t=env.t)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="cleanrl checkpoint")
    ap.add_argument("--aids", default="usbl,ins,none", help="逗号分隔：usbl,ins,none")
    ap.add_argument("--quality", default="baseline")
    ap.add_argument("--episodes", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"策略 {Path(args.model).name}  质量档 {args.quality}  {args.episodes} 回合/档")
    print(f"{'位置来源':<10}{'RMS e':>9}{'均|e|max':>11}{'最大':>8}{'成功':>7}{'时长':>8}")
    rows, actor, first_aid = [], None, None
    for aid in [a.strip() for a in args.aids.split(",") if a.strip()]:
        first_aid = first_aid or aid
        env = AUVSFTrackEnv(sensor_quality=args.quality, position_aid=aid, use_dr=False)
        actor = load_actor(args.model, env) if aid == first_aid else actor
        res = [run_episode(env, actor, args.seed * 1000 + i) for i in range(args.episodes)]
        env.close()
        rms = float(np.mean([r["rms"] for r in res]))
        mae = float(np.mean([r["emax"] for r in res]))       # 每回合最大偏差的均值
        emax = float(np.max([r["emax"] for r in res]))
        ok = float(np.mean([r["ok"] for r in res]))
        t = float(np.mean([r["t"] for r in res]))
        rows.append((aid, rms, mae, emax, ok, t))
        print(f"{aid:<12}{rms:8.2f}{mae:8.2f}{emax:8.2f}{ok * 100:6.0f}%{t:8.1f}")

    if len(rows) > 1:
        base = rows[0][1]
        print("\n相对 usbl 的退化：", end="")
        print("  ".join(f"{r[0]} +{(r[1] / base - 1) * 100:.0f}%" for r in rows[1:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
