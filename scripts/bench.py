"""吞吐基准：证明"无头 + 不等实时时钟"到底快多少。

输出三段：
* 纯物理：直接 StonefishAUV.step_many()，即 Bullet 求解 + 传感器更新的裸成本；
* 控制步：完整 env.step()（观测/奖励/传感器调度/Python 开销全算上）；
* 实时倍率：1 秒仿真时间（100 个物理步）实际花多少毫秒。

    python scripts/bench.py
    python scripts/bench.py --secs 60
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auv_sf_sac.env import AUVSFTrackEnv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--secs", type=float, default=20.0, help="每段基准的仿真时长")
    args = ap.parse_args()

    t0 = time.perf_counter()
    env = AUVSFTrackEnv()
    t_create = time.perf_counter() - t0

    t0 = time.perf_counter()
    env.reset(seed=0)
    t_reset = time.perf_counter() - t0

    auv = env.auv

    # ---- 纯物理 ---------------------------------------------------------
    auv.reset(x=0.0, y=0.0, depth=env.depth, psi=0.0)
    n_phys = int(args.secs * auv.fps)
    t0 = time.perf_counter()
    auv.step_many(n_phys)
    t_phys = time.perf_counter() - t0
    per_phys = t_phys / n_phys

    # ---- 完整控制步 ------------------------------------------------------
    env.reset(seed=1)
    n_ctrl = int(args.secs / env.dt_ctrl)
    rng = np.random.default_rng(0)
    acts = rng.uniform(-1.0, 1.0, size=(n_ctrl, 2))
    t0 = time.perf_counter()
    for a in acts:
        env.step(a)
        if env.t >= env.max_time:
            env.reset()
    t_ctrl = time.perf_counter() - t0
    per_ctrl = t_ctrl / n_ctrl
    env.close()

    sim_secs_phys = n_phys / auv.fps
    sim_secs_ctrl = n_ctrl * env.dt_ctrl
    print(f"建环境        {t_create*1e3:8.1f} ms")
    print(f"reset 一次    {t_reset*1e3:8.1f} ms")
    print(f"纯物理        {per_phys*1e6:8.1f} us/物理步  "
          f"({sim_secs_phys/max(t_phys,1e-9):7.0f}× 实时, {1/per_phys:8.0f} 步/s)")
    print(f"完整控制步    {per_ctrl*1e3:8.2f} ms/控制步  "
          f"({sim_secs_ctrl/max(t_ctrl,1e-9):7.0f}× 实时, {1/per_ctrl:8.0f} 控制步/s)")
    print(f"1 秒仿真     纯物理 {per_phys*auv.fps*1e3:.1f} ms，"
          f"完整控制 {per_ctrl*auv.fps*1e3:.1f} ms")
    print(f"300k 控制步   纯物理 {300_000*per_ctrl/60:.1f} min（按完整控制步估）")


if __name__ == "__main__":
    main()
