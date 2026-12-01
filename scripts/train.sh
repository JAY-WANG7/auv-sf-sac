#!/usr/bin/env bash
# 训练一键脚本（参数透传给 cleanrl_sac.py）
#
#   ./scripts/train.sh                       # 默认 300k 步、域随机化
#   ./scripts/train.sh --total-timesteps 1000000 --seed 3   # 必须是整数，不能写 1e6
#   ./scripts/train.sh --no-cuda             # 没显卡时
#
# 注意：一个进程只能有一个 Stonefish 世界，所以 num_envs 必须是 1；
# 想并行采样请用子进程（见 docs/DESIGN.md 第 10 节）。
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python}
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
unset DISPLAY   # 无头；ConsoleSimulationApp 不需要 X

exec "$PY" -u -m auv_sf_sac.cleanrl_sac "$@"
