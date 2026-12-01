# 训练结果

一次参考训练，机器：RTX 4060 Laptop 8 GB + conda `rl-sf`（Python 3.10 / torch 2.4.1）。

```bash
python -m auv_sf_sac.cleanrl_sac \
    --exp-name sf_sac_dr_300k --total-timesteps 300000 --seed 1
```

- 300k 步，端到端 **~29 min**（平均 ~172 SPS，含 SAC 反向传播；纯环境侧上限 849 步/s）
- 域随机化：默认档（推力 ×U(0.30,1.15)、转向 ×U(0.10,1.10)，初始位姿/航向随机）
- 权重：`runs/<run_name>/sf_sac_dr_300k.cleanrl_model`（另有 50k/100k/… 快照）

## 评估口径

`scripts/eval.py`，确定性动作（取 tanh(mean)），航线每回合随机抽。
300k 那一行是 30 回合（每类 10），开 DR 那行 18 回合（每类 6），早期快照各 9 回合（每类 3，所以抖动大）。

| 阶段 | 横向 RMS | arc | line | sine | 成功率 |
|---|---|---|---|---|---|
| 50k 快照 | 2.02 m | 1.30 | 0.83 | 3.16 | 89% |
| 200k 快照 | 2.69 m | 4.04 | 1.48 | 2.29 | 100% |
| **300k（无 DR）** | **1.70 m** | 2.03 | 1.24 | 1.95 | 100% |
| **300k（开 DR）** | **1.94 m** | 2.08 | 1.51 | 2.31 | 100% |

开 DR 后只掉 14%，说明策略对执行器权限变化不敏感——这是训练时做了域随机化的直接收益。

参考点：旧项目 `auv-sim-sac` 用 Python 物理训练、搬到 Stonefish 里验证，line 1.34 m / arc 2.78 m
且重跑波动 1.3–4.1 m。本项目中同一台车、同一套任务，line 1.24 m / arc 2.03 m，且**训练与
评估是同一个物理**，没有 sim2sim 这一步。

## 和经典控制器比

`scripts/sanity.py` 的 LOS+PD 在**真值状态**下 RMS 0.54 m。这不是同一难度：策略只能看到
带噪声的罗盘/DVL/深度，位置靠稀疏 USBL + 航位推算。所以 1.70 m 与 0.54 m 的差距里，
一部分是"传感器通行费"，一部分是策略还不够好。

## 看轨迹

```
docs/track.png —— 6 个回合叠加（蓝=参考航线，彩=实走）
```

生成方式（不依赖 matplotlib）：

```bash
python scripts/eval.py --model runs/.../sf_sac_dr_300k.cleanrl_model \
    --episodes 6 --traj traj.csv
python scripts/plot_track.py traj.csv --out docs/track.png
```

## 想更好看的话

1. 训练更久（1M 步）；SAC 在 300k 时还在缓慢改善，快照间抖动也大。
2. 加大 `AUV_W_CROSS`（默认 2.0）——现在的奖励里"跑得快"的权重相对更大，策略倾向于切内弯。
3. 开 `AUV_PROFILE=dr7`（航迹角奖励）或 `dr8`（LOS 期望航向 + 距离门控），治"车头对正但慢慢漂"。
4. 用 `AUV-sf-track-truth-v0` 做一次上限实验，把"传感器通行费"和"策略不够好"分开。
