#!/usr/bin/env python
"""把 CleanRL 的 torch 检查点导出成 .npz —— 给 ROS 2 部署节点用。

为什么需要这一步：ROS 2 Jazzy 的 rclpy 扩展是为 CPython 3.12 编译的，而训练用的
conda 环境是 3.10（装不了 rclpy）。所以"训练用 torch / 部署用 numpy"这个边界
必须走一次导出——策略只是 256-256 的两层 MLP，numpy 前向和 torch 的差别在 1e-6
量级（node 里有自检）。

导出内容分两类：

* **权重**：fc1 / fc2 / fc_mean 的 weight+bias、action_scale、action_bias
* **动作映射常量**：u_cruise、U_MAX、SPEED_TABLE、d_max_setpoint、heave_deadband、
  depth_kp、depth_kd、depth_ki —— 直接取自 `auv_sf_sac/sim.py`，保证部署端的"动作 → 4 个
  推进器 setpoint"与训练时**逐位相同**。这一步很关键：如果部署节点自己另写一套
  映射，同一个观测就会输出不同推力，闭环表现和评估结果对不上，而且很难查。

用法::

    conda activate rl-sf
    python scripts/export_npz.py runs/<run>/<exp>.cleanrl_model -o models/sf_sac_dr_300k.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import inspect

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from auv_sf_sac import sim as simmod            # noqa: E402  （需要 _sf_gym.so，故在 conda 里跑）
from auv_sf_sac.cleanrl_sac import Actor        # noqa: E402
from auv_sf_sac import env as envmod            # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="*.cleanrl_model（torch 保存的 dict）")
    ap.add_argument("-o", "--out", required=True, help="输出的 .npz")
    ap.add_argument("--obs-dim", type=int, default=102)
    ap.add_argument("--act-dim", type=int, default=2)
    ap.add_argument("--yaw-mode", choices=["torque", "heading", "auto"], default="auto",
                    help="a_N 的语义；auto = 读 env 的 yaw_mode 默认值（兼容旧 ckpt 时给 torque）")
    a = ap.parse_args()

    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt

    class _Shim:
        """只为拿到 action_scale/action_bias 的正确形状与取值。"""

        class _Space:
            shape = (a.act_dim,)
            high = np.ones(a.act_dim, np.float32)
            low = -np.ones(a.act_dim, np.float32)

        single_observation_space = type("S", (), {"shape": (a.obs_dim,)})
        single_action_space = _Space()

    actor = Actor(_Shim())
    actor.load_state_dict(sd, strict=True)
    actor.eval()

    d = {k: v.detach().cpu().numpy().astype(np.float32)
         for k, v in actor.state_dict().items() if k.startswith(("fc1.", "fc2.", "fc_mean."))}
    d["action_scale"] = actor.action_scale.detach().cpu().numpy().astype(np.float32)
    d["action_bias"] = actor.action_bias.detach().cpu().numpy().astype(np.float32)

    # ---- 动作映射常量（与 sim.py 同源）----
    table = np.asarray(simmod.SPEED_TABLE, dtype=np.float64)   # (N, 2): [setpoint, u]
    # 拆成两条**同名语义**的数组，避免部署端把行列搞反（踩过）
    d["speed_table_setpoint"] = table[:, 0].astype(np.float64)   # 原始 setpoint，递增
    d["speed_table_speed"] = table[:, 1].astype(np.float64)      # 对应稳态航速 [m/s]，递增
    d["u_max"] = np.float64(simmod.U_MAX)
    d["d_max_setpoint"] = np.float64(simmod._DT_MAX_SETPOINT)
    d["heave_deadband"] = np.float64(simmod._HEAVE_DEADBAND)
    # 深度辅助环的 PID 增益也从 StonefishAUV 的默认值取（改了一处就只有一处）
    sig = inspect.signature(simmod.StonefishAUV.__init__)
    for key in ("depth_kp", "depth_kd", "depth_ki"):
        d[key] = np.float64(sig.parameters[key].default)
    d["n_thrusters"] = np.int64(4)      # 欠驱动版：2 个纵向 + 2 个垂向，无横向推进器
    # 偏航：|a_N| → 差动量的标定反查表（把动作空间抹平），以及满指令转向率
    d["yaw_cmd_table"] = np.asarray(simmod._YAW_CMD, dtype=np.float64)
    d["yaw_diff_table"] = np.asarray(simmod._YAW_DIFF, dtype=np.float64)
    d["yaw_diff_ref"] = np.float64(simmod._YAW_DIFF_REF)
    d["r_max"] = np.float64(simmod.R_MAX)

    d["u_cruise"] = np.float64(sig.parameters["u_cruise"].default)

    # ---- 自检：numpy 前向必须复现 torch ----
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, size=(8, a.obs_dim)).astype(np.float32)
    with torch.no_grad():
        mean_t, _ = actor(torch.tensor(x))
        yt = torch.tanh(mean_t) * actor.action_scale + actor.action_bias
    h = np.maximum(x @ d["fc1.weight"].T + d["fc1.bias"], 0.0)
    h = np.maximum(h @ d["fc2.weight"].T + d["fc2.bias"], 0.0)
    yn = np.tanh(h @ d["fc_mean.weight"].T + d["fc_mean.bias"]) * d["action_scale"] + d["action_bias"]
    err = float(np.max(np.abs(yn - yt.numpy())))
    if err > 1e-5:
        print(f"[export] 自检失败：numpy 与 torch 的最大差 {err:.2e}", file=sys.stderr)
        return 1
    print(f"[export] numpy 前向自检通过（最大差 {err:.1e}）")

    # 观测构型：部署节点靠这几个值复现 env._frame 的每帧维度
    # 105 = 102 说明是"12 基础 + 3 lookahead + 2 上一动作"的 17 维/帧
    n_frame = a.obs_dim // 6
    d["n_frame"] = np.int64(n_frame)
    d["los_obs"] = np.int64(1 if ("AUV_LOS_OBS" in os.environ and int(os.environ["AUV_LOS_OBS"])) else 0)
    d["los_delta"] = np.float64(4.0)
    d["use_lookahead"] = np.int64(1 if n_frame >= 17 else 0)
    # 横向误差归一化尺度：观测里 e 实际是 e/e_scale，部署端必须用同一个值
    esig = inspect.signature(envmod.AUVSFTrackEnv.__init__)
    d["sigma_obs"] = np.int64(1 if ("AUV_SIGMA_OBS" in os.environ
                                    and int(os.environ["AUV_SIGMA_OBS"]))
                              else int(bool(esig.parameters["sigma_obs"].default)))
    d["e_scale"] = np.float64(esig.parameters["e_scale"].default)

    # 动作语义标签：旧模型（力矩）与新模型（航向偏置）靠它区分，节点/评测按标签分派
    env_default_mode = str(esig.parameters["yaw_mode"].default)
    yaw_mode = env_default_mode if a.yaw_mode == "auto" else a.yaw_mode
    d["yaw_mode"] = np.str_(yaw_mode)
    csig = inspect.signature(simmod.StonefishAUV.command_heading)
    d["kp_yaw"] = np.float64(csig.parameters["kp"].default)
    d["kd_yaw"] = np.float64(csig.parameters["kd"].default)
    d["psi_off_max"] = np.float64(0.35)      # 动作 ±1 对应的期望航向偏置 [rad] ≈ ±20°

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    np.savez(a.out, **d)
    print(f"[export] 写出 {a.out}")
    print(f"[export]   obs_dim={d['fc1.weight'].shape[1]}  u_cruise={float(d['u_cruise']):.2f}  "
          f"u_max={float(d['u_max']):.2f}  d_max={float(d['d_max_setpoint']):.2f}  "
          f"yaw_mode={str(d['yaw_mode'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
