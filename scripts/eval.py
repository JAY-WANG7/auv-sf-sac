"""加载训练好的 SAC 权重，在 Stonefish 里做确定性评估（不用 matplotlib，纯 CSV+SVG）。

    python scripts/eval.py --model runs/<run>/xxx.cleanrl_model
    python scripts/eval.py --model ... --dr --episodes 30 --svg out.svg

权重来自 auv_sf_sac/cleanrl_sac.py 的 `torch.save({"actor": state_dict, ...})`，
所以这里直接重建 Actor 结构并把均值当动作（tanh 之后不再采样）。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from auv_sf_sac.cleanrl_sac import Actor  # noqa: E402
from auv_sf_sac.env import AUVSFTrackEnv  # noqa: E402


class _Shim:
    """只为了给 Actor 提供 single_*_space 两个属性。"""

    def __init__(self, env):
        self.single_observation_space = env.observation_space
        self.single_action_space = env.action_space


class NpActor:
    """纯 numpy 的确定性 actor（与部署节点 ros2/auv_sf_track_node.py 的 NpActor 同构）。

    给 `scripts/export_npz.py` 导出的 .npz 用，好处是不依赖 torch，谁都能跑。
    """

    def __init__(self, path: str):
        z = np.load(path)
        self.w1, self.b1 = z["fc1.weight"], z["fc1.bias"]
        self.w2, self.b2 = z["fc2.weight"], z["fc2.bias"]
        self.wm, self.bm = z["fc_mean.weight"], z["fc_mean.bias"]
        self.scale, self.bias = z["action_scale"], z["action_bias"]
        self.meta = {k: z[k] for k in z.files if k.startswith(("yaw_", "speed_table", "depth_k", "u_", "d_", "heave_", "r_max", "n_thrusters"))}
        # 动作语义标签（旧 npz 没有 → torque），与部署节点同款默认值
        self.yaw_mode = str(z["yaw_mode"]) if "yaw_mode" in z.files else "torque"
        self.kp_yaw = float(z["kp_yaw"]) if "kp_yaw" in z.files else 3.0
        self.kd_yaw = float(z["kd_yaw"]) if "kd_yaw" in z.files else 1.0
        self.psi_off_max = float(z["psi_off_max"]) if "psi_off_max" in z.files else 0.35

    def act(self, obs: np.ndarray) -> np.ndarray:
        h = np.maximum(obs @ self.w1.T + self.b1, 0.0)
        h = np.maximum(h @ self.w2.T + self.b2, 0.0)
        return np.tanh(h @ self.wm.T + self.bm) * self.scale + self.bias


def load_actor(path: str, env, device="cpu"):
    """`*.npz` → NpActor；其它（cleanrl checkpoint）→ torch Actor。"""
    if str(path).endswith(".npz"):
        return NpActor(path)
    ck = torch.load(path, map_location=device, weights_only=False)
    actor = Actor(_Shim(env)).to(device)
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return actor


def act(actor, obs: np.ndarray) -> np.ndarray:
    if isinstance(actor, NpActor):
        return actor.act(np.asarray(obs, dtype=np.float64)).astype(np.float32)
    with torch.no_grad():
        mean, _ = actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        a = torch.tanh(mean)[0]
    return (a * actor.action_scale + actor.action_bias).cpu().numpy()


def svg_track(env, traj, path_pts, out_path: str) -> None:
    """把航线与实走轨迹画成 SVG（无第三方依赖，方便贴 README）。"""
    allp = np.vstack([np.asarray(path_pts), np.asarray(traj)[:, :2]])
    lo, hi = allp.min(0) - 2.0, allp.max(0) + 2.0
    w, h = 760, 460
    sc = min((w - 40) / max(hi[0] - lo[0], 1e-6), (h - 40) / max(hi[1] - lo[1], 1e-6))

    def xy(p):
        return ((p[0] - lo[0]) * sc + 20, h - ((p[1] - lo[1]) * sc + 20))

    ref = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(p) for p in path_pts))
    tr = " ".join(f"{x:.1f},{y:.1f}" for x, y in (xy(p) for p in traj))
    with open(out_path, "w") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                f'viewBox="0 0 {w} {h}"><rect width="{w}" height="{h}" fill="#0d1117"/>')
        f.write(f'<polyline points="{ref}" fill="none" stroke="#58a6ff" stroke-width="2" '
                f'stroke-dasharray="6 4"/>')
        f.write(f'<polyline points="{tr}" fill="none" stroke="#3fb950" stroke-width="2"/>')
        f.write(f'<text x="12" y="20" fill="#8b949e" font-family="monospace" '
                f'font-size="12">blue dash = reference, green = AUV</text></svg>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=9)
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--dr", action="store_true", help="开域随机化（默认关，和被训练时一致地考验收敛）")
    ap.add_argument("--out", default=None, help="CSV 输出路径")
    ap.add_argument("--svg", default=None, help="最后一回合画成 SVG")
    ap.add_argument("--traj", default=None, help="逐控制步轨迹 CSV（给 plot_track.py 用）")
    ap.add_argument("--deterministic", action="store_true", default=True)
    ap.add_argument("--e-scale", type=float, default=None,
                    help="横向误差归一化尺度；旧模型（e/10）评估时传 10，默认用 env 默认值")
    ap.add_argument("--yaw-mode", choices=["auto", "torque", "heading"], default="auto",
                    help="动作语义；auto = 用 npz 里的 yaw_mode 字段（旧 npz 视为 torque）")
    args = ap.parse_args()

    kw = {} if args.e_scale is None else {"e_scale": args.e_scale}
    yaw_mode = args.yaw_mode
    if yaw_mode == "auto":
        yaw_mode = "torque"
        if str(args.model).endswith(".npz"):
            with np.load(args.model, allow_pickle=False) as _d:
                if "yaw_mode" in _d:
                    yaw_mode = str(_d["yaw_mode"])
    kw["yaw_mode"] = yaw_mode
    if str(args.model).endswith(".npz"):
        with np.load(args.model, allow_pickle=False) as _d:
            kw["sigma_obs"] = bool(int(_d["sigma_obs"])) if "sigma_obs" in _d else False
    env = AUVSFTrackEnv(use_dr=args.dr, random_start=True, **kw)
    actor = load_actor(args.model, env)
    print(f"[eval] 动作语义 yaw_mode={yaw_mode}")

    rows, last_traj, last_path_pts, all_traj = [], None, None, []
    for i in range(args.episodes):
        obs, info = env.reset(seed=args.seed + i)
        traj, e_hist, u_hist, rows_traj = [], [], [], []
        while True:
            obs, rew, term, trunc, info = env.step(act(actor, obs))
            traj.append((info["x"] if "x" in info else env.z[0],
                         info["y"] if "y" in info else env.z[1],
                         info["depth"], rew))
            e_hist.append(info["e"])
            if args.traj:
                pr = env.path.project((env.z[0], env.z[1]), env.s_true)
                rows_traj.append((i, env.t, env.z[0], env.z[1], pr["point"][0],
                                  pr["point"][1], info["e"], info["u"], info["depth"]))
            u_hist.append(info["u"])
            if term or trunc:
                break
        e = np.asarray(e_hist)
        rows.append(dict(kind=info["kind"], rms=float(np.sqrt(np.mean(e ** 2))),
                         mae=float(np.mean(np.abs(e))),
                         e_max=float(np.max(np.abs(e))),
                         u=float(np.mean(u_hist)),
                         ret=float(np.sum([t[3] for t in traj])),
                         secs=float(env.t), success=bool(info.get("success", False)),
                         thrust_scale=float(env.thrust_scale),
                         yaw_scale=float(env.yaw_scale)))
        all_traj.extend(rows_traj)
        last_traj = [(t[0], t[1]) for t in traj]
        last_path_pts = [env.path.point_at(s) for s in
                         np.linspace(0.0, env.path.length, 160)]
    env.close()

    print(f"{'kind':>6} {'RMS e':>8} {'MAE e':>8} {'|e|max':>8} "
          f"{'u':>6} {'return':>9} {'t':>7} {'成功':>5}")
    for kind in sorted({r["kind"] for r in rows}):
        sub = [r for r in rows if r["kind"] == kind]
        print(f"{kind:>6} {np.mean([r['rms'] for r in sub]):8.2f} "
              f"{np.mean([r['mae'] for r in sub]):8.2f} "
              f"{np.mean([r['e_max'] for r in sub]):8.2f} "
              f"{np.mean([r['u'] for r in sub]):6.3f} "
              f"{np.mean([r['ret'] for r in sub]):9.1f} "
              f"{np.mean([r['secs'] for r in sub]):7.1f} "
              f"{np.mean([r['success'] for r in sub]):5.0%}")
    print(f"\n总体 RMS = {np.mean([r['rms'] for r in rows]):.2f} m，"
          f"成功率 = {np.mean([r['success'] for r in rows]):.0%}")

    if args.out:
        with open(args.out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"CSV -> {args.out}")
    if args.traj:
        with open(args.traj, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["ep", "t", "x", "y", "px", "py", "e", "u", "depth"])
            wr.writerows(all_traj)
        print(f"轨迹 CSV -> {args.traj}")
    if args.svg and last_traj is not None:
        svg_track(env, last_traj, last_path_pts, args.svg)
        print(f"SVG -> {args.svg}")


if __name__ == "__main__":
    main()
