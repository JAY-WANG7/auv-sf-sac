#!/usr/bin/env python3
"""把 RViz 里那张图用 matplotlib 画出来（离线）或实时画（在线）。

离线：读策略节点结束时写的两份 CSV
    python scripts/plot_rviz.py --csv logs/ros_demo.csv --path-csv logs/ros_path.csv \\
        --out logs/ros_demo.png            # 加 --gif logs/ros_demo.gif 出动画

在线：订阅节点的 /auv_sf/markers，实时刷图（完全不依赖 RViz）
    /usr/bin/python3 scripts/plot_rviz.py --live

坐标说明：CSV 里是 ROS 的 NED（x=北, y=东），图按 RViz 的 map 系画（右=东, 上=北），
即 mx = y, my = x，和 ROS 那条静态 TF world_ned -> map 一致。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import matplotlib

if "--live" in sys.argv:
    matplotlib.use("TkAgg")
else:
    matplotlib.use("Agg" if "--gif" in sys.argv or "--out" in sys.argv else "TkAgg")

import matplotlib.pyplot as plt
import matplotlib.animation as mpl_anim
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch

# 与 RViz 配置呼应的配色（背景 48,48,48）
BG = "#303030"
FG = "#dcdcdc"
GRID = "#4a4a4a"
C_PATH = "#39d353"     # 参考航线
C_TRAJ = "#4c9df0"     # 已航行轨迹
C_VEH = "#ff5a33"      # 车体
C_ERR = "#ffd633"      # 横向偏差
C_EST = "#c77dff"      # USBL+推算的估计误差

_CJK = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "AR PL UMing CN"]


def _setup_fonts():
    have = {f.name for f in font_manager.fontManager.ttflist}
    picked = [n for n in _CJK if n in have]
    if picked:
        plt.rcParams["font.sans-serif"] = picked + ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False   # 中文负号
    return bool(picked)


def _dark(ax):
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=FG, labelsize=8)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.7)


# --------------------------------------------------------------------- #
# 离线
# --------------------------------------------------------------------- #
def load_csvs(csv_path, path_csv):
    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        raise SystemExit(f"{csv_path} 是空的")
    col = lambda k: np.array([float(r[k]) for r in rows])          # noqa: E731
    d = dict(t=col("t"), e=col("e_true"), e_hat=col("e_hat"), u=col("u"),
             depth=col("depth"), x=col("x"), y=col("y"), px=col("px"), py=col("py"))
    if path_csv and os.path.exists(path_csv):
        pr = list(csv.DictReader(open(path_csv)))
        d["path"] = np.array([[float(r["x"]), float(r["y"])] for r in pr])
    else:   # 老 CSV 没有参考航线文件时，用最近点拼一条
        d["path"] = np.column_stack([d["px"], d["py"]])
    return d


def _map_xy(d):
    """NED -> map（右=东, 上=北）。"""
    # 图里就用 NED 的两个水平轴：x=北, y=东（与 RViz 的 map 只差一次旋转）
    return dict(x=d["x"], y=d["y"], px=d["px"], py=d["py"], path=d["path"])


def draw_offline(d, out=None, gif=None, title="AUV 航迹跟踪（Stonefish ROS 闭环）"):
    _setup_fonts()
    m = _map_xy(d)
    t, e, u, depth = d["t"], d["e"], d["u"], d["depth"]
    rms = float(np.sqrt(np.mean(e ** 2)))
    emax = float(np.max(np.abs(e)))

    nx = np.concatenate([m["path"][:, 0], m["x"]])   # 北
    ey = np.concatenate([m["path"][:, 1], m["y"]])   # 东
    # 上图按数据纵横比定尺寸（不能硬拉，否则圆弧会被拉扁）
    aspect = float((ey.max() - ey.min()) / max(1e-6, nx.max() - nx.min()))
    if aspect <= 0.62:                       # 宽航线（直线为主）：上图满宽 + 下方三栏
        top_h = 5.2
        top_w = top_h / aspect
        if top_w > 11.5:
            top_w, top_h = 11.5, 11.5 * aspect
        fig_w = max(top_w + 2.2, 9.0)
        fig_h = top_h + 3.5
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor=BG)
        ax = fig.add_axes([(fig_w - top_w - 0.55) / fig_w, (3.5 + 0.45) / fig_h,
                           top_w / fig_w, top_h / fig_h])
        bw = (fig_w - 1.5) / 3.0
        ax_e = fig.add_axes([0.8 / fig_w, 0.5 / fig_h, bw / fig_w, 2.45 / fig_h])
        ax_u = fig.add_axes([(0.8 + bw + 0.25) / fig_w, 0.5 / fig_h, bw / fig_w, 2.45 / fig_h])
        ax_d = fig.add_axes([(0.8 + 2 * (bw + 0.25)) / fig_w, 0.5 / fig_h, bw / fig_w, 2.45 / fig_h])
    else:                                    # 高/方航线（圆弧、正弦）：左图右三栏竖排
        col_w, ph, gap = 4.5, 2.05, 0.55
        fig_w, fig_h = 6.3 + col_w + 2.0, max(3 * ph + 2 * gap + 1.1, 6.0)
        fig = plt.figure(figsize=(fig_w, fig_h), facecolor=BG)
        top_w = 6.3
        top_h = top_w / aspect
        if top_h > fig_h - 1.1:
            top_h = fig_h - 1.1
            top_w = top_h * aspect
        ax = fig.add_axes([0.55 / fig_w, (fig_h - top_h - 0.85) / fig_h,
                           top_w / fig_w, top_h / fig_h])
        x0 = (0.55 + top_w + 1.10) / fig_w
        y1 = (fig_h - 0.55 - ph) / fig_h
        ax_e = fig.add_axes([x0, y1, col_w / fig_w, ph / fig_h])
        ax_u = fig.add_axes([x0, y1 - (ph + gap) / fig_h, col_w / fig_w, ph / fig_h])
        ax_d = fig.add_axes([x0, y1 - 2 * (ph + gap) / fig_h, col_w / fig_w, ph / fig_h])

    # ---------------- 上：俯视图（横轴=北，纵轴=东，60 m 航线横向铺开） ----------------
    _dark(ax)
    ax.plot(m["path"][:, 0], m["path"][:, 1], color=C_PATH, lw=1.8,
            label="参考航线", zorder=2)
    sc = ax.scatter(m["x"], m["y"], c=t, cmap="viridis", s=7, zorder=3, label="轨迹")
    _p = ax.get_position()                      # 色标单独占一条窄轴，避免压到右侧三栏
    cax = fig.add_axes([_p.x1 + 0.10 / fig_w, _p.y0, 0.16 / fig_w, _p.height])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("t / s", color=FG)
    cb.ax.tick_params(colors=FG, labelsize=7)
    cb.ax.locator_params(nbins=5)
    cb.outline.set_edgecolor(GRID)

    # 每隔若干拍画一条横向偏差连线（RViz 里那条黄线）
    step = max(1, len(t) // 26)
    for i in range(0, len(t), step):
        ax.plot([m["x"][i], m["px"][i]], [m["y"][i], m["py"][i]],
                color=C_ERR, lw=0.7, alpha=0.6, zorder=1)

    ax.plot(m["x"][0], m["y"][0], "o", color=C_PATH, ms=6, mfc="none", mew=1.4,
            zorder=5, label="起点")
    ax.plot(m["x"][-1], m["y"][-1], "o", color=C_VEH, ms=6, zorder=5, label="终点")
    psi = float(d["psi_m"][-1]) if "psi_m" in d else 0.0
    ang = math.pi / 2.0 - psi          # map 系里自 +x(东) 逆时针的航向
    dx, dy = math.sin(ang), math.cos(ang)   # (北, 东) 两个分量
    ax.add_patch(FancyArrowPatch((m["x"][-1] - 3.0 * dx, m["y"][-1] - 3.0 * dy),
                                 (m["x"][-1], m["y"][-1]),
                                 arrowstyle="-|>", mutation_scale=16, lw=2.0,
                                 color=C_VEH, zorder=6))

    x0, x1 = float(nx.min()) - 3.0, float(nx.max()) + 3.0
    y0, y1 = float(ey.min()) - 4.0, float(ey.max()) + 3.0
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    # 画布高度已按数据纵横比给足，这里不再 set_aspect（否则 axes 会缩成小块）
    ax.set_xlabel("北 / m")
    ax.set_ylabel("东 / m")
    ax.set_title(f"{title}    RMS={rms:.2f} m · 最大偏差={emax:.2f} m · 时长={t[-1]:.1f} s",
                 fontsize=10.5, color=FG, loc="left", pad=8)
    leg = ax.legend(loc="upper right", fontsize=7.5, facecolor=BG, edgecolor=GRID, ncol=4)
    for tx in leg.get_texts():
        tx.set_color(FG)

    # ---------------- 下：三条时间曲线 ----------------
    _dark(ax_e)
    ax_e.plot(t, np.abs(e), color=C_TRAJ, lw=1.3, label="|e| 真值")
    ax_e.plot(t, np.abs(d["e_hat"]), color=C_EST, lw=0.9, alpha=0.8, label="|e| USBL+推算")
    ax_e.axhline(10.0, color=C_VEH, lw=0.8, ls="--", alpha=0.8)
    ax_e.set_title("横向误差（虚线 = 10 m 阈值）", fontsize=9, color=FG, loc="left")
    ax_e.set_xlabel("t / s")
    ax_e.set_ylabel("|e| / m")
    ax_e.set_ylim(bottom=0)
    leg = ax_e.legend(fontsize=7, facecolor=BG, edgecolor=GRID, loc="upper right")
    for tx in leg.get_texts():
        tx.set_color(FG)

    _dark(ax_u)
    ax_u.plot(t, u, color=C_PATH, lw=1.3)
    ax_u.axhline(float(np.mean(u)), color=C_PATH, lw=0.7, ls=":", alpha=0.75)
    ax_u.set_title(f"航速（均值 {np.mean(u):.2f} m/s）", fontsize=9, color=FG, loc="left")
    ax_u.set_xlabel("t / s")
    ax_u.set_ylabel("u / (m/s)")

    _dark(ax_d)
    ax_d.plot(t, depth, color=C_ERR, lw=1.3)
    ax_d.invert_yaxis()
    ax_d.set_title(f"深度（均值 {np.mean(depth):.2f} m，向下为正）", fontsize=9,
                   color=FG, loc="left")
    ax_d.set_xlabel("t / s")
    ax_d.set_ylabel("depth / m")

    if gif:
        sc.set_alpha(0.10)          # 动画里让"跑出来的红轨迹"当主角
        _save_gif(fig, ax, m, t, path_out=gif)
    if out:
        fig.savefig(out, dpi=130, facecolor=BG, bbox_inches="tight", pad_inches=0.25)
        print(f"图已保存：{out}")
    return fig


def _save_gif(fig, ax, m, t, path_out, every=4, fps=20):
    """只让"车在跑、轨迹长出来"动起来，其余保持静态。"""
    trail, = ax.plot([], [], color=C_VEH, lw=1.6, zorder=7)
    dot, = ax.plot([], [], "o", color=C_VEH, ms=8, zorder=8)
    idx = list(range(0, len(t), every))

    def upd(k):
        i = idx[k]
        trail.set_data(m["x"][:i + 1], m["y"][:i + 1])
        dot.set_data([m["x"][i]], [m["y"][i]])
        return trail, dot

    anim = mpl_anim.FuncAnimation(fig, upd, frames=len(idx), interval=1000 / fps, blit=False)
    anim.save(path_out, writer=mpl_anim.PillowWriter(fps=fps))
    print(f"动画已保存：{path_out}")


# --------------------------------------------------------------------- #
# 在线：订阅 /auv_sf/markers
# --------------------------------------------------------------------- #
def run_live(topic="/auv_sf/markers", max_pts=400):
    import rclpy
    from rclpy.node import Node
    from visualization_msgs.msg import MarkerArray

    class Watcher(Node):
        def __init__(self):
            super().__init__("auv_sf_matplotlib_view")
            self.path = None
            self.traj = None
            self.vehicle = None       # (x, y, psi_map)
            self.text = ""
            self.depth = 0.0
            self.create_subscription(MarkerArray, topic, self.cb, 10)

        def cb(self, arr):
            for mk in arr.markers:
                ns = getattr(mk, "ns", "")
                if ns == "path" and mk.points:
                    self.path = np.array([[p.x, p.y] for p in mk.points])
                elif ns == "traj" and mk.points:
                    self.traj = np.array([[p.x, p.y] for p in mk.points])
                elif ns == "vehicle" and mk.pose:
                    q = mk.pose.orientation
                    yaw = math.atan2(2 * (q.w * q.z), 1 - 2 * (q.z * q.z))
                    self.vehicle = (mk.pose.position.x, mk.pose.position.y, yaw)
                    self.depth = -mk.pose.position.z
                elif ns == "info":
                    self.text = mk.text

    _setup_fonts()
    rclpy.init()
    node = Watcher()
    fig, ax = plt.subplots(figsize=(9, 7), facecolor=BG)
    _dark(ax)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("东 / m")
    ax.set_ylabel("北 / m")
    l_path, = ax.plot([], [], color=C_PATH, lw=1.5, label="参考航线")
    l_traj, = ax.plot([], [], color=C_TRAJ, lw=1.3, label="轨迹")
    l_veh, = ax.plot([], [], color=C_VEH, marker="o", ms=7, lw=0)
    txt = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left",
                  color=FG, fontsize=9, family="monospace")
    leg = ax.legend(loc="lower right", fontsize=8, facecolor=BG, edgecolor=GRID)
    for tx in leg.get_texts():
        tx.set_color(FG)
    ax.set_title(f"matplotlib 实时视图（订阅 {topic}）", color=FG, fontsize=10)
    plt.ion()
    plt.show(block=False)

    print("等第一条标记消息……（Ctrl-C 退出）")
    try:
        while plt.fignum_exists(fig.number):
            rclpy.spin_once(node, timeout_sec=0.05)
            if node.path is not None:
                l_path.set_data(node.path[:, 0], node.path[:, 1])
            if node.traj is not None:
                d = node.traj
                if len(d) > max_pts:
                    d = d[-max_pts:]
                l_traj.set_data(d[:, 0], d[:, 1])
            if node.vehicle is not None:
                l_veh.set_data([node.vehicle[0]], [node.vehicle[1]])
            if node.text:
                txt.set_text(node.text.replace(" m/s", "m/s"))
            ax.relim()
            ax.autoscale_view()
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    ap = argparse.ArgumentParser(description="用 matplotlib 复现 RViz 的跟踪视图")
    ap.add_argument("--csv", default="logs/ros_demo.csv", help="节点写的逐拍 CSV")
    ap.add_argument("--path-csv", default="logs/ros_path.csv", help="节点写的参考航线 CSV")
    ap.add_argument("--out", default=None, help="输出 PNG")
    ap.add_argument("--gif", default=None, help="输出 GIF 动画")
    ap.add_argument("--live", action="store_true", help="订阅 /auv_sf/markers 实时画")
    ap.add_argument("--topic", default="/auv_sf/markers")
    a = ap.parse_args()

    if a.live:
        run_live(a.topic)
        return
    if not os.path.exists(a.csv):
        raise SystemExit(f"找不到 {a.csv}；先跑一轮 demo（节点默认写 logs/ros_demo.csv）")
    d = load_csvs(a.csv, a.path_csv)
    fig = draw_offline(d, out=a.out, gif=a.gif)
    if not a.out and not a.gif:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
