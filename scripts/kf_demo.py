import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams["font.family"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

rng = np.random.default_rng(7)
T, dt = 60.0, 0.1                 # 60 s，控制 10 Hz
n = int(T/dt)
fix_every = 10                    # 1 Hz 定位
sigma_pos = 0.8                   # USBL 噪声 std 0.8 m
q = 0.02                          # 每米航程的过程噪声

# 真值：横向误差缓慢漂移（正弦+慢漂，模拟船体不均造成的真实横漂）
t = np.arange(n)*dt
e_true = 0.8*np.sin(2*np.pi*t/150) + 0.45*np.sin(2*np.pi*t/75)

# DVL 推算增量（每秒走 0.45 m），带一点标度误差
u = 0.45
dr = u*dt

e_kf, P = None, 4.0
est, Ps, Ks = [], [], []
for k in range(n):
    # ---- 预测：用推算增量推进，方差按航程涨 ----
    if e_kf is None:
        e_kf = 0.0
    else:
        e_kf += rng.normal(0.0, 0.02)     # 推算本身不完美（无噪声时为 0）
        P += q*abs(dr) + 1e-4
    # ---- 更新：来了定位就融合 ----
    if k % fix_every == 0:
        z = e_true[k] + rng.normal(0.0, sigma_pos)
        R = sigma_pos**2
        K = P/(P+R)
        e_kf += K*(z - e_kf)
        P *= (1.0-K)
        Ks.append((t[k], K, z))
    est.append(e_kf); Ps.append(P)

est = np.array(est); Ps = np.array(Ps)
raw_t = np.array([x[0] for x in Ks]); raw_z = np.array([x[2] for x in Ks])
K_t   = np.array([x[0] for x in Ks]); K_v   = np.array([x[1] for x in Ks])
raw_on_grid = np.interp(t, raw_t, raw_z)

BG, FG = "#303030", "#dcdcdc"
fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True, facecolor=BG)
for a in ax:
    a.set_facecolor(BG)
    a.tick_params(colors=FG); a.grid(alpha=.15, color=FG)
    for s in a.spines.values(): s.set_color(FG)

ax[0].plot(t, e_true, color="#4c9df0", lw=2.2, label="真实横向误差 e（策略看不到）")
ax[0].plot(raw_t, raw_z, "o", color="#ff5a33", ms=5, alpha=.75, label="USBL 原始定位（1 Hz，±0.8 m 噪声）")
ax[0].plot(t, est, color="#39d353", lw=2.2, label="卡尔曼滤波输出（喂给策略）")
ax[0].set_ylabel("e / m", color=FG); ax[0].legend(facecolor=BG, edgecolor=FG, labelcolor=FG, fontsize=8, loc="upper right")
ax[0].set_title("卡尔曼滤波在干什么：把“跳动的定位”和“推算”合成一条平滑的估计",
                color=FG, fontsize=11)

ax[1].fill_between(t, est-2*np.sqrt(Ps), est+2*np.sqrt(Ps), color="#39d353", alpha=.18,
                   label="±2σ（方差越大越不确定）")
ax[1].plot(t, e_true, color="#4c9df0", lw=1.6, label="真值")
ax[1].plot(t, est, color="#39d353", lw=1.6)
ax[1].set_ylabel("e / m", color=FG); ax[1].legend(facecolor=BG, edgecolor=FG, labelcolor=FG, fontsize=8)
ax[1].set_title("方差 P 的样子：定位刚过 → 收窄；没定位 → 慢慢变宽", color=FG, fontsize=10)

ax[2].plot(K_t, K_v, "o-", color="#ffd633", ms=4, lw=1.4)
ax[2].set_ylabel("增益 K", color=FG); ax[2].set_xlabel("t / s", color=FG)
ax[2].set_title("每次定位“信多少”：K 就是本次测量所占的权重（其余靠推算）", color=FG, fontsize=10)
ax[2].set_ylim(0, 1)

fig.tight_layout()
fig.savefig("figures/kf_demo.png", dpi=130, facecolor=BG)
print("saved figures/kf_demo.png")
print("原始定位残差 std = %.2f m" % np.std(raw_z - np.interp(raw_t, t, e_true)))
print("KF 估计残差 std  = %.2f m" % np.std(est - e_true))
print("稳态 K 末值 = %.2f" % K_v[-1])
