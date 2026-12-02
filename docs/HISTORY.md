# auv-sf-sac 项目进展记录（按时间顺序）

> 记录从"读两个 ROS 程序"到"欠驱动 AUV 强化学习训练 + Stonefish 闭环部署 + 三轮模型迭代"的完整过程，
> 包含**每一步为什么这么做、试了什么、失败的原因**。给论文写作和后续接手用。

---

## 0. 起点（背景）

最初拿到的两个程序是同一套"水下 AUV 对接/光通信对准"项目的两代代码：

| 文件 | 作用 | 关键点 |
|---|---|---|
| `auv_ros.py` | 训练环境（Gymnasium 包真实 ROS） | 4 维动作（推力/偏航/深度/云台扫描角）、9 维观测、连续 50 步光链路判成功 |
| `rl.py` | 部署推理节点（TriTon 2 代） | 7 维状态、SAC 推理、5 Hz 发布 `NavReference` |

随后了解到前作 `auv-sim-sac` 的做法：**用纯 Python 写的 AUV 模型训练 SAC，再拿到 Stonefish 里验证**。
它暴露两个问题，也是本项目的立项动机：

1. **纯 Python 环境与 Stonefish 差距太大**——运动学/动力学、推进器死区、负浮力、偏航权限都对不上，
   策略在 Python 里 RMS 0.45–2 m，搬进 Stonefish 就变 1.34–2.78 m；
2. **Stonefish 自带 ROS 接口是 1:1 实时的**，用它训练 300k 步需要几天。

目标：**把 Stonefish 的 `.scn` 场景用 pybind11 包成无渲染、可加速的 Gymnasium 环境**，
让训练和验证跑在**同一个物理引擎**上，从根上消掉 sim2sim 差距。

---

## 1. 绑定层：把 Stonefish 变成"库"（96× 实时）

Stonefish 1.6.0（含 GitHub master）**没有官方 Python 绑定**，只能自己写。要点：

| 问题 | 结论 |
|---|---|
| 头文件路径 | `~/stonefish/Library/include` 下是**扁平布局**（`core/`、`entities/`…），不是 `include/Stonefish/` |
| 编译宏 | 必须 `-DBT_USE_DOUBLE_PRECISION -DBT_EULER_DEFAULT_ZYX`，否则 `Scalar` 变 float 直接 ABI 崩 |
| 实时节拍 | `SimulationManager::AdvanceSimulation()` 才用真实时钟；**绕开它直接 `StepSimulation(dt)`** 就脱离 1:1 |
| 无头 | `ConsoleSimulationApp`（`HasGraphics()==false`）+ 把 protected 的 `Init()` 暴露成 `build()` |
| 复位 | `Robot::Respawn(manager, transform)` 是"便宜瞬移"，不用重建世界 |
| 批量步进 | C++ 里 `advance(n)` 一次跑 n 个物理步，避免 Python 往返 |

**踩过的最深一个坑**：`SimulationApp::handle` 是**进程级私有静态单例**，传感器时间戳要走它。
`gymnasium.check_env` 结尾会再造一个 env 并 `close()`，旧世界析构后 handle 变 `nullptr`，
**还活着的那个 env 下次传感器更新就 SIGSEGV**。解决办法是"墓地"：`~StonefishSim` 不销毁 app，
而是 `graveyard().push_back(std::move(app_))`，让世界活到进程退出。
副产品结论：**一个进程只能有一个 Stonefish 世界** → 训练时 `num_envs=1`（要并行得用 SubprocVecEnv）。

性能实测（fps=100，girona500）：

| 版本 | 物理步耗时 | 相对实时 |
|---|---|---|
| v1（5 推进器，无 DVL/INS） | 102 µs | **98×** |
| v2（4 推进器 + DVL 4 束 + INS） | 123 µs | **81×**（控制步 1.41 ms，71×） |

100 Hz **不能降**：实测 50 Hz 动力学就变了（20 s 满推 7.05 m vs 12.11 m）。

---

## 2. 物理标定（v1，5 推进器 + 原始场景）

第一次跑通后先做标定，因为"动作→运动"的关系全靠它：

| 项 | 实测 |
|---|---|
| 原始 setpoint → 稳态航速 | 0.15→0.013 … 0.50→0.193、1.00→0.663 m/s（**明显死区**） |
| 差动 → 转向率 | d=0.25→0.125、0.50→0.221、1.00→0.305 rad/s（满差动掉速 50%） |
| 垂向 | heave ±1 → ∓0.5 m/s，死区约 0.22 |
| 无指令漂移 | 自沉 0.07 m/s、偏航漂移约 0.2–0.75 °/s（推进器不对称，真实存在） |

据此在 `sim.py` 里做了**动作语义映射**（这也是后面所有一致性的基础）：

```
u_des = u_cruise + a_T·(U_MAX − u_cruise)     # a_T=0 就是巡航，学的是"残差"
sp_fwd = interp(u_des, SPEED_TABLE)            # 反查表 + 死区补偿
d      = interp(|a_N|, YAW_CMD, YAW_DIFF)      # 偏航也查表，抹平非线性
port = −(sp_fwd + d);  stbd = −(sp_fwd − d)
```

---

## 3. v1 训练：过驱动 girona500（5 推进器）

- 环境与旧项目 `AUVTrackEnv` **逐项对齐**：17 维/帧 × 6 帧 = 102 维观测、同样的奖励、同样的终止条件；
- CleanRL SAC，300k 步，RTX 4060 上约 29 min（~172 SPS）；
- 评估（30 回合）：**RMS 1.70 m、成功率 100%**（开域随机化 1.94 m）；
- 对比：旧项目"Python 训练 → Stonefish 验证"的 line 1.34 / arc 2.78 —— **同引擎训练确实更好**。

## 4. 部署回 Stonefish + RViz

因为 ROS Jazzy 是 CPython 3.12、conda 是 3.10，节点必须用 `/usr/bin/python3`，所以策略**导出成 npz**（numpy 前向）：

- `scripts/export_npz.py`：torch checkpoint → npz（权重 + 动作映射常量 + 观测构型），自带 numpy/torch 一致性自检；
- `ros2/auv_sf_track_node.py`：订阅 odometry，组观测、跑 npz 策略、发 4 个推进器 setpoint + `/auv_sf/markers`；
- `ros2/auv_sf_track.rviz`：静态 TF `world_ned→map`，3D 里画航线/轨迹/车体箭头/偏差线/文字；
- `scripts/demo_stonefish.sh`：一条命令起 Stonefish + 节点 + RViz；
- `scripts/plot_rviz.py`：不依赖 RViz，直接把 CSV 画成论文用图（含 GIF/实时两种模式）。

实测（graphics 版 Stonefish + RViz）：line `108.9 s / RMS 1.14 m`，与仿真内评估 1.10 吻合。

---

## 5. 任务书 → v2：欠驱动 + Stonefish 直读传感器

毕业论文任务书要求"**水平面三自由度欠驱动 AUV（Surge/Sway/Yaw），两个独立控制输入：纵向推力 + 偏航力矩，不设横向推进器**"，
并且观测要带噪声/短时缺失/可信度指标。据此做了 v2 改造：

### 5.1 场景（`scenarios/girona500_underactuated.scn`，可用 `scripts/make_underactuated_scn.py` 重新生成）

| 改动 | 原因 |
|---|---|
| 删除 `ThrusterSway`（5→4 推进器） | 水平面无侧向推力 → 真正欠驱动 |
| BatteryCylinder 70.0→64.9 kg | 配平到中性浮力（实测每减 1 kg 约 −0.0088 m/s） |
| 加 z=25 m 的 `<static name="Seabed" type="plane">` | 给 DVL 一个反射面 |
| 加 `dvl`（z=0.45 m、`beam_positive_z="true"`、altitude 0.8–30 m） | 底速 + 对地高度 |
| 加 `compass`（noise heading 0.01 rad） | 航向（0.5 rad 的坑：**单位是弧度**） |
| **保留** 两个垂向推进器 | 删掉会 11° 俯仰 + 0.17 m/s 爬升，三自由度平面假设崩掉；它们是**定深 PID 的执行器**，不占策略动作维度 |

### 5.2 观测直读 Stonefish（`auv_sf_sac/nav.py`）

| 观测来源 | Stonefish 传感器 | 说明 |
|---|---|---|
| 航向 ψ | compass | 直读 |
| 速度 u/v | dvl | 直读（含底锁判据 status∈{0,2}） |
| 深度 | pressure / INS | 直读 |
| 角速度 r | imu / INS | 直读 |
| 位置修正 | **无**（Stonefish 1.6 没有 USBL/INS 之外的水声定位） | Python 侧建了三档 `position_aid`：`ins`（纯惯导，会漂）/ `usbl`（加低频白噪声，**明确标注是建模**）/ `none`（无修正） |

消融（9 回合）：`usbl` 1.87 m → `ins` 1.97 m（+5%）→ `none` 4.62 m（+147%，成功率 0）。
**结论：惯导短时可用，但没有位置修正会发散**——这正好是论文里"感知不确定性"的实证。

### 5.3 重新标定（4 推进器版）

| 项 | 实测 |
|---|---|
| setpoint → 航速 | 0.10→0.010 … 0.75→0.467、1.00→0.633 m/s |
| 差动 → 转向率 | d=0.15→0.093、0.29→0.168、0.45→0.196、0.60→0.210 rad/s（**饱和在 0.21**，掉速 46%） |
| 垂向 | heave=0 仍以 −0.086 m/s 爬升 → 深度环必须带积分 |

---

## 6. v2 训练第一次：弧段全挂 → 定位到"偏航动作空间畸形"

第一轮 300k（`ua_dr_300k`）结果：50k 3.55 m/44%，100k 2.57/67%，150k 3.24/44%，**弧段成功率 0%**。

诊断过程：

1. 轨迹 CSV 显示失败回合的 `e` 单调发散到 −10 m（**持续欠转**）；
2. 实测差动 → 转向率：`d=0.15` 就吃掉 44% 的转向权限，后 25% 的权限要 2–3 倍差动，代价是 40% 掉速；
3. 结论：**动作箱 70% 落在饱和区**，策略学不出精细转向。

三种改法与结果（都记下来了，避免以后再走）：

| 方案 | 结果 |
|---|---|
| 转向率内环 P（`d = clip(2.5·(r_des − r), ±(1−sp_fwd))`） | `a_N=1` 只到 0.145 rad/s（目标 0.24），增益不够 → 放弃 |
| 反查表再乘 `(sp_fwd/0.73)` 等比缩放 | 域随机化把推力压到 0.35 时**车转不动**，出现 `\|e\|≈9` 挂满整回合的死亡螺旋（单回合回报 −3531）→ 放弃 |
| **绝对 setpoint 反查表**（不按 sp_fwd 缩放） | ✅ 采用 |

最终 `_YAW_CMD=(0,0.25,0.50,0.75,1.0)` / `_YAW_DIFF=(0,0.09,0.17,0.27,0.55)`，
实现 `|a_N| ∝ r` 的近似线性化。实测 `a_N=0.25/0.5/0.75/1.0 → r=0.054/0.104/0.162/0.207`。

改造后 `ua3_dr_300k`：

| 快照 | 总体 | 弧 | 直线 | 正弦 | 成功率 |
|---|---|---|---|---|---|
| 50k | 4.14 | 5.70 | 1.80 | 3.34 | 44% |
| **150k** | **2.46**（复测 2.20） | **3.48** | 1.10 | 1.60 | **100%** |
| 250k | 2.92 | 4.44 | 1.13 | 2.88 | 83% |
| 300k | 2.69 | 4.32 | 1.16 | 2.15 | 83% |

→ **非单调**，交付选 step150000（后来成为 `models/ua_sf_sac_150k.npz`）。

---

## 7. 想把"更好"再推一步：1M 训练 → 反而更差

`ua8_1m`（1,000,000 步，多快照，约 75 min）：

| 快照 | 总体 | 弧 | 直线 | 成功率 |
|---|---|---|---|---|
| 300k | 3.92 | 5.27/0% | 1.90 | 44% |
| 500k | 3.75 | — | — | 44% |
| 700k | 2.89 | 3.28/60% | — | 78% |
| 1M | 3.33 | 4.30/40% | 1.90 | 67% |

**训练更久 ≠ 更好**，曲线剧烈起伏。此时导出 `models/ua_sf_sac_1m.npz` 备查，但主推仍是 150k。

---

## 8. 关键发现：策略根本不"看"横向误差

用户拿 1M 模型跑长航线，观察到三件怪事：减小初始偏移没用、加长路径偏差等比例上升、"根本不按 e 改动作"。
逐拍统计坐实了：

| 指标（274 s / 2740 步） | 值 |
|---|---|
| `corr(a1, e)` | **−0.04** |
| `|e| ∈ [2,3)` 时 `a1` 均值 | **+0.039**（几乎零舵） |
| `a1` 标准差 | 0.44（主要是抖） |
| `|e| > 2 m` 时间占比 | 49% |
| 分段漂移 | −59 → −20 → +5 → +22 → +57 mm/s（**随时间线性累积**） |

再做一个"扰动探针"（把观测里 e 的通道人为改 ±4 m）：`|Δa1| = 0.70` ——
**网络确实"接了 e 这根线"，但闭环运行中被其他通道淹没**。

归因（三条，写进论文讨论很合适）：

1. 奖励里 `w_cross=2.0`、`|e|/10`，e=2 m 只罚 0.4，而前进一步给 1.0 → **直走更划算**；
2. `γ=0.99` @10 Hz 视野只有 10 s，而收回 2 m 要 30–60 s → **看不到回报**；
3. 欠驱动转向权限只有 0.21 rad/s 且掉速 46% → 最优解退化成"保持航向 + 抖"。

**本质**：策略学到的是"**平行跟随**"（把 ψ 压在航线切线上），而不是"**收敛跟踪**"（朝航线偏一个角度）。

---

## 9. 三轮奖励/观测工程（全部真跑，全部对比过）

| 实验 | 改动 | 总体 | 弧 | 直线 | 正弦 | 150 m 直线 |
|---|---|---|---|---|---|---|
| `ua_sf_sac_150k` | 基线（`e/10`, w_cross 2） | 2.20 | 3.50 | **1.15** | 1.58 | 1.90 m |
| `model1` | 观测 `e/3` + `w_cross 8` | 2.04 | **1.72** | 2.98 | **1.35** | 5.51 m |
| `model2` | `e/3` + 势函数 `w_pot 8` | 2.06（另一 seed 1.66） | 2.09 | 1.34 | 2.92（62%） | **1.41 m** |
| `model3` | `e/3` + 势函数 `w_pot 4` | 2.13 | 1.87 | 1.37 | 3.46 | 3.83 m |

结论：

- **势函数强度是"长航程能力"的开关**：pot=8 → 150 m 1.41 m；pot=4 → 3.83 m；pot=0 → 5.51 m（阈值效应）；
- 代价是**正弦精度**（pot 让策略"用减速换精度"）；
- `w_cross=8` 走另一个极端：弧/正弦最好、直线最差；
- **没有一条配置能同时压住三类路径** —— 说明问题不在权重，而在**动作语义**（策略被迫自己当航向控制器）。

（附带结果：中间还试过 `ua4_damp`、`ua6_pot+γ=0.999`（把 Q 值搞崩，回报锁在 −1000）、`ua7_los_obs`（观测加 LOS 制导误差，反而更差 4.24/33%），均已放弃。）

---

## 10. 中间状态（截至 model3 时代，已被第 13 节取代）

当时只有 v1/v2 早期模型与三轮奖励工程的对比（model1/2/3），文件地图与复现命令见
**第 13 节"当前状态"**，那里是最新的。

## 11. 方案 D：把"打舵"交给内环，策略只学"该偏多少度"

**动机**：第 9 节三种奖励工程都没能让"横向误差 → 动作"变单调，根因是策略必须**自己实现航向环**
（还要在 0.21 rad/s 的受限权限、46% 掉速、域随机化下实现），而 10 Hz 的折扣视野只有 10 s。

**做法**：`a = [a_T, ψ_off]`，内环 PD 负责打舵，策略只给期望航向偏置：

```
ψ_des = ψ_path + ψ_off
d = Kp·wrap(ψ_des − ψ) − Kd·r                  # 固定增益航向环
sp = [−(sp_fwd+d), −(sp_fwd−d), hv, hv]
```

物理上仍是 2 个输入（共模推力 + 差模力矩），**欠驱动约束没破**；收敛律从"力矩时序"变成静态函数
`ψ_off* = −atan(e/Δ)`，好学得多。

### 11.1 两步验证（`scripts/yaw_loop_check.py`，训练前完成）

| 项目 | 结果 |
|---|---|
| 阶跃 5°/10°/20°（Kp=3, Kd=1） | 上升 1.6/1.8/2.5 s、超调 8.7/7.6/5.3%、稳态误差 −0.10° |
| 常数 `ψ_off=+10°`（直线） | e 从 +3.00 单调漂到 +5.06 m，+69 mm/s（理论 u·sin10° = 78 mm/s，吻合 88%） |
| LOS 闭环 `ψ_off=−atan(e/4)` | e 3.00 → 0.01 m，**17.8 s 单调收敛、无反向超调** |

增益扫描（Kp 2→4、Kd 0.25→1.0）：再加大只有更多超调，说明限制在推进器转子动态而非增益。

### 11.2 兼容层：新旧模型可以共存

旧/新模型唯一不兼容点是 `a_N` 的语义，观测与网络结构不变。做法是 npz 里加标签：

| 字段 | 含义 |
|---|---|
| `yaw_mode` | `torque`（旧，差动量）/ `heading`（新，期望航向偏置） |
| `kp_yaw` / `kd_yaw` | 内环增益 |
| `psi_off_max` | 动作 ±1 对应 ±0.35 rad（≈20°） |
| `sigma_obs` | 观测是否含可信度通道（第 12 节） |

`export_npz.py` 写、`NpActor`（节点 + eval）读，**默认一律 torque**，旧 npz 缺字段即走旧路径。
回归验证：`models/model2.npz` 重导出后 30 回合 **1.68/93%**（历史 1.66/90%，arc/line 完全一致）。

### 11.3 model4：只换动作语义（结果不理想）

`AUV_YAW_MODE=heading AUV_W_POT=8.0`，300k 步、~35 min、`models/model4.npz`：

| 配置 | 总体 | 弧 | 直线 | 正弦 | 150 m 直线 |
|---|---|---|---|---|---|
| model2（力矩） | **1.68 / 93%** | 1.74 | 1.19 | 2.63/67% | **1.41** |
| model4（航向） | 2.29 / 97% | 4.08/91% | **0.87** | **2.09** | 1.73 |

直线/正弦变好、**圆弧反而崩到 4.08 m**。快照还非单调（50k 2.75 → 100k 2.37 → 250k 3.09 → 300k 2.29）。

### 11.4 为什么——探针找到真原因

**(a) 策略对 e 的响应是"弱且反向"的**：扫观测里的 e 通道（±1.8 m），`a1` 只从 −0.946 变到 −0.713
（3.6 m 只改舵 0.23），方向还是正反馈。

**(b) 但任务本身极简单**——环境里直接试三条固定律：

```
a1 = −1·(e/3)  →  e −1.81 → −0.27 m，末段 |e| = 0.35 m   ✅
a1 = +1·(e/3)  →  e −1.81 → −4.87 m（发散）               ❌
a1 = 0         →  |e| 停在 1.76 m                          ⚠️
```

**(c) 病根在观测的 e**：`e_hat = e_fix + DR` 在开局就有符号翻转（t=1 s：e_hat −3.67 vs 真值 −2.26；
t=5 s：+1.38 vs −2.41），稳态残差 std 1.5 m（baseline）/3.4 m（degraded），**与信号同量级**：

| 档 | 残差 std | corr(e_hat, e_true) |
|---|---|---|
| high | 0.60 m | +0.82 |
| baseline | 1.53 m | +0.41（短窗）/+0.92（长窗） |
| degraded | 3.37 m | **−0.44**（短窗，反相关） |

→ 策略从"看不见"的信号里只能学到弱映射，这就是"过线不反打"的真正原因（不是奖励、不是动作空间）。

---

## 12. 滤波 + 可信度通道 + 课程学习（model5，当前最好）

三处改动，全部可开关、默认不影响旧模型：

1. **横向误差卡尔曼滤波**（`env.py` 的 `e_kf/p_kf/q_kf`，节点同款）：
   USBL 到来时做量测更新（`R = usbl_noise²`），两次定位之间按 DVL/罗经推算增量预测、方差按航程累积。
   残差 std **0.62 → 0.39 m**。
2. **可信度通道**（`sigma_obs`）：观测每帧加 1 维 `sqrt(P)/e_scale`，即"这个 e 有多可信"
   ——正好落地任务书要求的"观测可信度指标"。帧长 17 → 18，总观测 102 → 108。
3. **课程学习**（`cleanrl_sac.py --curriculum-at 50000 --curriculum-quality baseline`）：
   前 50k 步用 high 精度传感器、关 DR，让策略先学会"看见 e 就反打"，再切回 baseline + DR。

```bash
AUV_YAW_MODE=heading AUV_SIGMA_OBS=1 AUV_W_POT=8.0 AUV_QUALITY=high AUV_DR=0 \
PYTHON=$CONDA_PREFIX/bin/python nohup systemd-inhibit --what=sleep:idle \
  ./scripts/train.sh --exp-name model5 --total-timesteps 300000 --seed 5 \
  --curriculum-at 50000 --curriculum-quality baseline > logs/model5.txt 2>&1 &
```

### 12.1 结果（30 回合 seed 20000，全部同口径）

| 模型 | 总体 RMS | 成功率 | 弧 | 直线 | 正弦 | 150 m 直线 |
|---|---|---|---|---|---|---|
| `ua_sf_sac_150k`（v2 起点） | 2.20 | 100% | 3.50 | 1.15 | 1.58 | 1.90 |
| `model2`（奖励工程最好） | 1.68 | 93% | 1.74 | 1.19 | 2.63 | 1.41 |
| `model4`（只换动作语义） | 2.29 | 97% | 4.08 | 0.87 | 2.09 | 1.73 |
| **`model5`（+KF+可信度+课程）** | **0.64** | **100%** | **0.72** | **0.51** | **0.76** | **0.64** |

- 相对 model2：总体 **−62%**，150 m 直线 **−55%**；
- 已经**追平甚至略优于现场调参的经典 LOS+PD 基线**（0.58 m，但那个用了真值 e 和人工调参）；
- 训练中途 50k 就已达 1.03 m，说明"看见信号 + 会打舵"之后就没什么可学的了。

---

## 13. 当前状态（文件与数字）

### 模型（`models/`）

| 文件 | 说明 |
|---|---|
| **`model5.npz`** | **当前主推**：航向语义 + KF + 可信度 + 课程，0.64 m / 100% |
| `model2.npz` | 力矩语义 + pot 8：1.68 m，正弦偏弱 |
| `model4.npz` | 航向语义（无 KF/课程）：2.29 m，圆弧差 |
| `ua_sf_sac_150k.npz` | v2 起点（2.20 m），评估时需 `--e-scale 10` |
| `model1/model3`、`ua_sf_sac_1m/700k`、`sf_sac_dr_300k` | 历史版本 |

### 代码地图

```
cpp/sf_gym.cpp        绑定层（HeadlessManager / HeadlessApp / StonefishSim / graveyard）
auv_sf_sac/sim.py     StonefishAUV：动作→推进器映射（command / command_heading）、深度 PID、传感器读取
auv_sf_sac/nav.py     StonefishNav：传感器直读 + 可靠性层（丢包/噪声/中断/位置辅助三档）
auv_sf_sac/env.py     AUVSFTrackEnv：观测(102 或 108)/奖励/终止/DR/KF/动作语义分派
auv_sf_sac/paths.py + guidance.py   三种航线 + LOS 制导
scripts/              build / calibrate / sanity / bench / eval / export_npz / plot_rviz / yaw_loop_check / demo_stonefish
ros2/                 部署节点 + RViz 配置
docs/                 DESIGN（设计）/ RESULTS（结果）/ DEPLOY_RVIZ（部署）/ HISTORY（本文）
```

### 复现命令

```bash
./scripts/build.sh                                   # 编译绑定层
python -m auv_sf_sac.register                        # 三个环境自检
python scripts/yaw_loop_check.py                     # 内环标定（不训练）
# 主推模型：航向语义 + 可信度观测 + 课程
AUV_YAW_MODE=heading AUV_SIGMA_OBS=1 AUV_W_POT=8.0 AUV_QUALITY=high AUV_DR=0 \
  ./scripts/train.sh --exp-name model5 --total-timesteps 300000 --seed 5 \
  --curriculum-at 50000 --curriculum-quality baseline
python scripts/eval.py --model models/model5.npz --episodes 30
POL=models/model5.npz ./scripts/demo_stonefish.sh    # Stonefish + RViz 演示（含 150 m 长线）
```

---

## 14. 经验与坑（血泪版）

1. **`pkill -f <模式>` 会匹配到自己所在的 bash 命令行**，把自己 SIGTERM 掉，连带的补丁也写不进去 → 用 `kill <pid>` 或 `pkill -x`。
2. `ros2 topic list` 走 daemon 时可能只剩 `/rosout`（daemon 被 SIGKILL 搞坏）→ 用 `--no-daemon`。
3. 图形版 Stonefish 的 3D 窗口被其他窗口盖住时 **GL swap 阻塞、物理步停摆**（车不动但 DDS 还在发旧数据）→ demo 默认 `GUI=0`（nogpu）+ 节点加了"多久没 odometry"看门狗。
4. DVL 的 `beam_positive_z="false"` 波束朝上，打不到海底 → `status=3`、`alt=30`；罗经噪声单位是**弧度**不是度。
5. 场景里**只有静态体（Seabed）才能被 DVL 打到**，且波束不能先撞到自己船体（抬高安装点 + blanking）。
6. 训练脚本要用 **conda 的 python**（系统 python 没有 gymnasium）：`python -m auv_sf_sac.cleanrl_sac`，`scripts/train.sh` 里的 `PYTHON` 变量指向那个解释器。
7. `tyro` 的整数参数不能写 `1e6`，要写 `1000000`。
8. 导出/评估 npz 时**必须带对 `e_scale`**（旧模型 e/10、新模型 e/3），否则等于给网络喂错尺度的输入（`eval.py --e-scale`）。
