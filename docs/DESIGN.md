# 设计说明

这份文档记录 `auv-sf-sac` 的关键设计决策、实测数据和踩过的坑。想改物理参数或换机器人时先读这里。

## 1. 目标与取舍

**目标**：训练环境和验证环境必须是**同一个**物理引擎，且训练要快到能用。

旧项目 `auv-sim-sac` 的做法是自己写一套 3 自由度运动学 + 简化水动力，训练完再丢进
Stonefish 验证。结果 policy 在 Python 环境里横向 RMS 1.4 m，在 Stonefish 里 1.3–4.1 m
且方差极大——差距全部来自模型差异（推进器死区、掉速、负浮力、横漂、转子滞后）。

Stonefish 本身完全够用，唯一问题是官方 `SimulationApp` 按**墙钟**推进：
`AdvanceSimulation()` 算出这一步该走多少物理时间，然后 `SimulationClockSleep()` 睡掉
余量。所以 ROS 仿真永远 1:1。

三条取舍：

| 取舍 | 选择 | 代价 |
|---|---|---|
| 速度 vs 保真 | 直接调 `SimulationManager::StepSimulation(dt)`，完全不等墙钟 | 不能和外部 ROS 节点同步（本来也不需要） |
| 无头 vs 渲染 | `ConsoleSimulationApp`（`HasGraphics()==false`） | 没有可视化；要看就另外用 `stonefish_simulator` 跑真场景 |
| 自己写绑定 vs 等官方 | 手写 416 行 pybind11 | 只暴露训练需要的 13 个方法，不是完整封装 |

## 2. 绑定层（`cpp/sf_gym.cpp`）

### 2.1 三个类

```
HeadlessManager : SimulationManager
    BuildScenario()            → ScenarioParser::Parse(scn)
    SimulationClockSleep(us)   → 空实现（关键：不睡）

HeadlessApp : ConsoleSimulationApp
    void build()               → Init()   （Init 在基类是 protected）
    console_ 替换成 non-stdout → 关掉 Stonefish 的 INFO 刷屏

StonefishSim                  → 对 Python 暴露的唯一入口
```

### 2.2 生命周期

```
new StonefishSim(scn, robot, fps, verbose)
  ├─ new HeadlessApp(...)                  // SimulationApp 构造：注册全局 handle
  ├─ app_->build()                        // ConsoleSimulationApp::Init
  │     └─ InitializeSimulation → simManager_->RestartScenario()
  │            └─ DestroyScenario + InitializeSolver + InitializeScenario + BuildScenario
  │                   └─ ScenarioParser::Parse(scn) → 建 world、机器人、推进器、传感器
  ├─ mgr_->GetRobot("girona500")
  ├─ cacheThrusters() / cacheSensors()     // 名字缓存，避免每步字符串查找
  └─ mgr_->StartSimulation()               // 时间归零、SolveICProblem、传感器 Reset
```

之后每次 `step()`/`advance(n)` 只做两件事：

```cpp
mgr_->StepSimulation(dt_);              // Bullet 一步，内部会 Update 所有传感器
mgr_->SimulationStepCompleted(dt_);     // 只有这个回调是给 ROS 发布用的，这里每 n 步调一次
```

### 2.3 暴露的 API

| 方法 | 底层 |
|---|---|
| `reset(x, y, depth, yaw)` | `Quaternion(Z,yaw)` + `Transform` → `Robot::Respawn()`；推进器清零；所有 `Sensor::Reset()` |
| `step(setpoints)` / `advance(n)` | 设 4 个 `Thruster::SetSetpoint`，然后循环 `StepSimulation(dt)` |
| `state()` | `Robot::GetTransform()` + `GetLinearVelocity/AngularVelocity` → 13 doubles `[pos3, quat4(wxyz), linvel3, angvel3]` |
| `link_state(name)` | 同上，对任意 link |
| `sensor_sample(name)` | `dynamic_cast<ScalarSensor*>` → `GetLastSample().GetData()` |
| `thruster_name(i)` / `sensor_name(i)` / `num_*()` / `link_name(i)` | 枚举器 |
| `time()` / `dt()` / `fps()` / `steps()` / `set_current(names)` | 状态与调试 |

`Respawn()` 是"便宜复位"：`SetBaseTransform` + 速度和角速度清零 + 关节推到限位 +
`forwardKinematics` + 更新碰撞体世界变换，不重建 world，一次 0.6 ms。

### 2.4 编译必须对齐的两个宏

`libStonefish.so` 编译时用了 `-DBT_USE_DOUBLE_PRECISION -DBT_EULER_DEFAULT_ZYX`，
`Scalar` 因此是 `double`。绑定必须加同样的宏：否则 `Scalar=float`，符号名对不上
（`StepSimulation(double)` vs `StepSimulation(float)`）——运气好链接失败，运气不好
链接到别的重载然后在回调里按错的 ABI 解释栈。

## 3. 坐标与单位约定（实测确认）

- **世界系：z 向下（NED），水面 z = 0，深度 = +z。** 加速度计静止读 `[0, 0, -9.81]`。
  原场景里的 `world_transform xyz="0 0 -5"` 是"水面以上 5 m"，训练场景把初始位姿交给
  `reset()` 决定（默认 z=20 m）。
- 姿态绕 z 轴为航向（yaw），`quat = (w,x,y,z)`。
- 推进器 setpoint 归一化到 `±1`，**负值 = 前进**（`specs` 里 `inverted_setpoint="true"`）。
- `heave` 正值 = 上浮（vz 为负）。

> 坑：车体在 `z<0`（空气）里时推进器**完全不出力**。`Thruster::Update` 只在
> `ocean->IsInsideFluid(thrusterPoint)` 为真时才产生推力，否则 `thrust_=0`。所有动力学
> 测试必须从水下开始，否则会得到"满推不动的神秘结果"（实际上是 1.714 m/s² 自由下坠）。

## 4. 场景（欠驱动版）

`scenarios/girona500_underactuated.scn` 由 `girona500_train.scn`（= stonefish_ros2 的
`girona500auv_ros.scn` 去掉 ROS 标签）改造而来，`scripts/make_underactuated_scn.py`
可以一键重新生成，改了什么一目了然：

1. **删掉横向推进器 `ThrusterSway`**。水平面从此没有直接侧向力，只剩"纵向合力 + 差动
   偏航力矩"两个独立输入 —— 3 自由度 / 2 输入 = **欠驱动**，正是任务书要求的对象。
2. **配平到近中性浮力**：电池舱 70.0 → 64.9 kg，总质量 149.303 → 144.203 kg。
   实测自由漂 `vz ≈ 0`（原版是 −0.07 m/s 的负浮力，每波都要靠垂向推力顶着）。
3. **补海底平面**：`<static name="Seabed" type="plane" z=25 m>`，给 DVL 一个真实回波面。
4. **补两个真传感器**：4 波束 DVL（30° 锥角、10 Hz、速度噪声 0.01 m/s、blanking 0.8 m，
   装在龙骨下方 z = +0.45 m，`beam_positive_z="true"` 朝下）和罗经（20 Hz、噪声
   0.01 rad ≈ 0.57°）。
5. **保留垂向两个推进器**，但它们不参与策略动作，只由内部定深 PID 驱动。为什么不能连它们
   一起删：实测只留两个纵向推进器时，巡航俯仰约 11°，车会以 0.17 m/s 持续爬升
   （20 s 内 20 → 16.6 m），三自由度平面假设直接失效。

留着的物理：车体 144.2 kg、排水体积 147 dm³、桨径 0.18 m、`mechanical_pi` 转子动力学
（kp=1.0 ki=0.5 ilimit=2.0）、`fluid_dynamics` 推力系数 0.48。

训练场景里**没有**海流，也没有把传感器噪声写死在场景里 —— 见下一节。

## 5. 动作映射（`sim.py`）

策略输出 `a = [a_T, a_N] ∈ [-1,1]²`，落到 4 个推进器：

```
a_T ≥ 0:  u_des = u_cruise + a_T·(U_MAX − u_cruise)        # 0.45 → 0.633 m/s
a_T < 0:  u_des = u_cruise·(1 + a_T)                       # 0.45 → 0
u_des   *= thrust_scale                                    # 域随机化：桨垢/电压降
sp_fwd   = interp(u_des, SPEED_TABLE)                      # 反查 setpoint（补偿死区）
d        = yaw_curve(|a_N·yaw_scale|)                      # 标定反查表（绝对值，见下）
port     = −(sp_fwd + d),  stbd = −(sp_fwd − d)            # 负 = 前进；差动 = 偏航
heave    = 1.5·(depth − z) + 2.0·vz + 0.4·∫(depth − z)     # 定深 PID（不是策略维度）
            → 过死区 0.22 → [Bow, Stern]
```

**为什么 2 个输入**：水平面欠驱动的定义就是"没有横向推进器"——横向速度 `v` 只能由
转向时的耦合产生（实测满差动时 `v ≈ −0.16 m/s`）。深度由辅助环维持，不占动作维度，
这样策略面对的输入约束与任务书一致，也便于和传统控制器对比。

**为什么偏航也要查表**：差动推力 → 转向率是强非线性的。实测（`sp_fwd = 0.73`，巡航）：

| 差动量 d | 0.15 | 0.29 | 0.45 | 0.60 |
|---|---|---|---|---|
| r [rad/s] | 0.093 | 0.168 | 0.196 | 0.210 |
| u [m/s] | 0.368 | 0.320 | 0.276 | 0.254 |

也就是"d 走到 0.15 就已经拿到 44% 的转向率，最后 25% 要 2–3 倍差动，还要掉速 40%"。
如果直接把 `a_N` 当差动量用，2 维动作箱里有 70% 的行程是"饱和区"，策略在弧线航段上
要么不转、要么猛转，学不出精细的转向 —— 第一版（`--exp-name ua_dr_300k`）在 arc 上
RMS 4 m / 成功率 0 就是这么来的。所以 `sim._YAW_DIFF/_YAW_CMD` 存了实测反查表，
把动作空间抹平成 `|a_N| ∝ r`（实测 a_N = 0.25/0.5/0.75/1.0 → r = 0.054/0.104/0.162/0.207，
近似线性），`R_MAX = 0.21` 就是满指令下的转向率。

反查表给的是**绝对 setpoint**，不能按 `sp_fwd` 等比缩放：域随机化把推力权限压到 0.3 时
`sp_fwd` 只有 0.2，再乘个比例差动量就只剩 0.15，车几乎转不动、直接失控退化成"漂到
|e|≈9 m 一直挂着"。实测 `thrust_scale=0.35` 时满偏航指令仍有 r = 0.197 rad/s（"一侧停桨"
的原地转向）。

**为什么必须补偿死区**：setpoint 0.15 只换来 0.025 m/s，到 0.45 才 0.234 m/s。不补偿的话
策略前 40% 的动作行程是"空挡"，采样效率极低。

### 5.1 观测量从哪来（`nav.py`）

这是本项目与 `auv-sim-sac` 最本质的区别：**传感器不是 Python 里造出来的，是从 Stonefish
读出来的**。

| 观测量 | 来源 | 说明 |
|---|---|---|
| 航向 `psi` | `compass` 通道 0 | Stonefish 罗经直接给 NED 航向 |
| 偏航率 `r` | `imu_filter` 通道 5 | |
| 纵向/横向速度 `u, v` | `dvl` 通道 0/1 | **4 束射线真的打到海底平面**，`altitude` 是回波距离 |
| DVL 有效性 | `dvl` 通道 7 + altitude | status ∈ {0,2} 且 0.8 ≤ alt ≤ 30 m |
| 深度 `depth` | `ins` 通道 2（压力修正） | 退化路径：`pressure / (ρg)` |
| 位置 `N, E` | `ins` 通道 0/1 | **惯导积分**（DVL + 压力 + GPS 修正），会漂 |
| 位置修正 | `aid="usbl"` 时低频加噪 | Stonefish 1.6 没有 USBL，见下 |

Stonefish 1.6 的传感器清单里没有 USBL / 声学定位，也**不能在 .scn 里声明 INS**，所以
惯导是在 `cpp/sf_gym.cpp` 里用 `mgr_->AddSensor(std::make_unique<sf::INS>(...))` 装的
（`install_ins()`，连接场景里的 dvl/pressure/gps）。位置修正有三种模式：

* `aid="ins"`：直接用惯导解算的位置（有真实漂移，最接近工程实际）；
* `aid="usbl"`（默认）：在惯导位置上叠加 `usbl_noise` 并按 `usbl_rate` 低频输出，
  等效于外部 USBL 修正 —— **这是对"不存在的那颗传感器"的建模**，不是 Stonefish 给的；
* `aid="none"`：不做位置修正，只靠 DVL + 罗经航位推算。

Python 侧（`nav.py`）只做三件事：**丢包**（`dvl_dropout`，以及底锁失效时自动无效）、
**额外噪声**（质量档位 degraded/severe 才加）、**定位中断**（`usbl_blackout`），并输出
可信度指标（DVL 有效性、距上次定位时间、离底高度）供策略使用。

## 6. 标定数据（`scripts/calibrate.py` 可复现，欠驱动版）

z = 20 m，fps = 100，跑 20 s 取后半段平均。

**A. 原始 setpoint → 稳态航速**（`SPEED_TABLE` 的来源）

| setpoint | 0.00 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.45 | 0.60 | 0.75 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u [m/s] | 0.001 | 0.010 | 0.025 | 0.048 | 0.077 | 0.117 | 0.154 | 0.234 | 0.360 | 0.467 | 0.633 |

**B. 动作层**（经过反查表）：`a_T = −1/0/0.5/1` → `u = 0.001/0.457/0.553/0.640 m/s`。

**C. 差动偏航**（巡航 setpoint 0.78，基线 u ≈ 0.47）

| d | 0.00 | 0.10 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|---|
| r [rad/s] | −0.004 | +0.063 | +0.147 | +0.196 | +0.213 | +0.231 |
| u [m/s] | 0.489 | 0.428 | 0.356 | 0.275 | 0.253 | 0.227 |
| v [m/s] | +0.010 | −0.091 | −0.159 | −0.164 | −0.166 | −0.162 |

满差动 `r_max ≈ 0.23 rad/s`，同时**掉速到 46%** 并产生 −0.16 m/s 的侧滑 —— 这些都是旧
Python 模型里没有、但真实存在的耦合（`env._authority_cap` 用 0.23 这个实测值）。

**D. 垂向**：heave `+1/+0.5/+0.25/0/−0.5/−1` → `vz = −0.510/−0.244/−0.129/−0.086/+0.111/+0.449 m/s`，
死区约 0.22（`_HEAVE_DEADBAND`）。注意 heave = 0 时仍有 −0.086 m/s 的爬升，所以定深环
必须带积分项（`depth_ki = 0.4`），否则会有 0.1–0.2 m 的静差。

**E. 无指令漂移**：巡航 60 s，`v = +0.005 m/s`、`r = −0.004 rad/s`（−0.21 °/s）。
推进器不一致带来的真实漂移，旧项目用 `sway_bias` 手工伪造过。

**F. 深度 PID**：指令 20 → 15 m，20 s 内收敛到 15.03 m；巡航 / 满推下 40 s 内稳到
20.00 m（带积分），误差带 ±0.05 m。

### 6.2 为什么加势函数塑形 `w_pot`

10 Hz 控制、`γ=0.99` → 有效视野只有 10 s；而"从偏 2 m 收回航线"要几十秒。
靠 `-w_cross·|e|` 这种持续负分，策略学到的是"慢慢回、不着急回"（实测：过线后航向只偏
2~5°，以 0.02 m/s 的速度往回挪），而不是"现在就该打舵"。

加了望远镜和的塑形项：

```
r += w_pot * (|e_prev| - |e_now|)
```

整回合净额 = `w_pot·(|e_0| - |e_T|)`，**有界**、不会诱导"为了拿奖励去绕圈"；
但它把长视野收益变成即时收益，与 γ 无关。实测 `w_pot=3.0, γ=0.999` 下 60k 步就把
arc RMS 从 5.70（默认档 50k）压到 1.80。

## 7. 性能

| 项目 | 数值 |
|---|---|
| 建环境（含 parse + 建 world） | ~199 ms |
| `reset()` | 0.6 ms |
| 纯物理步（`advance`） | 103.8 µs → 9636 步/s ≈ **96× 实时** |
| 完整 `env.step()`（10 物理步 + 观测/奖励） | 1.18 ms → 849 步/s ≈ **85× 实时** |
| 1 s 仿真成本 | 纯物理 10.4 ms；含 Python 侧 118 ms |
| SAC 端到端 | ~440–580 SPS（GPU）；300k 步 10–25 min |

瓶颈分析：

- 去掉**所有传感器**：112 µs/步，几乎没变 → 瓶颈不是传感器，是 Bullet 多体 + 浮力体积
  查询 + 推进器转子/流体动力学 + DVL 的 4 束射线（加了真传感器后比原来慢 20%）。
- 降到 50 Hz（dt=0.02）：207 µs/步，**更慢**，且动力学明显失真（满推 20 s 只走 7.05 m）。
  Bullet 的接触/浮力对步长敏感，100 Hz 是这套场景的甜点。
- Python 侧每控制步 1.18 ms 里有 ~1.04 ms 是物理（10 × 103.8 µs），剩下 0.14 ms 是
  观测/传感器调度/奖励计算——已经很薄了。

## 8. 事故复盘：段错误与单例

**现象**：同一进程建两个 env，关掉第二个之后，第一个再 `reset()` 直接 SIGSEGV。

**栈**：`sf::SimulationApp::GetSimulationManager()` ← `sf::Sample::Sample()` ←
`sf::Odometry::InternalUpdate()` ← `StonefishSim::reset()`。

**根因**：`SimulationApp::handle` 是 **private static** 指针。构造时 `handle = this`，
析构时 `if (handle == this) handle = nullptr`。而传感器打时间戳走
`SimulationApp::GetApp()->GetSimulationManager()->GetSimulationTime()`。
于是"后建的 app 析构"会把 handle 置空，第一个 app 还活着但拿不到 manager → 空指针解引用。
Stonefish 没有提供重新认领 handle 的公开 API。

**触发条件**：`gymnasium.utils.env_checker.check_env()` 结尾会 `env.spec.make()` 再造一个
再看一眼然后 close —— 所以**只要跑 check_env 就必崩**，第一次跑自检就撞上了。

**对策**：

```cpp
inline std::vector<std::unique_ptr<HeadlessApp>>& graveyard() {
    static std::vector<std::unique_ptr<HeadlessApp>> g;
    return g;
}
// ~StonefishSim: 不析构 app，搬进 graveyard
```

退休的世界留在进程里（几十 MB 泄漏，只发生在 check_env / 反复建 env 的场景），
保证 handle 永远指向一个活着的 app。

**由此得到的硬约束**：一个进程 = 一个 Stonefish 世界。`cleanrl_sac.py` 里加了
`assert args.num_envs == 1`，要并行只能开子进程。

## 9. 与 `auv-sim-sac` 的逐项对照

保持一致（这样才能直接比数字）：

| 项 | 说明 |
|---|---|
| 观测 17 维 × 6 帧 | 逐维定义、归一化常量相同 |
| 动作 2 维 `[推力, 偏航]` | 语义相同（巡航速度 → 满速的插值） |
| 奖励 | 前进封顶 − 横偏 − 航向 − 超速 − 动作平滑；可选势函数塑形 `w_pot`（见 6.2） |
| 终止/截断 | `|e|>10 → −50`、`s≥L−2 → +100`、200 s 截断 |
| 航线 | line / arc / sine，60 m，随机采样 |
| 传感器噪声 | `quality.py` 四档（high/baseline/degraded/severe），`sensors.py` 同一套模型 |
| 域随机化 | 推力/转向权限区间相同（旧项目直接改模型参数，这里改动作映射） |

刻意不同：

| 项 | 旧 | 新 |
|---|---|---|
| 物理 | 3 自由度 Python 积分器 + 手工横漂/负浮力 | Stonefish 多体 + 浮力 + 转子动力学 |
| 深度 | 常量 | 内部 PD 真的定深在 20 m |
| 横漂 | `sway_bias` 手工加 | 推进器不对称天然产生（−0.12 m/s @ 满差动） |

## 10. 后续可以做的

1. **并行采样**：`SubprocVecEnv` + 多进程，每个进程一个世界。理论上线性加速到 CPU 核数
   （物理是 CPU-bound，SAC 反向传播在 GPU 上不冲突）。
2. **海流**：`Ocean::EnableVelocityFields()` + `sf::OceanCurrent`，比在观测里加噪声真实。
3. **更丰富的欠驱动控制**：现在只有纵向合力 + 差动偏航两个输入；可以再加"艉舵角"这类
   真正的欠驱动输入，考察策略对非完整约束的处理。
4. **换机器人**：改 `scenarios/*.scn` + 重跑 `calibrate.py` 更新 `SPEED_TABLE`/`U_MAX`/
   `r_max`，其余代码不动（`reset()` 里的机器人名可配）。
5. **视觉/声呐**：Stonefish 有 sonar/camera 传感器，瓶颈会从物理变成渲染——那时候就得
   回到 GPU 路径了。
