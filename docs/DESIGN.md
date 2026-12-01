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
| `step(setpoints)` / `advance(n)` | 设 5 个 `Thruster::SetSetpoint`，然后循环 `StepSimulation(dt)` |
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

## 4. 场景

`scenarios/girona500_train.scn` = `stonefish_ros2/scenarios/girona500auv_ros.scn`
删掉所有 `<ros_publisher>` / `<ros_subscriber>` / `<ros_base_link_transform>` 标签
（307 → 299 行）。普通 `ScenarioParser` 不认识这些标签。

保留的东西（都是要用的物理）：Girona500 车体（149.303 kg，惯量 95.4/127.4/134.9，
排水体积 147 dm³）、5 个推进器（`ThrusterSurgePort/Starboard`、`ThrusterHeaveBow/Stern`、
`ThrusterSway`，桨径 0.18 m，`mechanical_pi` 转子动力学 kp=1.0 ki=0.5 ilimit=2.0，
`fluid_dynamics` 推力系数 0.48）、传感器 dynamics/pressure/acc/imu_filter/gps。

训练时**没有**加海流、没有加传感器真实的方位依赖缺陷（那部分靠 `sensors.py` 的噪声模型
在观测侧模拟）。

## 5. 动作映射（`sim.py`）

策略输出 `a = [a_T, a_N] ∈ [-1,1]²`，映射到 5 个推进器：

```
a_T ≥ 0:  u_des = u_cruise + a_T·(U_MAX − u_cruise)       # 0.45 → 0.68 m/s
a_T < 0:  u_des = u_cruise·(1 + a_T)                       # 0.45 → 0
u_des   *= thrust_scale                                    # 域随机化
sp_fwd   = interp(u_des, SPEED_TABLE)                      # 反查 setpoint（补偿死区）
d        = a_N · 1.0 · yaw_scale
port     = −(sp_fwd + d),  stbd = −(sp_fwd − d)            # 负 = 前进；差动 = 偏航
heave    = depth PD: 0.55·(depth − z) + 1.20·vz   →  过死区  →  [Bow, Stern]
sway     = 0                                               # 第 5 个推进器不用
```

死区为什么必须补偿：setpoint 0.15 只换来 0.015 m/s，0.25 才 0.036 m/s。不补偿的话
策略在低速段基本没有分辨率，前 30% 的动作行程是"空挡"。

深度为什么用内部 PD：把 4 维动作（含深度）压成 2 维，和旧项目可比；而且定深是"活下来"
的前提，不该让 RL 去学。

## 6. 标定数据（`scripts/calibrate.py` 可复现）

z = 20 m，fps = 100，跑 20 s 取后半段平均。

**A. 原始 setpoint → 稳态航速**（`SPEED_TABLE` 的来源）

| setpoint | 0.00 | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.45 | 0.60 | 0.75 | 1.00 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| u [m/s] | 0.003 | 0.008 | 0.015 | 0.024 | 0.036 | 0.052 | 0.070 | 0.124 | 0.245 | 0.433 | 0.663 |

**B. 动作层**（经过反查表）：`a_T = −1/0/0.5/1` → `u = −0.001/0.464/0.550/0.628 m/s`。

**C. 差动偏航**（巡航 setpoint 0.78，基线 u = 0.470）

| d | 0.00 | 0.10 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|---|
| r [rad/s] | +0.003 | +0.069 | +0.153 | +0.198 | +0.216 | +0.232 |
| u [m/s] | 0.470 | 0.405 | 0.338 | 0.244 | 0.220 | 0.197 |
| v [m/s] | −0.004 | −0.091 | −0.150 | −0.133 | −0.128 | −0.121 |

满差动 `r_max ≈ 0.23 rad/s`，同时**掉速到 42%** 并产生 −0.12 m/s 的侧滑——这些都是旧
Python 模型里没有、但真实存在的耦合。

**D. 垂向**：heave `+1/+0.5/+0.25/0/−0.5/−1` → `vz = −0.455/−0.127/+0.012/+0.067/+0.231/+0.505 m/s`，
死区约 0.22（`_HEAVE_DEADBAND`）。

**E. 无指令漂移**：巡航 60 s，`v = +0.011 m/s`、`r = −0.028 rad/s`（−1.63 °/s）。
推进器不一致带来的真实漂移，旧项目用 `sway_bias` 手工伪造过。

**F. 深度 PD**：指令 20 → 15 m，20 s 内收敛到 15.03 m，无超调振荡；巡航与满推都能把
20 m 稳在 ±0.01 m。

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
  查询 + 5 个推进器的转子/流体动力学。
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
| 奖励 | 前进封顶 − 横偏 − 航向 − 超速 − 动作平滑，权重相同 |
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
3. **更多动作维度**：现在第 5 个推进器（Sway）没用；加进来可以学侧向保持。
4. **换机器人**：改 `scenarios/*.scn` + 重跑 `calibrate.py` 更新 `SPEED_TABLE`/`U_MAX`/
   `r_max`，其余代码不动（`reset()` 里的机器人名可配）。
5. **视觉/声呐**：Stonefish 有 sonar/camera 传感器，瓶颈会从物理变成渲染——那时候就得
   回到 GPU 路径了。
