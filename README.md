# auv-sf-sac — 直接用 Stonefish 当物理引擎训练 AUV 航迹跟踪策略

把 Stonefish（Girona500 的水动力/推进器/传感器模型）通过 **pybind11 编译成无头、无渲染、
不等实时时钟** 的 C++ 扩展，外面套一层和 `auv-sim-sac` 完全同构的 Gymnasium 环境，
用 CleanRL 的 SAC 训练。

一句话对比：

| | auv-sim-sac（旧） | auv-sf-sac（本仓库） |
|---|---|---|
| 训练用物理 | 自己写的 3 自由度 Python 运动学/动力学 | Stonefish 多体 + 浮力 + 5 推进器 + 转子动力学 |
| 验证用物理 | Stonefish（sim2sim 有差距） | 同一套 Stonefish（**差距归零**） |
| 实时性 | 纯 Python，快 | **~96× 实时**（103.8 µs / 100 Hz 物理步） |
| 渲染 | 无 | 无（`ConsoleSimulationApp`，训练期不需要 RViz/3D） |
| 观测/奖励/航线/传感器/DR | — | **与旧项目逐项相同**，只换物理 |

训练环境的观测是 17 维 × 6 帧 = 102 维，动作 2 维（推力、偏航），控制 10 Hz、物理 100 Hz。

## 结果速览

| 指标 | 数值 | 出处 |
|---|---|---|
| 纯物理吞吐 | 103.8 µs / 物理步 ≈ **96× 实时**（9636 步/s） | `scripts/bench.py` |
| 完整 env.step() | 1.18 ms / 控制步 ≈ **85× 实时**（849 控制步/s） | `scripts/bench.py` |
| 1 秒仿真耗时 | 纯物理 10.4 ms，含观测/奖励 118 ms | `scripts/bench.py` |
| LOS+PD 经典基线（真值状态） | 横向 RMS **0.54 m**，成功率 100% | `scripts/sanity.py` |
| SAC 训练速度 | ~170 SPS（含反向传播，RTX 4060 Laptop） | `docs/RESULTS.md` |
| 300k 步耗时 | 约 29 min | 同上 |
| 训练后策略 | 横向 RMS **1.70 m**，成功率 100%（line 1.24 / arc 2.03 / sine 1.95） | `docs/RESULTS.md` |
| 满推稳态航速 | 0.663 m/s（setpoint 1.0） | `scripts/calibrate.py` |
| 满差动转向率 | 0.232 rad/s @ 巡航（掉速到 42%） | `scripts/calibrate.py` |

`0.54 m` 这个数字很重要（注意：sanity.py 给经典控制器的是**真值状态**，是上限参考；RL 策略只能看带噪声、USBL 稀疏的观测，两者不是同一难度）：旧项目里同一套 LOS+PD 在**纯 Python 环境**里是 0.45–0.57 m，
而用 Python 环境训练出的策略搬到 Stonefish 里是 1.3–4.1 m。也就是说石鱼里经典控制器
能到 0.54 m，说明环境本身的物理尺度是可信的，剩下那 1.3–4.1 m 全是 **sim2sim 差距**——
这正是本项目要消掉的东西。

![训练后的 6 个回合轨迹（蓝=参考航线，彩=实走）](docs/track.png)

## 架构

```
scenarios/girona500_train.scn          （由 stonefish_ros2 的 ROS 场景删掉 <ros_*> 标签得到）
        │  ScenarioParser
        ▼
libStonefish.so  ── Bullet 3.26 多体 + 浮力 + 推进器 ──►  C++ 扩展 _sf_gym（无渲染，直接 StepSimulation(dt)）
        ▲                                                      │  StonefishSim
        │                                                      ▼
   5 个推进器 setpoint                          auv_sf_sac/sim.py     动作映射 + 深度 PD + 反查表
        ▲                                                      ▼
        │                                        auv_sf_sac/env.py    Gymnasium：102 维观测 / 2 维动作
        │                                                      ▼
   策略动作 ────────────────────────────────  auv_sf_sac/cleanrl_sac.py  （CleanRL SAC）
```

关键点：**训练时不存在"实时时钟"**。Stonefish 官方的 `SimulationApp` 用
`AdvanceSimulation()` 按墙钟推进（所以 ROS 仿真必须 1:1），本绑定直接每步调
`SimulationManager::StepSimulation(dt)`，把物理和墙钟解耦。

## 快速开始

### 0. 依赖

- Stonefish 1.6.0，且**已编译**（`$STONEFISH_DIR/build/libStonefish.so`）
- g++ 13 / cmake、系统自带 `libpython3.10-dev` 头文件、`pybind11`（`/usr/include/pybind11` 或 `pip install pybind11`）
- Python 环境：`numpy<2`、`gymnasium==0.29.1`、`torch>=2.4`、`tyro`、`tensorboard`

```bash
pip install -r requirements.txt
```

### 1. 编译 C++ 绑定

```bash
./scripts/build.sh                                   # 默认找 ~/stonefish
STONEFISH_DIR=/opt/stonefish ./scripts/build.sh      # 自定义路径
```

产物是 `auv_sf_sac/_sf_gym.cpython-310-x86_64-linux-gnu.so`（约 290 KB）。
脚本会按需自动加 `-DBT_USE_DOUBLE_PRECISION -DBT_EULER_DEFAULT_ZYX`——**这两个宏必须和
libStonefish.so 一致**，否则 `Scalar` 在两边一个是 double 一个是 float，链接不报错但运行时崩。

### 2. 自检

```bash
python -m auv_sf_sac.register      # 三个环境过 gymnasium check_env
python scripts/calibrate.py        # 打印速度/转向/升沉标定表
python scripts/sanity.py           # LOS+PD 基线（应得到 RMS ≈ 0.54 m、成功率 100%）
python scripts/bench.py            # 吞吐基准（应得到 ~96× 实时）
```

### 3. 训练

```bash
python -m auv_sf_sac.cleanrl_sac \
    --exp-name sf_sac_dr_300k --total-timesteps 300000
#   布尔开关用 --no-cuda / --no-track

tensorboard --logdir runs
```

权重保存在 `runs/<run_name>/<exp_name>.cleanrl_model`，每 50k 步另有快照。

### 4. 评估

```bash
python scripts/eval.py --model runs/<run>/sf_sac_dr_300k.cleanrl_model \
    --episodes 9 --svg eval.svg
python scripts/eval.py --model ... --dr        # 开域随机化再考一遍泛化

# 想要图（训练环境没有 matplotlib，所以自带一个纯标准库 PNG 画图器）
python scripts/eval.py --model ... --episodes 6 --traj traj.csv
python scripts/plot_track.py traj.csv --out track.png
```

`eval.py` 输出每类航线的 RMS/MAE/成功率/平均回报，可写 CSV 和一张轨迹 SVG（不依赖
matplotlib——训练环境一般不装它）。

### 5. 在 Stonefish 里跑 + RViz 看 3D

训练走无头 pybind11 通道，展示走官方 `stonefish_ros2` 节点——同一套物理参数，纯部署。

```bash
# A. 导出策略（conda 里跑，节点侧不需要 torch）
python scripts/export_npz.py --model runs/<run>/sf_sac_dr_300k.cleanrl_model \
    --out models/sf_sac_dr_300k.npz

# B. 一条命令：Stonefish(GUI) + 策略节点 + RViz
./scripts/demo_stonefish.sh

# 想分开起就照 docs/DEPLOY_RVIZ.md 的三步走
```

![RViz 闭环跟踪](docs/rviz_demo.png)

实测（官方 Stonefish 节点 + 本仓库策略节点闭环）：图形版 1280×720 下 **成功 108.9 s，
横向 RMS 1.14 m**（`eval.py` 同一策略 line 上是 1.24 m）；一条命令跑通的一轮 RMS 1.68 m。
不想开 RViz 也行：节点会把逐拍状态和参考航线写成 CSV，`scripts/plot_rviz.py` 用 matplotlib
直接画出同一张图（静态 PNG / GIF 动画 / `--live` 实时订阅标记）：

```bash
/usr/bin/python3 scripts/plot_rviz.py --out track.png     # 俯视轨迹 + 误差/航速/深度
/usr/bin/python3 scripts/plot_rviz.py --gif track.gif     # 车在跑的动画
/usr/bin/python3 scripts/plot_rviz.py --live              # 边跑边画，不用 RViz
```

细节、参数表、踩坑记录见 [docs/DEPLOY_RVIZ.md](docs/DEPLOY_RVIZ.md)。

## 环境规格（与 auv-sim-sac 一致）

- **观测** 17 维/帧 × 6 帧 = 102 维：横向误差、航向误差、剩余航程、航速、偏航率、
  深度误差、视线前视误差、传感器新鲜度等（`env.py` 的 docstring 有逐维定义）。
  `AUV-SF-track-nostack-v0` 给单帧 17 维（消融用），`AUV-SF-track-truth-v0` 给真值观测（上限参考）。
- **动作** 2 维，`[-1, 1]`：`[推力, 偏航]`。推力经反查表映射成"期望航速 → 推进器 setpoint"
  （补偿了 0.3 以下的死区），偏航是左右两个推进器的差动，深度由内部 PD 真的保持在 20 m。
- **奖励** `r = 前进(封顶于巡航速度) − 2.0·|e|/10 − 0.5·|Δψ| − 0.3·超速 − 0.05·Σ(a−a_prev)²`
- **终止** `|e| > 10 m` → −50；`s ≥ L−2` → +100；200 s 超时截断。
- **域随机化** 在动作映射层：推力权限 ×U(0.30, 1.15)、转向权限 ×U(0.10, 1.10)，
  另有 `dr_weak` 档模拟更差的执行器（结垢/掉电）。初始位姿、航向、航线随机。

## 为什么不用官方的 Python 接口

Stonefish 1.6.0（含 GitHub master）**没有任何 Python/pybind11 绑定**，只有 C++ 库和
ROS 2 节点。所以 `cpp/sf_gym.cpp` 是手写的：整个绑定只暴露 13 个方法，够训练用，不追求
完整封装。

## 已知限制（都是踩过的坑）

1. **一个进程只能有一个 Stonefish 世界。** `SimulationApp::handle` 是私有静态单例，
   库内部到处用 `SimulationApp::GetApp()->GetSimulationManager()`。第二个世界会接管
   handle，第一个在下次传感器更新时段错误。绑定的对策是 `graveyard()`：退休的 app 不
   析构，留到进程退出。想并行就开子进程（`SubprocVecEnv`），不要多线程。
2. **物理步频必须 100 Hz。** 降到 50 Hz 不加速（207 µs/步）而且动力学变了：满推 20 s
   只走 7.05 m（100 Hz 时 8.81 m）。Bullet 的接触/浮力积分对步长敏感。
3. **水面在 z=0，z 向下为正（NED）。** `depth = z`。车体放到 `z<0`（空气里）时推进器
   完全不出力（`Thruster::Update` 只在 `IsInsideFluid()` 为真时算推力），会自由下坠。
4. **传感器/推进器名带机器人名前缀**：`girona500/dynamics`、`girona500/ThrusterSurgePort`。
5. 启动时那行 `[INFO] Welcome to Stonefish 1.6.` 在替换 console 之前打印，无法静默，无害。
6. 训练吞吐的天花板是 Bullet 多体 + 浮力体积查询 + 5 个推进器转子动力学（去掉传感器
   一点没变快）。要更快只能减少推进器/关掉转子动力学，会改变物理。

## 目录

```
cpp/sf_gym.cpp              # pybind11 绑定（HeadlessManager / HeadlessApp / StonefishSim）
scenarios/girona500_train.scn   # 训练场景（ROS 标签已删）
auv_sf_sac/sim.py           # 推进器映射、深度 PD、传感器读取（薄封装）
auv_sf_sac/env.py           # Gymnasium 环境：观测/奖励/终止/DR
auv_sf_sac/register.py      # 环境注册 + 环境变量档位
auv_sf_sac/cleanrl_sac.py   # CleanRL SAC
auv_sf_sac/{guidance,sensors,quality,policy,paths}.py  # 与旧项目同源
ros2/auv_sf_track_node.py   # 部署节点：观测/动作映射/标记，系统 python3 跑
ros2/auv_sf_track.rviz      # RViz 配置（Fixed Frame: map）
scripts/plot_rviz.py        # 用 matplotlib 复现 RViz 的视图（PNG/GIF/实时）
scenarios/girona500auv_demo.scn  # 带 ROS 标签的展示场景（起始深度 20 m）
scripts/{build,train,demo_stonefish}.sh
scripts/{calibrate,sanity,bench,eval,plot_track,export_npz}.py
docs/DESIGN.md              # 设计细节、坐标约定、标定数据、踩坑记录
docs/RESULTS.md             # 参考训练的结果与对比
docs/DEPLOY_RVIZ.md         # 放回 Stonefish + RViz 3D 的完整步骤
```

## 许可与出处

- 场景、水动力参数、推进器模型来自 [Stonefish](https://github.com/patrykcieslak/stonefish)（GPL）与
  [stonefish_ros2](https://github.com/patrykcieslak/stonefish_ros2) 的 `girona500auv` 例子。
- 训练循环来自 [CleanRL](https://github.com/vwxyzjn/cleanrl)（MIT）。
- 观测/奖励/传感器模型沿用作者自己的 `auv-sim-sac`。
