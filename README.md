# auv-sf-sac — 直接用 Stonefish 当物理引擎训练 AUV 航迹跟踪策略

把 Stonefish（Girona500 的水动力/推进器/传感器模型）通过 **pybind11 编译成无头、无渲染、
不等实时时钟** 的 C++ 扩展，外面套一层 Gymnasium 环境，用 CleanRL 的 SAC 训练。

平台按毕业设计任务书改造成**欠驱动**：删掉横向推进器，水平面只剩"纵向推力 + 差动偏航力矩"
两个控制输入（3 自由度 / 2 输入）；观测不再由 Python 运动学伪造，而是**直接读 Stonefish
的 DVL（4 束射线打到海底平面）、罗经、压力、IMU 和惯导解算**，Python 只负责丢包/额外噪声/
定位中断这些"感知不可靠"的建模。

一句话对比：

| | auv-sim-sac（旧） | auv-sf-sac（本仓库） |
|---|---|---|
| 训练用物理 | 自己写的 3 自由度 Python 运动学/动力学 | Stonefish 多体 + 浮力 + 4 推进器 + 转子动力学 |
| 验证用物理 | Stonefish（sim2sim 有差距） | 同一套 Stonefish（**差距归零**） |
| 实时性 | 纯 Python，快 | **~81× 实时**（123.3 µs / 100 Hz 物理步） |
| 渲染 | 无 | 无（`ConsoleSimulationApp`，训练期不需要 RViz/3D） |
| 观测量来源 | Python 传感器模型（纯数值噪声） | **Stonefish 传感器本体**（DVL 射线/罗经/压力/惯导） |
| 驱动形式 | 过驱动（5 推进器，含横向） | **欠驱动**（无横向推进器，2 个控制输入） |

训练环境的观测是 17 维/帧 × 6 帧历史 = 102 维（`sigma_obs` 打开时多一维可信度通道 → 108 维），
动作 2 维（推力 + 偏航指令），控制 10 Hz、物理 100 Hz。

## 结果速览

| 指标 | 数值 | 出处 |
|---|---|---|
| 纯物理吞吐 | 123.3 µs / 物理步 ≈ **81× 实时**（8108 步/s） | `scripts/bench.py` |
| 完整 env.step() | 1.41 ms / 控制步 ≈ **71× 实时**（709 控制步/s） | `scripts/bench.py` |
| 1 秒仿真耗时 | 纯物理 12.3 ms，含观测/奖励 141 ms | `scripts/bench.py` |
| LOS+PD 经典基线（真值状态） | 横向 RMS **0.58 m**，成功率 100% | `scripts/sanity.py` |
| SAC 训练速度 | ~175 SPS（含反向传播，RTX 4060 Laptop） | `docs/RESULTS.md` |
| 300k 步耗时 | 约 28 min | 同上 |
| **当前主推策略 `model5`** | 横向 RMS **0.64 m**，成功率 100%（line 0.51 / arc 0.72 / sine 0.76；150 m 长线 0.64） | `docs/HISTORY.md` §12 |
| 早期策略 `ua_sf_sac_150k` | 横向 RMS 2.20 m，成功率 100%（line 1.14 / arc 3.48 / sine 1.60） | `docs/RESULTS.md` |
| 满推稳态航速 | 0.633 m/s（setpoint 1.0） | `scripts/calibrate.py` |
| 满差动转向率 | 0.231 rad/s @ 巡航（掉速到 46%） | `scripts/calibrate.py` |

`0.58 m` 是经典 LOS+PD 用**真值状态**跑出来的（上限参考）；`model5` 的 0.64 m 只比它差 10%，
但用的是带噪声的罗经/DVL、10 Hz 的 DVL、"惯导 + 低频定位修正"的位置。这条差距是怎么补上的，
见 `docs/HISTORY.md`：**动作语义从"差动量"换成"期望航向偏置"（内环 PD 打舵）+ 横向误差卡尔曼滤波
+ 一维可信度通道 + 课程学习**（前 50k 步用高精度传感器）。

顺带说明为什么做这个项目：旧方案是**纯 Python 环境训练 → Stonefish 验证**，同一套 LOS+PD 在
Python 里 0.45–0.57 m、搬到 Stonefish 里策略却是 1.3–4.1 m，那一段就是 sim2sim 差距。
现在训练和评估都用同一个 Stonefish 物理，这个差距被消掉了，剩下的误差是纯粹的"策略行不行"。

![训练后的 6 个回合轨迹（蓝=参考航线，彩=实走）](figures/track_model5.png)

## 架构

```
scenarios/girona500_train.scn          （由 stonefish_ros2 的 ROS 场景删掉 <ros_*> 标签得到）
        │  ScenarioParser
        ▼
libStonefish.so  ── Bullet 3.26 多体 + 浮力 + 推进器 ──►  C++ 扩展 _sf_gym（无渲染，直接 StepSimulation(dt)）
        ▲                                                      │  StonefishSim
        │                                                      ▼
   4 个推进器 setpoint                          auv_sf_sac/sim.py     动作映射 + 深度 PID + 反查表
        ▲                                                      ▼
        │                                        auv_sf_sac/env.py    Gymnasium：102/108 维观测 / 2 维动作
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
python scripts/sanity.py           # LOS+PD 基线（应得到 RMS ≈ 0.58 m、成功率 100%）
python scripts/bench.py            # 吞吐基准（应得到 ~81× 实时，欠驱动 + DVL）
```

### 3. 训练

```bash
python -m auv_sf_sac.cleanrl_sac \
    --exp-name ua3_dr_300k --total-timesteps 300000
#   布尔开关用 --no-cuda / --no-track

tensorboard --logdir runs
```

权重保存在 `runs/<run_name>/<exp_name>.cleanrl_model`，每 50k 步另有快照。

### 4. 评估

```bash
python scripts/eval.py --model runs/<run>/ua3_dr_300k.cleanrl_model \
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
python scripts/export_npz.py runs/<run>/model5.cleanrl_model -o models/model5.npz

# B. 一条命令：Stonefish(GUI) + 策略节点 + RViz
./scripts/demo_stonefish.sh

# C. 如果用其他策略（在仓库根目录执行）
POL=models/model2.npz ./scripts/demo_stonefish.sh    # 换模型；默认 model5

# 想分开起就照 docs/DEPLOY_RVIZ.md 的三步走
```

![RViz 闭环跟踪](figures/rviz_demo.png)

实测（官方 Stonefish 节点 + 本仓库策略节点闭环，欠驱动场景 4 推进器）：**成功 109.5 s，
横向 RMS 1.08 m**（`eval.py` 同一策略 line 上是 1.14 m，两者对得上）。早前过驱动版本用图形版
1280×720 跑过一次 108.9 s / 1.14 m，那是同一套链路。
不想开 RViz 也行：节点会把逐拍状态和参考航线写成 CSV，`scripts/plot_rviz.py` 用 matplotlib
直接画出同一张图（静态 PNG / GIF 动画 / `--live` 实时订阅标记）：

```bash
/usr/bin/python3 scripts/plot_rviz.py --out track.png     # 俯视轨迹 + 误差/航速/深度
/usr/bin/python3 scripts/plot_rviz.py --gif track.gif     # 车在跑的动画
/usr/bin/python3 scripts/plot_rviz.py --live              # 边跑边画，不用 RViz

# 指定csv
/usr/bin/python3 scripts/plot_rviz.py \
  --csv logs/xxx.csv --path-csv logs/ros_path_arc.csv --out figures/track_arc.png
```

细节、参数表、踩坑记录见 [docs/DEPLOY_RVIZ.md](docs/DEPLOY_RVIZ.md)。

## 环境规格（与 auv-sim-sac 一致）

- **观测** 17 维/帧 × 6 帧 = 102 维（+1 维可信度 = 108）：横向误差（卡尔曼滤波后的**估计**）、航向误差、剩余航程、航速、偏航率、
  深度误差、视线前视误差、传感器新鲜度等（`env.py` 的 docstring 有逐维定义）。
  `AUV-SF-track-nostack-v0` 给单帧 17 维（消融用），`AUV-SF-track-truth-v0` 给真值观测（上限参考）。
- **动作** 2 维，`[-1, 1]`：`[推力, 偏航]`。推力经反查表映射成"期望航速 → 推进器 setpoint"
  （补偿了 0.45 以下的死区），偏航是左右两个纵向推进器的差动 —— **没有横向推进器**，
  水平面 3 自由度只有这 2 个输入（欠驱动），横向速度完全由转向耦合产生；深度由内部
  PID（kp/kd/ki = 1.5/2.0/0.4）保持在 20 m，不占动作维度。
- **观测量** 来自 Stonefish 传感器本体：DVL（4 束射线打到 z=25 m 的海底平面，8 通道）、
  罗经、压力、IMU、惯导（`install_ins()` 在 C++ 里挂上去的，.scn 声明不了）。
  Python 侧只加丢包、额外噪声、定位中断，见 `auv_sf_sac/nav.py` 与 DESIGN 的 5.1 节。
  位置修正 `position_aid`：`usbl`（默认，惯导+低频修正）、`ins`（纯惯导，会漂）、
  `none`（只靠 DVL+罗经航位推算）。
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
6. 训练吞吐的天花板是 Bullet 多体 + 浮力体积查询 + 推进器转子动力学（去掉传感器
   一点没变快）。要更快只能减少推进器/关掉转子动力学，会改变物理。
7. **Stonefish 1.6 没有 USBL/声学定位传感器**（`REGISTER_SENSOR` 只有 acc/compass/dvl/
   force_torque/gps/gyro/imu/multibeam/odometry/pressure/profiler/encoder/torque）。
   所以"外部定位修正"是在 Python 侧建模的，`position_aid="usbl"` 时用的是惯导 + 加噪
   低频输出，文档里明确标注，不要当成 Stonefish 给的。

## 目录

```
requirements.txt            # 训练端依赖（numpy / gymnasium / torch / tyro）
LICENSE                     # MIT
cpp/sf_gym.cpp              # pybind11 绑定（HeadlessManager / HeadlessApp / StonefishSim + install_ins）
scenarios/girona500_underactuated.scn  # 训练场景：4 推进器欠驱动 + DVL/罗经 + 海底
scenarios/girona500_train.scn   # 改造前的 5 推进器版本（保留作对照）
scripts/make_underactuated_scn.py  # 从 train 场景生成欠驱动版（改了什么一目了然）
auv_sf_sac/sim.py           # 推进器映射、深度 PID、读 Stonefish 传感器（薄封装）
auv_sf_sac/nav.py           # 观测层：Stonefish 数据 + 丢包/噪声/定位中断 + 可信度指标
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
docs/HISTORY.md             # 按时间顺序的完整进展记录（含所有失败实验与数字）
models/model5.npz           # 当前主推策略（0.64 m / 100%）；model2/4 等留作对比
figures/                    # 结果图：track_*.png 三类航线、rviz_* RViz/绘图、kf_demo.png 滤波讲解
cleanrl_utils/              # 从 CleanRL 复制的经验回放缓冲
```

## 许可与出处

- 场景、水动力参数、推进器模型来自 [Stonefish](https://github.com/patrykcieslak/stonefish)（GPL）与
  [stonefish_ros2](https://github.com/patrykcieslak/stonefish_ros2) 的 `girona500auv` 例子。
- 训练循环来自 [CleanRL](https://github.com/vwxyzjn/cleanrl)（MIT）。
- 观测/奖励/传感器模型沿用作者自己的 `auv-sim-sac`。
