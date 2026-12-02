# 把训练好的策略放回 Stonefish，并在 RViz 里看 3D

训练走的是 pybind11 直连 Bullet 的无头通道（欠驱动场景约 81× 实时），这一步反过来：用**官方
`stonefish_ros2` 节点**跑带 ROS 接口的 `.scn`，策略以 ROS 节点形式闭环，RViz 订阅标记看三维效果。
两条路用的是**同一套物理参数**（同一份水动力/推进器模型），所以这里是纯粹的"部署 + 展示"，
不是 sim2sim 换模型。

![RViz 里的闭环跟踪](../figures/rviz_demo.png)

（上图：绿=参考航线，蓝=已航行轨迹，白字=实时 `e / s / u / depth / 动作`，橙色方块+红箭头=车体与艏向。）

## 0. 一次性准备

```bash
# 1) 训练侧（conda rl-sf）：导出策略为 npz，节点侧不依赖 torch
python scripts/export_npz.py --model runs/<run>/sf_sac_dr_300k.cleanrl_model \
    --out models/sf_sac_dr_300k.npz

# 2) 系统 python3 需要 numpy + rclpy（ROS Jazzy 自带 rclpy，numpy 一般都有）
/usr/bin/python3 -c "import numpy, rclpy; print('ok')"
```

`export_npz.py` 会把 Actor 权重**和**动作映射常量（`u_cruise / u_max / 速度反查表 /
差动上限 / 垂向死区 / 深度 PD 增益`）一起写进去，并在导出时做一次 numpy-vs-torch
前向对比（实测最大误差 3.6e-07）。节点的映射表因此和训练时逐位一致——这是最容易搞错的地方。

## 1. 起 Stonefish（带 3D 窗口）

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_sf/install/setup.bash     # 你的 stonefish_ros2 工作区

ros2 run stonefish_ros2 stonefish_simulator \
  ~/stonefish/Library \
  $PWD/scenarios/girona500auv_demo.scn \
  100 1280 720 medium
```

参数是 `<数据目录> <场景> <每秒物理步数> <宽> <高> <渲染质量>`。**`100` 必须保留**：
训练与标定都在 100 Hz 下做的，降到 50 Hz 动力学就变了（见 DESIGN.md）。

- 没有 GPU / 走 ssh：换成 `stonefish_simulator_nogpu <数据目录> <场景> 100`，RViz 照样能看（只是没有那个 3D 海底窗口）。
- `scenarios/girona500auv_demo.scn` 与训练场景同源，只是保留了 8 个 `ros_*` 标签、起始深度改成 20 m（训练深度）。
  别把 `girona500_train.scn` 拿来起 ROS 节点——那些标签已经被删了，没有话题可接。

## 2. 起策略节点

```bash
cd <仓库根>
/usr/bin/python3 ros2/auv_sf_track_node.py \
  --policy models/sf_sac_dr_300k.npz \
  --path line --start-offset 2.0
```

节点做四件事：把观测拼成和训练完全一样的维度（12 基础 + 3 前视 + 1 可信度 + 2 上一动作 = 18 维/帧，×6 帧历史 → 108 维；老模型没有可信度那维，是 17×6=102），
用 numpy 跑 Actor，把动作按训练时的映射变成 4 个推进器 setpoint（欠驱动版没有横向推进器） 发到 `/girona500/thruster_setpoints`，
再把航线/轨迹/车体/误差连线/文字打成 `MarkerArray` 发到 `/auv_sf/markers`（5 Hz）。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--policy` | `models/sf_sac_dr_300k.npz` | `export_npz.py` 的产物 |
| `--path` | `line` | `line` / `arc` / `sine`（和训练同一套生成器） |
| `--start-offset` | `2.0` | 起始横向偏差（米，正=航线右侧），测"能不能收回来" |
| `--quality` | `baseline` | 传感器四档 `high/baseline/degraded/severe` |
| `--history` / `--lookahead` | `6` / `1` | 必须和训练时一致 |
| `--rate` | `10` | 控制频率（训练是 10 Hz） |
| `--duration` | `200` | 超时（秒） |
| `--depth-target` | `-1` | 负值=保持开局深度（约 20 m） |
| `--markers` | `1` | `0` 关掉 RViz 标记，只跑控制 |

结束后会打印横向 RMS / 最大偏差，并把逐控制步的 CSV 写到 `logs/ros_demo.csv`。

## 3. 起 RViz

```bash
rviz2 -d ros2/auv_sf_track.rviz
```

配置里已经设好：`Fixed Frame: map`、`Grid`、`Track`（`MarkerArray` → `/auv_sf/markers`）。
`map` 这个坐标系是节点发布的静态 TF `world_ned → map`（四元数 `(0.7071, 0.7071, 0, 0)`，
把 NED 的 (n, e, d) 映射成 ENU 的 (e, n, −d)），所以所有标记都画在 `z = −depth` 那一层平面上。

看不到东西时按顺序查：① `ros2 topic echo /auv_sf/markers --once` 有没有输出；② Fixed Frame 是不是 `map`；
③ 左侧 Displays 里 `Track` 的 Status 是不是 Ok。

## 4. 一条命令全套

```bash
./scripts/demo_stonefish.sh
```

脚本会依次起 Stonefish（GUI）、等 `/girona500/odometry` 出现、起策略节点、起 RViz，`Ctrl-C` 一起收尾。
常用开关（都是环境变量）：

```bash
GUI=0 ./scripts/demo_stonefish.sh                 # 不开 3D 窗口（只用 RViz）
RV=0  ./scripts/demo_stonefish.sh                 # 不开 RViz
QUALITY=low W=960 H=540 ./scripts/demo_stonefish.sh
NODE_ARGS="--path arc --start-offset 1.5 --duration 260" ./scripts/demo_stonefish.sh
```


## 5. 不想开 RViz：用 matplotlib 画同一张图

RViz 只是一个"看标记"的客户端，标记本身是普通数据，所以同一份结果可以完全用 matplotlib 重画——
出图更可控、能进论文/PPT、还能批量拼图。`ros2/auv_sf_track_node.py` 结束时会写两份 CSV
（逐拍状态 `logs/ros_demo.csv` + 参考航线 `logs/ros_path.csv`），matplotlib 直接读它们：

```bash
# 静态图（俯视图 + 横向误差 / 航速 / 深度三条曲线）
/usr/bin/python3 scripts/plot_rviz.py --out logs/ros_demo.png

# 动画：车在跑、轨迹长出来
/usr/bin/python3 scripts/plot_rviz.py --gif logs/ros_demo.gif

# 实时：订阅 /auv_sf/markers，边跑边画（这个模式下不需要 RViz）
/usr/bin/python3 scripts/plot_rviz.py --live
```

![matplotlib 版：俯视轨迹 + 误差/航速/深度](../figures/rviz_matplotlib.png)

matplotlib 在**系统 python3** 里（3.6.3），conda 的 `rl-sf` 里没有——所以绘图脚本用 `/usr/bin/python3` 跑，
和节点同一个解释器，`--live` 才能直接 `import rclpy`。

上面这张图就是 `--out figures/rviz_matplotlib.png` 直接产出的（同一轮 106.6 s、RMS 1.69 m 的数据）：
上半是俯视图（横轴北、纵轴东，绿=航线、按时间上色的轨迹、黄线=横向偏差、箭头=终点航向），
下半是误差 / 航速 / 深度三条曲线。`--gif` 出的动画是同一个俯视图里车慢慢跑完 60 m（红轨迹长出来）：

![动画](../figures/rviz_demo.gif)

配色刻意对齐 RViz 配置：绿=参考航线、蓝=轨迹（按时间上色）、橙=车体、黄=横向偏差连线，
背景也是同一个深灰。CSV 里存的是 ROS 的 NED（x=北, y=东），脚本内部换成 map 系（右=东, 上=北）再画，
和那条 `world_ned -> map` 静态 TF 一致。

## 6. 实测结果

三重验证，都是"官方 Stonefish 节点 + 本仓库策略节点"闭环：

| 轮次 | 仿真 | 结果 |
| --- | --- | --- |
| 1 | nogpu，动作映射表行列写反 | u 只有 0.25 m/s（诊断出 bug，已修） |
| 2 | nogpu，修好后 | 成功 113.2 s，横向 RMS **2.25 m**，最大偏差 3.99 m |
| 3 | 图形版 1280×720 medium，全新启动 | 成功 108.9 s，横向 RMS **1.14 m**，最大偏差 2.00 m |
| 4 | 图形版，`./scripts/demo_stonefish.sh` 一条命令 | 成功 106.1 s，横向 RMS **1.68 m**，最大偏差 2.20 m |

训练侧 `eval.py` 同一策略在 line 上的 RMS 是 1.24 m，所以第 3/4 轮（1.14 / 1.68 m）与之一致；
第 2 轮偏大是因为节点是从一个已经在漂的车体上接手的（起始航向 −68.6°，航线被对齐到该航向）。

## 7. 踩过的坑

1. **节点必须用 `/usr/bin/python3`。** ROS Jazzy 是 CPython 3.12，conda 的 3.10 加载不了
   `rclpy._rclpy_pybind11`。所以策略导出成 npz、节点里只有 numpy 前向，不碰 torch。
2. **别照抄旧项目的动作映射。** 旧 `auv-sim-sac/ros2/auv_track_node.py` 是"推力比例"语义
   （`t_frac = cruise + a0(1−cruise)`）；本项目训练用的是"期望航速 → 查表反查 setpoint"。
   两者在死区附近的差别很大，照抄必然变差。
3. **`ros2 topic list` 有时会卡在旧状态**（只剩 `/rosout`），这是 daemon 的问题，`--no-daemon`
   能立刻看到真实话题。demo 脚本因此先 `ros2 daemon stop`，等待循环也用 `--no-daemon`。
4. **`pkill -f stonefish_simulator` 会杀掉自己**（自己的命令行里就含这个字符串），用
   `pkill -x stonefish_simul`（进程名被截断到 15 字符）。
5. **同时起多个 Stonefish 会互相打架**：它们都往 `/girona500/odometry` 发布，轨迹会散成扇形。
   换航线就重启仿真，别叠着开。
6. **图形版 Stonefish 的 3D 窗口被 RViz 盖住时，物理步会卡住**（GL swap 阻塞）。表现是节点日志里
   `s` 和 `e_true` 定住不动、`u` 却还是 0.5 m/s（拿到的是最后一帧 DDS 数据），一轮跑成"超时 + 原地不动"。
   对策：演示时用 `GUI=0`（默认就是）+ RViz，3D 交给 RViz；节点现在也会在 3 s 收不到 odometry 时
   直接 warn 出来。
7. 实测这个车体有约 0.7°/s 的偏航漂移（推进器不对称），策略一直在补——所以单次跑出来的 RMS
   会在 1.1～2.3 m 之间浮动，属正常。
