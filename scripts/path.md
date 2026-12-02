轨迹参数都通过 `NODE_ARGS` 传给节点，写法是：

```bash
NODE_ARGS="--path arc --length 80 --start-offset 3 --duration 300" ./scripts/demo_stonefish.sh
```

## 能改的参数（节点实际支持的）

| 参数 | 默认 | 作用 |
|---|---|---|
| `--path` | `line` | 航线类型：`line` / `arc` / `sine` / `random` |
| `--length` | `60.0` | **航线长度（弧长）[m]**，三种形状都按这个裁 |
| `--start-offset` | `2.0` | 开局横向偏移 [m]（正=航线在你右手侧） |
| `--start-yaw-deg` | `0.0` | 开局航向偏差 [deg] |
| `--duration` | `200.0` | 最长运行时间 [s]，到点判超时 |
| `--max-err` | `10.0` | 横向偏差超这个值判失败 [m] |
| `--rate` | `10.0` | 决策频率 [Hz]（训练时就是 10 Hz，别改） |
| `--seed` | `0` | 航线形状/起点抽样种子 |
| `--depth-target` | `-1` | 目标深度，负值 = 保持开局深度 |
| `--quality` | `baseline` | 传感器噪声档：`high/baseline/degraded/severe` |
| `--sensor-seed` | `0` | 传感器噪声种子 |
| `--thrust-scale` / `--yaw-scale` | `1.0` | 人为削弱推力/转向（测试鲁棒性） |
| `--csv` / `--path-csv` | `logs/ros_demo.csv` / `logs/ros_path.csv` | 逐拍数据与参考航线落盘 |

## 三个典型用法

```bash
# 1) 圆弧、半径由 seed 决定、拉长到 80 m
NODE_ARGS="--path arc --length 80 --duration 320" ./scripts/demo_stonefish.sh

# 2) 正弦、长 100 m、开局偏 4 m、时间给足
NODE_ARGS="--path sine --length 100 --start-offset 4 --duration 400" ./scripts/demo_stonefish.sh

# 3) 每回合随机形状（random = 三种轮换），方便连着看
NODE_ARGS="--path random --length 60" ./scripts/demo_stonefish.sh
```

## 两个需要注意的点

**1. 圆弧半径 / 正弦幅值目前没有单独的命令行参数**，是 `auv_sf_sac/paths.py` 里 `make_path()` 按 `--seed` 随机抽的：

- 圆弧半径：`rng.uniform(18.0, 30.0)` m；弧长固定 = `--length`
- 正弦幅值：`rng.uniform(4.0, 8.0)` m；波长 `uniform(40, 80)` m
- 直线：横向偏移 `uniform(-5, 5)` m

想固定某个半径/幅值，要么改 `paths.py` 里的区间，要么告诉我，我给它加 `--arc-radius` / `--sine-amp` 两个参数。

**2. 航线是"贴着你开局位姿"摆的**，不是固定世界坐标：节点读取到第一帧 odometry 后，会把局部生成的航线做刚体变换（旋转到你当时的航向、并沿法向平移 `--start-offset`）。所以你每次重启仿真，看到的航线方向都是"车头正前方"，这与训练时的设定一致。

## 顺带说明长度与时间的换算

60 m 航线、巡航 0.45 m/s，实际约 110–130 s 走完（实测直线 108.7 s、圆弧 119.6 s、正弦 129.6 s）。所以 `--length` 加大时，`--duration` 要同步加大，否则会被判"超时"而不是"成功"：

```bash
--length 100  →  --duration 400     # 留足余量
```
