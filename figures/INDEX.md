# figures/ 说明

论文/汇报用的图。所有轨迹图都来自**同一套闭环仿真**（Stonefish + stonefish_ros2 + 策略节点），
不是手绘示意。

## 目录结构

```
figures/
├── track_model5.png      # 当前主推策略 model5：6 回合轨迹叠加（0.64 m / 100%）
├── track.png             # 早期策略（ua_sf_sac_150k，2.20 m）的 6 回合，留作对照
├── track_{line,arc,sine}.png   # 三条航线的 Stonefish 闭环结果（单回合，含误差/航速/深度）
├── rviz_demo.png         # 直接从 RViz 窗口截的图（Orbit 视角，单回合直线）
├── rviz_demo.gif         # 同一回合的轨迹生长动画（266 帧）
├── rviz_matplotlib.png   # matplotlib 复刻 RViz 的完整一页（三栏 + 色标）
├── kf_demo.png           # 卡尔曼滤波讲解图（原始定位 vs 滤波估计 vs 真值 + 方差 + 增益）
├── line/                 # 直线航线上各模型的对比（line_model2/4/5、line_1m…）
├── arc/                  # 圆弧航线上各模型的对比（arc_model2/4/5、arc_1m）
└── sine/                 # 正弦航线上各模型的对比（sine_model1…5）
```

## 三条航线的闭环结果（`track_*.png`）

生成方式：`RV=1 ./scripts/demo_stonefish.sh` 配 `NODE_ARGS="--path <kind> --duration 260"` 跑一遍，
节点把逐控制步 CSV 写进 `logs/ros_<kind>.csv`，再用 `scripts/plot_rviz.py` 从 CSV 画图：

```bash
for k in line arc sine; do
  /usr/bin/python3 scripts/plot_rviz.py \
    --csv logs/ros_$k.csv --path-csv logs/ros_path_$k.csv --out figures/track_$k.png
done
```

| 图 | 航线 | 实测（当时用的 ua3 150k 策略） |
|---|---|---|
| `track_line.png` | 直线 60 m | 108.7 s，横向 RMS **1.05 m**，最大 2.03 m |
| `track_arc.png` | 圆弧 R≈25 m | 119.6 s，横向 RMS **3.24 m**，最大 5.36 m |
| `track_sine.png` | 正弦 幅 6 m | 129.6 s，横向 RMS **3.08 m**，最大 7.47 m |

> 这三张是**早期策略**的成绩（model5 训练出来之前），保留下来正好和 `track_model5.png`
> （0.64 m）形成前后对比：当时的缺陷是"弧线一律切内弯"。

每张图分四块：俯视图（绿=参考航线，彩=实走轨迹按时间上色，黄短线=横向偏差，红箭头=终点航向）、
`|e|`（蓝=真值，紫=USBL+推算）、航速、深度。

## 各模型的航线对比（`line/ arc/ sine/`）

同一航线、不同策略各跑一次的原始 `plot_rviz.py` 出图，用于横向比较模型的形状差异
（例如 `arc_model2.png` 切内弯、`arc_model5.png` 贴线）。

## 关于 RViz 原始截图

本机屏幕 4096×2560 + Qt 缩放，RViz 窗口最大化后文字/线条相对窗口很小，直接截屏效果差，
所以论文用图建议用 `plot_rviz.py` 出的 `track_*.png`（与 RViz 显示的是同一份 marker/CSV 数据）。
要 RViz 原图就把窗口拖成 ~1400×900 再截。
