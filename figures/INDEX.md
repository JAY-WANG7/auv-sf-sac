# figures/ 说明

本目录是论文/汇报用的图。所有图都由**同一套闭环仿真**（Stonefish + stonefish_ros2 + 策略节点）跑出来，不是手绘示意。

## 三条航线的 RViz 闭环结果（`track_*.png`）

生成方式：先在 RViz 里把线/圆弧/正弦三种航线各跑一遍（`RV=1 ./scripts/demo_stonefish.sh`，
带 `NODE_ARGS="--path <kind> --duration 260"`），节点把逐控制步的 CSV 写进 `logs/ros_<kind>.csv`，
再用 `scripts/plot_rviz.py` 从 CSV 画图：

```bash
for k in line arc sine; do
  /usr/bin/python3 scripts/plot_rviz.py \
    --csv logs/ros_$k.csv --path-csv logs/ros_path_$k.csv --out figures/track_$k.png
done
```

| 图 | 航线 | 实测（Stonefish 闭环） |
|---|---|---|
| `track_line.png` | 直线 60 m | 108.7 s 完成，横向 RMS **1.05 m**，最大偏差 2.03 m |
| `track_arc.png` | 圆弧 R≈25 m | 119.6 s 完成，横向 RMS **3.24 m**，最大偏差 5.36 m |
| `track_sine.png` | 正弦 幅 6 m | 129.6 s 完成，横向 RMS **3.08 m**，最大偏差 7.47 m |

每张图分四块：左上俯视图（绿=参考航线，彩=实走轨迹按时间上色，黄短线=横向偏差，红箭头=终点航向），
左下 `|e|`（蓝=真值，紫=USBL+航位推算，虚线=10 m 出界阈值），中下航速，右下深度。

**怎么读这三张图**：直线段贴合很好（RMS 1.05 m，与 `scripts/eval.py` 的 1.14 m 一致）；
弧线段**一律切内弯**（`e` 恒为负、最大值 5.36 m 在入弯后出现），正弦段在峰值附近过冲。
这是当前策略的主要缺陷，原因与后续改法见 `docs/RESULTS.md` 最后一节。

## 其它

| 文件 | 说明 |
|---|---|
| `track.png` | 仿真内评估（`scripts/eval.py --traj`）6 个回合的轨迹叠加，900×560 |
| `rviz_matplotlib.png` | matplotlib 复刻 RViz 的完整一页（含误差/航速/深度三栏 + 色标） |
| `rviz_demo.png` | 早先直接从 RViz 窗口截的图（Orbit 视角，单回合直线） |
| `rviz_demo.gif` | 同一回合的轨迹生长动画（266 帧） |
| `track1.png` | 早期单回合调试图，可删 |

> 关于 RViz 截图：本机屏幕分辨率 4096×2560 且 Qt 有缩放，RViz 窗口被最大化后
> 文字/线条相对窗口变得很小，直接截屏效果差；因此论文用图建议用 `plot_rviz.py` 出的
> `track_*.png`（数据与 RViz 显示的是同一份 marker/CSV）。若确实要 RViz 原始截图，
> 把 RViz 窗口拖成 ~1400×900 再截即可。
