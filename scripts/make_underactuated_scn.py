#!/usr/bin/env python3
"""生成欠驱动版训练场景 `scenarios/girona500_underactuated.scn`。

任务书要求"水平面三自由度欠驱动 AUV：两个独立控制输入（纵向推力 + 偏航力矩），
不设置横向独立驱动力"。Girona500 原版是 5 推进器的过驱动平台，所以这里做三件事：

1. **删掉横向推进器** `ThrusterSway` —— 水平面从此没有直接侧向力，
   只剩"纵向推力 + 差动偏航力矩"两个输入，3 自由度 / 2 输入 = 欠驱动。
2. **配平到近中性浮力**：电池舱 70.0 → 64.9 kg（总质量 144.2 kg）。
   实测自由漂 vz ≈ 0（原版是 −0.07 m/s 的负浮力）。
3. **补上传感器与海底**：4 波束 DVL（需要真实回波面）、罗经、z=25 m 的海底平面。

保留 `ThrusterHeaveBow/Stern`：它们不参与策略动作，只由内部定深 PID 驱动，
相当于真实 AUV 的深度自动驾驶仪。若把垂向推力也去掉，实测巡航时车体俯仰约 11°、
以 0.17 m/s 持续爬升，三自由度平面假设就不成立了（见 docs/DESIGN.md）。

用法::

    python scripts/make_underactuated_scn.py            # 覆盖 scenarios/girona500_underactuated.scn
    python scripts/make_underactuated_scn.py --check    # 只比较，不写文件
    python scripts/make_underactuated_scn.py --demo     # 同时生成带 ROS 标签的展示场景

训练场景不能带 `<ros_*>` 标签（普通 ScenarioParser 不认识，虽然会静默跳过，但没必要）。
部署到 `stonefish_ros2` 时需要标签，所以 `--demo` 会把 8 个标签插回去，生成
`scenarios/girona500auv_demo.scn`（展示用场景）。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "scenarios" / "girona500_train.scn"
DST = ROOT / "scenarios" / "girona500_underactuated.scn"
DEMO = ROOT / "scenarios" / "girona500auv_demo.scn"

# stonefish_ros2 才认识的标签（训练时不加）
ROS_ROBOT = """		<ros_publisher thrusters="/girona500/thruster_states"/>
		<ros_subscriber thrusters="/girona500/thruster_setpoints"/>
		<ros_base_link_transform publish="true"/>
"""
ROS_SENSORS = {
    'sensor name="dynamics"': "odometry",
    'sensor name="pressure"': "pressure",
    'sensor name="acc"': "accelerometer",
    'sensor name="imu_filter"': "imu",
    'sensor name="gps"': "gps",
}

SEABED = """	<static name="Seabed" type="plane">
		<material name="Rock"/>
		<look name="yellow"/>
		<world_transform rpy="0.0 0.0 0.0" xyz="0.0 0.0 25.0"/>
	</static>

"""

SENSORS = """		<sensor name="dvl" type="dvl" rate="10.0">
			<link name="Vehicle"/>
			<origin rpy="0.0 0.0 0.0" xyz="0.0 0.0 0.45"/>
			<specs beam_angle="30.0" beam_positive_z="true"/>
			<range velocity="3.0 3.0 3.0" altitude_min="0.8" altitude_max="30.0"/>
			<noise velocity="0.01" altitude="0.02"/>
		</sensor>

		<sensor name="compass" type="compass" rate="20.0">
			<link name="Vehicle"/>
			<origin rpy="0.0 0.0 0.0" xyz="0.0 0.0 0.0"/>
			<noise heading="0.01"/>
		</sensor>

		<sensor name="acc" type="accelerometer" rate="100.0">"""


def build(src: str) -> str:
    # 1) 横向推进器：物理删除
    pat = re.compile(r'\n[ \t]*<actuator name="ThrusterSway" type="thruster">.*?</actuator>', re.S)
    src, n = pat.subn("", src)
    if n != 1:
        raise SystemExit(f"找不到 ThrusterSway（替换了 {n} 次）")

    # 2) 配平
    if '<mass value="70.0"/>' not in src:
        raise SystemExit("找不到 BatteryCylinder 的 <mass value=\"70.0\"/>")
    src = src.replace('<mass value="70.0"/>', '<mass value="64.9"/>')

    # 3) 传感器
    anchor = '\t\t<sensor name="acc" type="accelerometer" rate="100.0">'
    if anchor not in src:
        raise SystemExit("找不到 accelerometer 传感器作为插入点")
    src = src.replace(anchor, SENSORS, 1)

    # 4) 海底
    robot = '<robot name="girona500"'
    if robot not in src:
        raise SystemExit("找不到 <robot name=\"girona500\"")
    src = src.replace(robot, SEABED + robot, 1)
    return src


def add_ros_tags(src: str) -> str:
    """把 stonefish_ros2 需要的 8 个标签插回去（部署/演示用）。"""
    # 推进器话题挂在 robot 下（原文件在 base_link 之前）
    anchor = '\t\t<base_link name="Vehicle"'
    if anchor not in src:
        raise SystemExit("找不到 base_link 插入点")
    src = src.replace(anchor, ROS_ROBOT + anchor, 1)
    # 展示场景从水下 20 m 起步（原 ROS 场景是 -5 m，即水面以上 5 m，推进器不出力）
    src = src.replace('<world_transform rpy="0.0 0.0 0.0" xyz="0.0 0.0 -5.0"/>',
                      '<world_transform rpy="0.0 0.0 0.0" xyz="0.0 0.0 20.0"/>')
    for key, topic in ROS_SENSORS.items():
        i = src.index(key)
        # 找这个 sensor 块里最后一个 ">" 行结束处（</sensor> 之前）
        j = src.index("</sensor>", i)
        indent = "\t\t\t\t\t"
        src = src[:j] + f'{indent}<ros_publisher topic="/girona500/{topic}"/>\n\t\t' + src[j:]
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只比较，不写文件")
    ap.add_argument("--demo", action="store_true", help="同时生成带 ROS 标签的展示场景")
    args = ap.parse_args()

    if not SRC.is_file():
        print(f"缺失源场景：{SRC}", file=sys.stderr)
        return 1
    out = build(SRC.read_text(encoding="utf-8"))
    if args.demo and not args.check:
        DEMO.write_text(add_ros_tags(out), encoding="utf-8")
        print(f"written {DEMO.relative_to(ROOT)}")

    if args.check:
        same = DST.is_file() and DST.read_text(encoding="utf-8") == out
        print("一致" if same else "不一致（重新生成一下）")
        return 0 if same else 2

    DST.write_text(out, encoding="utf-8")
    n_thr = len(re.findall(r"<actuator name=", out))
    print(f"written {DST.relative_to(ROOT)}  ({len(out.splitlines())} 行, {n_thr} 个推进器)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
