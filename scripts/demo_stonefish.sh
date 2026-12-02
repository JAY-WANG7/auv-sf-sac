#!/usr/bin/env bash
# 一条命令起全套：Stonefish（带 3D 窗口）+ 策略节点 + RViz。
#
# 用法：./scripts/demo_stonefish.sh
# 可选环境变量：
#   GUI=1        打开 Stonefish 自带的 3D 窗口（默认 0：用 nogpu 版，3D 看 RViz 就够，
#                而且图形版窗口被 RViz 盖住时 GL swap 会阻塞、物理步会卡死）
#   RV=0         不启动 RViz
#   QUALITY=low  渲染质量 low|medium|high（图形窗口卡顿时降一档）
#   W=1280 H=720 窗口分辨率
#   POL=models/xxx.npz   SCN=...scn   SF_DIR=~/stonefish/Library
#   NODE_ARGS="--path arc --start-offset 1.5 --duration 260"  传给策略节点
set +u   # ROS 的 setup.bash 里有未绑定变量

cd "$(dirname "$0")/.." || exit 1

# 节点依赖 rclpy（cp312），必须用系统 python——这里顺带把 conda 的污染摘掉
if [ -n "${CONDA_PREFIX:-}" ]; then
  echo "检测到 conda 环境 ${CONDA_PREFIX}：子进程里摘掉 PYTHONPATH/PYTHONHOME，节点用 /usr/bin/python3"
  unset PYTHONPATH PYTHONHOME
  export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v "conda" | paste -sd:)
fi

# ROS 2 环境：默认 jazzy；装了别的发行版就 ROS_DISTRO=humble ./scripts/demo_stonefish.sh
ROS_DISTRO=${ROS_DISTRO:-jazzy}
ROS_SETUP=${ROS_SETUP:-/opt/ros/$ROS_DISTRO/setup.bash}
# shellcheck disable=SC1091
source "$ROS_SETUP"
# 包含 stonefish_ros2 的工作区（默认 ~/ros2_sf），没 source 过就自己指定
ROS_WS=${ROS_WS:-$HOME/ros2_sf}
if [ -f "$ROS_WS/install/setup.bash" ]; then
  # shellcheck disable=SC1091
  source "$ROS_WS/install/setup.bash"
else
  echo "warning: 找不到 $ROS_WS/install/setup.bash —— stonefish_ros2 可能没装，试试 ROS_WS=/path/to/ws"
fi

SCN=${SCN:-$PWD/scenarios/girona500auv_demo.scn}
POL=${POL:-models/model5.npz}
SF_DIR=${SF_DIR:-$HOME/stonefish/Library}
GUI=${GUI:-0}
QUALITY=${QUALITY:-medium}
W=${W:-1280}
H=${H:-720}
RV=${RV:-1}
NODE_ARGS=${NODE_ARGS:---path line --start-offset 2.0 --duration 200}

[ -f "$POL" ] || { echo "找不到策略 $POL —— 先在 conda 里跑 scripts/export_npz.py"; exit 1; }
[ -f "$SCN" ] || { echo "找不到场景 $SCN"; exit 1; }

pkill -x stonefish_simul 2>/dev/null
sleep 1
# ros2 的守护进程偶尔卡在旧状态（topic list 只剩 /rosout），重启它最省事
ros2 daemon stop >/dev/null 2>&1

if [ "$GUI" = "1" ]; then
  ros2 run stonefish_ros2 stonefish_simulator "$SF_DIR" "$SCN" 100 "$W" "$H" "$QUALITY" \
    > /tmp/sf_demo.log 2>&1 &
else
  ros2 run stonefish_ros2 stonefish_simulator_nogpu "$SF_DIR" "$SCN" 100 \
    > /tmp/sf_demo.log 2>&1 &
fi
SF_PID=$!
NODE_PID=""
RV_PID=""

cleanup() {
  echo
  echo "收尾……"
  [ -n "$NODE_PID" ] && kill "$NODE_PID" 2>/dev/null
  [ -n "$RV_PID" ] && kill "$RV_PID" 2>/dev/null
  kill "$SF_PID" 2>/dev/null
  pkill -x stonefish_simul 2>/dev/null
  wait 2>/dev/null
}
trap cleanup EXIT INT TERM

echo "启动 Stonefish（GUI=$GUI）……日志 /tmp/sf_demo.log"
have_topic() { ros2 topic list --no-daemon 2>/dev/null | grep -qx "/girona500/odometry"; }
for _ in $(seq 1 60); do
  have_topic && break
  sleep 1
done
if ! have_topic; then
  echo "60 s 内没等到 /girona500/odometry，看 /tmp/sf_demo.log："
  tail -20 /tmp/sf_demo.log
  exit 1
fi
sleep 2   # 让车先安静下来（负浮力会先沉一点，节点起始深度取这一刻的值）

# shellcheck disable=SC2086
/usr/bin/python3 ros2/auv_sf_track_node.py --policy "$POL" $NODE_ARGS &
NODE_PID=$!

if [ "$RV" = "1" ] && [ -n "${DISPLAY:-}" ]; then
  rviz2 -d ros2/auv_sf_track.rviz > /tmp/rviz_demo.log 2>&1 &
  RV_PID=$!
  echo "RViz 已启动（Fixed Frame=map，看 /auv_sf/markers 与 TF）"
else
  echo "跳过 RViz（RV=$RV DISPLAY=${DISPLAY:-<空>}）"
fi

echo "策略节点运行中；关闭本终端或 Ctrl-C 结束（会一并关掉仿真与 RViz）"
wait "$NODE_PID"
