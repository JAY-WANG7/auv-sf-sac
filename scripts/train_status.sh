#!/usr/bin/env bash
# 看训练进度：./scripts/train_status.sh [日志文件名，默认 logs/ua8_1m.txt]
set -u
cd "$(dirname "$0")/.."
LOG=${1:-logs/ua8_1m.txt}
[ -f "$LOG" ] || { echo "没有 $LOG"; exit 1; }

TOTAL=$(grep -oE "total_timesteps[^0-9]*[0-9]+" "$LOG" | grep -oE "[0-9]+$" | head -1)
TOTAL=${TOTAL:-1000000}
last=$(grep -E "global_step=" "$LOG" | tail -1 | sed -E 's/global_step=([0-9]+).*/\1/')
last=${last:-0}
snaps=$(grep -c "model saved to" "$LOG")
sps=$(grep -E "^SPS: " "$LOG" | tail -1 | awk '{print $2}')
done_file=$(ls runs/*"$(basename "$LOG" .txt)"*/"$(basename "$LOG" .txt)".cleanrl_model 2>/dev/null | tail -1)

printf "日志:      %s\n" "$LOG"
printf "进度:      %s / %s  (%.1f%%)\n" "$last" "$TOTAL" "$(awk -v a="$last" -v b="$TOTAL" 'BEGIN{print 100*a/b}')"
printf "SPS:       %s\n" "${sps:-?}"
printf "快照:      %s 个（每 50k 存一个）\n" "$snaps"
if pgrep -f "exp-name $(basename "$LOG" .txt)" >/dev/null; then
  printf "进程:      还在跑\n"
else
  printf "进程:      已退出\n"
fi
if [ -n "$done_file" ]; then
  printf "结论:      ✅ 已跑完，最终模型 %s\n" "$done_file"
elif tail -3 "$LOG" | grep -qE "Traceback|Error"; then
  printf "结论:      ❌ 崩了，日志末尾有报错\n"
else
  printf "结论:      进行中\n"
fi
