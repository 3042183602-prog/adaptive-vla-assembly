#!/bin/bash
# M3.2.3 watcher: waits for the R5 collector to finish, restarts it if it died
# prematurely (resumable), then runs the acceptance script. Writes marker files
# so that no agent has to sit in a polling loop.
set -u
LOG=/home/student4/m3_2_3_r5_collect.log
PY=/home/student4/IsaacLab/env_isaaclab/bin/python
COLL=/home/student4/adaptive_vla_assembly/scripts/m3_2_3_collect_r5.py
CKPT=/home/student4/IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth
DONE=/home/student4/m3_2_3_WATCH_DONE
FAILED=/home/student4/m3_2_3_WATCH_INCOMPLETE
PROGRESS=/home/student4/m3_2_3_WATCH_PROGRESS
cd /home/student4/IsaacLab || exit 1
export OMNI_KIT_ACCEPT_EULA=YES

attempts=0
while true; do
  while pgrep -f "m3_2_3_collect_r5.py --mode collect" > /dev/null; do
    n=$(grep -cE 'EPISODE ' "$LOG" 2>/dev/null || echo 0)
    echo "ts=$(date -u +%FT%TZ) episodes=$n attempts=$attempts" > "$PROGRESS"
    sleep 60
  done
  n=$(grep -cE 'EPISODE ' "$LOG" 2>/dev/null || echo 0)
  if grep -q COLLECT_DONE "$LOG" 2>/dev/null && [ "$n" -ge 90 ]; then
    echo "collector finished with $n episodes; running acceptance" > "$DONE"
    "$PY" /home/student4/adaptive_vla_assembly/scripts/m3_2_3_accept.py > /home/student4/m3_2_3_accept.log 2>&1
    echo "ACCEPT_RC=$?" >> "$DONE"
    echo "ts=$(date -u +%FT%TZ)" >> "$DONE"
    exit 0
  fi
  attempts=$((attempts + 1))
  if [ "$attempts" -gt 3 ]; then
    {
      echo "INCOMPLETE after $attempts attempts, episodes=$n, ts=$(date -u +%FT%TZ)"
      echo "--- last 60 log lines ---"
      tail -60 "$LOG" 2>/dev/null
    } > "$FAILED"
    exit 2
  fi
  echo "restart attempt $attempts at $(date -u +%FT%TZ): collector not running, episodes=$n" >> /home/student4/m3_2_3_watch.log
  nohup setsid "$PY" "$COLL" --mode collect --ckpt "$CKPT" --out /home/student4/m3_2_3_r5 --device cuda:0 \
    >> "$LOG" 2>&1 < /dev/null &
  disown
  sleep 45
done
