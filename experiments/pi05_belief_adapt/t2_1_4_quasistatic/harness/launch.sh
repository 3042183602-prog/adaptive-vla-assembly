#!/usr/bin/env bash
# T2.1.4 launcher - one Isaac Sim process at a time, GPU 0 only, detached with setsid.
#
#   usage: launch.sh <level> <phase> [tag]
#
# Guards (ps/pgrep are unusable on this host - they block for minutes):
#   * refuses to start if any /tmp/t214_*.log was written in the last 120 s, i.e. another
#     T2.1.4 Isaac process is (almost certainly) still running,
#   * pins CUDA_VISIBLE_DEVICES=0.  GPU 1 is never used by this stage,
#   * answers the Omniverse EULA prompt through stdin and ACCEPT_EULA.
set -uo pipefail
LEVEL="${1:?level}"; PHASE="${2:?phase}"; TAG="${3:-run1}"
EXP=/home/student4/experiments/pi05_belief_adapt/t2_1_4_quasistatic
LOG=/tmp/t214_${PHASE}_${LEVEL}_${TAG}.log

BUSY=0
for f in /tmp/t214_*.log; do
  [ -e "$f" ] || continue
  if [ $(( $(date +%s) - $(stat -c %Y "$f") )) -lt 120 ]; then
    echo "REFUSE: $f was written <120 s ago; another T2.1.4 run is active"
    BUSY=1
  fi
done
[ "$BUSY" -eq 0 ] || exit 4
[ -e "$LOG" ] && mv "$LOG" "$LOG.prev.$(date +%s)"

cd ~/IsaacLab || exit 5
nohup setsid bash -c "printf \"Yes\\n\" | env ACCEPT_EULA=Y CUDA_VISIBLE_DEVICES=0 \
  ~/IsaacLab/env_isaaclab/bin/python $EXP/harness/t214_run.py \
  --level $LEVEL --phase $PHASE --tag $TAG > $LOG 2>&1" > /dev/null 2>&1 &
sleep 8
echo "launched level=$LEVEL phase=$PHASE tag=$TAG log=$LOG gpu=0"
