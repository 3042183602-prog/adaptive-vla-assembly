#!/bin/bash
# M4.0 Track A / A3 campaign: one fresh Isaac process AND one fresh pi0.5 server per
# physical environment.  The server is single-threaded; a fresh server removes any chance
# that a crashed Isaac client leaves a half-read localhost connection that stalls the next
# environment.  A1 weights are read-only and unchanged.
# Usage: bash run_a3_campaign.sh [episodes_per_env] [max_steps]
set -u
EP=${1:-10}
STEPS=${2:-149}
ROOT=/home/student4/results/M4_0/trackA/a3_baseline
CODE=/home/student4/experiments/M4_0/01_action_bridge
PI05=/home/student4/experiments/pi05_belief_adapt/m3_13/pi05
DEFAULT_ENVS="L020_S0 L020_S1 L020_S2 L040_S0 L040_S1 L040_S2 L070_S0 L070_S1 L070_S2 L130_S0 L130_S1 L130_S2 L260_S0 L260_S1 L260_S2 L700_S0 L700_S1 L700_S2"
ENVS="${A3_ENVS:-$DEFAULT_ENVS}"
mkdir -p "$ROOT"
IDX=0
for E in $ENVS; do
  IDX=$((IDX+1))
  D="$ROOT/$E"
  SD="$D/server"
  mkdir -p "$D/logs" "$SD"
  PORT=$((48100+IDX))
  TD="/tmp/carb_m4_a3_${E}_$$_${IDX}"
  mkdir -p "$TD"
  rm -f "$SD/ready.json"
  echo "[campaign] $(date -Is) env=$E port=$PORT episodes=$EP steps=$STEPS"
  nohup setsid env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
    /dev/shm/pi05_venv/bin/python "$PI05/pi05_server.py" --port "$PORT" \
    --ready-file "$SD/ready.json" > "$SD/server.log" 2>&1 < /dev/null &
  SPID=$!
  READY=0
  for i in $(seq 1 90); do
    if [ -f "$SD/ready.json" ]; then READY=1; break; fi
    sleep 2
  done
  if [ "$READY" != "1" ]; then
    echo "[campaign] $(date -Is) env=$E SERVER_NOT_READY"
    kill -9 "$SPID" 2>/dev/null || true
    continue
  fi
  timeout -s KILL 1800 env CARB_TMPDIR="$TD" CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES \
    /home/student4/IsaacLab/env_isaaclab/bin/python "$CODE/run_closed_loop.py" \
    --env-ids "$E" --out-dir "$D" --episodes "$EP" --max-steps "$STEPS" \
    --tag a3 --server-port "$PORT" > "$D/logs/campaign.log" 2>&1
  RC=$?
  kill -9 "$SPID" 2>/dev/null || true
  sleep 2
  echo "[campaign] $(date -Is) env=$E rc=$RC"
done
echo "[campaign] DONE $(date -Is)"
