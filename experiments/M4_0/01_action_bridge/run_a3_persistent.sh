#!/bin/bash
# Remaining A3 environments against one persistent pi05 server (port 47811).
# One Isaac process per environment; hard exit in run_closed_loop.py.
set -u
EP=${1:-1}
STEPS=${2:-149}
PORT=${3:-47811}
ROOT=/home/student4/results/M4_0/trackA/a3_baseline
CODE=/home/student4/experiments/M4_0/01_action_bridge
ENVS="${A3_ENVS:-L040_S2 L070_S0 L070_S1 L070_S2 L130_S0 L130_S1 L130_S2 L260_S0 L260_S1 L260_S2 L700_S0 L700_S1 L700_S2}"
for E in $ENVS; do
  D="$ROOT/$E"
  mkdir -p "$D/logs"
  TD="/tmp/carb_m4_a3p_${E}_$$"
  mkdir -p "$TD"
  echo "[campaign-p] $(date -Is) env=$E port=$PORT episodes=$EP"
  timeout -s KILL 900 env CARB_TMPDIR="$TD" CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES \
    /home/student4/IsaacLab/env_isaaclab/bin/python "$CODE/run_closed_loop.py" \
    --env-ids "$E" --out-dir "$D" --episodes "$EP" --max-steps "$STEPS" \
    --tag a3 --server-port "$PORT" > "$D/logs/campaign.log" 2>&1
  RC=$?
  echo "[campaign-p] $(date -Is) env=$E rc=$RC"
  sleep 2
done
echo "[campaign-p] DONE $(date -Is)"
