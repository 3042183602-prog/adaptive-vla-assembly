#!/bin/bash
# Stage 0 post-acquisition pipeline: validate -> pull -> build -> train -> integration.
# Run from the repo root after the probe sweep finishes.
set -eu
REPO="/srv/drone/Desktop/零次方/adaptive_vla_assembly"
REMOTE_RES=/home/student4/results/stage0
LOCAL_RES="$REPO/results/stage0"
PY=python3

echo "=== 1. validate on the server (reads the real files in place) ==="
ssh m361-lab "cd /home/student4/experiments/pi05_belief_adapt/stage0 && /home/student4/IsaacLab/env_isaaclab/bin/python stage0_validate.py" \
  | tee "$LOCAL_RES/validation_stdout.json"

echo "=== 2. pull the dataset (probe + registry + validation) ==="
mkdir -p "$LOCAL_RES"
rsync -a --info=progress2 m361-lab:$REMOTE_RES/probe/      "$LOCAL_RES/probe/"
rsync -a m361-lab:$REMOTE_RES/registry/                    "$LOCAL_RES/registry/"
rsync -a m361-lab:$REMOTE_RES/validation.json              "$LOCAL_RES/"

echo "=== 3. build the belief dataset ==="
cd "$REPO/experiments/pi05_belief_adapt/stage0/belief"
STAGE0_RESULTS="$LOCAL_RES" $PY stage0_belief.py build --probe "$LOCAL_RES/probe" --out "$LOCAL_RES/belief"

echo "=== 4. causality / leakage tests ==="
STAGE0_RESULTS="$LOCAL_RES" $PY test_causality.py --probe "$LOCAL_RES/probe" --work /tmp/stage0_causality \
  | tee "$LOCAL_RES/belief/causality_report.json"

echo "=== 5. train A/B/C + capacity-matched arms ==="
STAGE0_RESULTS="$LOCAL_RES" $PY stage0_belief.py train --data "$LOCAL_RES/belief/dataset.npz" \
  --out "$LOCAL_RES/belief" | tee "$LOCAL_RES/belief/train_stdout.json"

echo "=== 6. VLA offline integration check ==="
STAGE0_RESULTS="$LOCAL_RES" $PY vla_offline_integration.py --belief "$LOCAL_RES/belief" \
  --probe "$LOCAL_RES/probe" --dataset "$LOCAL_RES/belief/dataset.npz" \
  --out "$LOCAL_RES/belief/vla_offline_integration.json" \
  | tee "$LOCAL_RES/belief/integration_stdout.json"

echo "=== DONE ==="
