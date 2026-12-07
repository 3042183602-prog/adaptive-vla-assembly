#!/bin/bash
# M4.1 Stage 2 - full T2/T4 run. One Isaac process at a time.
set -u
PY=/home/student4/IsaacLab/env_isaaclab/bin/python
DIR=/home/student4/experiments/M4_1_FACTORY_ABC/02_factory_variants
OUT=/home/student4/results/M4_1/factory_variants
cd "$DIR" || exit 1
mkdir -p "$OUT/friction_verification" "$OUT/smoke_ppo" "$OUT/logs"

log() { echo "=== $(date -u +%FT%TZ) $*"; }

# 1) reference run at the nominal friction: frozen PPO, 2 episodes, freezes the action sequence
log "START smoke FR0750_E00"
"$PY" smoke_ppo.py --env-id FR0750_E00 --out-dir "$OUT" --episodes 2 --write-reference \
  > "$OUT/logs/smoke_FR0750_E00.log" 2>&1
log "END smoke FR0750_E00 rc=$?"

# 2) friction verification probe, one representative per friction level (needs the reference)
for ID in FR0150_E00 FR0300_E00 FR0500_E00 FR0750_E00 FR1000_E00 FR1250_E00; do
  log "START probe $ID"
  "$PY" friction_probe.py --env-id "$ID" --out-dir "$OUT" > "$OUT/logs/probe_$ID.log" 2>&1
  log "END probe $ID rc=$?"
done

# 3) frozen-PPO smoke on the low / mid / high friction variants
for ID in FR0150_E00 FR0300_E00 FR1250_E00; do
  log "START smoke $ID"
  "$PY" smoke_ppo.py --env-id "$ID" --out-dir "$OUT" --episodes 2 \
    > "$OUT/logs/smoke_$ID.log" 2>&1
  log "END smoke $ID rc=$?"
done

log "ALL DONE"
