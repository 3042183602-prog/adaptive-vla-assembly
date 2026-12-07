#!/bin/bash
# M4.1 G12 + G13 run: identifiability probes, matched-seed frozen-PPO smoke, audits.
# One Isaac process at a time (shared GPU).
set -u
PY=/home/student4/IsaacLab/env_isaaclab/bin/python
DIR=/home/student4/experiments/M4_1_FACTORY_ABC/02_factory_variants
OUT=/home/student4/results/M4_1/factory_variants
cd "$DIR" || exit 1
mkdir -p "$OUT/g12" "$OUT/logs" "$OUT/smoke_ppo"
log() { echo "=== $(date -u +%FT%TZ) $*"; }

for ID in FR0150_E00 FR0300_E00 FR0500_E00 FR0750_E00 FR1000_E00 FR1250_E00; do
  log "START g12 $ID"
  "$PY" g12_probe.py --env-id "$ID" --out-dir "$OUT" > "$OUT/logs/g12_$ID.log" 2>&1
  log "END g12 $ID rc=$?"
done

# matched-seed frozen-PPO smoke: every level uses the SAME seed so episodes pair by index
for ID in FR0150_E00 FR0300_E00 FR0500_E00 FR0750_E00 FR1000_E00 FR1250_E00; do
  log "START smoke(matched seed) $ID"
  "$PY" smoke_ppo.py --env-id "$ID" --out-dir "$OUT" --episodes 3 --seed 20273601 \
    > "$OUT/logs/smoke_matched_$ID.log" 2>&1
  log "END smoke(matched seed) $ID rc=$?"
done

log "AGGREGATE"
"$PY" g12_aggregate.py --out-dir "$OUT" > "$OUT/logs/g12_aggregate.log" 2>&1
"$PY" g13_audit.py --out-dir "$OUT" > "$OUT/logs/g13_audit.log" 2>&1
"$PY" aggregate_smoke.py --out-dir "$OUT" > "$OUT/logs/aggregate_smoke.log" 2>&1
"$PY" aggregate_verification.py --out-dir "$OUT" > "$OUT/logs/aggregate_verification.log" 2>&1
"$PY" finalize_manifest.py --out-dir "$OUT" --code-dir "$DIR" > "$OUT/logs/finalize.log" 2>&1
log "ALL DONE"
