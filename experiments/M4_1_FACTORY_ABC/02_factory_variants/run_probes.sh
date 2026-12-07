#!/bin/bash
# M4.1 Stage 2 - run the friction verification probe for one representative env per friction level.
# One Isaac process at a time (GPU is shared with other agents).
set -u
PY=/home/student4/IsaacLab/env_isaaclab/bin/python
DIR=/home/student4/experiments/M4_1_FACTORY_ABC/02_factory_variants
OUT=/home/student4/results/M4_1/factory_variants
cd "$DIR" || exit 1
mkdir -p "$OUT/friction_verification" "$OUT/logs"
for ID in FR0150_E00 FR0300_E00 FR0500_E00 FR0750_E00 FR1000_E00 FR1250_E00; do
  echo "=== $(date -u +%FT%TZ) START $ID"
  "$PY" friction_probe.py --env-id "$ID" --out-dir "$OUT" > "$OUT/logs/probe_$ID.log" 2>&1
  echo "=== $(date -u +%FT%TZ) END $ID rc=$?"
done
echo "=== ALL PROBES DONE $(date -u +%FT%TZ)"
