#!/bin/bash
set -u
PY=/home/student4/IsaacLab/env_isaaclab/bin/python
DIR=/home/student4/experiments/M4_1_FACTORY_ABC/02_factory_variants
OUT=/home/student4/results/M4_1/factory_variants
cd "$DIR" || exit 1
for ID in FR0300_E00 FR1250_E00; do
  ok=0
  for t in 1 2 3; do
    timeout 420 "$PY" g12_probe.py --env-id "$ID" --out-dir "$OUT" > "$OUT/logs/g12_$ID.log" 2>&1
    rc=$?
    echo "$(date -u +%FT%TZ) $ID try=$t rc=$rc"
    if [ $rc -eq 0 ]; then ok=1; break; fi
  done
  echo "$(date -u +%FT%TZ) $ID ok=$ok"
done
"$PY" g12_aggregate.py --out-dir "$OUT" > "$OUT/logs/g12_aggregate.log" 2>&1
"$PY" g13_audit.py --out-dir "$OUT" > "$OUT/logs/g13_audit.log" 2>&1
"$PY" aggregate_smoke.py --out-dir "$OUT" > "$OUT/logs/aggregate_smoke.log" 2>&1
"$PY" aggregate_verification.py --out-dir "$OUT" > "$OUT/logs/aggregate_verification.log" 2>&1
"$PY" finalize_manifest.py --out-dir "$OUT" --code-dir "$DIR" > "$OUT/logs/finalize.log" 2>&1
echo "$(date -u +%FT%TZ) FIXUP DONE"
