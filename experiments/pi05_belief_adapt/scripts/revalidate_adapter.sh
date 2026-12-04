#!/bin/bash
# PI05-BELIEF-ADAPT-0 / T0.1 - re-run the PI05-ZERITH-ADAPT-1 dataset validation end to end.
#
# The ADAPT-1 report claims 19/19 checks passed.  This task requires that claim to be re-established
# now rather than quoted, so the UNCHANGED validation script is executed again against the same
# 79-episode dataset, with the local pi05_base checkpoint as the inference model (the ADAPT-1 run used
# pi05_droid from GCS; the initialisation decision has since changed to pi05_base, so the re-check also
# confirms that the deployable pi0.5 checkpoint of record can drive the pipeline).
set -euo pipefail
W="$HOME/experiments/pi05_zerith_workspace"
OUT="$HOME/experiments/pi05_belief_adapt"
PY=/dev/shm/pi05_venv/bin/python
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# The ADAPT-1 script builds its inference policy with the default TrainConfig assets_base_dir ("./assets"),
# so it has to run from the workspace root that contains assets/pi05_zerith/zerith_m3_11_0.
cd "$W"

$PY "$HOME/experiments/pi05_zerith_adapter/scripts/validate_dataset.py" \
  --repo-id zerith/m3_11_0_peg_in_hole_full \
  --root "$W/datasets/zerith/m3_11_0_peg_in_hole_full" \
  --source-index "$W/datasets/zerith/m3_11_0_peg_in_hole_full_source_index.json" \
  --ckpt "$W/checkpoints/openpi-assets/checkpoints/pi05_base" \
  --assets-root "$W/assets" \
  --out "$OUT/results/revalidate_adapter_t0_1.json" \
  2>&1 | tee "$OUT/logs/revalidate_adapter.log"
echo "=== REVALIDATION DONE"
