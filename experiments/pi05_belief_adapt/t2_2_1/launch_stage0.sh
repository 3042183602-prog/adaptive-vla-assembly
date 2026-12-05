#!/bin/bash
# T2.2.1 / Task 3 - Stage 0 collection launcher.
#
# THIS SCRIPT REFUSES TO RUN. Collection is not authorised in this milestone: the gap hook is off by
# default, the GPU driver is in a NVML driver/library mismatch, and the measured clearance has never been
# obtained. The script exists so that the command sequence is committed and reviewable, not so that it
# can be fired by accident.
set -euo pipefail
echo "=== Stage 0 collection launcher (T2.2.1) ==="
echo "NOT EXECUTED. Reasons:"
echo "  1. configs/t2_1/gap_hook.yaml has enabled: false (no authorised gap randomisation yet)"
echo "  2. nvidia-smi: Failed to initialize NVML: Driver/library version mismatch -> no simulator"
echo "  3. measured_clearance has never been MEASURED, so no environment can claim a clearance"
echo
echo "When those are resolved the sequence is:"
cat <<'STEPS'
  # 0) verify the allocation lists are the frozen ones
  python experiments/pi05_belief_adapt/t2_2_1/prepare_stage0.py
  # 1) pilot: 4 environments x 3 episodes x 3 arms = 36 episodes, then STOP and inspect
  GAP_HOOK__ENABLED=true python -m pe_lib.collect_stage0 \
      --allocation results/t2_2_1/stage0_allocation.json --which pilot \
      --store ~/experiments/pi05_belief_adapt/stage0_store
  # 2) integrity gate before looking at any number
  python experiments/pi05_belief_adapt/t2_2_1/check_stage0_data.py ~/experiments/pi05_belief_adapt/stage0_store
  # 3) only if step 2 exits 0: the formal 540-episode run
STEPS
exit 2
