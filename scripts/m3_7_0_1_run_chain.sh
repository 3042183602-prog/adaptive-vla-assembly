#!/bin/bash
# M3.7.0.1 overnight chain: wait for the running pilot, gate it, run the formal 80 episodes,
# then compute the statistics. Every stage writes its own log under data/m3_7_0_1/.
# Safe to re-run: completed roles are skipped (--resume) and the pilot gate is re-checked.
set -u
cd /home/student4/adaptive_vla_assembly || exit 1
PY=~/IsaacLab/env_isaaclab/bin/python
LOG=data/m3_7_0_1/logs_chain.out
say() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

say "chain start"
# 1. wait for any pilot that is already running (never two Isaac instances at once)
while pgrep -f "m3_7_0_1_constant_bias.py --mode pilot" > /dev/null; do sleep 20; done
say "pilot process finished"

# 2. hard gate on the pilot acceptance checks
if ! $PY - <<'EOF'
import json, sys
p = "data/m3_7_0_1/pilot_check.json"
try:
    d = json.load(open(p))
except Exception as exc:
    print("no pilot_check.json:", exc); sys.exit(1)
print("pilot PASSED =", d.get("PASSED"), "failed:", d.get("failed_checks"))
sys.exit(0 if d.get("PASSED") else 1)
EOF
then
  say "PILOT GATE FAILED - formal experiment NOT run"
  exit 3
fi
say "pilot gate passed"

# 3. formal experiment (2 scenes x 10 seeds x A/A2/B/C = 80 episodes)
$PY scripts/m3_7_0_1_constant_bias.py --mode formal --resume >> "$LOG" 2>&1
rc=$?
say "formal exited rc=$rc"
if [ $rc -ne 0 ]; then
  say "formal run did not complete cleanly - stopping before the statistics"
  exit $rc
fi

# 4. statistics, curves, verdicts
$PY scripts/m3_7_0_1_analysis.py --tag-prefix m3701_formal >> "$LOG" 2>&1
say "analysis exited rc=$?"
say "chain end"
