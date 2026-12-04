#!/bin/bash
# PI05-BELIEF-ADAPT-0 / T1 - everything that runs after the A1 training loop finishes.
#  1. a real --resume test on a COPY of the final checkpoint (2 extra steps)
#  2. the one-shot test evaluation A0 vs A1
#  3. figures 3, 4 and the summary/metrics JSONs
set -uo pipefail
OUT="$HOME/experiments/pi05_belief_adapt"
PY=/dev/shm/pi05_venv/bin/python
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$OUT"

echo "===== 1. resume test"
BK="$OUT/checkpoints/pi05_belief_zerith"
rm -rf "$BK/lora_a1_resume_test"
cp -r "$BK/lora_a1" "$BK/lora_a1_resume_test"
$PY -u scripts/train_lora.py --config configs/train_a1.yaml --resume --tag resume_test \
    --max-steps 3002 > logs/resume_test.log 2>&1
echo "resume exit=$?"
grep -E "resumed from step|^step" logs/resume_test.log | tail -4

echo "===== 2. evaluation A0 vs A1 on the test block"
$PY -u scripts/eval_policies.py --ckpt-dir "$BK/lora_a1_best" \
    --out "$OUT/results/eval_a0_a1.json" --tag a1 > logs/eval_a0_a1.log 2>&1
echo "eval exit=$?"
tail -5 logs/eval_a0_a1.log

echo "===== 3. figures + summary"
$PY -u scripts/make_figures.py > logs/figures.log 2>&1
tail -6 logs/figures.log
$PY -u scripts/build_summary.py > logs/summary.log 2>&1
tail -20 logs/summary.log

echo "===== disk + checkpoints"
df -h / | tail -1
du -sh "$BK"/* 2>/dev/null
echo "===== FINISH T1 DONE"
