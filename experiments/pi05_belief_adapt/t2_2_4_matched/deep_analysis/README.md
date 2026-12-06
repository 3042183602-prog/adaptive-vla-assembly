# T2.2.4 deep attribution — reproduction

## What this is

A read-only statistical attribution of the two T2.2.4 runs. **No checkpoint is loaded and no
forward pass is run.** Inputs are stored evaluation JSON/CSV, stored training curves, and the stored
test targets (used only for target-variance weights and environment attributes).

The task brief's numbers (1.43%, raw -12.24%, per-seed +3.17/+3.35/-2.38, dims 17/5/15/6,
content control 5.8-7.0%) are exactly commit **b1d14fb** ("mask-identical"). The current HEAD
**da740d0** is a different sequence construction: A has all 33 valid steps, B is left-padded and the
current token is always at index 32. It gives 1.66% normalized and +3.96% raw. Both are analysed;
the report labels the first BRIEF/as-cited and the second HEAD.

## Run

From the repository root:

    bash experiments/pi05_belief_adapt/t2_2_4_matched/deep_analysis/run_all.sh

or, step by step:

    python3 experiments/pi05_belief_adapt/t2_2_4_matched/deep_analysis/run_deep_analysis.py
    python3 experiments/pi05_belief_adapt/t2_2_4_matched/deep_analysis/verify_outputs.py
    python3 experiments/pi05_belief_adapt/t2_2_4_matched/deep_analysis/make_sha256sums.py

The old run is read with "git show b1d14fb:<path>"; it is never checked out and no existing file is
modified. The current run is read from the working tree.

## Outputs

- "results/t2_2_4/deep/*.json", "*.csv" — machine-readable results.
- "results/t2_2_4/deep/13_verification.json" — 29 internal checks (expect overall PASS).
- "results/t2_2_4/deep/SHA256SUMS.txt" — hashes of every new artifact.
- "docs/T2.2.4_DEEP_ANALYSIS.md" — Chinese report.

## Fixed statistics

- Primary unit: environment (24 test environments), paired A/B.
- Bootstrap: 10,000 resamples, seed 20260702, percentile 95% CI.
- Permutations: 10,000, seed 20260702 (Kendall uses 20260703).
- LOO bootstrap: 23 remaining environments, 10,000 resamples, seed 20260702+1000+i.
- Weighted bootstrap: 10,000 resamples, seed 20260702+77.
- All 24 environments have exactly 148 transitions, so equal-environment and sample-count weighting
  are algebraically identical.

## Blocked by missing artifacts

- Per-transition predictions / signed errors are not stored ("jsonable_metrics" drops
  "per_sample_mse_normalized"). Therefore per-sample target-variance weighting, per-dimension bias,
  per-dimension correlation, and transition-level inference are **BLOCKED**. Re-running inference is
  forbidden by the task, so they are not estimated.
- Exact causal attribution of the 7.46% -> 1.43% drop (action_policy history vs direct current path
  vs GRU placement) is **BLOCKED** without retraining matched variants.
