# T2.1.4 progressive clearance identification

This directory contains the analysis code for the T2.1.4 three-class
(tight / nominal / loose) identification experiment. It reads the existing
T2.1.4 artifacts under results/t2_1_4/ as immutable inputs and writes new
artifacts only to results/t2_1_4/identification/.

## Important data-inventory correction

The persistent store contains 45 episodes = 3 levels x 15, but those are
9 zero-offset episodes + 36 ramp episodes (3 levels x 12). Only the
200-um ramp episodes have 41 holds; the four scan amplitudes are 40/80/160/200
um with 9/17/33/41 holds. All 900 ramp holds are present and are used. The
brief's "45 ramp episodes, 41 holds each" is not what the data contains.

Within a level, every shorter scan is a bit-identical prefix of every longer
scan, and the three robot_reset_seed values produce bit-identical curves
(the arm is parked at z = 3 m). There is therefore one unique curve per
level, not 12 independent episodes. The grouped CV in this directory is
episode-grouped as required, but it is not evidence of environment-level
generalisation. This is stated in every result table and in the report.

## Commands

From the repository root:

    cd /srv/drone/Desktop/零次方/adaptive_vla_assembly

    # A. integrity (no plotting dependency)
    python3 experiments/pi05_belief_adapt/t2_1_4_quasistatic/identification/run_integrity.py

    # B. physics + plots (needs a matplotlib built for NumPy 2.x)
    MPLCONFIGDIR=/tmp/mplconfig \
      /tmp/t214plotenv/bin/python \
      experiments/pi05_belief_adapt/t2_1_4_quasistatic/identification/run_physics.py

    # C/D/E. progressive classification + learning curve + plots
    MPLCONFIGDIR=/tmp/mplconfig \
      /tmp/t214plotenv/bin/python \
      experiments/pi05_belief_adapt/t2_1_4_quasistatic/identification/run_identification.py

    # Convenience wrapper (honours PY and MPLCONFIGDIR)
    PY=/tmp/t214plotenv/bin/python \
      bash experiments/pi05_belief_adapt/t2_1_4_quasistatic/identification/run_all.sh

The host's system matplotlib 3.6.3 is ABI-incompatible with the installed
NumPy 2.5.1. A working local plotting environment was created with:

    python3 -m venv --system-site-packages /tmp/t214plotenv
    /tmp/t214plotenv/bin/pip install --no-deps "matplotlib>=3.9"

The analysis scripts import matplotlib at module import time, so use the
plot-capable interpreter for run_physics.py and run_identification.py.
run_integrity.py runs with plain python3.

## Outputs

All outputs are under results/t2_1_4/identification/:

- integrity_checks.json, hold_audit.csv, sha_manifest_check.csv
- physics_summary.json, physics_fits.csv, contact_summary.csv,
  contact_stiffness.csv, first_contact.csv, first_contact_summary.csv,
  failures_effect.csv, common_offset_repeatability.csv,
  slope_repeatability.csv, cross_process.json
- stage_information.csv, dataset_summary.json,
  learning_curve.csv, learning_curve_summary.json
- classification_metrics.csv, confusion_matrices.json,
  oof_predictions.csv, ablation_metrics.csv,
  loeo_metrics.csv, loeo_predictions.csv,
  physical_rule_folds.json, cv_folds_{early,mid,full}.json,
  class_separation.json, identification_answers.json,
  identification_summary.json
- fig_*.png
- SHA256SUMS.txt (generated after the report exists)

The human-readable report is docs/T2.1.4_IDENTIFICATION_REPORT.md.

## Protocol summary

- Stage budgets: early = prefix through 40 um (9 holds); mid = through 80 um
  (17 holds); full = through 200 um (41 holds).
- One row per episode prefix; 23 physical features (force, measured
  displacement, first-contact timing, slope, contact angle).
- StratifiedGroupKFold grouped by episode_id, shuffle seed 20241206;
  5 folds early/mid, 3 folds full (3 episodes per class).
- Imputer and scaler are fit inside each training fold; no test-fold
  statistics are used.
- Physical baselines are one-feature ordered threshold rules; class medians
  and thresholds are fit on the training fold only. Tied medians are merged.
- Bootstrap: 10,000 stratified episode resamples (within true class), seed
  20241206. CIs are conditional on the duplicated episode set.
- Ablation: 12 pre-registered feature sets x 2 model families x 3 stages.
- Leave-one-episode-out: 36 / 27 / 9 fits per method at early / mid / full.

## Reproducibility notes

- The raw CSV stores float64 values; features are rounded to a declared
  numerical floor (ROUND_UM=1e-6, ROUND_N=1e-6, ROUND_SLOPE=1e-8) so a
  classifier cannot exploit last-bit differences between otherwise identical
  simulator episodes.
- qc_only is included as an ablation to expose a measurement artifact:
  the unsettled-hold pattern correlates with the class. It must not be used
  as a deployment feature.
- No file under results/t2_1_4/ outside identification/ is written.
