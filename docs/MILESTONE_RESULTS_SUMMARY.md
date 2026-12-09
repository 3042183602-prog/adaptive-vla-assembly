# Milestone results summary (M3.1 – M4.1)

This file keeps the per-milestone results that used to live in the top-level README, so that the
README can stay focused. Every row was measured in a real run; the milestone report in `docs/` is
the authority for the numbers and the exact protocol.

## What actually breaks peg-in-hole here

| Milestone | Question | Answer (measured) |
|---|---|---|
| Perturbation study | What actually breaks the insertion? | **Tilt dominates.** `tilt = 0`: 10/10 success at 0, 3 and 6 mm offset. `tilt = 5 deg`: 0.1–0.2 success. |
| Innovation predictor (M3.2.4) | Does action conditioning help? | **Yes, significantly.** C (proprio + action) beats B (proprio only): dRMSE **−0.000732**, 95% CI [−0.001025, −0.000440], 86.7% of episodes improved. The gain concentrates on *dynamic* channels (`d_ee_angvel` −34.9%). |
| Innovation predictor (M3.2.4) | Does vision help on top of that? | **No, not in this form.** D vs C: +0.000288, CI crosses 0; a time-scrambled visual control (E) is statistically indistinguishable from D. Reported as a negative result. |
| VLA closed loop (M3.3) | Do the VLA policies execute the task? | Round 1: PPO **9/15**; VLA-BC **0/15**; Adaptive **0/15** (identical initial states, `MATCHING max_diff = 0.0 m`). |
| Root cause + fix (M3.3.1) | Why did BC fail, and does fixing it work? | The VLA was missing the official `fingertip_pos_rel_fixed` observation the expert consumes. Feeding it (33-D input) cut the first-step action error by **60%** and took closed-loop success at 0 mm / 0° from **0/5 → 3/5** (PPO 5/5). |
| Precision + action fidelity (M3.3.2) | What blocks the last millimetres? | **XY direction and magnitude**, not timing: on expert states within 2 mm the XY action cosine is 0.67 and its magnitude 76% of the expert's, while Z and rotation are reproduced almost exactly (cos 1.00 / 0.92). An XY gain of 1.15 lifts the 0 mm / 0° closed loop to **4/5 = 80%** on five fresh seeds (PPO 5/5). |
| Frequency response (M3.12.0) | Is there a usable transfer function in the contact data? | **No.** Autocorrelation is a static offset (99.6% between-episode), only 1 of 4 frequency bands is excited, and spectral features add *negative* information over static geometry (R² 0.978 → 0.337); a time-shift control beats the real data. |
| Active probing (M3.12.1) | Can the robot excite the environment and learn from it? | Partially. 48 matched baseline/probe pairs (96 episodes, 0 aborts, success unchanged), probe excitation centroid 0.58 → 2.37 Hz with a measurable differential response (16.9 mm/unit lateral, 164 mm/unit vertical, FIR R² 0.15) — but the response carries **no** environment information beyond the visual prior (best +2.8%). |
| Closed-loop substrate (M3.13) | Can the H1/Factory substrate host the belief closed loop? | **Blocked** with layered evidence (no per-step pin, hole placement not applied). |
| Online belief in closed loop (M3.14-R2) | Is the belief online-consistent? | Online features bit-identical over 240 holds, 0 causality leaks, action sensitivity 5/5; but the C-vs-B comparison FAILED (C force integral +20–30%, μ drifts 51.7 → 141.4 µm against a truth of 22 µm, driven by 55.75% OOD rows). |
| Reliability + protocol alignment (M4.0 Track B) | Is the belief reliable across cells? | range-OOD **55.75% → 0%**, clearance MAE **93.8 → 37.2 µm** after re-deriving the protocol from the training split; uncertainty calibration fails (95% coverage 0.34–0.70). |
| Action bridge (M4.0 Track A) | Is the belief→action bridge faithful? | **bridge ≡ direct, max abs difference 0.0**; EMA/applied contract exact. |
| A1 LoRA baseline (M4.1 Stage 1) | Does the adapted π0.5 execute the Factory task? | **0/20** on the official success metric; execution completes but the task metric fails. |
| Friction identifiability (M4.1 G12) | Can friction be identified on this substrate? | Physical channel is readable; the **belief channel is degenerate** (`contact_level` constant 2.0, clearance 10⁴–10⁵× apart). Verdict recorded as **EXPLORATORY**, not a pass. |

## Engineering notes worth keeping

- **Data contract frozen and audited**: 30-D proprio / 24-D privileged (never a policy input) / official
  6-D action semantics (×0.02 m, ×0.097 rad, EMA α = 0.2); SHA-256 manifest over 90 episodes (arrays +
  meta + every RGB frame).
- **Temporal audit before training**: 13,320 transitions, exactly one terminal transition per episode, no
  cross-episode pairs, and `prev_actions` proven to be an EMA identity (fitted α = 0.2000, residual 7e-8)
  — so it is excluded from the prediction target instead of silently inflating scores.
- **Kinematic-shortcut control**: `d_position ≈ velocity × dt` already reaches the kinematic ceiling, so
  only velocity-change channels can demonstrate real dynamics learning.
- **Fault-tolerant long runs**: a server-side watcher survives a Kit crash mid-run (auto-restart,
  resumable, no duplicated episodes), plus a 2-step field gate before any 90-episode collection.
- **Honest statistics**: episode (not frame) as the unit, Student-t intervals with the correct
  small-sample quantile, capacity-matched control arms, and explicit corrections when an earlier claim
  turned out to be an artefact of the wrong quantile.

## Reproduce (the commands that were actually used)

```bash
# M3.1 official PPO baseline (Isaac Lab Factory, 512 envs)
bash scripts/train_ppo.sh

# M3.2.3 perturbed expert collection (resumable, auto-verified)
python scripts/m3_2_3_collect_r5.py --mode verify  --ckpt <PPO.pth> --out ~/m3_2_3_r5
python scripts/m3_2_3_collect_r5.py --mode collect --ckpt <PPO.pth> --out ~/m3_2_3_r5
python scripts/m3_2_3_accept.py

# M3.2.4 predictor ablation
python scripts/m3_2_4_freeze.py && python scripts/m3_2_4_audit.py
python scripts/m3_2_4_extract_vision.py
python scripts/run_ablation.py --arms A,M,B,C,D,E --seeds 0,1,2 --epochs 60

# M3.3 training + closed-loop evaluation
python scripts/m3_3_train.py --mode bc       --seed 0 --epochs 80
python scripts/m3_3_train.py --mode adaptive --seed 0 --epochs 80
python scripts/m3_3_eval.py --policies ppo,bc,adaptive \
    --groups 0:0,3:3,3:5 --seeds 0,1,2,3,4 --tag round1
```
