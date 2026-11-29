# Agent 6 Acceptance: Agent 4 Learning-Model Delivery

Status: **CONDITIONAL**
Date: 2026-11-27
Source: independent Agent 6 run, transcribed by the main integrator after Agent 6
stopped before writing this file. The checks and numbers below are Agent 6's
own execution, not Agent 4's claims. Final-tree re-runs after the code freeze
were added where Agent 6 flagged a verification race.

## Verdict

The learning-model infrastructure passes its CPU smoke, dataset-contract,
training-plumbing, and deployment-static checks. It is **not** evidence of a
real visual assembly policy: there is no target expert trajectory dataset and
no accessible Isaac Lab/CUDA host. A four-episode synthetic fixture was used
only for plumbing and is not capability evidence.

## Per-check

| Check | Result | Evidence |
|---|---|---|
| Smoke regression | PASS | Exact 50-step run reproduced initial loss 0.48857972025871277, final 0.320936918258667, loss delta 0.16764280200004578; grad first/last/min/max/mean 0.21293850243091583 / 0.5646530389785767 / 0.12092337757349014 / 0.8681731820106506 / 0.3660490237176418; 50/50 nonzero. |
| Checkpoint reload | PASS | outputs_identical=True, max_abs_diff=0.0, state_dict identical, optimizer loaded; original ckpt_smoke.pt still loads with current vision_policy.py. |
| Dataset contract | PASS after final re-run | python -m unittest models.test_real_dataset -v: 15/15 PASS in 0.282 s. Episode-disjoint splits, train-only stats, no privileged_state in __getitem__, canonical 30-D proprio, native >=256 enforcement. |
| Real training plumbing | PASS (plumbing only) | Four-episode 256x256 fixture, 2 epochs, 2 train / 1 val / 1 test. Epoch 1 train 1.020270, val 7.838191, test 21.200475; epoch 2 train 0.872239, val 7.856992, test 21.228116. CNN/proprio/fusion/head gradients all present and nonzero. |
| Action contract | PASS | Isaac Lab release/3.0.0 source: 6-D Box(-inf,inf), position threshold 0.02 m, rotation threshold 0.097 rad, EMA 0.2, position target clip +/-0.05 m. Static inspection: no tanh/clip in policy action path. Final re-run: normalize/denormalize roundtrip max diff 0.0 on values outside [-1,1]. |
| Observation preprocessing | PASS after final re-run | Training _prepare_inputs and deployment policy_action produced bitwise-equal raw actions (max diff 0.0); 19-D official policy obs reconstructed the 30-D proprio exactly; perturbing privileged obs[0:3] did not change the proprio input. |
| Visual ablation readiness | PASS | run_visual_ablation.py --dry-run: four commands share root, split, image size, epochs, batch size, LR, weight decay, seed, shuffle seed, device, and min-train-episodes; only ablation and run name differ. |
| Data leakage | PASS | Episode-level disjoint splits; stats computed from train split only. |
| Action-normalization error | PASS | Train-only stats recorded with fit_split=train; roundtrip verified; no clipping in deployment path. |
| Privileged-state leakage | PASS | privileged_state absent from sample; excluded from 30-D proprio; privileged obs slice invariant test passed. |
| CNN participation | PASS for the full model | CNN gradient group nonzero in both epochs. This does not prove visual grounding or benefit. |
| Synthetic misrepresentation | PASS | metrics set formal_capability_evaluation=false; fixture is labeled plumbing-only; no real policy or success rate claimed. |

## Bugs / findings

- No confirmed functional bug.
- One verification race occurred: train_real.py gained a failed-episode guard
  during Agent 6's run. Agent 6 observed the guard correctly rejecting a
  mixed-success fixture. Final-tree tests were re-run after code freeze and
  pass.
- The original smoke metrics file lacks the newer use_vision/use_proprio
  fields in its model block; numbers and checkpoint behavior are unchanged.

## Remaining blockers

1. No target Isaac Lab Factory PegInsert expert trajectory dataset (0 episodes,
   0 RGB frames).
2. No configured SSH/GPU host, no CUDA, no Isaac Lab/Isaac Sim installation.
3. Consequently: no real held-out evaluation, no closed-loop assembly episodes,
   and no assembly success rate. Do not promote fixture losses to capability.
