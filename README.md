# Adaptive VLA for Precision Assembly

**Closed-loop vision-language-action policies for sub-millimetre peg-in-hole assembly in NVIDIA Isaac Lab, with an action-conditioned innovation predictor and strictly ablated baselines.**

[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-3.0-76B900)](https://isaac-sim.github.io/IsaacLab/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C)](https://pytorch.org/) [![Qwen3-VL](https://img.shields.io/badge/Qwen3--VL--4B-frozen%20backbone-6A5ACD)](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

---

## What this repository demonstrates

An end-to-end research chain where **every layer is validated by real simulation rollouts before the next layer is built** — no layer is justified by training loss alone:

```
Isaac Lab Factory (8 mm peg, micron clearance)
        |  official rl_games PPO  -> 20-episode eval: 95% success
        v
90 real perturbed expert episodes (3x3 design: 0/3/6 mm offset x 0/3/5 deg tilt)
        |  13,410 RGB frames - 30-D proprio - 6-D actions - 24-D privileged (never a policy input)
        +--------------> action-conditioned innovation predictor  (A/M/B/C/D/E ablation)
        v
VLA-BC  vs  Adaptive VLA (innovation-gated context)  vs  PPO -- closed-loop success rate
```

### Two real rollouts from the same expert policy

| 0 mm offset, 0° tilt — success | 0 mm offset, 5° tilt — failure |
|---|---|
| ![success](docs/assets/episode_success.gif) | ![failure](docs/assets/episode_fail_tilt5.gif) |

Same 8 mm peg, same policy, same nominal geometry: a 5° hole tilt is enough to turn
a 100% insertion into a jam. The 19-D proprio observation contains **no hole orientation**,
so the policy cannot perceive the disturbance it has to compensate — which is exactly the
motivation for the visual/adaptive part of this project.

### Results that are already settled

| Milestone | Question | Answer (measured) |
|---|---|---|
| Perturbation study | What actually breaks peg-in-hole? | **Tilt dominates.** `tilt=0`: 10/10 success at 0, 3 and 6 mm offset. `tilt=5 deg`: 0.1-0.2 success. |
| Innovation predictor (M3.2.4) | Does action conditioning help? | **Yes, significantly.** C (proprio+action) beats B (proprio only): dRMSE **-0.000732**, 95% CI [-0.001025, -0.000440], 86.7% of episodes improved. The gain concentrates on *dynamic* channels (`d_ee_angvel` -34.9%). |
| Innovation predictor (M3.2.4) | Does vision help on top of that? | **No, not in this form.** D vs C: +0.000288, CI crosses 0; a time-scrambled visual control (E) is statistically indistinguishable from D. Reported as a negative result. |
| VLA closed loop (M3.3) | Do the VLA policies execute the task? | Round 1: PPO **9/15**; VLA-BC **0/15**; Adaptive **0/15** (identical initial states, `MATCHING max_diff = 0.0 m`). |
| Root cause + fix (M3.3.1) | Why did BC fail, and does fixing it work? | The VLA was missing the official `fingertip_pos_rel_fixed` observation the expert consumes. Feeding it (33-D input) cut the first-step action error by **60%** and took closed-loop success at 0 mm/0° from **0/5 → 3/5** (PPO 5/5) — see [docs/M3.3.1_REPORT.md](docs/M3.3.1_REPORT.md). |
| Precision + action fidelity (M3.3.2) | What actually blocks the last millimetres? | **XY direction and magnitude**, not timing: on expert states within 2 mm the XY action cosine is 0.67 and its magnitude 76% of the expert's, while Z and rotation are reproduced almost exactly (cos 1.00 / 0.92). An XY gain of 1.15 (selected on dev seeds, 1.30 overshoots) lifts the 0 mm/0° closed loop to **4/5 = 80%** on five fresh seeds (PPO 5/5) — see [docs/M3.3.2_REPORT.md](docs/M3.3.2_REPORT.md). |

### Engineering highlights

- **Reproducible data contract**: 30-D proprio / 24-D privileged / official 6-D action semantics (x0.02 m, x0.097 rad, EMA alpha=0.2) frozen and audited; SHA-256 manifest over 90 episodes (arrays + meta + every RGB frame).
- **Temporal audit before training**: 13,320 transitions, exactly one terminal transition per episode, no cross-episode pairs, and `prev_actions` proven to be an EMA identity (fitted alpha = 0.2000, residual 7e-8) — so it is excluded from the prediction target instead of silently inflating scores.
- **Kinematic-shortcut control**: shows that `d_position ~= velocity x dt` already reaches the kinematic ceiling, so only the velocity-change channels can demonstrate real dynamics learning.
- **Fault-tolerant long runs**: a server-side watcher survives a Kit crash mid-run (auto-restart, resumable, no duplicated episodes), plus a 2-step field gate before any 90-episode collection.
- **Honest statistics**: episode (not frame) as the unit, Student-t intervals with the correct small-sample quantile, capacity-matched control arms, and explicit corrections when an earlier claim turned out to be an artefact of the wrong quantile.

## Repository layout

```
configs/       experiment configs (incl. the full M3.2.4 ablation spec)
models/        policies, predictors, data interfaces (pure PyTorch + numpy)
scripts/       collection, freezing/audit, feature extraction, ablation, training, closed-loop eval
docs/          per-milestone reports + debugging post-mortem
coordination/  project state and milestone status ledgers
data/          only small JSON/CSV/PNG results are committed (see .gitignore)
```

## Reproduce

```bash
# M3.1 official PPO baseline
bash scripts/train_ppo.sh

# M3.2.3 perturbed expert collection (single instance, resumable, auto-verified)
python scripts/m3_2_3_collect_r5.py --mode verify  --ckpt <PPO.pth> --out ~/m3_2_3_r5
python scripts/m3_2_3_collect_r5.py --mode collect --ckpt <PPO.pth> --out ~/m3_2_3_r5
python scripts/m3_2_3_accept.py

# M3.2.4 predictor ablation
python scripts/m3_2_4_freeze.py && python scripts/m3_2_4_audit.py
python scripts/m3_2_4_extract_vision.py          # 3.2 GB Qwen3-VL feature cache
python scripts/run_ablation.py --arms A,M,B,C,D,E --seeds 0,1,2 --epochs 60

# M3.3 training + closed-loop evaluation
python scripts/m3_3_train.py --mode bc       --seed 0 --epochs 80
python scripts/m3_3_train.py --mode adaptive --seed 0 --epochs 80
python scripts/m3_3_eval.py --policies ppo,bc,adaptive \
    --groups 0:0,3:3,3:5 --seeds 0,1,2,3,4 --tag round1
```

## Data contract (frozen)

- 30-D proprio: `joint_pos[7], joint_vel[7], fingertip_quat[4] (xyzw), ee_linvel[3], ee_angvel[3], prev_actions[6]`
- 24-D privileged: `fixed_pos[3], fixed_quat[4], held_pos[3], held_quat[4], fingertip_midpoint_pos[3], fingertip_midpoint_quat[4], fingertip_pos_rel_fixed[3]` — **never** a policy input
- Action semantics: `action[0:3] x 0.02 m`, `action[3:6] x 0.097 rad` (axis-angle); env-side EMA alpha = 0.2, position target clipped to +/-0.05 m
- Success: the official `info["logs_rew_curr_success"]` signal — reward is never used as a success label
- Quaternion convention: **(x, y, z, w)**

## Not in this repository

| Asset | Size | Why / how to rebuild |
|---|---|---|
| `data/m3_2_3_perturb/` | 249 MB | 90 real perturbed episodes, kept on the lab server; regenerate with the collector |
| `data/m3_2_4/feat/` | 3.2 GB | Qwen3-VL feature cache; `scripts/m3_2_4_extract_vision.py` rebuilds it in ~12 min |
| `*.pt` weights | ~40 MB | configs + fixed seeds + training scripts fully determine them |

## Notes on third-party components

Isaac Lab, Isaac Sim, rl_games and Qwen3-VL are used under their own licences and are **not** vendored here; only my own code, configs and measurement outputs are committed.

---

<sub>Author: newyi - 3042183602@qq.com - built with NVIDIA Isaac Lab 3.0 + PyTorch 2.11 + a frozen Qwen3-VL-4B backbone</sub>
