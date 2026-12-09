**English** | [中文](README_zh.md)

# Persistent Physical Belief for Adaptive VLA

**Can an embodied policy use its own interaction history to infer the physical parameters of an
unseen environment — and then use that belief to adapt a frozen vision-language-action policy?**

This repository is an independent research project on that question. It builds 30 independent
physics environments, collects 300 multi-episode interaction rollouts, trains a history-conditioned
**physical belief** estimator, adapts **π0.5** with LoRA, and evaluates the belief online against a
frozen VLA policy in Isaac Lab.

[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-3.0-76B900)](https://isaac-sim.github.io/IsaacLab/)[![π0.5 / OpenPI](https://img.shields.io/badge/%CF%800.5-OpenPI-6A5ACD)](https://github.com/Physical-Intelligence/openpi)[![JAX](https://img.shields.io/badge/JAX-online%20inference-9F7AEA)](https://jax.readthedocs.io/)[![LoRA](https://img.shields.io/badge/LoRA-1.53%25%20trainable-2F855A)](#44-%CF%8005-lora-adaptation-and-online-inference)

> **Read this first.** The *offline physical identification* result is solid and replicated; the
> *closed-loop task-level* claim is **not** established. Sections [4.1–4.4](#experimental-results)
> are measured and verified; [4.6](#46-what-is-not-yet-shown) lists exactly what is not. The online
> estimation improvement is **never** presented here as an assembly-success improvement.

---

## Project Overview

**Problem.** A pretrained VLA policy is frozen against the environment it was trained on. Real
assembly cells differ in ways a policy cannot see from a single observation: the actual bore
clearance, the friction coefficient, tiny fixture tilts. These parameters are *not observable from
one frame*, but they *are* identifiable from how the robot's own contacts evolve over time.

**Approach.** Give the policy a **persistent physical belief**: a compact, online-updated estimate
of the environment's hidden physical parameters, built from the observation **plus the history of
its own actions and contact outcomes**, and injected into a frozen π0.5 policy through a residual
adapter at action level.

**What is built and running.** The environment factory (30 physics environments), the interaction
collector, the LeRobot-format dataset, the GRU history encoder and belief head, the ablation and
capacity-matched controls, the π0.5 LoRA adaptation (A1), the JAX online inference path, the
ActionBridge into Isaac Lab, and the online feature-distribution (OOD) detector.

---

## Highlights

| # | Result | Status | Evidence |
|---|---|---|---|
| 1 | **Interaction history cuts clearance-estimation error in half on unseen environments.** Gap MAE **137.4 µm → 65.1 µm** (−53%; 60.1 µm with the recent-8-step variant) over 6 held-out environments, with a **capacity-matched control at 136.4 µm** proving the gain is not parameter count. | verified | `docs/STAGE0_REPORT.md` §10 |
| 2 | **The belief converges through interaction.** Grouped by "how many interactions the robot has seen", the history arm's error falls monotonically **138.7 → 21.3 µm** while the current-observation arm stays flat at 130–167 µm. | verified | `docs/STAGE0_REPORT.md` §10.1 |
| 3 | **π0.5 LoRA adaptation with a documented deviation.** A1 trains **52,153,376** parameters (**1.53%** of 3.40 B): LoRA factors 49,987,584 + action/state heads 2,165,792; the visual tower is frozen (the official recipe would train 466,957,072 = 13.7%, almost all in the SigLIP tower). | verified | `docs/PI05_BELIEF_ADAPT_T0_T1_REPORT.md` |
| 4 | **Real online inference at ~21 Hz.** π0.5 steady-state inference **0.0477 s median** (min 0.0473 / max 0.0494, 11 runs) against a 15 Hz control period (0.0667 s) → **1.40× timing margin**, driven end-to-end into the simulator's action pipeline. | verified | `docs/M3.13_PI05_INFERENCE.md` |
| 5 | **Protocol misalignment can be diagnosed and repaired.** An online feature-distribution detector flagged **55.75%** out-of-distribution rows on a second robot cell; after re-deriving the adaptation protocol from the training split, range-OOD dropped to **0%** and clearance MAE **93.8 → 37.2 µm**. | verified | `docs/M4.0_TRACKB_BELIEF_RELIABILITY.md` |

---

## System Architecture

Implemented components are solid boxes; the research question that is still open is dashed.

```mermaid
flowchart LR
  E["30 physics environments<br/>6 clearance levels x 5 slots<br/>independent USD + SHA256"] --> C["Interaction collector<br/>10 back-to-back episodes/env"]
  C --> D["Dataset: 300 episodes<br/>13,116 contact holds x 77 features<br/>18 / 6 / 6 environment split"]
  D --> H["History encoder (GRU)<br/>models/temporal_context.py"]
  D --> A["Current observation arm<br/>(ablation baseline)"]
  H --> B["Physical belief<br/>clearance mu, tilt, contact state"]
  A --> B
  B --> R["Residual adapter<br/>models/action_adapter.py"]
  V["frozen pi0.5 + LoRA A1<br/>52.15 M trainable (1.53%)"] --> AB["ActionBridge<br/>models/isaac_deploy.py"]
  R --> AB
  AB --> ACT["6-D action in Isaac Lab"]
  ACT --> E
  ACT --> OOD["Online feature-distribution detector<br/>range-OOD 55.75% -> 0%"]
  B -.->|"open question:<br/>does belief improve task success?"| T["Assembly success rate"]
```

Two different robot cells are involved and are never mixed: a **Franka slider substrate** (used for
the offline identification and the belief dataset) and the **H1/Factory insertion substrate** (used
for the closed-loop VLA experiments). Where a result is substrate-specific it is labelled as such.

---

## Experimental Results

### 4.1 Offline physical identification (verified)

**Setup.** 6 clearance levels (20 / 40 / 70 / 130 / 260 / 700 µm nominal) × 5 independent physics
environments = **30 environments**, each with its own USD file and SHA256; **10 back-to-back episodes**
per environment = **300 episodes**; the split is **by environment** (18 train / 6 val / 6 test), so no
test environment is ever seen during training. The dataset has **13,116 contact holds × 77 features**
(63 MB). Each environment keeps its geometry, material friction and fixture tilt constant across its
10 episodes — the history is physically real, not stitched from independent environments.

Held-out (6 unseen environments) clearance estimation:

| Arm | Parameters | **Gap MAE (µm)** | 95% coverage | Tilt MAE (deg) | Contact-state accuracy |
|---|---|---|---|---|---|
| A — current observation only | 5,379 | **137.4** | 0.402 | 0.277 | 0.991 |
| B — + history aggregation | 6,275 | **65.1** | 0.671 | 0.253 | 0.994 |
| C — + history + last 8 steps | 9,347 | **60.1** | 0.696 | 0.241 | 0.998 |
| A' — capacity matched | 9,312 | **136.4** | 0.344 | 0.254 | 0.997 |
| B' — capacity matched | 9,318 | **62.1** | 0.650 | 0.248 | 0.997 |

The capacity-matched row is the control that matters: giving the current-observation arm 1.7× more
parameters does **not** help it (136.4 µm), so the improvement comes from the history, not from model
size. **Calibration is a known weakness**: 95% coverage rises from 0.402 to 0.671/0.696, still far
below the nominal 0.95 — the intervals are over-confident and are not used as a safety signal.

### 4.2 Belief convergence with interaction (verified)

Grouped by the number of interactions the robot has already experienced in that environment
(k = 0 … 9), gap MAE on unseen environments:

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| A current observation | 155.7 | 131.1 | 121.8 | 166.6 | 129.9 | 144.2 | 160.2 | 146.5 | 80.2 | 140.6 |
| B + history | 138.7 | 89.4 | 84.0 | 64.3 | 61.5 | 51.1 | 59.5 | 42.3 | **21.3** | 34.1 |
| C + history + sequence | 146.5 | 89.8 | 82.7 | 49.3 | 55.3 | 44.4 | 30.0 | 37.8 | **23.7** | 34.5 |

![History increment](results/t2_0/figures/t2_fig3_history_increment.png)

*Held-out R² of the A→B→C→D→E arms at three decision points across four targets (T2.0 dataset: 120
episodes). Generated by `experiments/pi05_belief_adapt/t2_0/scripts/make_figures_t2.py`.*

![Cross-episode history](results/t2_0/figures/t2_fig4_cross_episode_history.png)

*Temporal structure across episodes and the D−C gain: positive differences appear only in cells where
the shorter-history arm has already collapsed.*

### 4.3 Online feature-distribution detection (verified)

An online detector on the belief's input features flagged **55.75%** of rows as out-of-distribution on
a second robot cell. Root cause: a protocol mismatch (`dact` protocol features, 49/113 rows), not a
physics difference. Re-deriving the adaptation protocol from the training split alone:

| Metric | Before | After |
|---|---|---|
| range-OOD fraction | 55.75% | **0%** |
| clearance MAE | 93.8 µm | **37.2 µm** |
| Stage-0 validation MAE | 51.23 µm | 51.74 µm (unchanged) |

### 4.4 π0.5 LoRA adaptation and online inference (verified)

| Item | Value |
|---|---|
| Base model | π0.5 (OpenPI), 3,403,421,456 parameters |
| Adaptation | LoRA on the two Gemma trunks + action/state projection heads |
| Trainable parameters (A1) | **52,153,376 = 1.53%** (LoRA 49,987,584 + heads 2,165,792) |
| Frozen | vision tower, both LLM trunks (vision-tower trainable tensors: 0) |
| Deviation from the official recipe | the official LoRA filter keeps the SigLIP tower trainable (466,957,072 = 13.7%); A1 freezes it deliberately and **both numbers are recorded** |
| Steady-state inference | **0.0477 s** median (min 0.0473, max 0.0494, n = 11) ≈ **20.96 Hz** |
| Control period | 15 Hz = 0.0667 s → **1.40× margin** |
| Weight integrity | A1 weights unmodified; restored via the official `init_train_state` + `restore_lora` (`step = 750`, trainable set reproduced exactly) |

### 4.5 Closed-loop execution: what runs, and what it says

| Milestone | Question | Measured outcome |
|---|---|---|
| M3.3.1 | Why did behaviour cloning fail on the base VLA? | root cause: the official relative-position observation was missing from the policy input; repaired |
| M3.3.2 | Does the repaired base VLA execute the task? | **4/5 (80%)** at 0 mm offset / 0° tilt, 85.6 ms/step — base policy frozen at this point |
| M4.0 Track A | Is the belief→action bridge faithful? | **bridge ≡ direct, max abs difference 0.0**, EMA/applied contract exact (bit-level) |
| M4.0 | Does the adapted policy improve task success? | **not demonstrated** — A1 baseline closed loop scored **0/20** on the official success metric; belief features were **degenerate** on this substrate (`contact_level` constant at 2.0, clearance differing by 10⁴–10⁵×) |

![A1 baseline](results/M4_1/figures/fig3_a1_baseline_failure.png)

*A1 baseline closed-loop behaviour at the Factory insertion substrate (M4.1 Stage 1).*

![G12 verdict](results/M4_1/figures/fig5_g12_verdict_belief_degenerate.png)

*The decisive G12 panel pair: the physical channel is readable, the belief channel is degenerate. The
verdict recorded in the claim ledger is **EXPLORATORY**, not a pass.*

### 4.6 What is NOT yet shown

The research goal — *does a persistent physical belief improve the end-to-end assembly success rate of
a VLA policy?* — is **not** answered by this repository. Specifically:

- The **offline** identification gain (137.4 → 65.1 µm) is on unseen *slider-substrate* environments.
  It is **not** an assembly-success improvement and must not be described as one.
- The belief is **degenerate** on the Factory insertion substrate used for closed-loop experiments
  (constant `contact_level`, clearance variations 10⁴–10⁵× apart), so the closed loop cannot yet test
  the hypothesis; M3.13 and M3.14 judged that substrate BLOCKED with layered evidence.
- The A1 baseline closed loop reached **0/20** on the official success metric; that is a substrate and
  control-authority result, not a verdict on the belief idea.
- Belief uncertainty is **not calibrated** (95% coverage 0.67 vs nominal 0.95).

For completeness the negative results are kept in the repository rather than deleted: the innovation
predictor gains that vanish under a time-scrambled control (`docs/M3.2.4_*`), the frequency-domain
analysis where a time-shifted control beat the real data (`docs/M3.12.0_FREQUENCY_REPORT.md`), and the
active-probing study whose response carried no environment information (`docs/M3.12.1_REPORT.md`).

---

## Demo

Two real rollouts from the *same* expert policy at the Factory substrate — the disturbance the policy
cannot see is what breaks it:

| 0 mm offset, 0° tilt — success | 0 mm offset, 5° tilt — jam |
|---|---|
| ![success](docs/assets/episode_success.gif) | ![failure](docs/assets/episode_fail_tilt5.gif) |

Same 8 mm peg, same policy, same nominal geometry: a 5° hole tilt turns 10/10 insertion into a jam,
because the 19-D proprio observation contains **no hole orientation**. That observation gap is the
motivation for the belief channel.

---

## Installation and Quick Start

| Component | Version |
|---|---|
| Python | 3.10 / 3.12 (per subsystem) |
| Isaac Lab / Isaac Sim | 3.0.0 / 4.x |
| PyTorch | 2.11 |
| JAX / OpenPI | π0.5 checkpoints from OpenPI; JAX for online inference |
| LeRobot dataset format | v2 (pi05_zerith_workspace) |

This repository is **research-stage**: it has no single installer, because the closed-loop part needs
Isaac Lab + Isaac Sim and the VLA part needs the π0.5 checkpoint. The two that can be exercised
without the simulator are the dataset validation and the belief training:

```bash
# 1. Validate the π0.5 dataset (21 checks; needs LeRobot + the π0.5 transform chain)
python experiments/pi05_belief_adapt/t0_t1/validate_dataset.py

# 2. Rebuild the belief dataset and train the ablation arms (needs results/stage0/*.jsonl)
python scripts/m3_14_r2/stage0_belief.py --build --train

# 3. Closed-loop VLA evaluation (needs Isaac Lab 3.0 + a π0.5 checkpoint)
python scripts/m3_3_eval.py --policies bc --groups 0:0 --seeds 10,11,12,13,14 \
    --ckpt models/m3_3/bc/ckpt.pt
```

Model weights, datasets and the π0.5 checkpoint are **not** committed (`.gitignore`); the committed
configuration files, seeds and scripts are what make the runs reproducible on a machine that has them.

---

## Repository Structure

```text
.
├── models/          belief + history encoder + adapters + task policies
│   ├── temporal_context.py     GRU history encoder
│   ├── innovation_predictor.py action-conditioned innovation model
│   ├── action_adapter.py       residual action adapter
│   └── isaac_deploy.py         ActionBridge / simulator deployment
├── scripts/         per-milestone entry points (collect / train / evaluate / analyse)
│   └── m3_*/        one directory or file per milestone, as executed
├── experiments/     per-campaign workspaces (pi05_belief_adapt, M4_0, M4_1_FACTORY_ABC, ...)
├── data/            interaction datasets in JSONL/NPZ (large blobs git-ignored)
├── results/         measured artifacts: JSON/CSV per experiment, plus figures/
├── docs/            one report per milestone (M3.0 … M4.1) + the claim ledger
├── coordination/    per-milestone acceptance and status notes
└── patches/         upstream patches required by the VLA stack
```

`docs/H1_VLA_CLAIM_LEDGER.md` is the authoritative list of what this project claims and what it
does **not** claim; read it before citing any number from an older milestone report.

---

## Research Status and Limitations

**Status by layer** (this is the honest split the project maintains):

| Layer | Status |
|---|---|
| System functionality (env factory, collector, dataset, belief training, LoRA, bridge, OOD detector) | **implemented and running** |
| Offline physical identification on unseen environments | **verified, replicated** (137.4 → 65.1 µm, capacity-matched control) |
| Online inference and real action execution (π0.5 at ~21 Hz into the simulator) | **verified** (0.0477 s median, 1.40× margin, bit-exact bridge) |
| Task-level improvement of VLA assembly success via the belief | **under research, not demonstrated** |

**Known limitations.** (i) The two robot cells are different substrates and results are labelled per
substrate. (ii) Belief calibration is over-confident (coverage 0.67 vs 0.95). (iii) The belief is
degenerate on the insertion substrate, which blocks the decisive closed-loop test. (iv) Sample sizes
are small (6 test environments, 4–5 episode closed-loop batches), so confidence intervals are wide.
(v) No hardware experiments.

---

## Acknowledgements and License

- **OpenPI / π0.5** (Physical Intelligence) — the VLA backbone and the LoRA recipe; see the OpenPI
  license and model terms.
- **Isaac Lab / Isaac Sim** (NVIDIA) — BSD-3-Clause for Isaac Lab, EULA for Isaac Sim.
- **LeRobot** (Hugging Face) — dataset format and tooling, Apache-2.0.
- **JAX / Flax** — Apache-2.0.
- **rl_games** — MIT.

Third-party code, model weights and robot assets keep their original licenses; nothing here is
presented as original work that is not.

中文说明见 [`README_zh.md`](README_zh.md)。
