# M4.1 Stage 2 / 02_factory_variants

Friction-only derived Factory environments built on the **original, unmodified** factory hole asset,
plus the run-time proof that the friction change is physically active.

## What is changed (and what is not)

| item | status |
|---|---|
| hole USD geometry (blind hole, 45°×1 mm mouth chamfer, floor z=0) | **unchanged** (byte-identical copy, SHA256 checked before/after every run) |
| peg USD geometry | unchanged |
| robot / control cfg / action contract | unchanged |
| reward / official success criterion | unchanged |
| **fixed-asset PhysX friction** (`cfg.task.fixed_asset_cfg.friction`) | **the only change** |

The friction is applied by the stock helper `factory_utils.set_friction` at scene construction
(`FactoryEnv._set_default_dynamics_parameters`), i.e. it is a runtime material property, not an
asset edit. Nothing is written back to the USD.

## Files

| file | role |
|---|---|
| `variant_common.py` | paths, env builder, PhysX material readback, matched-state placement, metrics |
| `make_registry.py` | T3: builds `registry.json` + `manifest.json` (30 envs, 6 friction levels, 18/6/6) |
| `friction_probe.py` | T2: one process per env — runtime material readback + live `set_friction` sweep + replay of the frozen-PPO action sequence at matched state (P1), no-contact control (P0), flat drag (P2) |
| `smoke_ppo.py` | T4: frozen `Factory.pth` rollout on a variant (official success, `check_rot=False`); with `--write-reference` freezes the deterministic action sequence used by the probe |
| `aggregate_verification.py` | T2: merges the probe records into `friction_verification.json` with the pre-declared gates |
| `aggregate_smoke.py` | T4: merges the smoke runs into `smoke_ppo.json` |
| `finalize_manifest.py` | SHA256 list of every artifact + code-file hashes (`SHA256SUMS`, `final_manifest.json`) |
| `g12_probe.py` | **G12**: one process per friction level — material + USD combine mode, raw wrench, sliding displacement, the 77-D Stage-0 online features, and the frozen Stage-0 ensemble belief outputs, all along the same replayed action sequence |
| `g12_aggregate.py` | **G12**: two SEPARATE verdicts (physical response distinguishable vs belief identifiable), the held-out friction read-out feasibility estimate, and the C-group decision |
| `g13_audit.py` | **G13**: identity uniqueness, train/val/test friction-set isolation, episode-vs-environment accounting, and BOTH episode-level and environment-level statistics with CIs and the matched-seed paired analysis |
| `run_all.sh` / `run_probes.sh` / `run_g12_g13.sh` / `run_g12_only.sh` / `run_g12_fixup.sh` | serial drivers (one Isaac process at a time; the GPU is shared) |
| `calibrate_actions.py`, `calibrate_noise.py` | one-off calibration that established the Factory OSC response characteristics (kept for traceability of the probe design; not part of the result) |

## Why the probe replays the frozen PPO

The Factory OSC has **no gravity compensation** and soft task gains (100/100/100 N/m), so a small
open-loop action does not dominate the controller: a pure `-z` command of ±0.02 can be swamped by
the null-space/gravity drift (measured in `calibrate_actions.py` / `calibrate_noise.py`). The
frozen PPO's own saturated action sequence is therefore used as the diagnostic controller:

1. `smoke_ppo.py --write-reference` runs the frozen PPO once at friction 0.75 and stores its
   deterministic 149-step action sequence plus the reset state (`ppo_reference_actions.json`).
2. `friction_probe.py` rebuilds each variant with the **reference seed** and the **same rl_games
   runner construction order** (so the first `env.reset()` consumes the same RNG stream), then
   replays the stored actions verbatim.

At friction 0.75 the replay must reproduce the closed-loop episode (gate A3); at other friction
levels any divergence is caused by friction alone. The probe seed is deliberately the reference
seed, not the registry seed: the registry seed identifies the environment, the probe seed makes the
physical comparison matched.

## G12 / G13

- `g12_probe.py` feeds the same 149-step replay into the frozen Stage-0 77-D online feature
  constructor (`pi05_belief_adapt/m3_14/online_belief_features.py`) and the 5-member ensemble in
  `results/stage0/belief/`; the per-step records land in `results/.../g12/FR*.npz`.
- `g12_aggregate.py` reports physical separability and belief identifiability as two independent
  verdicts. Belief identifiability is expected to fail (no friction output channel + the Factory
  insertion protocol is out of the Stage-0 radial-probing distribution), and it is measured, not
  assumed. The only decoder used is a 1-D least-squares read-out fitted on the training friction
  levels and evaluated on the never-seen val/test levels; nothing is trained or deployed.
- `g13_audit.py` proves that an environment is `(asset SHA, friction, instance index)`, that the
  train/val/test friction sets are disjoint, and that repeated episodes of one environment are
  never counted as extra environments. The frozen-PPO smoke is run with a matched seed
  (`smoke_ppo.py --seed`) so the paired analysis is valid.

## Reproduce (remote `m361-lab`)

```bash
cd ~/experiments/M4_1_FACTORY_ABC/02_factory_variants
PY=~/IsaacLab/env_isaaclab/bin/python
OUT=~/results/M4_1/factory_variants
$PY make_registry.py --out-dir "$OUT"
nohup setsid bash run_all.sh > "$OUT/logs/run_all.log" 2>&1 &
$PY aggregate_verification.py --out-dir "$OUT"
$PY aggregate_smoke.py --out-dir "$OUT"
$PY finalize_manifest.py --out-dir "$OUT" --code-dir "$PWD"
```

Statuses are only PASS / FAIL / BLOCKED / NOT RUN. The pre-declared gates of
`aggregate_verification.py` are listed in its docstring and in the stage report
(`docs/M4.1_STAGE2_FACTORY_VARIANTS.md`).
