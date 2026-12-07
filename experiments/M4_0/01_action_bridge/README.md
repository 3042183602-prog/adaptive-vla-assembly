# M4.0 Track A - Action Bridge / A1 Baseline / Shadow Mode

This directory is the Track A implementation.  It is deliberately outside the pi0.5 model,
the pi0.5 Player, the official action decoder, and the Factory environment.

## Files

| File | Purpose |
|---|---|
| `action_bridge.py` | External decode + residual injection + shared clamp. Input `(1,15,32)`, `(15,32)` or decoded `(6,)/(1,6)`. |
| `shadow_adapter.py` | A4 diagnostic belief -> candidate residual. Not trained, not executed. |
| `run_closed_loop.py` | A3/A4 real `env.step` loop. One environment per process, hard exit at the end. |
| `audit_a1_action_chain.py` | Read-only A1 audit over the M3.13 30-step replay. |
| `test_action_bridge.py` | 12 pure-numpy unit tests, including real A1 32-D -> 6-D rows and A/B/C shared bridge. |
| `test_shadow_adapter.py` | 5 shadow-adapter unit tests. |
| `test_action_bridge_env.py` | Real Isaac/PhysX `env.step` equivalence test. |
| `run_a3_campaign.sh` | Per-environment fresh-server campaign variant; retained as a failure reproduction (one JAX server segfaulted at import). |
| `run_a3_persistent.sh` | Final A3 path: one persistent pi05 server + one hard-exiting Isaac process per environment. |
| `aggregate_results.py` | Aggregate per-environment results. |

## A2 contract

```
raw model (B,15,32) -> first 6 dims -> a=(y+1)/2*(q99-q01+1e-6)+q01
OR decoded (6,) / (1,6)
base_action = that 6-D row
pre_clamp  = base_action + delta
final      = clip(pre_clamp, [-2.5, +2.5])   # action units, all six channels, shared by A/B/C
env.step(final)                              # env applies EMA 0.2 new / 0.8 old
```

The bridge does not apply EMA.  With `delta=0` and a frozen-A1 action inside +/-2.5, the
bridge output is bitwise equal to the direct decoded action.  The limit is the position
workspace bound in action units (`0.05 m / 0.02 m per unit = 2.5`), not a rewrite of the
environment position clip.

## Run

```bash
# unit tests
cd experiments/M4_0/01_action_bridge
python -m unittest -v test_action_bridge.py test_shadow_adapter.py

# A2 real env.step test (remote, Isaac python)
/home/student4/IsaacLab/env_isaaclab/bin/python test_action_bridge_env.py \
  --out-dir /home/student4/results/M4_0/trackA/a2_bridge

# A1 audit (read-only)
python audit_a1_action_chain.py \
  --out results/M4_0/trackA/a1_audit/a1_audit.json

# A3 campaign (remote; starts its own pi05 server per environment)
cd /home/student4/experiments/M4_0/01_action_bridge
A3_ENVS="L020_S0 L020_S2 ..." bash run_a3_campaign.sh 2 149

# A4 shadow (remote; one full episode)
/home/student4/IsaacLab/env_isaaclab/bin/python run_closed_loop.py \
  --mode shadow --env-ids L700_S0 --out-dir /home/student4/results/M4_0/trackA/a4_shadow/L700_S0 \
  --episodes 1 --max-steps 149 --server-port 47811
```

## Non-negotiable caveats

* The vision channel is a real M3.12.1 recording, one frame per step.  State is closed-loop;
  vision is not.  This is not a visual closed-loop result.
* The environment reward and success criterion (`success_threshold=0.04`, `check_rot=True`)
  are untouched.  0 successes are reported as 0, never rewritten.
* A4 candidate residuals are logged only.  The executed action is `base_action`; the
  candidate never reaches `env.step`.
* Stage 0 belief input in A4 is a documented proxy built from the live arm state (lateral
  offset, force, tilt, tip station).  The resulting 100% OOD rate is a finding, not a bug
  hidden by renormalisation.
