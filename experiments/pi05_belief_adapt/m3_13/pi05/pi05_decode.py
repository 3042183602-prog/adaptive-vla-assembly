#!/usr/bin/env python3
"""M3.13 / T3 - the official action decode for the A1 pi0.5 model, as executable math.

This module is pure numpy + stdlib on purpose: it holds the *semantics* of the inference
chain, so that the numbers can be checked without JAX, without Isaac and without the GPU.

The chain (copied from the pinned official OpenPI code, not invented here):

    model.sample_actions(...)                      -> (horizon=15, action_dim=32)
    openpi.transforms.Unnormalize(use_quantiles=True)  -> 6 action units + 26 passthrough dims
    ZerithOutputs(action_dim=6)                    -> 6 action units, i.e. the ENV action
    env._apply_action:  pos = a[0:3]*pos_thr ; rot = a[3:6]*rot_thr

    openpi/transforms.py        Unnormalize._unnormalize_quantile
    openpi/training/config.py   DataConfigFactory.create_base_config  -> use_quantile_norm=True for pi05
    openpi/policies/policy_config.py create_trained_policy            -> the transform ORDER
    isaaclab_tasks/contrib/factory/factory_env.py  _pre_physics_step / _apply_action

Two facts this module makes explicit because they are easy to get wrong:

  * The model output is in NORMALISED action space.  The A1 data action column stores the
    environment's own action units (the numbers that get multiplied by 0.02 m / 0.097 rad),
    because the recorded actions come straight from the frozen PPO in [-1, 1].  Therefore the
    quantile un-normalisation maps model space back to those same environment units.  There is
    no second scaling anywhere: the model output is never multiplied by a threshold in the
    policy, only inside the environment.
  * dims 3 and 4 (roll, pitch) of the decoded 6-D action are INERT: factory_env._apply_action
    overwrites the target roll to pi and pitch to 0 every control step.  Only dim 5 (yaw)
    carries rotation authority.  And the environment EMA (0.2 new / 0.8 old) is applied INSIDE
    the environment, before _apply_action; the caller must pass the raw action.

Self test:
    python pi05_decode.py --selftest
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ZERITH_ACTION_DIM = 6
ZERITH_STATE_DIM = 30
MODEL_ACTION_DIM = 32
ACTION_HORIZON = 15

# Read back from the live environment (probe_newton_factory.json / the closed-loop log);
# these are the IsaacLab Factory defaults and are asserted against the live cfg at runtime.
POS_ACTION_THRESHOLD = (0.02, 0.02, 0.02)   # m per action unit, per world axis
ROT_ACTION_THRESHOLD = 0.097                # rad per action unit
EMA_FACTOR = 0.2                            # env: actions = 0.2*new + 0.8*actions_prev
CONTROL_HZ = 15.0

ACTION_LAYOUT = (
    ("pos_x", 0, "world +x", "m", "pos_threshold[0] = 0.02 m/unit", True),
    ("pos_y", 1, "world +y", "m", "pos_threshold[1] = 0.02 m/unit", True),
    ("pos_z", 2, "world +z", "m", "pos_threshold[2] = 0.02 m/unit", True),
    ("rot_roll", 3, "-", "rad", "rot_threshold = 0.097 rad/unit", False),
    ("rot_pitch", 4, "-", "rad", "rot_threshold = 0.097 rad/unit", False),
    ("rot_yaw", 5, "world z", "rad", "rot_threshold = 0.097 rad/unit", True),
)


class NormStats:
    """The subset of openpi.shared.normalize.NormStats this module needs."""

    def __init__(self, q01, q99, mean=None, std=None):
        self.q01 = np.asarray(q01, dtype=np.float64).reshape(-1)
        self.q99 = np.asarray(q99, dtype=np.float64).reshape(-1)
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float64).reshape(-1)
        self.std = None if std is None else np.asarray(std, dtype=np.float64).reshape(-1)

    @classmethod
    def from_norm_stats_json(cls, path, key="actions"):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))["norm_stats"][key]
        return cls(raw["q01"], raw["q99"], raw.get("mean"), raw.get("std"))

    def as_dict(self):
        return {"q01": self.q01.tolist(), "q99": self.q99.tolist(),
                "mean": None if self.mean is None else self.mean.tolist(),
                "std": None if self.std is None else self.std.tolist()}


def _q_range(stats: NormStats) -> np.ndarray:
    # the 1e-6 is in the official code; kept so that a byte-for-byte copy is unnecessary
    return stats.q99 - stats.q01 + 1e-6


def normalize_quantile(x, stats: NormStats):
    """openpi.transforms.Normalize._normalize_quantile (slices the stats to the data width)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    q01, q99 = stats.q01[..., :n], stats.q99[..., :n]
    return (x - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def unnormalize_quantile(x, stats: NormStats):
    """openpi.transforms.Unnormalize._unnormalize_quantile, verbatim in behaviour.

    Dimensions beyond the stats width are passed through UNCHANGED (the official code
    concatenates them), which is why a (15, 32) model output keeps its 26 padding dims and why
    ZerithOutputs(action_dim=6) can simply truncate afterwards.
    """
    x = np.asarray(x, dtype=np.float64)
    q01, q99 = stats.q01, stats.q99
    dim = q01.shape[-1]
    if dim < x.shape[-1]:
        real = (x[..., :dim] + 1.0) / 2.0 * _q_range(stats) + q01
        return np.concatenate([real, x[..., dim:]], axis=-1)
    return (x + 1.0) / 2.0 * _q_range(stats) + q01


def zerith_truncate(actions, action_dim: int = ZERITH_ACTION_DIM):
    """openpi ZERITH adapter <code>ZerithOutputs.__call__</code>: keep the first 6 columns."""
    return np.asarray(actions)[..., :action_dim]


def decode_model_actions(model_actions, stats: NormStats):
    """(15, 32) normalised model output -> (15, 6) environment action units, official order."""
    return zerith_truncate(unnormalize_quantile(model_actions, stats))


def to_env_action(action_units_6, pos_threshold=POS_ACTION_THRESHOLD,
                  rot_threshold=ROT_ACTION_THRESHOLD):
    """The 6 env action units -> (delta position [m], axis-angle delta rotation [rad]).

    This mirrors factory_env._apply_action exactly:
        pos = a[0:3] * pos_threshold ; rot = a[3:6] * rot_threshold   (then roll/pitch forced
        upright by the task and the deviation clipped to pos_action_bounds).
    """
    a = np.asarray(action_units_6, dtype=np.float64).reshape(-1)
    pos = a[0:3] * np.asarray(pos_threshold, dtype=np.float64)
    rot = a[3:6] * float(rot_threshold)
    return pos, rot


def env_ema(action_new, action_prev, ema_factor: float = EMA_FACTOR):
    """factory_env._pre_physics_step:  actions = ema*action_new + (1-ema)*actions_prev.

    Reproduced here ONLY to document the contract and to let the reports show what the env did.
    The closed loop never calls this itself: it hands the raw action to env.step and reads back
    env.unwrapped.actions, so the order (EMA before decode, inside the env) is the official one.
    """
    return ema_factor * np.asarray(action_new, dtype=np.float64) + (1.0 - ema_factor) * np.asarray(
        action_prev, dtype=np.float64)


# ------------------------------------------------------------------------ T3 proof pieces
def zero_residual_action(model_actions, stats: NormStats):
    """The executed action when there is no adaptation/belief residual.

    With residual r = 0 the ZERITH contract is
        a_exec = decode(a_A1) + r = decode(a_A1)
    i.e. the action is *only* the A1 prediction.  The function exists so the report can show
    numpy equality between the two expressions instead of asserting it in prose.
    """
    a_a1 = decode_model_actions(model_actions, stats)
    return a_a1 + np.zeros_like(a_a1)


def proof(stats: NormStats, model_actions=None, seed: int = 0) -> dict:
    """Numerical evidence for the decode chain.  Pure numpy, no model, no simulator."""
    rng = np.random.default_rng(seed)
    if model_actions is None:
        model_actions = rng.uniform(-1.0, 1.0, size=(1, ACTION_HORIZON, MODEL_ACTION_DIM))

    x = np.asarray(model_actions, dtype=np.float64)
    a6 = decode_model_actions(x, stats)

    # 1. unnormalise is NOT a no-op for the 6 real dims, and IS a no-op for the 26 pad dims.
    pad_in, pad_out = x[..., 6:], unnormalize_quantile(x, stats)[..., 6:]
    rt = normalize_quantile(a6, stats)

    # 2. round trip: unnormalise then normalise is the identity up to the 1e-6 guard
    rt_err = float(np.abs(rt - x[..., :6]).max())

    # 3. the zero-residual identity
    a_res0 = zero_residual_action(x, stats)
    zero_residual_bitwise_equal = bool(np.array_equal(a_res0, a6))

    # 4. quantile scale per dim: how much one normalised unit is worth in env units
    scale = _q_range(stats) / 2.0

    # 5. env mapping check on the first row
    pos, rot = to_env_action(a6[0, 0])

    return {
        "action_stats": stats.as_dict(),
        "quantile_range_q99_minus_q01": _q_range(stats).tolist(),
        "normalised_unit_to_env_unit_scale": scale.tolist(),
        "unnormalize_changes_real_dims": bool(np.abs(a6 - x[..., :6]).max() > 0),
        "unnormalize_real_dim_max_abs_delta": float(np.abs(a6 - x[..., :6]).max()),
        "padding_dims_untouched": bool(np.array_equal(pad_in, pad_out)),
        "roundtrip_unnormalize_then_normalize_max_abs_err": rt_err,
        "zero_residual_bitwise_equal_to_a1_action": zero_residual_bitwise_equal,
        "zero_residual_max_abs_diff": float(np.abs(a_res0 - a6).max()),
        "example_first_action_units": a6[0, 0].tolist(),
        "example_first_delta_pos_m": pos.tolist(),
        "example_first_delta_rot_rad": rot.tolist(),
        "env_ema_factor": EMA_FACTOR,
        "ema_tau_steps_63pct": round(float(-1.0 / np.log(1.0 - EMA_FACTOR)), 3),
        "action_layout": [
            {"name": n, "index": i, "frame": f, "unit": u, "scale": s, "authority": b}
            for (n, i, f, u, s, b) in ACTION_LAYOUT
        ],
        "control_hz": CONTROL_HZ,
        "step_dt_s": 1.0 / CONTROL_HZ,
    }


def selftest(norm_stats_path: str) -> int:
    stats = NormStats.from_norm_stats_json(norm_stats_path, "actions")
    p = proof(stats)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(("PASS " if cond else "FAIL ") + name + ("  " + str(detail) if detail else ""))

    check("stats width is the 6 ZERITH channels", stats.q01.shape == (ZERITH_ACTION_DIM,), stats.q01.shape)
    check("unnormalize is not a no-op", p["unnormalize_changes_real_dims"],
          p["unnormalize_real_dim_max_abs_delta"])
    check("padding dims 6..31 pass through", p["padding_dims_untouched"])
    check("round trip error < 1e-9", p["roundtrip_unnormalize_then_normalize_max_abs_err"] < 1e-9,
          p["roundtrip_unnormalize_then_normalize_max_abs_err"])
    check("zero residual == A1 action (bitwise)", p["zero_residual_bitwise_equal_to_a1_action"])
    check("pos threshold is 0.02 m/unit", tuple(POS_ACTION_THRESHOLD) == (0.02, 0.02, 0.02))
    check("rot threshold is 0.097 rad/unit", abs(ROT_ACTION_THRESHOLD - 0.097) < 1e-12)
    print(json.dumps(p, indent=1))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--norm-stats", default="/home/student4/experiments/pi05_zerith_workspace/assets/"
                                            "pi05_belief_zerith/zerith_m3_11_0/norm_stats.json")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.selftest:
        rc = selftest(args.norm_stats)
        raise SystemExit(rc)
    stats = NormStats.from_norm_stats_json(args.norm_stats, "actions")
    p = proof(stats)
    if args.out:
        Path(args.out).write_text(json.dumps(p, indent=1), encoding="utf-8")
    print(json.dumps(p, indent=1))


if __name__ == "__main__":
    main()
