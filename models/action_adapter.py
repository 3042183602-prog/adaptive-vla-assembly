#!/usr/bin/env python3
"""Task3: official Factory 6-D action mapping (single source of truth).

Verified against Isaac Lab 3.0.0 source
(isaaclab_tasks/contrib/factory/factory_control.py + factory_env.py):
  action[0:3] * 0.02      -> fingertip position displacement [m] in the task frame
  action[3:6] * 0.097     -> axis-angle rotation displacement [rad]
  the environment then EMA-filters the *target* (prev_action*0.2 + new*0.8 style)
  and clips the position target to +-0.05 m relative to the fixed asset.
Policy side: no tanh/clip on the raw action; the raw unbounded Box is fed to env.
"""
from __future__ import annotations
import numpy as np

POS_SCALE = 0.02        # m per unit action (official)
ROT_SCALE = 0.097       # rad per unit action (official)
TARGET_CLIP_M = 0.05    # env-side clip of position target relative to fixed asset
ACTION_DIM = 6


def to_env_action(policy_out: np.ndarray, clip: float | None = None) -> np.ndarray:
    """policy (already in gym action units) -> env action. Identity + optional safety clip."""
    a = np.asarray(policy_out, dtype=np.float32).reshape(-1, ACTION_DIM)
    if clip is not None:
        a = np.clip(a, -clip, clip)
    return a


def to_control_target(policy_out: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """env action units -> (position delta [m], rotation delta [rad] axis-angle)."""
    a = np.asarray(policy_out, dtype=np.float32).reshape(-1, ACTION_DIM)
    return a[:, 0:3] * POS_SCALE, a[:, 3:6] * ROT_SCALE


def from_control_target(dpos: np.ndarray, drot: np.ndarray) -> np.ndarray:
    """inverse mapping (used to check round-trip consistency)."""
    dpos = np.asarray(dpos, dtype=np.float32).reshape(-1, 3)
    drot = np.asarray(drot, dtype=np.float32).reshape(-1, 3)
    return np.concatenate([dpos / POS_SCALE, drot / ROT_SCALE], axis=1)


def ema_target(prev_action: np.ndarray, new_action: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    """Documented env-side EMA on the action target (alpha = weight of the previous action)."""
    return alpha * np.asarray(prev_action, np.float32) + (1.0 - alpha) * np.asarray(new_action, np.float32)


def selftest(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    a = rng.uniform(-1.5, 1.5, size=(4, ACTION_DIM)).astype(np.float32)
    dp, dr = to_control_target(a)
    back = from_control_target(dp, dr)
    return {"roundtrip_max_abs_err": float(np.abs(back - a).max()),
            "pos_scale_m": POS_SCALE, "rot_scale_rad": ROT_SCALE,
            "target_clip_m": TARGET_CLIP_M, "ema_example": ema_target(np.zeros(6), a[0]).round(4).tolist()}


if __name__ == "__main__":
    import json
    print(json.dumps(selftest(), indent=1))
