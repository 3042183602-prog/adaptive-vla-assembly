#!/usr/bin/env python3
"""M4.0 / Track A - external ActionBridge between pi0.5 raw output and Factory env.step.

This module is deliberately *outside* the pi0.5 model, the pi0.5 Player, the official
action decoder, and the Factory environment.  It does exactly four things:

    raw model block (B,15,32) -> first 6 dims -> openpi quantile un-normalisation
    OR a decoded (B,6)/(6,) action row
    -> base_action (6,)
    -> optional residual injection: final = clip(base + delta, limits)
    -> a 6-D float32 action that is safe to hand to env.step

It never applies the environment EMA.  The environment owns
    actions = 0.2 * new + 0.8 * actions_prev
and applies it before the 0.02 m / 0.097 rad thresholds.  Applying EMA here would
double-filter the action and break the measured action_applied[t] == action_ema[t+1]
contract.

The clamp is a *bridge-level safety guard*, not the environment position clip.  The default
limits are the position-action workspace bound expressed in action units:
    pos_action_bounds[0] / pos_action_threshold[0] = 0.05 / 0.02 = 2.5
The same limits are used for all six channels and for all A/B/C groups.  With the frozen A1
policy (observed max |a| = 1.33 in the 30-step real replay), the guard is a no-op for
delta == 0, which is what the A-group identity test asserts.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ZERITH_ACTION_DIM = 6
MODEL_ACTION_DIM = 32
ACTION_HORIZON = 15
POS_ACTION_THRESHOLD = np.array([0.02, 0.02, 0.02], dtype=np.float64)
ROT_ACTION_THRESHOLD = np.array([0.097, 0.097, 0.097], dtype=np.float64)
POS_ACTION_BOUNDS_M = np.array([0.05, 0.05, 0.05], dtype=np.float64)
# 0.05 m / 0.02 m per unit = 2.5 action units.  Uniform across channels on purpose: a single
# limit vector is shared by all groups, and it contains every frozen-A1 output seen in replay.
DEFAULT_LIMITS = np.array([2.5, 2.5, 2.5, 2.5, 2.5, 2.5], dtype=np.float64)

# A = no residual; B/C = residual injected through this same bridge and the same limits.
GROUP_RESIDUAL = {"A": False, "B": True, "C": True}


class BridgeError(ValueError):
    """Raised for an input that cannot be interpreted as a pi0.5 action."""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class BridgeStep:
    """One control step, with every quantity the report has to trace."""

    row: int
    base_action: list[float]
    delta: list[float]
    pre_clamp_action: list[float]
    final_action: list[float]
    clamp_hits: list[bool]
    clamp_count: int
    base_inside_limits: bool
    limits: list[float]
    pos_threshold_m: list[float] = field(default_factory=lambda: POS_ACTION_THRESHOLD.tolist())
    rot_threshold_rad: list[float] = field(default_factory=lambda: ROT_ACTION_THRESHOLD.tolist())
    residual_enabled: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def env_action(self) -> np.ndarray:
        return np.asarray(self.final_action, dtype=np.float32).reshape(1, 6)


class ActionBridge:
    """Decode + residual injection + documented clamp, shared by A/B/C.

    Parameters
    ----------
    norm_stats_path:
        Path to the official norm_stats.json.  The actions block must contain 6-D
        q01/q99 arrays.  If omitted, only already-decoded 6-D actions can be used.
    limits:
        6-D symmetric per-channel action-unit limits, or a (2,6) array [low, high].
        The default is the 2.5-unit workspace guard described in the module docstring.
    """

    def __init__(self, norm_stats_path: str | Path | None = None,
                 limits: np.ndarray | list[float] | None = None,
                 stats_key: str = "actions"):
        self.norm_stats_path = None if norm_stats_path is None else str(norm_stats_path)
        self.stats_key = stats_key
        self.q01: np.ndarray | None = None
        self.q99: np.ndarray | None = None
        if norm_stats_path is not None:
            raw = json.loads(Path(norm_stats_path).read_text(encoding="utf-8"))
            block = raw["norm_stats"][stats_key]
            q01 = np.asarray(block["q01"], dtype=np.float64).reshape(-1)
            q99 = np.asarray(block["q99"], dtype=np.float64).reshape(-1)
            if q01.shape != (ZERITH_ACTION_DIM,) or q99.shape != (ZERITH_ACTION_DIM,):
                raise BridgeError(f"expected 6-D action stats, got {q01.shape} / {q99.shape}")
            self.q01, self.q99 = q01, q99
        if limits is None:
            lim = np.stack([-DEFAULT_LIMITS, DEFAULT_LIMITS], axis=0)
        else:
            lim = np.asarray(limits, dtype=np.float64)
            if lim.shape == (2, ZERITH_ACTION_DIM):
                if np.any(lim[0] > lim[1]):
                    raise BridgeError("limits low > high")
            elif lim.shape == (ZERITH_ACTION_DIM,):
                lim = np.stack([-np.abs(lim), np.abs(lim)], axis=0)
            else:
                raise BridgeError(f"limits must be (6,) or (2,6), got {lim.shape}")
        self.limits = lim.astype(np.float64)

    # ------------------------------------------------------------------ decoding
    def decode_model_output(self, model_actions: np.ndarray) -> np.ndarray:
        """(...,32) normalised model output -> (...,6) env action units.

        Implements openpi Unnormalize._unnormalize_quantile for the first six channels:
            a = (y + 1) / 2 * (q99 - q01 + 1e-6) + q01
        The 26 padding dims are discarded, never modified in the caller array.
        """
        if self.q01 is None or self.q99 is None:
            raise BridgeError("no norm stats loaded; only decoded 6-D actions are accepted")
        x = np.asarray(model_actions, dtype=np.float64)
        if x.ndim < 1 or x.shape[-1] != MODEL_ACTION_DIM:
            raise BridgeError(f"model output must have last dim {MODEL_ACTION_DIM}, got {x.shape}")
        real = x[..., :ZERITH_ACTION_DIM]
        decoded = (real + 1.0) / 2.0 * (self.q99 - self.q01 + 1e-6) + self.q01
        return decoded.astype(np.float32)

    def decode_chunk(self, model_chunk: np.ndarray, row: int = 0) -> np.ndarray:
        """(1,15,32)/(15,32) -> one 6-D base action, without mutating the input."""
        block = self.decode_model_output(model_chunk)
        if block.ndim == 2:
            if row < 0 or row >= block.shape[0]:
                raise BridgeError(f"row {row} outside chunk of {block.shape[0]} rows")
            return np.array(block[row], dtype=np.float32, copy=True)
        if block.ndim == 3:
            b = block[0]
            if row < 0 or row >= b.shape[0]:
                raise BridgeError(f"row {row} outside chunk of {b.shape[0]} rows")
            return np.array(b[row], dtype=np.float32, copy=True)
        raise BridgeError(f"unexpected decoded shape {block.shape}")

    @staticmethod
    def as_decoded_action(action_6: np.ndarray) -> np.ndarray:
        """Accept (6,) or (1,6) already-decoded env action units; return a copy."""
        a = np.asarray(action_6, dtype=np.float32)
        if a.shape == (1, ZERITH_ACTION_DIM):
            a = a[0]
        if a.shape != (ZERITH_ACTION_DIM,):
            raise BridgeError(f"decoded action must be (6,) or (1,6), got {a.shape}")
        if not np.all(np.isfinite(a)):
            raise BridgeError("decoded action contains non-finite values")
        return np.array(a, dtype=np.float32, copy=True)

    # ------------------------------------------------------------------ execution
    def inject(self, base_action: np.ndarray, delta: np.ndarray | None = None,
               row: int = 0, residual_enabled: bool = True) -> BridgeStep:
        """final = clip(base + delta, limits); delta=0 is bitwise identical to base."""
        base = self.as_decoded_action(base_action)
        if delta is None:
            d = np.zeros(ZERITH_ACTION_DIM, dtype=np.float64)
        else:
            d = np.asarray(delta, dtype=np.float64).reshape(-1)
            if d.shape != (ZERITH_ACTION_DIM,):
                raise BridgeError(f"delta must be 6-D, got {d.shape}")
            if not np.all(np.isfinite(d)):
                raise BridgeError("delta contains non-finite values")
            if not residual_enabled:
                d = np.zeros_like(d)
        pre = base.astype(np.float64) + d
        final = np.clip(pre, self.limits[0], self.limits[1])
        hits = ~np.isclose(final, pre, rtol=0.0, atol=0.0)
        inside = bool(np.all(base >= self.limits[0]) and np.all(base <= self.limits[1]))
        return BridgeStep(
            row=int(row),
            base_action=base.tolist(),
            delta=d.tolist(),
            pre_clamp_action=pre.tolist(),
            final_action=final.astype(float).tolist(),
            clamp_hits=[bool(x) for x in hits],
            clamp_count=int(np.sum(hits)),
            base_inside_limits=inside,
            limits=self.limits.tolist(),
            residual_enabled=bool(residual_enabled),
        )

    def step_from_model(self, model_chunk: np.ndarray, delta: np.ndarray | None = None,
                        row: int = 0, residual_enabled: bool = True) -> BridgeStep:
        base = self.decode_chunk(model_chunk, row=row)
        return self.inject(base, delta=delta, row=row, residual_enabled=residual_enabled)

    def step_from_decoded(self, action_6: np.ndarray, delta: np.ndarray | None = None,
                          row: int = 0, residual_enabled: bool = True) -> BridgeStep:
        return self.inject(action_6, delta=delta, row=row, residual_enabled=residual_enabled)

    def step_for_group(self, group: str, action_6: np.ndarray,
                       delta: np.ndarray | None = None, row: int = 0) -> BridgeStep:
        """One explicit entry point for A/B/C: same bridge, same limits.

        A ignores delta; B and C inject it.  The caller decides what candidate delta B/C
        supply; the bridge never invents one.
        """
        if group not in GROUP_RESIDUAL:
            raise BridgeError(f"group must be one of A/B/C, got {group!r}")
        return self.inject(action_6, delta=delta, row=row,
                           residual_enabled=GROUP_RESIDUAL[group])

    def process_chunk(self, model_chunk: np.ndarray,
                      delta: np.ndarray | None = None) -> dict[str, Any]:
        """Decode and clamp every row of a chunk; returns arrays plus clamp statistics.

        delta may be (6,), (T,6) or (B,T,6).  It is broadcast against the decoded block.
        """
        block = self.decode_model_output(model_chunk)
        if block.ndim == 2:
            block = block[None, ...]
        if block.ndim != 3:
            raise BridgeError(f"unexpected decoded block shape {block.shape}")
        B, T, _ = block.shape
        if delta is None:
            d = np.zeros((B, T, ZERITH_ACTION_DIM), dtype=np.float64)
        else:
            d = np.asarray(delta, dtype=np.float64)
            d = np.broadcast_to(d, (B, T, ZERITH_ACTION_DIM))
        pre = block.astype(np.float64) + d
        final = np.clip(pre, self.limits[0], self.limits[1])
        hits = ~np.isclose(final, pre, rtol=0.0, atol=0.0)
        return {
            "base_actions": block.astype(np.float32),
            "delta": d.astype(np.float32),
            "final_actions": final.astype(np.float32),
            "clamp_hits": hits,
            "clamp_count": int(np.sum(hits)),
            "base_inside_limits": bool(np.all(block >= self.limits[0])
                                       and np.all(block <= self.limits[1])),
            "limits": self.limits.tolist(),
            "shape": [int(B), int(T), ZERITH_ACTION_DIM],
        }

    def provenance(self) -> dict[str, Any]:
        return {
            "bridge": "M4_0.external_action_bridge.v1",
            "norm_stats_path": self.norm_stats_path,
            "norm_stats_sha256": (sha256_file(self.norm_stats_path)
                                  if self.norm_stats_path and Path(self.norm_stats_path).exists()
                                  else None),
            "first_six_dimensions_only": True,
            "padding_dims_discarded": True,
            "unnormalize_formula": "a=(y+1)/2*(q99-q01+1e-6)+q01",
            "pos_action_threshold_m": POS_ACTION_THRESHOLD.tolist(),
            "rot_action_threshold_rad": ROT_ACTION_THRESHOLD.tolist(),
            "limits_action_units": self.limits.tolist(),
            "limits_source": "pos_action_bounds/pos_action_threshold = 0.05/0.02 = 2.5",
            "ema_applied_here": False,
            "env_owns_ema": "0.2*new + 0.8*prev, inside factory_env._pre_physics_step",
            "dims_3_4_authority": "NONE (env overwrites roll=pi, pitch=0 each control step)",
        }
