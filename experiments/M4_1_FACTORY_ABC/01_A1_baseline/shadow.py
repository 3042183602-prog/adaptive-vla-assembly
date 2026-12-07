#!/usr/bin/env python3
"""Shadow-only Stage 0 Physical Belief + candidate residual for M4.1 T4.

This is the A4 mechanism, not a new policy.  On every executed control step it:
  1. builds the same proxy step used by M4.0 A4 from the live corrected measurement,
  2. calls the frozen Stage 0 5-member ensemble once,
  3. computes a diagnostic candidate delta with the M4.0 shadow adapter,
  4. passes that candidate through the same ActionBridge ONLY for logging.

The candidate is never sent to env.step.  The runner executes the frozen A1 base action and
asserts final_action == base_action for every step.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from action_bridge import ActionBridge, POS_ACTION_THRESHOLD
from shadow_adapter import BeliefResidualAdapter


def trust_state(belief: dict[str, Any] | None) -> str:
    if belief is None:
        return "NO_BELIEF"
    if not belief.get("finite", False):
        return "NONFINITE"
    if not belief.get("within_train_range", True):
        return "OOD"
    if float(belief.get("sigma_um", 0.0)) > 60.1:
        return "LOW_CONFIDENCE"
    return "TRUSTED"


class ShadowRecorder:
    """One episode of per-step belief inference and candidate-delta logging."""

    def __init__(self, ensemble: str, dataset: str, m3_14_dir: str, norm_stats: str):
        self.ensemble = str(ensemble)
        self.dataset = str(dataset)
        self.m3_14_dir = str(m3_14_dir)
        self.norm_stats = str(norm_stats)
        self.ok = False
        self.error = None
        self.OBF = None
        self.predictor = None
        self.adapter = None
        self.bridge = None
        self.history = None
        self.steps = 0
        self.n_errors = 0
        self._load()

    def _load(self):
        try:
            p = Path(self.m3_14_dir)
            if not p.exists():
                raise FileNotFoundError("M3.14 dir not found: " + str(p))
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
            import online_belief_features as OBF  # noqa: E402
            self.OBF = OBF
            self.predictor = OBF.BeliefPredictor(self.ensemble, dataset_path=self.dataset)
            self.adapter = BeliefResidualAdapter()
            self.bridge = ActionBridge(self.norm_stats)
            self.ok = True
        except Exception as exc:  # noqa: BLE001
            self.error = repr(exc)
            self.ok = False

    def start_episode(self, env_id: str = "FACTORY_NATIVE"):
        if not self.ok:
            return
        self.history = self.OBF.Stage0OnlineHistory(env_id)

    def step(self, m_pre: dict[str, Any], base_action, k: int) -> dict[str, Any]:
        if not self.ok or self.history is None:
            return {"shadow_status": "NOT_RUN", "shadow_error": self.error,
                    "candidate_not_executed": True}
        try:
            lat = np.asarray(m_pre["lat_vec_mm"], dtype=np.float64).reshape(3)
            lat_norm = float(np.linalg.norm(lat))
            lat_um = lat_norm * 1000.0
            unit = lat / (lat_norm + 1e-12)
            base_m = np.asarray(base_action, dtype=np.float64)[:3] * POS_ACTION_THRESHOLD
            cmd_lat_um = float(np.dot(base_m, unit) * 1e6)
            contact = bool(m_pre.get("in_contact", False))
            depth = float(m_pre.get("depth_mm", 0.0))
            proxy = {
                "target_offset_um": max(0.0, lat_um + cmd_lat_um),
                "steady_joint_pos_um": lat_um,
                "steady_actual_offset_um": lat_um,
                "steady_force_n": float(m_pre.get("contact_force_n", 0.0)),
                "steady_radial_force_n": float(m_pre.get("contact_force_radial_n", 0.0)),
                "steady_axial_force_n": float(m_pre.get("contact_force_axial_n", 0.0)),
                "steady_force_vector_n": m_pre.get("contact_force", [0.0, 0.0, 0.0]),
                "peg_tilt_deg": float(m_pre.get("tilt_deg", 0.0)),
                "peg_tip_s_mm": max(0.0, depth),
                "hold_index": int(k),
                "n_contact_rows_last": 1 if contact else 0,
                "penetration_mm": (max(0.0, depth - 25.0)
                                   if float(m_pre.get("lateral_mm", 999.0)) <= 1.0 else 0.0),
            }
            xrow = self.history.add_executed_step(proxy)
            belief = self.predictor.predict(xrow["x77"])
            cand = self.adapter.candidate(m_pre["lat_vec_mm"], belief, contact=contact,
                                          pos_threshold=float(POS_ACTION_THRESHOLD[0]))
            cand_bridge = self.bridge.step_from_decoded(base_action, delta=cand.candidate_delta)
            self.steps += 1
            return {
                "shadow_status": "RUN",
                "proxy_step": proxy,
                "x77": xrow["x77"],
                "belief": belief,
                "belief_mu_um": belief.get("mu_um"),
                "belief_sigma_um": belief.get("sigma_um"),
                "belief_tilt_deg": belief.get("tilt_deg"),
                "belief_contact_level": belief.get("contact_level"),
                "belief_confidence": belief.get("confidence"),
                "ood_score": belief.get("max_abs_z"),
                "within_train_range": belief.get("within_train_range"),
                "n_out_of_range_dims": belief.get("n_out_of_range_dims"),
                "trust_state": trust_state(belief),
                "candidate_delta": cand.candidate_delta,
                "candidate_delta_norm": cand.candidate_delta_norm,
                "candidate_step_um": cand.candidate_step_um,
                "candidate_reason": cand.reason,
                "candidate_confidence": cand.confidence,
                "belief_mu_effective_um": cand.belief_mu_effective_um,
                "belief_sigma_effective_um": cand.belief_sigma_effective_um,
                "belief_saturated": cand.belief_saturated,
                "candidate_final_if_executed": cand_bridge.final_action,
                "candidate_clamp_hits": cand_bridge.clamp_hits,
                "candidate_clamp_count": cand_bridge.clamp_count,
                "candidate_not_executed": True,
            }
        except Exception as exc:  # noqa: BLE001
            self.n_errors += 1
            return {"shadow_status": "ERROR", "shadow_error": repr(exc),
                    "candidate_not_executed": True, "candidate_delta": [0.0] * 6}

    def end_episode(self):
        if self.history is not None:
            self.history.end_episode()

    def stats(self) -> dict[str, Any]:
        return {"ok": self.ok, "error": self.error, "n_calls": self.steps,
                "n_errors": self.n_errors,
                "predictor": self.predictor.stats() if self.predictor is not None else None}
