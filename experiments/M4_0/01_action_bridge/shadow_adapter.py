#!/usr/bin/env python3
"""A4 Shadow-mode candidate residual adapter (diagnostic, NOT trained, NOT executed).

The Stage 0 ensemble predicts a radial clearance.  This adapter turns that belief plus the
current observed lateral offset into a candidate 6-D residual for the external ActionBridge.
It is deliberately simple and deterministic:

    lateral_um  = ||lateral_vec_mm|| * 1000
    mu_um       = clip(belief.mu_um, 0, 3000)       # OOD saturation guard
    sigma_um    = clip(belief.sigma_um, 0, 600)    # OOD saturation guard
    confidence  = 1 / (1 + sigma_um / 60.1)
    excess_um   = max(lateral_um - mu_um, 0)
    step_um     = min(0.5 * excess_um, 5000) * confidence
    delta_xy    = -unit(lateral_vec) * step_um * 1e-6 / pos_threshold
    delta[3:6]  = 0     # dims 3/4 have no authority and dim 5 yaw is not used

The raw belief is always logged.  The clip exists only so that an OOD Stage 0 prediction cannot
make the diagnostic candidate trivially zero (or explode); it is not a recalibration.

This is a *candidate only*.  A4 intentionally sets the executed residual to zero, so
final_action == base_action.  The candidate is passed through the same ActionBridge limits and
logged with clamp hits, which is why A/B/C later share one bridge and one clamp.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

CONFIDENCE_SIGMA_REF_UM = 60.1


@dataclass
class ShadowCandidate:
    candidate_delta: list[float]
    candidate_delta_norm: float
    candidate_step_um: float
    lateral_um: float
    belief_mu_um: float | None
    belief_sigma_um: float | None
    confidence: float
    reason: str
    belief_mu_effective_um: float | None = None
    belief_sigma_effective_um: float | None = None
    belief_saturated: bool = False
    trained: bool = False
    candidate_only: bool = True
    authority_mask: list[bool] = field(default_factory=lambda: [True, True, True, False, False, False])

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class BeliefResidualAdapter:
    """Belief -> candidate delta, with no training and no execution authority."""

    name = "M4_0.shadow_belief_residual_candidate.v1"

    def __init__(self, pos_threshold: float = 0.02, gain: float = 0.5,
                 max_step_um: float = 5000.0, sigma_ref_um: float = CONFIDENCE_SIGMA_REF_UM,
                 max_belief_um: float = 3000.0, max_sigma_um: float = 600.0):
        self.pos_threshold = float(pos_threshold)
        self.gain = float(gain)
        self.max_step_um = float(max_step_um)
        self.sigma_ref_um = float(sigma_ref_um)
        self.max_belief_um = float(max_belief_um)
        self.max_sigma_um = float(max_sigma_um)

    def candidate(self, lateral_vec_mm, belief: dict | None, contact: bool = False,
                  pos_threshold: float | None = None) -> ShadowCandidate:
        lat = np.asarray(lateral_vec_mm, dtype=np.float64).reshape(-1)
        if lat.shape != (3,):
            raise ValueError("lateral_vec_mm must be 3-D")
        lat_norm_um = float(np.linalg.norm(lat)) * 1000.0
        if belief is None:
            return ShadowCandidate(
                candidate_delta=[0.0] * 6, candidate_delta_norm=0.0, candidate_step_um=0.0,
                lateral_um=lat_norm_um, belief_mu_um=None, belief_sigma_um=None,
                confidence=0.0, reason="NO_BELIEF")
        mu = float(belief.get("mu_um", float("nan")))
        sigma = float(belief.get("sigma_um", float("nan")))
        finite = bool(np.isfinite(mu) and np.isfinite(sigma) and np.all(np.isfinite(lat)))
        confidence = (1.0 / (1.0 + max(sigma, 0.0) / self.sigma_ref_um)) if finite else 0.0
        if not finite or lat_norm_um < 1e-9:
            return ShadowCandidate(
                candidate_delta=[0.0] * 6, candidate_delta_norm=0.0, candidate_step_um=0.0,
                lateral_um=lat_norm_um, belief_mu_um=mu if np.isfinite(mu) else None,
                belief_sigma_um=sigma if np.isfinite(sigma) else None,
                confidence=confidence, reason="NONFINITE_OR_ZERO_LATERAL")
        mu_eff = float(np.clip(max(mu, 0.0), 0.0, self.max_belief_um))
        sigma_eff = float(np.clip(max(sigma, 0.0), 0.0, self.max_sigma_um))
        saturated = bool(mu > self.max_belief_um or sigma > self.max_sigma_um)
        confidence = 1.0 / (1.0 + sigma_eff / self.sigma_ref_um)
        excess_um = max(lat_norm_um - mu_eff, 0.0)
        step_um = min(self.gain * excess_um, self.max_step_um) * confidence
        if step_um <= 0.0:
            return ShadowCandidate(
                candidate_delta=[0.0] * 6, candidate_delta_norm=0.0, candidate_step_um=0.0,
                lateral_um=lat_norm_um, belief_mu_um=mu, belief_sigma_um=sigma,
                confidence=confidence, reason="BELIEVED_INSIDE_OR_NO_EXCESS",
                belief_mu_effective_um=mu_eff, belief_sigma_effective_um=sigma_eff,
                belief_saturated=saturated)
        pt = self.pos_threshold if pos_threshold is None else float(pos_threshold)
        direction = -lat / (np.linalg.norm(lat) + 1e-12)
        delta = np.zeros(6, dtype=np.float64)
        delta[:3] = direction * step_um * 1e-6 / pt
        reason = ("SHADOW_CANDIDATE: lateral=%.1fum mu=%.1fum sigma=%.1fum "
                  "mu_eff=%.1fum sigma_eff=%.1fum excess=%.1fum step=%.1fum"
                  % (lat_norm_um, mu, sigma, mu_eff, sigma_eff, excess_um, step_um))
        if saturated:
            reason += "; belief_saturated_to_guard"
        if contact:
            reason += "; contact=true (candidate still not executed)"
        return ShadowCandidate(
            candidate_delta=delta.tolist(), candidate_delta_norm=float(np.linalg.norm(delta)),
            candidate_step_um=float(step_um), lateral_um=lat_norm_um,
            belief_mu_um=mu, belief_sigma_um=sigma, confidence=float(confidence), reason=reason,
            belief_mu_effective_um=mu_eff, belief_sigma_effective_um=sigma_eff,
            belief_saturated=saturated)
