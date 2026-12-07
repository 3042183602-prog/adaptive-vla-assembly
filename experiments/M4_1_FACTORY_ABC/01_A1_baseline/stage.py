#!/usr/bin/env python3
"""Failure-stage classification and per-episode / cross-episode summaries.

The five stages are a post-hoc DESCRIPTION of how far the trajectory progressed.  They are
not an alternative success criterion.  Official Factory success remains the only primary
success metric.

Stage rules (fixed before the run; documented in docs/M4.1_STAGE1_A1_BASELINE.md):

  Approach        never reached the mouth-plane vicinity: max depth < -5 mm
  Alignment       reached the mouth-plane vicinity, but neither aligned at the mouth
                  (depth >= -2 mm AND lateral <= 1.0 mm) nor made an acceptable mouth
                  contact (force > 0.2 N at depth >= -2 mm AND lateral <= 5.5 mm)
  First Contact   aligned or made an acceptable mouth/chamfer contact, but never entered
                  >= 1 mm with lateral <= 1.0 mm
  Insertion       entered >= 1 mm with lateral <= 1.0 mm, but never reached the near-final
                  depth (max inside-bore depth < 24 mm)
  Final Completion reached >= 24 mm inside the bore but official success never became true
  Success         official success true at least once (failure_stage = null)

All thresholds are diagnostic and symmetric with the corrected peg-tip convention.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

STAGES = ("Approach", "Alignment", "First Contact", "Insertion", "Final Completion")
CONTACT_N = 0.2
APPROACH_DEPTH_MM = -5.0
APPROACH_LATERAL_MM = 8.5  # retained for reporting the old corridor check
ALIGN_DEPTH_MM = -2.0
ALIGN_LATERAL_MM = 1.0
CONTACT_DEPTH_MM = -2.0
CONTACT_LATERAL_MM = 5.5
INSERT_DEPTH_MM = 1.0
INSERT_LATERAL_MM = 1.0
NEAR_FINAL_DEPTH_MM = 24.0
BORE_LATERAL_MM = 1.0


def _stats(values: Iterable[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None,
                "p10": None, "p90": None}
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max()),
            "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}


def trajectory(rows: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any], str]]:
    """Chronological measured states: initial, then every available post-step state.

    The 149th env.step triggers Factory's mandatory auto-reset; its post-step state belongs to
    the NEXT episode and is therefore not used.  The pre-step state of that last step is used
    only to keep the trajectory continuous, and is marked 'before_auto_reset'.
    """
    out: list[tuple[int, dict[str, Any], str]] = []
    if rows:
        out.append((-1, rows[0]["state_before"], "initial"))
    for r in rows:
        if r.get("state_after") is not None:
            out.append((int(r["k"]), r["state_after"], "after"))
        else:
            out.append((int(r["k"]), r["state_before"], "before_auto_reset"))
    return out


def stage_flags(traj: list[tuple[int, dict[str, Any], str]], success: bool) -> dict[str, Any]:
    # Approach is an AXIAL milestone: the peg lower face reached the mouth-plane vicinity.
    # Lateral proximity is the separate Alignment milestone.  A peg that descends to the
    # block top 18 mm off axis has approached but failed alignment; calling that "Approach"
    # would hide the actual failure mode.
    approach = any(s["depth_mm"] >= -5.0 for _k, s, _p in traj)
    aligned = any(s["depth_mm"] >= ALIGN_DEPTH_MM and s["lateral_mm"] <= ALIGN_LATERAL_MM
                  for _k, s, _p in traj)
    contact_ok = any(s["in_contact"] and s["depth_mm"] >= CONTACT_DEPTH_MM
                     and s["lateral_mm"] <= CONTACT_LATERAL_MM for _k, s, _p in traj)
    inserted = any(s["depth_mm"] >= INSERT_DEPTH_MM and s["lateral_mm"] <= INSERT_LATERAL_MM
                   for _k, s, _p in traj)
    inside = [(k, s) for k, s, _p in traj if s["lateral_mm"] <= BORE_LATERAL_MM]
    max_depth_inside = max((s["depth_mm"] for _k, s in inside), default=None)
    near_final = bool(max_depth_inside is not None and max_depth_inside >= NEAR_FINAL_DEPTH_MM)
    flags = {
        "approach_reached": bool(approach),
        "aligned_at_mouth": bool(aligned),
        "contact_ok": bool(contact_ok),
        "inserted_ge_1mm": bool(inserted),
        "near_final_depth": near_final,
        "official_success": bool(success),
    }
    if success:
        stage = None
    elif not approach:
        stage = "Approach"
    elif not (aligned or contact_ok):
        stage = "Alignment"
    elif not inserted:
        stage = "First Contact"
    elif not near_final:
        stage = "Insertion"
    else:
        stage = "Final Completion"
    return {**flags, "failure_stage": stage}


def episode_summary(payload: dict[str, Any], step_dt: float) -> dict[str, Any]:
    rows = payload["rows"]
    initial = rows[0]["state_before"] if rows else {}
    traj = trajectory(rows)
    success = bool(payload.get("success", False))
    flags = stage_flags(traj, success)

    first_contact = None
    for k, s, phase in traj:
        if s.get("in_contact"):
            first_contact = (k, s, phase)
            break
    first = first_contact[1] if first_contact else None
    contact_k = first_contact[0] if first_contact else None
    contact_lat = first["lateral_mm"] if first else None
    contact_depth = first["depth_mm"] if first else None
    post_contact = [(k, s) for k, s, _p in traj
                    if contact_k is not None and k >= contact_k]
    post_depth_gain = (max(s["depth_mm"] for _k, s in post_contact) - contact_depth
                       if post_contact and contact_depth is not None else None)
    max_depth_post = (max(s["depth_mm"] for _k, s in post_contact) if post_contact else None)

    depths = [s["depth_mm"] for _k, s, _p in traj]
    lats = [s["lateral_mm"] for _k, s, _p in traj]
    tilts = [s["tilt_deg"] for _k, s, _p in traj]
    forces = [s["contact_force_n"] for _k, s, _p in traj]
    inside = [(k, s) for k, s, _p in traj if s["lateral_mm"] <= BORE_LATERAL_MM]
    max_depth_inside = max((s["depth_mm"] for _k, s in inside), default=None)
    max_depth_state = max(traj, key=lambda t: t[1]["depth_mm"])[1] if traj else None
    max_depth_inside_state = (max(inside, key=lambda t: t[1]["depth_mm"])[1] if inside else None)
    max_pen_inside = (max(0.0, max_depth_inside - 25.0) if max_depth_inside is not None else None)
    max_pen_any = max((max(0.0, d - 25.0) for d in depths), default=None)
    contact_steps = [(k, s) for k, s, _p in traj if s.get("in_contact")]
    outside_contact_steps = [(k, s) for k, s in contact_steps
                             if s["depth_mm"] < CONTACT_DEPTH_MM
                             or s["lateral_mm"] > CONTACT_LATERAL_MM]

    reward_sum = float(sum(float(r.get("reward", 0.0)) for r in rows))
    # Rectangle rule on the measured states.  The final auto-reset row uses its pre-step
    # state, never the next episode's reset state.
    force_integral = 0.0
    for r in rows:
        s = r.get("state_after") or r.get("state_before") or {}
        force_integral += float(s.get("contact_force_n", 0.0)) * step_dt

    e_x = [r.get("tracking", {}).get("e_x_mm") for r in rows]
    e_R = [r.get("tracking", {}).get("e_R_deg") for r in rows]
    track_ratio = [r.get("tracking", {}).get("tracking_ratio") for r in rows]
    yaw_err = [r.get("tracking", {}).get("yaw_error_deg") for r in rows]
    margins = [(r.get("state_after") or r.get("state_before") or {}).get(
        "joint_limit_margin_rad") for r in rows]
    ema_lag = [r.get("action", {}).get("ema_lag_norm") for r in rows]
    base_box = [r.get("action", {}).get("base_exceeds_unit_box") for r in rows]
    clip_counts = [r.get("target", {}).get("env_pos_clip_count", 0) for r in rows]

    return {
        "episode_id": payload.get("episode_id"),
        "seed": payload.get("seed"),
        "success": success,
        "reward": round(reward_sum, 6),
        "steps": len(rows),
        "max_steps": payload.get("max_steps"),
        "completion_time_wall_s": payload.get("wall_seconds"),
        "completion_time_sim_s": round(len(rows) * step_dt, 6),
        "peak_force_n": round(max(forces), 6) if forces else None,
        "force_integral_n_s": round(force_integral, 6),
        "lateral_error_mm": round(min(lats), 6) if lats else None,
        "lateral_error_final_mm": round(lats[-1], 6) if lats else None,
        "lateral_error_at_max_depth_mm": (round(max_depth_state["lateral_mm"], 6)
                                           if max_depth_state else None),
        "angular_error_deg": (round(max_depth_state["tilt_deg"], 6)
                              if max_depth_state else None),
        "angular_error_min_deg": round(min(tilts), 6) if tilts else None,
        "angular_error_max_deg": round(max(tilts), 6) if tilts else None,
        "angular_error_final_deg": round(tilts[-1], 6) if tilts else None,
        "insertion_depth_mm": (round(max_depth_inside, 6)
                               if max_depth_inside is not None else None),
        "insertion_depth_overall_mm": round(max(depths), 6) if depths else None,
        "max_depth_mm": round(max(depths), 6) if depths else None,
        "max_depth_inside_bore_mm": (round(max_depth_inside, 6)
                                     if max_depth_inside is not None else None),
        "max_penetration_mm": (round(max_pen_inside, 6)
                               if max_pen_inside is not None else None),
        "max_penetration_overall_mm": round(max_pen_any, 6) if max_pen_any is not None else None,
        "max_depth_step": (int(traj[max(range(len(traj)),
                                        key=lambda i: traj[i][1]["depth_mm"])][0])
                            if traj else None),
        "n_contact_steps": len(contact_steps),
        "n_contact_steps_outside_bore": len(outside_contact_steps),
        "ever_in_contact": bool(contact_steps),
        "first_contact_k": contact_k,
        "first_contact_phase": first_contact[2] if first_contact else None,
        "first_contact_lateral_mm": round(contact_lat, 6) if contact_lat is not None else None,
        "first_contact_depth_mm": round(contact_depth, 6) if contact_depth is not None else None,
        "first_contact_outside_bore": bool(first_contact and (
            contact_depth < CONTACT_DEPTH_MM or contact_lat > CONTACT_LATERAL_MM)),
        "post_contact_depth_gain_mm": (round(post_depth_gain, 6)
                                       if post_depth_gain is not None else None),
        "post_contact_max_depth_mm": (round(max_depth_post, 6)
                                      if max_depth_post is not None else None),
        "initial_lateral_mm": round(initial.get("lateral_mm"), 6) if initial else None,
        "initial_depth_mm": round(initial.get("depth_mm"), 6) if initial else None,
        "initial_tilt_deg": round(initial.get("tilt_deg"), 6) if initial else None,
        "initial_in_contact": bool(initial.get("in_contact", False)),
        **flags,
        "e_x_mm": _stats(e_x),
        "e_R_deg": _stats(e_R),
        "tracking_ratio": _stats(track_ratio),
        "yaw_error_deg": _stats(yaw_err),
        "joint_limit_margin_rad": _stats(margins),
        "ema_lag_norm": _stats(ema_lag),
        "n_action_unit_box_violations": int(sum(bool(x) for x in base_box)),
        "n_bridge_would_clamp": int(sum(bool(r.get("action", {}).get("bridge_would_clamp"))
                                        for r in rows)),
        "n_env_clip_steps": int(sum(1 for c in clip_counts if c)),
        "env_clip_components_total": int(sum(int(c or 0) for c in clip_counts)),
        "ema_contract_max_abs": payload.get("ema_contract_max_abs"),
        "final_equals_base_all": all(bool(r.get("action", {}).get("final_equals_base"))
                                     for r in rows),
        "post_auto_reset_state_used": bool(rows and rows[-1].get("state_after") is None),
    }


def aggregate(summaries: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    n = len(summaries)
    success = [s for s in summaries if s["success"]]
    stages = {k: 0 for k in STAGES}
    for s in summaries:
        if s.get("failure_stage") is None:
            stages["Success"] = stages.get("Success", 0) + 1
        else:
            stages[s["failure_stage"]] += 1
    out: dict[str, Any] = {
        "n_episodes": n,
        "n_success": len(success),
        "success_rate": (len(success) / n) if n else None,
        "seeds": seeds,
        "failure_stage_distribution": stages,
        "n_approach_reached": int(sum(s["approach_reached"] for s in summaries)),
        "n_aligned_at_mouth": int(sum(s["aligned_at_mouth"] for s in summaries)),
        "n_contact_ok": int(sum(s["contact_ok"] for s in summaries)),
        "n_inserted_ge_1mm": int(sum(s["inserted_ge_1mm"] for s in summaries)),
        "n_near_final_depth": int(sum(s["near_final_depth"] for s in summaries)),
        "n_ever_in_contact": int(sum(s["ever_in_contact"] for s in summaries)),
        "n_first_contact_outside_bore": int(sum(s["first_contact_outside_bore"] for s in summaries)),
        "n_initial_contact": int(sum(s["initial_in_contact"] for s in summaries)),
        "n_env_clip_steps": int(sum(s["n_env_clip_steps"] for s in summaries)),
        "n_action_unit_box_violations": int(sum(s["n_action_unit_box_violations"] for s in summaries)),
        "n_bridge_would_clamp": int(sum(s["n_bridge_would_clamp"] for s in summaries)),
        "final_equals_base_all_episodes": all(s["final_equals_base_all"] for s in summaries),
        "steps_total": int(sum(s["steps"] for s in summaries)),
        "wall_seconds_total": float(sum(s["completion_time_wall_s"] or 0 for s in summaries)),
        "peak_force_n": _stats([s["peak_force_n"] for s in summaries]),
        "force_integral_n_s": _stats([s["force_integral_n_s"] for s in summaries]),
        "lateral_error_mm": _stats([s["lateral_error_mm"] for s in summaries]),
        "angular_error_deg": _stats([s["angular_error_deg"] for s in summaries]),
        "insertion_depth_mm": _stats([s["insertion_depth_mm"] for s in summaries]),
        "max_depth_inside_bore_mm": _stats([s["max_depth_inside_bore_mm"] for s in summaries]),
        "max_penetration_mm": _stats([s["max_penetration_mm"] for s in summaries]),
        "first_contact_k": _stats([s["first_contact_k"] for s in summaries]),
        "first_contact_lateral_mm": _stats([s["first_contact_lateral_mm"] for s in summaries]),
        "first_contact_depth_mm": _stats([s["first_contact_depth_mm"] for s in summaries]),
        "post_contact_depth_gain_mm": _stats([s["post_contact_depth_gain_mm"] for s in summaries]),
        "e_x_mm_median": _stats([s["e_x_mm"]["median"] for s in summaries]),
        "e_x_mm_max": _stats([s["e_x_mm"]["max"] for s in summaries]),
        "e_R_deg_median": _stats([s["e_R_deg"]["median"] for s in summaries]),
        "e_R_deg_max": _stats([s["e_R_deg"]["max"] for s in summaries]),
        "tracking_ratio_median": _stats([s["tracking_ratio"]["median"] for s in summaries]),
        "yaw_error_deg_median": _stats([s["yaw_error_deg"]["median"] for s in summaries]),
        "joint_limit_margin_rad_min": _stats([s["joint_limit_margin_rad"]["min"] for s in summaries]),
        "ema_lag_norm_median": _stats([s["ema_lag_norm"]["median"] for s in summaries]),
        "env_clip_components_total": int(sum(s["env_clip_components_total"] for s in summaries)),
    }
    return out
