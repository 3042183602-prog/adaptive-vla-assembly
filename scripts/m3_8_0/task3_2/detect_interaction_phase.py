#!/usr/bin/env python3
"""M3.8.0 Task 3.2 - Task 2: candidate interaction-phase detection from DEPLOYABLE signals only.

No contact sensor, no contact force and no joint torque exist in this task (see the audit). The only
evidence of interaction available online is that the descent the robot is still commanding stops
producing motion, and how that motion evolves.

Two deployable landmarks are detected per episode
  bottoming_step  optimal two-segment split of the descent-rate series
                  rate[t] = -(p_z[t+1] - p_z[t]) / dt      (FK fingertip, deployable)
                  the split minimises the within-segment sum of squares, so there is no free
                  threshold; it marks the moment the arm can no longer descend.
  deviation_step  first step where the descent rate leaves the free-flight trend, i.e. the residual
                  of a quadratic fit over the early window exceeds 3 robust standard deviations.

The candidate interaction window is [deviation_step, bottoming_step].

Offline validation uses simulator ground truth (never an input, never a label for a model):
  gt_peg_contact   first step where the PEG (not the fingertip) is within 2 mm of the hole root
  gt_peg_bottom    first step after which the peg-to-hole gap stops decreasing

Wording rule: these are CANDIDATE INTERACTION PHASES, not detected physical contact.

Usage
  python scripts/m3_8_0/task3_2/detect_interaction_phase.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

EARLY = (3, 11)          # free-flight fit window (the first 3 steps move upwards)
SIGMA = 3.0
PEG_TOL_MM = 2.0


def descent_rate(e):
    p = e["ftp_pos"]
    return -(p[1:, 2] - p[:-1, 2]) / common.DT          # mm/s, positive = descending


def optimal_split(rate, minlen=5):
    n = len(rate)
    best = (float("inf"), -1)
    for k in range(minlen, n - minlen):
        a, b = rate[:k], rate[k:]
        sse = float(((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum())
        if sse < best[0]:
            best = (sse, k)
    return best[1]


def deviation_step(rate, lo, hi):
    idx = np.arange(lo, hi)
    if len(idx) < 4:
        return -1
    coef = np.polyfit(idx, rate[lo:hi], 2)
    fit = np.polyval(coef, idx)
    res = rate[lo:hi] - fit
    mad = float(np.median(np.abs(res - np.median(res)))) * 1.4826 + 1e-6
    for t in range(hi, len(rate)):
        pred = float(np.polyval(coef, t))
        if abs(rate[t] - pred) > SIGMA * mad:
            return int(t)
    return -1


def gt_landmarks(e):
    """offline only. peg = held asset root; the peg reaches the hole root when inserted."""
    peg = e["peg_pos"][:, 2] * 1000.0
    hole = e["hole_pos"][:, 2] * 1000.0
    gap = peg - hole
    contact = int(np.where(gap <= PEG_TOL_MM)[0][0]) if (gap <= PEG_TOL_MM).any() else -1
    dg = np.diff(gap)
    bottom = -1
    for t in range(5, len(dg)):
        if dg[t - 3:t + 1].max() < 0.05:          # gap stopped shrinking for 4 steps
            bottom = t
            break
    return contact, bottom


def main():
    eps = common.load_episodes()
    rows = []
    for ep_id, e in eps.items():
        rate = descent_rate(e)
        bottom = optimal_split(rate)
        dev = deviation_step(rate, *EARLY)
        gc, gb = gt_landmarks(e)
        rows.append({
            "episode": ep_id, "split": e["split"], "theta_mag": e["theta_mag"],
            "offset_mm": e["offset_mm"], "success": e["success"],
            "bottoming_step": int(bottom), "deviation_step": int(dev),
            "window_length": int(bottom - dev) if (dev >= 0 and bottom > dev) else None,
            "gt_peg_contact_offline": int(gc), "gt_peg_bottom_offline": int(gb),
            "bottoming_minus_gt_bottom": (bottom - gb) if gb >= 0 else None,
            "deviation_minus_gt_contact": (dev - gc) if (gc >= 0 and dev >= 0) else None,
            "peak_descent_mm_s": float(rate.max()),
            "rate_after_bottoming_mean": float(rate[bottom:].mean()) if bottom < len(rate) else None,
        })

    def summarise(key, delta_key):
        onsets = [r[key] for r in rows if r[key] >= 0]
        deltas = [r[delta_key] for r in rows if r[delta_key] is not None]
        return {"detected": len(onsets), "detection_rate": len(onsets) / len(rows),
                "mean_step": float(np.mean(onsets)) if onsets else None,
                "sd_step": float(np.std(onsets)) if onsets else None,
                "n_compared_with_gt": len(deltas),
                "gt_agreement_within_2": (float(np.mean([abs(x) <= 2 for x in deltas]))
                                          if deltas else None),
                "gt_agreement_within_5": (float(np.mean([abs(x) <= 5 for x in deltas]))
                                          if deltas else None),
                "signed_offset_mean": float(np.mean(deltas)) if deltas else None,
                "signed_offset_sd": float(np.std(deltas)) if deltas else None}

    out = {"n_episodes": len(rows),
           "bottoming": summarise("bottoming_step", "bottoming_minus_gt_bottom"),
           "deviation": summarise("deviation_step", "deviation_minus_gt_contact"),
           "window": {"n": sum(1 for r in rows if r["window_length"]),
                      "mean_length_steps": float(np.mean([r["window_length"] for r in rows
                                                          if r["window_length"]])),
                      "sd_length_steps": float(np.std([r["window_length"] for r in rows
                                                       if r["window_length"]]))},
           "per_group": {}, "per_episode": rows,
           "parameters": {"early_window": EARLY, "sigma": SIGMA, "peg_tol_mm": PEG_TOL_MM,
                          "min_segment_steps": 5},
           "wording": ("candidate interaction phase / motion-response change; NOT a detected "
                       "contact state"),
           "limitations": [
               "bottoming marks the end of the descending motion, which is the completion of the "
               "insertion rather than the first touch",
               "the deviation onset needs a smooth early window; episodes that deviate immediately "
               "return no onset",
               "a single window per episode is reported; slip and re-contact are not modelled",
               "the GT landmarks come from the hole and peg poses, which are simulator ground "
               "truth and are used only to score the deployable detector",
           ]}
    for mag in sorted({r["theta_mag"] for r in rows}):
        sub = [r for r in rows if r["theta_mag"] == mag]
        b = [r["bottoming_step"] for r in sub if r["bottoming_step"] >= 0]
        d = [r["deviation_step"] for r in sub if r["deviation_step"] >= 0]
        out["per_group"]["tilt%.1f" % mag] = {
            "n": len(sub), "success_rate": float(np.mean([r["success"] for r in sub])),
            "bottoming_mean": float(np.mean(b)) if b else None,
            "bottoming_sd": float(np.std(b)) if b else None,
            "deviation_mean": float(np.mean(d)) if d else None,
            "deviation_sd": float(np.std(d)) if d else None}
    common.RES.mkdir(parents=True, exist_ok=True)
    (common.RES / "interaction_phase.json").write_text(json.dumps(out, indent=1, default=str),
                                                       encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("bottoming", "deviation", "window", "per_group")},
                     indent=1, default=str))
    print("WROTE", common.RES / "interaction_phase.json")


if __name__ == "__main__":
    main()
