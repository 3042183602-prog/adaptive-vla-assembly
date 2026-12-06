#!/usr/bin/env python3
"""Erratum: the recorded per-episode force slope was computed against the ACTUAL radial offset.

The servo cannot push the peg past the bore wall, so the ACTUAL radial displacement saturates once
contact is made; a force-vs-actual slope then measures the wall's compliance, not the contact
stiffness, and reports ~1.43 N/um instead of ~0.076 N/um.  The physically meaningful quantity is
force vs the COMMANDED offset (the T2.1.4 convention).  The belief feature builder already uses the
commanded offset; this script recomputes the per-episode outcome field for every collected episode
and cross-checks the result against the independent T2.1.4 measurement.

    python stage0_fix_slope.py --probe <probe dir> --out results/stage0/probe_slope_erratum.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

THR = 0.04
T214_SLOPE = {20: 0.074034, 57: 0.073065, 150: 0.076335}   # N/um, independent T2.1.4 measurement


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="results/stage0/probe")
    ap.add_argument("--out", default="results/stage0/probe_slope_erratum.json")
    args = ap.parse_args()
    rows = []
    for env in sorted(os.listdir(args.probe)):
        d = os.path.join(args.probe, env)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not (fn.startswith("ep_") and fn.endswith(".json")):
                continue
            E = json.load(open(os.path.join(d, fn), encoding="utf-8"))
            h = E["holds"]
            tgt = np.array([x["target_offset_um"] for x in h], float)
            act = np.array([x["steady_actual_offset_um"] for x in h], float)
            F = np.array([x["steady_force_n"] for x in h], float)
            hit = np.where(F > THR)[0]
            row = {"env_id": env, "episode": E["episode_index"],
                   "clearance_um": E["physical_ground_truth"]["clearance_um"],
                   "recorded_force_slope_n_per_um":
                       E["outcome"].get("force_slope_n_per_um"),
                   "force_slope_vs_target_n_per_um": None,
                   "force_slope_vs_actual_n_per_um": None,
                   "actual_offset_saturation_ratio": None}
            if len(hit):
                i = int(hit[0])
                dt = float(tgt[-1] - tgt[i])
                da = float(act[-1] - act[i])
                row["force_slope_vs_target_n_per_um"] = (
                    float((F[-1] - F[i]) / dt) if dt > 1e-9 else None)
                row["force_slope_vs_actual_n_per_um"] = (
                    float((F[-1] - F[i]) / da) if da > 1e-9 else None)
                row["actual_offset_saturation_ratio"] = (
                    float(da / dt) if dt > 1e-9 else None)
            rows.append(row)
    by_lvl = {}
    for r in rows:
        s = r["force_slope_vs_target_n_per_um"]
        if s is None:
            continue
        by_lvl.setdefault(int(r["clearance_um"]), []).append(s)
    summary = {}
    for lvl, v in sorted(by_lvl.items()):
        summary[str(lvl)] = {"n": len(v), "mean_n_per_um": float(np.mean(v)),
                             "std_n_per_um": float(np.std(v)),
                             "min": float(np.min(v)), "max": float(np.max(v))}
    # cross-check against the independent T2.1.4 measurement on the same clearance values
    xcheck = {}
    for lvl, target in T214_SLOPE.items():
        got = summary.get(str(lvl))
        if got:
            xcheck["%d_um" % lvl] = {"stage0_mean": got["mean_n_per_um"], "t214": target,
                                     "relative_diff": float(got["mean_n_per_um"] / target - 1.0)}
    rep = {"kind": "slope_erratum",
           "why": "the recorded field was force vs ACTUAL radial offset, which saturates at the "
                  "bore wall; the meaningful contact stiffness is force vs COMMANDED offset",
           "n_episodes": len(rows),
           "n_episodes_with_contact": int(sum(1 for r in rows
                                              if r["force_slope_vs_target_n_per_um"] is not None)),
           "per_clearance": summary,
           "cross_check_against_T214": xcheck,
           "saturation_ratio_mean": float(np.mean([r["actual_offset_saturation_ratio"]
                                                   for r in rows
                                                   if r["actual_offset_saturation_ratio"]]))}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": rep, "episodes": rows}, f, indent=1)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
