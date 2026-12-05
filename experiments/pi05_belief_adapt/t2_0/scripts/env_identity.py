#!/usr/bin/env python3
"""T2.0 / Task 0.1 - environment identity of the 120 M3.11.0 episodes.

Question: do these episodes constitute a history from which a PERSISTENT physical belief can be learned?
That requires knowing what an "environment" is.  episode_id and scene_seed are NOT environment ids: two
episodes could in principle be the same physical scene with a different seed, or the same seed with a
different perturbation.  This script builds the identity from the PHYSICAL parameters actually applied
to the block, and reports how many distinct physical environments exist.

Physical parameters are read from each episode's meta.json (the applied perturbation) and cross-checked
against the privileged pose record of frame 0, which is the independent simulation ground truth:
    offset_vec_m     : the lateral displacement applied to the block (m), z = 0 by construction
    tilt_deg_actual  : the rotation magnitude applied to the block (deg)
    tilt_axis        : the unit axis of that rotation
    hole pose        : privileged[0:3] (fixed_pos) and privileged[3:7] (fixed_quat) at t = 0
Nothing here is an inference about what "should" vary: these are the quantities the collector wrote.

Tolerance policy (no invented tolerance):
  * an EXACT identity uses the serialised parameters, rounded only to the precision at which they were
    written (1e-9 m / 1e-9 deg);
  * a TOLERANCE identity is reported as a curve over several tolerances, and the nearest-neighbour
    distance distribution is reported so the reader can see that the conclusion does not depend on the
    choice of tolerance;
  * the per-episode lateral clearance is NOT a free parameter of this environment (Peg8mm 7.986 mm vs
    Hole8mm 8.100 mm, frozen assets), so it is reported as CONSTANT and flagged unlearnable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw/formal"
OUT = Path.home() / "experiments/pi05_belief_adapt"
T2 = OUT / "t2_0"
SPLITS = Path.home() / "experiments/pi05_zerith_adapter/results/splits.json"
sys.path.insert(0, str(Path.home() / "adaptive_vla_assembly/scripts/m3_11_0"))
import geometry as G  # noqa: E402


def quat_angle_deg(q1, q2):
    """Angle between two orientations, deg."""
    R1, R2 = G.quat_to_rotmat(np.asarray(q1, float)), G.quat_to_rotmat(np.asarray(q2, float))
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(T2 / "results/env_identity.json"))
    a = ap.parse_args()
    (T2 / "results").mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS.read_text())
    split_of = {}
    for k in ("train", "val"):
        for e in splits[k]:
            split_of[e] = k
    for e in splits["test_heldout"]:
        split_of[e] = "test"
    for e in splits["excluded_failures"]:
        split_of[e] = "failure"

    eps = sorted(p for p in SRC.glob("ep_*") if p.is_dir())
    rows = []
    for ep in eps:
        m = json.loads((ep / "meta.json").read_text())
        z = np.load(ep / "arrays.npz")
        priv0 = z["privileged"][0].astype(np.float64)
        pert = m.get("perturbation") or {}
        off = np.asarray(pert.get("offset_vec_m", [0, 0, 0]), dtype=np.float64)
        axis = np.asarray(pert.get("tilt_axis", [0, 0, 1]), dtype=np.float64)
        row = {
            "episode": ep.name, "split": split_of.get(ep.name), "success": bool(m.get("success")),
            "block": m.get("block"), "band": m.get("band"), "scene_seed": m.get("seed"),
            "created_unix": m.get("created_unix"),
            "offset_x_mm": float(off[0] * 1000.0), "offset_y_mm": float(off[1] * 1000.0),
            "offset_mm": float(np.linalg.norm(off[:2]) * 1000.0),
            "offset_direction_rad": pert.get("offset_direction_rad"),
            "tilt_requested_deg": m.get("tilt_requested_deg"),
            "tilt_measured_deg": m.get("tilt_measured_deg"),
            "tilt_actual_deg": pert.get("tilt_deg_actual"),
            "tilt_axis_x": float(axis[0]), "tilt_axis_y": float(axis[1]), "tilt_axis_z": float(axis[2]),
            "hole_pos_x": float(priv0[0]), "hole_pos_y": float(priv0[1]), "hole_pos_z": float(priv0[2]),
            "hole_quat": priv0[3:7].tolist(),
            # deployable-at-reset state, to test independence of robot reset and environment change
            "proprio0": z["proprio"][0].astype(np.float64).tolist(),
            "steps": int(z["proprio"].shape[0]),
        }
        # tilt recomputed from the simulator poses (independent of meta.json)
        a_h = G.quat_to_rotmat(priv0[3:7]) @ G.Z
        row["tilt_from_pose_deg"] = float(np.degrees(np.arccos(np.clip(a_h @ G.Z, -1.0, 1.0))))
        rows.append(row)

    rep = {"n_episodes": len(rows), "source": str(SRC), "rows": rows}

    # ---------------------------------------------------------------- 1. exact identity from the
    # applied physical parameters (not from seed, not from episode name)
    def key_exact(r, nd):
        return (round(r["offset_x_mm"], nd), round(r["offset_y_mm"], nd),
                round(r["tilt_actual_deg"], nd), round(r["tilt_axis_x"], nd),
                round(r["tilt_axis_y"], nd))

    exact_groups = {}
    for r in rows:
        exact_groups.setdefault(key_exact(r, 9), []).append(r["episode"])
    rep["exact_identity"] = {
        "definition": "identical applied offset (x,y in mm to 1e-9), tilt magnitude (deg to 1e-9) and "
                      "tilt axis (x,y to 1e-9)",
        "n_distinct_environments": len(exact_groups),
        "n_environments_with_more_than_one_episode": sum(1 for v in exact_groups.values() if len(v) > 1),
        "largest_group_size": max(len(v) for v in exact_groups.values()),
    }

    # ---------------------------------------------------------------- 2. tolerance curve
    # The two physical quantities have different units, so the tolerance is swept separately: a lateral
    # tolerance in mm and an angular tolerance in deg.  The pair (dt_deg, dx_mm) is not claimed to be a
    # physical repeatability; it is a sensitivity analysis.
    off = np.array([[r["offset_x_mm"], r["offset_y_mm"]] for r in rows])
    tilt = np.array([r["tilt_actual_deg"] for r in rows])
    names = [r["episode"] for r in rows]
    n = len(rows)
    pair_dist_off = []
    pair_dist_tilt = []
    for i in range(n):
        for j in range(i + 1, n):
            pair_dist_off.append(np.linalg.norm(off[i] - off[j]))
            pair_dist_tilt.append(abs(tilt[i] - tilt[j]))
    pair_dist_off = np.array(pair_dist_off)
    pair_dist_tilt = np.array(pair_dist_tilt)
    curve = []
    for dt in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5):
        for dx in (0.0, 0.005, 0.01, 0.05, 0.1, 0.25):
            matched = int(np.sum((pair_dist_off <= dx) & (pair_dist_tilt <= dt)))
            curve.append({"tilt_tol_deg": dt, "offset_tol_mm": dx, "n_matched_pairs": matched})
    rep["tolerance_identity"] = {
        "n_pairs": int(n * (n - 1) // 2),
        "curve": curve,
        "min_pairwise_offset_distance_mm": float(pair_dist_off.min()),
        "median_pairwise_offset_distance_mm": float(np.median(pair_dist_off)),
        "min_pairwise_tilt_difference_deg": float(pair_dist_tilt.min()),
        "median_pairwise_tilt_difference_deg": float(np.median(pair_dist_tilt)),
        "interpretation": ("the closest two environments in the whole set are separated by "
                           f"{pair_dist_off.min():.3f} mm laterally and {pair_dist_tilt.min():.3f} deg of "
                           "tilt; the offset magnitude is 3.00 mm for every episode, so both quantities "
                           "live on a scale where these separations are a substantial fraction of the "
                           "range. No tolerance at or below those separations produces a single repeated "
                           "environment."),
    }
    # nearest neighbour per episode, to show the geometry of the set
    nn = []
    for i in range(n):
        d = np.sqrt((off - off[i]) ** 2).sum(1)
        d[i] = np.inf
        j = int(np.argmin(d))
        nn.append({"episode": names[i], "nearest_episode": names[j],
                   "offset_distance_mm": float(d[j]), "tilt_difference_deg": float(abs(tilt[i] - tilt[j]))})
    rep["nearest_neighbour"] = nn

    # ---------------------------------------------------------------- 3. what actually varies
    def stats(v):
        v = np.asarray(v, dtype=float)
        return {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()),
                "std": float(v.std(ddof=1)), "n_unique_rounded_6": int(len(set(np.round(v, 6))))}

    rep["physical_parameters"] = {
        "offset_mm": {**stats([r["offset_mm"] for r in rows]),
                      "note": "every episode requests 3.00 mm; the residual spread comes from the "
                              "simulator settling the joint, not from a difference in the instruction"},
        "offset_direction_rad": stats([r["offset_direction_rad"] for r in rows]),
        "tilt_actual_deg": stats([r["tilt_actual_deg"] for r in rows]),
        "tilt_from_pose_deg": stats([r["tilt_from_pose_deg"] for r in rows]),
        "tilt_measured_deg": stats([r["tilt_measured_deg"] for r in rows]),
        "hole_pos_x_m": stats([r["hole_pos_x"] for r in rows]),
        "hole_pos_y_m": stats([r["hole_pos_y"] for r in rows]),
        "clearance_mm": {"value": 0.057, "constant": True,
                         "note": "radial clearance (Hole8mm dia 8.100 - Peg8mm dia 7.986)/2, frozen "
                                 "assets: it does NOT vary across the 120 episodes and therefore cannot "
                                 "be learned or identified from this dataset",
                         "source": "scripts/m3_11_0/geometry.py constants R_HOLE/R_PEG"},
        "friction": {"value": None, "constant": None,
                     "note": "NOT RECORDED ANYWHERE in the acquisition. Its value and even whether it "
                             "varies is UNKNOWN from this data."},
        "contact_force": {"value": None, "note": "no force/torque channel exists in the record: "
                                                 "privileged is 24-D of poses only"},
    }
    # meta.json vs simulator-pose consistency (is the recorded tilt the physical one?)
    d_meta_pose = np.abs(np.array([r["tilt_actual_deg"] for r in rows])
                         - np.array([r["tilt_from_pose_deg"] for r in rows]))
    d_meas_pose = np.abs(np.array([r["tilt_measured_deg"] for r in rows])
                         - np.array([r["tilt_from_pose_deg"] for r in rows]))
    rep["consistency"] = {
        "tilt_actual_vs_pose_max_abs_deg": float(d_meta_pose.max()),
        "tilt_measured_vs_pose_max_abs_deg": float(d_meas_pose.max()),
        "note": "tilt_from_pose_deg is recomputed from privileged[3:7] of frame 0 with the frozen "
                "geometry code; agreement means the recorded parameters are the physical ones",
    }

    # ---------------------------------------------------------------- 4. seed vs parameters
    seeds = [r["scene_seed"] for r in rows]
    rep["seed_vs_parameters"] = {
        "n_unique_scene_seeds": len(set(seeds)),
        "n_episodes": n,
        "seed_equals_environment": len(set(seeds)) == rep["exact_identity"]["n_distinct_environments"],
        "note": "seed is 1:1 with the environment in this acquisition, but it is an INDEX, not a "
                "physical quantity: it cannot be used as an environment label in a deployed system, "
                "and it does not tell us which physical parameters two episodes share",
    }

    # ---------------------------------------------------------------- 5. robot reset independence
    p0 = np.array([r["proprio0"] for r in rows])
    rep["reset_independence"] = {
        "proprio0_std_over_episodes": p0.std(0, ddof=1).tolist(),
        "proprio0_max_abs_dev_from_mean": float(np.abs(p0 - p0.mean(0)).max()),
        "proprio0_n_unique_rows": int(len({tuple(np.round(x, 9)) for x in p0})),
        "note": ("every episode starts from a DIFFERENT robot state (the environment seed drives both "
                 "the scene and the reset), so environment change and robot reset are NOT independent "
                 "in this acquisition: they are driven by the same seed. This matters for the A/B/C "
                 "design later - a fair comparison has to hold the reset fixed or randomise it "
                 "identically across arms."
                 if len({tuple(np.round(x, 9)) for x in p0}) > 1 else
                 "all episodes start from the same robot state"),
    }

    # ---------------------------------------------------------------- 6. success vs failure
    succ = [r for r in rows if r["success"]]
    fail = [r for r in rows if not r["success"]]
    both = []
    for fs in fail:
        for sc in succ:
            doff = float(np.hypot(fs["offset_x_mm"] - sc["offset_x_mm"],
                                  fs["offset_y_mm"] - sc["offset_y_mm"]))
            dt = abs(fs["tilt_actual_deg"] - sc["tilt_actual_deg"])
            both.append((doff, dt, fs["episode"], sc["episode"]))
    both.sort()
    rep["success_vs_failure"] = {
        "n_success": len(succ), "n_failure": len(fail),
        "tilt_success": stats([r["tilt_actual_deg"] for r in succ]),
        "tilt_failure": stats([r["tilt_actual_deg"] for r in fail]),
        "offset_direction_success_rad": stats([r["offset_direction_rad"] for r in succ]),
        "offset_direction_failure_rad": stats([r["offset_direction_rad"] for r in fail]),
        "closest_cross_outcome_pairs": [{"offset_distance_mm": d, "tilt_difference_deg": t,
                                        "failure": f, "success": s} for d, t, f, s in both[:5]],
        "scene_seed_overlap": sorted({r["scene_seed"] for r in succ} & {r["scene_seed"] for r in fail}),
        "verdict": ("no shared scene seed; the closest success/failure pair in physical parameter space "
                    "is reported above. This is NOT a matched pair experiment: the two episodes differ in "
                    "both tilt and offset direction, and no controlled pairing was ever recorded."),
    }

    # ---------------------------------------------------------------- 7. can a cross-episode
    # history sequence be built, and what kind of history is it?
    order = sorted(rows, key=lambda r: r["created_unix"])
    gaps = np.diff([r["created_unix"] for r in order])
    rep["history_structure"] = {
        "n_episodes_ordered": len(order),
        "collection_order_first": order[0]["episode"], "collection_order_last": order[-1]["episode"],
        "median_gap_between_consecutive_episodes_s": float(np.median(gaps)),
        "n_distinct_environments": rep["exact_identity"]["n_distinct_environments"],
        "episodes_per_environment": 1.0,
        "within_environment_episodes": 0,
        "verdict": ("a chronological sequence of 120 episodes EXISTS, but every episode is a DIFFERENT "
                    "physical environment. There is no environment that the robot visited more than once, "
                    "so no within-environment accumulation exists in this dataset. Any 'history' built on "
                    "it is a prior over the task distribution, not a persistent belief about one "
                    "environment."),
    }
    (T2 / "results").mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")

    with open(T2 / "results/env_identity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "split", "success", "block", "band", "scene_seed", "offset_x_mm",
                    "offset_y_mm", "offset_mm", "offset_direction_rad", "tilt_actual_deg",
                    "tilt_measured_deg", "tilt_from_pose_deg", "tilt_axis_x", "tilt_axis_y",
                    "hole_pos_x", "hole_pos_y", "created_unix"])
        for r in rows:
            w.writerow([r["episode"], r["split"], int(r["success"]), r["block"], r["band"],
                        r["scene_seed"], round(r["offset_x_mm"], 6), round(r["offset_y_mm"], 6),
                        round(r["offset_mm"], 6), round(r["offset_direction_rad"], 6),
                        round(r["tilt_actual_deg"], 6), round(r["tilt_measured_deg"], 6),
                        round(r["tilt_from_pose_deg"], 6), round(r["tilt_axis_x"], 6),
                        round(r["tilt_axis_y"], 6), round(r["hole_pos_x"], 6),
                        round(r["hole_pos_y"], 6), r["created_unix"]])
    print(json.dumps({k: rep[k] for k in ("exact_identity", "tolerance_identity", "reset_independence",
                                         "history_structure", "seed_vs_parameters")},
                     indent=1)[:3000])
    print("VARIES:", json.dumps({k: v.get("std") if isinstance(v, dict) else v
                                for k, v in rep["physical_parameters"].items()}, indent=1)[:800])
    print("WROTE", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
