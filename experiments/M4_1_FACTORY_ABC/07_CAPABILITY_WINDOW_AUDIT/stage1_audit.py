#!/usr/bin/env python3
"""M4.1-07 audit 01: per-episode table for the frozen A1 (pi0.5) baseline, Stage 1.

Reads the Stage-1 artefacts written by run_a1_baseline.py (measure.py convention:
peg tip = held_pos, depth origin = mouth plane, official success with check_rot=False)
and produces:
  * table_20ep.csv / table_20ep.json : one row per episode, five-stage failure class,
    initial / first-contact / closest-approach poses, joint travel vs TCP travel
  * pose_cases.json                  : the (rho, theta, phi) triple for the 3-D sweep
  * legacy_reconciliation.json       : the same frames measured in the OLD (fingertip) convention

CPU only; it never reruns the policy and never touches a checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime, timezone

import numpy as np

SUCCESS_XY_MM = 2.5
SUCCESS_Z_MM = 1.0


def q2R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def tilt_azimuth_deg(peg_axis, hole_axis, lat_vec):
    """Angle from the lateral-offset direction to the direction the peg axis leans towards.

    The 3-D sweep needs this because a tilt is not a scalar: which way it leans decides
    whether it adds to or cancels the lateral offset.
    """
    ah = np.asarray(hole_axis, float); ah /= np.linalg.norm(ah)
    up = np.asarray(peg_axis, float); up /= np.linalg.norm(up)
    u_xy = up - np.dot(up, ah) * ah
    lat = np.asarray(lat_vec, float)
    if np.linalg.norm(u_xy) < 1e-9 or np.linalg.norm(lat) < 1e-9:
        return None
    e = lat/np.linalg.norm(lat)
    x = float(np.dot(u_xy, e))
    y = float(np.dot(np.cross(e, u_xy), ah))
    return math.degrees(math.atan2(y, x))


CAPTURE_RADIUS_MM = 2.006   # from the 3-D sweep (03 section 2), = r_mouth - r_tip_rim
CLEARANCE_MM = 0.5063      # measured radial clearance


def classify_stage(ep, closest_lat_mm=None, n_inside=0, max_depth_mm=None):
    """Protocol section 3 five-class failure attribution, from the measured sequence.

    The classes are (i) geometrically unable to enter, (ii) enterable but attitude-precision
    limited, (iii) chamfer contact but no self-centering, (iv) enters but cannot continue,
    (v) physically feasible but the controller fails.
    """
    if ep.get("official_success") or ep.get("success"):
        return "S (success)"
    lat = closest_lat_mm if closest_lat_mm is not None else (ep.get("lateral_mm_min") or 1e9)
    dep = max_depth_mm if max_depth_mm is not None else (ep.get("max_depth_mm") or -1e9)
    if lat > CAPTURE_RADIUS_MM and (n_inside or 0) == 0:
        return "(i) geometrically unable to enter (never inside the 2.006 mm capture radius)"
    if lat > CAPTURE_RADIUS_MM:
        return "(i) geometrically unable to enter (tip crossed the mouth plane but outside capture)"
    if dep >= 20.0:
        return "(iv) entered the bore but did not reach the target depth"
    if dep > 1.0:
        return "(iii) entered the chamfer, could not pass the junction"
    return ("(v) physically feasible (3-D sweep: sliding contact reaches full depth) but the "
            "controller did not continue")


def load_episode(js_path, jsonl_path):
    d = json.load(open(js_path, encoding="utf-8"))
    rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    return d, rows


def episode_row(d, rows):
    s = d["summary"]
    ini = d["initial"]["state"]
    lat = [r["state_before"]["lateral_mm"] for r in rows]
    dep = [r["state_before"]["depth_mm"] for r in rows]
    tilt = [r["state_before"]["tilt_deg"] for r in rows]
    F = [r["state_before"]["contact_force_n"] for r in rows]
    latv = [r["state_before"]["lat_vec_mm"] for r in rows]
    pax = [r["state_before"]["peg_axis"] for r in rows]
    hax = [r["state_before"]["hole_axis"] for r in rows]

    aligned = [k for k in range(len(rows)) if lat[k] <= CAPTURE_RADIUS_MM]
    max_depth_aligned = float(max(dep[k] for k in aligned)) if aligned else None
    kmin = int(np.argmin(lat))
    kmax = int(np.argmax(dep))
    contact_idx = [k for k, f in enumerate(F) if f > 0.2]
    kfc = contact_idx[0] if contact_idx else None
    # frames whose peg tip is actually inside the mouth plane
    inside = [k for k in range(len(rows)) if dep[k] > 0.0 and lat[k] < 6.0]
    kin = int(min(inside, key=lambda k: lat[k])) if inside else None

    # joint travel vs TCP travel (per episode, and per unit depth gained)
    q = np.array([r["state_before"]["joint_pos_7"] for r in rows])
    tcp = np.array([r["state_before"]["fingertip_pos"] for r in rows]) if "fingertip_pos" in rows[0]["state_before"] else None
    joint_travel = float(np.sum(np.linalg.norm(np.diff(q, axis=0), axis=1)))
    tcp_travel = (float(np.sum(np.linalg.norm(np.diff(tcp, axis=0), axis=1))) if tcp is not None else None)

    def frame(k):
        if k is None:
            return None
        return {"k": k, "lateral_mm": round(lat[k], 4), "depth_mm": round(dep[k], 4),
                "tilt_deg": round(tilt[k], 4), "contact_force_n": round(F[k], 4),
                "lat_vec_mm": [round(float(x), 4) for x in latv[k]],
                "phi_deg": (None if tilt_azimuth_deg(pax[k], hax[k], latv[k]) is None
                            else round(tilt_azimuth_deg(pax[k], hax[k], latv[k]), 3))}

    row = {
        "episode": s["episode_id"], "seed": s.get("seed"),
        "success": bool(s.get("official_success", s.get("success"))),
        "failure_stage_reported": s.get("failure_stage"),
        "failure_class": classify_stage(s, np.median(sorted(lat)[:3]), len(inside),
                                        (max_depth_aligned if max_depth_aligned is not None else -1e9)),
        "max_depth_aligned_mm": (None if max_depth_aligned is None else round(max_depth_aligned, 4)),
        "n_frames_aligned": len(aligned),
        "descended_beside_bore": bool(float(max(dep)) > 20.0 and
                                      (np.median(sorted(lat)[:3]) > 2.006)),
        "initial": {"lateral_mm": ini["lateral_mm"], "depth_mm": ini["depth_mm"],
                    "tilt_deg": ini["tilt_deg"],
                    "phi_deg": (None if tilt_azimuth_deg(ini["peg_axis"], ini["hole_axis"],
                                                         ini["lat_vec_mm"]) is None
                                else round(tilt_azimuth_deg(ini["peg_axis"], ini["hole_axis"],
                                                            ini["lat_vec_mm"]), 3))},
        "first_contact": frame(kfc),
        "closest_approach": frame(kmin),
        "deepest": frame(kmax),
        "closest_inside_mouth": frame(kin),
        "max_depth_mm": round(float(max(dep)), 4),
        "n_frames_with_tip_below_mouth": len(inside),
        "peak_force_n": round(float(max(F)), 4),
        "n_contact_steps": int(sum(1 for f in F if f > 0.2)),
        "min_lateral_mm": round(float(np.median(sorted(lat)[:3])), 4),
        "min_lateral_single_frame_mm": round(float(min(lat)), 4),
        "tilt_max_deg": round(float(max(tilt)), 4),
        "e_x_mm_median": (s.get("e_x_mm") or {}).get("median"),
        "e_R_deg_median": (s.get("e_R_deg") or {}).get("median"),
        "tracking_ratio_median": (s.get("tracking_ratio") or {}).get("median"),
        "joint_travel_rad": round(joint_travel, 4),
        "tcp_travel_mm": (round(tcp_travel * 1e3, 4) if tcp_travel is not None else None),
        "joint_travel_per_tcp_mm_rad_per_mm": (round(joint_travel / (tcp_travel * 1e3), 6)
                                               if tcp_travel else None),
        "env_clip_steps": s.get("n_env_clip_steps"),
        "action_box_violations": s.get("n_action_unit_box_violations"),
        "depth_gain_after_contact_mm": s.get("post_contact_depth_gain_mm"),
        "alignment_at_mouth": s.get("aligned_at_mouth"),
    }
    return row


def legacy_reconciliation(d, rows):
    """The same episodes measured with the OLD (fingertip) convention, for reconciliation."""
    out = []
    for r in rows:
        sb = r["state_before"]; sa = r["state_after"]
        fp = np.asarray(sb["fixed_pos"]); ah = np.asarray(sb["hole_axis"])
        ent = fp + 0.025 * ah
        dt = np.asarray(sb["fingertip_pos"]) - ent
        ax = float(np.dot(dt, ah))
        out.append({"k": r["k"],
                    "fingertip_lateral_mm": round(float(np.linalg.norm(dt - ax * ah)) * 1e3, 4),
                    "fingertip_depth_mm": round(-ax * 1e3, 4),
                    "peg_lateral_mm": sb["lateral_mm"], "peg_depth_mm": sb["depth_mm"],
                    "offset_mm": round(float(np.linalg.norm(np.asarray(sb["held_pos"]) -
                                                            np.asarray(sb["fingertip_pos"]))) * 1e3, 4)})
    tip_lat = np.array([x["fingertip_lateral_mm"] for x in out])
    peg_lat = np.array([x["peg_lateral_mm"] for x in out])
    off = np.array([x["offset_mm"] for x in out])
    return {
        "note": ("the M4.0-R 'best A1 failure' numbers (lateral 0.4866 mm) were measured from the "
                 "fingertip_midpoint.  The task uses the peg (held_pos) for its own success test, and "
                 "the peg sits off the fingertip axis by an amount that is randomised per episode "
                 "(held_asset_pos_noise = [3, 0, 3] mm) and that also drifts while the peg is "
                 "loaded in the gripper.  Both conventions are reported here."),
        "fingertip_lateral_mm": {"min": float(tip_lat.min()), "median": float(np.median(tip_lat)),
                                 "max": float(tip_lat.max())},
        "peg_lateral_mm": {"min": float(peg_lat.min()), "median": float(np.median(peg_lat)),
                           "max": float(peg_lat.max())},
        "peg_minus_fingertip_lateral_mm": {"median": float(np.median(peg_lat - tip_lat)),
                                           "min": float((peg_lat - tip_lat).min()),
                                           "max": float((peg_lat - tip_lat).max())},
        "fingertip_to_peg_distance_mm": {"min": float(off.min()), "median": float(np.median(off)),
                                         "max": float(off.max())},
        "rows": out,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    eps = sorted(int(f[len("a1_baseline_ep"):-len(".json")])
                 for f in os.listdir(args.stage1_dir)
                 if f.startswith("a1_baseline_ep") and f.endswith(".json"))
    table = []
    cases = []
    legacy = {}
    for e in eps:
        js = os.path.join(args.stage1_dir, "a1_baseline_ep%03d.json" % e)
        jl = os.path.join(args.stage1_dir, "a1_baseline_ep%03d.jsonl" % e)
        d, rows = load_episode(js, jl)
        row = episode_row(d, rows)
        table.append(row)
        legacy["ep%03d" % e] = legacy_reconciliation(d, rows)
        for tag in ("closest_approach", "closest_inside_mouth", "first_contact"):
            f = row[tag]
            if f and f["phi_deg"] is not None:
                cases.append({"name": "stage1_ep%03d_%s" % (e, tag),
                              "source": "Stage 1 (corrected convention: peg tip = held_pos)",
                              "rho_mm": f["lateral_mm"], "theta_deg": f["tilt_deg"],
                              "phi_deg": f["phi_deg"], "depth_mm": f["depth_mm"],
                              "note": "k=%d" % f["k"]})

    with open(os.path.join(args.out_dir, "table_20ep.csv"), "w", newline="", encoding="utf-8") as f:
        flat = []
        for r in table:
            fr = {"episode": r["episode"], "seed": r["seed"], "success": r["success"],
                  "failure_stage_reported": r["failure_stage_reported"],
                  "failure_class": r["failure_class"],
                  "descended_beside_bore": r["descended_beside_bore"],
                  "max_depth_aligned_mm": r["max_depth_aligned_mm"],
                  "n_frames_aligned": r["n_frames_aligned"],
                  "init_lateral_mm": r["initial"]["lateral_mm"],
                  "init_depth_mm": r["initial"]["depth_mm"],
                  "init_tilt_deg": r["initial"]["tilt_deg"],
                  "first_contact_lateral_mm": (r["first_contact"] or {}).get("lateral_mm"),
                  "first_contact_depth_mm": (r["first_contact"] or {}).get("depth_mm"),
                  "first_contact_phi_deg": (r["first_contact"] or {}).get("phi_deg"),
                  "closest_lateral_mm": r["closest_approach"]["lateral_mm"],
                  "closest_depth_mm": r["closest_approach"]["depth_mm"],
                  "closest_tilt_deg": r["closest_approach"]["tilt_deg"],
                  "closest_phi_deg": r["closest_approach"]["phi_deg"],
                  "closest_inside_lateral_mm": (r["closest_inside_mouth"] or {}).get("lateral_mm"),
                  "closest_inside_depth_mm": (r["closest_inside_mouth"] or {}).get("depth_mm"),
                  "max_depth_mm": r["max_depth_mm"],
                  "n_frames_tip_below_mouth": r["n_frames_with_tip_below_mouth"],
                  "peak_force_n": r["peak_force_n"], "n_contact_steps": r["n_contact_steps"],
                  "min_lateral_mm": r["min_lateral_mm"], "tilt_max_deg": r["tilt_max_deg"],
                  "e_x_mm_median": r["e_x_mm_median"], "e_R_deg_median": r["e_R_deg_median"],
                  "tracking_ratio_median": r["tracking_ratio_median"],
                  "joint_travel_rad": r["joint_travel_rad"], "tcp_travel_mm": r["tcp_travel_mm"],
                  "joint_per_tcp": r["joint_travel_per_tcp_mm_rad_per_mm"],
                  "env_clip_steps": r["env_clip_steps"],
                  "action_box_violations": r["action_box_violations"],
                  "aligned_at_mouth": r["alignment_at_mouth"]}
            flat.append(fr)
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader(); w.writerows(flat)

    with open(os.path.join(args.out_dir, "table_20ep.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_utc": datetime.now(timezone.utc).isoformat(),
                   "n_episodes": len(table), "episodes": table}, f, indent=1)
    with open(os.path.join(args.out_dir, "legacy_reconciliation.json"), "w", encoding="utf-8") as f:
        json.dump(legacy, f, indent=1)
    with open(os.path.join(args.out_dir, "pose_cases_stage1.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=1)

    ok = [r for r in table if r["success"]]
    print(json.dumps({
        "n_episodes": len(table), "n_success": len(ok),
        "failure_classes": {c: sum(1 for r in table if r["failure_class"] == c)
                            for c in sorted(set(r["failure_class"] for r in table))},
        "reported_stages": {c: sum(1 for r in table if r["failure_stage_reported"] == c)
                            for c in sorted(set(r["failure_stage_reported"] for r in table))},
        "init_lateral_mm": sorted(r["initial"]["lateral_mm"] for r in table),
        "min_lateral_mm": sorted(r["min_lateral_mm"] for r in table),
        "max_depth_mm": sorted(r["max_depth_mm"] for r in table),
        "n_cases": len(cases)}, indent=1))


if __name__ == "__main__":
    main()
