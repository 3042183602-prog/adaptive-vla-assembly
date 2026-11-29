#!/usr/bin/env python3
"""M3.6.1 supplementary measurement: peg-vs-hole AXIS tilt from the privileged record.

Why this exists: the evaluator also logs tilt_err_deg = angle between the held and the
fixed frame quaternions. That number does not start at 0 deg when the peg is perfectly
aligned (the two local frames are defined with different axes), so it is kept only as a
per-step diagnostic. This script recomputes a physically defined tilt error from the same
per-step privileged vector: the angle between the peg axis and the hole axis, i.e.

    R(q_held) @ [0,0,1]  vs  R(q_fixed) @ [0,0,1]

and reports it at the L1 trigger step and at t+15. It reads only what the evaluator
already wrote (arrays.npz + meta.json); nothing is re-run and nothing is modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = ROOT / "data" / "m3_6_1" / "raw"
Z = np.array([0.0, 0.0, 1.0])


def quat_to_rotmat(q):
    """(x, y, z, w) -> 3x3 rotation matrix."""
    x, y, z, w = q / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def axis_angle_deg(priv):
    q_fixed = np.asarray(priv[3:7], dtype=np.float64)
    q_held = np.asarray(priv[10:14], dtype=np.float64)
    a_hole = quat_to_rotmat(q_fixed) @ Z
    a_peg = quat_to_rotmat(q_held) @ Z
    c = float(np.clip(np.dot(a_hole, a_peg) / (np.linalg.norm(a_hole) * np.linalg.norm(a_peg) + 1e-12), -1, 1))
    return float(np.degrees(np.arccos(c)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(DEFAULT_RAW))
    ap.add_argument("--tag", default="m361_formal")
    ap.add_argument("--out", default=str(ROOT / "data" / "m3_6_1" / "axis_tilt.json"))
    args = ap.parse_args()
    root = Path(args.raw) / args.tag
    rows = []
    for meta_p in sorted(root.rglob("meta.json")):
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        t0 = meta.get("l1_ref_step", -1)
        arr = np.load(meta_p.parent / "arrays.npz")
        priv = arr["privileged"]
        rel = arr["rel_xyz"]
        rec = {"scene": meta_p.parent.parent.name, "arm": meta.get("arm"), "seed": meta.get("seed"),
               "l1_ref_step": t0, "steps": int(len(priv)), "success": meta.get("success")}
        if 0 <= t0 < len(priv):
            rec["tilt_axis_deg_at_trigger"] = axis_angle_deg(priv[t0])
            rec["xy_mm_at_trigger"] = float(np.hypot(rel[t0][0], rel[t0][1]) * 1000.0)
            rec["z_mm_at_trigger"] = float(rel[t0][2] * 1000.0)
            t15 = t0 + 15
            if t15 < len(priv):
                rec["tilt_axis_deg_plus15"] = axis_angle_deg(priv[t15])
                rec["xy_mm_plus15"] = float(np.hypot(rel[t15][0], rel[t15][1]) * 1000.0)
                rec["z_mm_plus15"] = float(rel[t15][2] * 1000.0)
                rec["delta_tilt_axis_deg"] = rec["tilt_axis_deg_plus15"] - rec["tilt_axis_deg_at_trigger"]
                rec["delta_xy_mm"] = rec["xy_mm_plus15"] - rec["xy_mm_at_trigger"]
                rec["delta_z_mm"] = rec["z_mm_plus15"] - rec["z_mm_at_trigger"]
        rows.append(rec)

    summary = {}
    for scene in sorted({r["scene"] for r in rows}):
        for arm in ("control", "treatment"):
            sub = [r for r in rows if r["scene"] == scene and r["arm"] == arm]
            def mean(key):
                v = np.array([r[key] for r in sub if r.get(key) is not None], dtype=float)
                return float(v.mean()) if v.size else None
            summary["%s|%s" % (scene, arm)] = {
                "n": len(sub), "n_with_window": sum(1 for r in sub if "delta_xy_mm" in r),
                "tilt_at_trigger_deg_mean": mean("tilt_axis_deg_at_trigger"),
                "tilt_plus15_deg_mean": mean("tilt_axis_deg_plus15"),
                "delta_tilt_deg_mean": mean("delta_tilt_axis_deg"),
                "delta_xy_mm_mean": mean("delta_xy_mm"),
                "delta_z_mm_mean": mean("delta_z_mm"),
                "success": int(sum(1 for r in sub if r["success"])),
            }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"per_episode": rows, "per_arm_scene": summary,
                                          "note": "tilt = angle between peg axis and hole axis, "
                                                  "computed from the 24-D privileged vector "
                                                  "(measurement only, never a policy input)"},
                                         indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print("written:", args.out)


if __name__ == "__main__":
    main()
