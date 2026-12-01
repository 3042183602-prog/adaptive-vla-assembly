#!/usr/bin/env python3
"""M3.11.0 - build the task-outcome dataset from the RGB-D episodes.

Reads only what the collector wrote.  Produces:

  data/m3_11_0/results/outcome_dataset_<stage>.npz   ragged per-episode arrays
  data/m3_11_0/results/outcome_index_<stage>.json    dataset summary + component ranges

The outcome labels come from the privileged record (supervision only).  The in_view flag is
computed from the ground-truth hole pose projected through the stored camera calibration; it
only decides which steps enter the observer validity denominator and is never a model input.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402


def phase_of(depth_mm, lat_mm):
    """Offline physical phase label from the outcome trajectory only."""
    over = lat_mm <= (G.R_HOLE * 1000.0 + 0.5)
    if depth_mm >= 0.5:
        return "insert"
    return "align" if over else "approach"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--raw", default=str(ROOT / "data" / "m3_11_0" / "raw"))
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "m3_11_0" / "results"))
    a = ap.parse_args()

    root = Path(a.raw) / a.stage
    eps = sorted(p.parent for p in root.rglob("meta.json"))
    if not eps:
        raise SystemExit("no episodes under %s" % root)
    keys_txt = ("insertion_depth_mm", "lateral_offset_x_mm", "lateral_offset_y_mm",
                "axis_error_x_deg", "axis_error_y_deg", "lateral_offset_mm",
                "axis_error_tot_deg")
    store = {k: [] for k in keys_txt}
    for extra in ("t", "phase", "in_view", "success", "action_ema", "proprio",
                  "fingertip_pose_fk", "hole_pos_gt", "hole_axis_gt"):
        store[extra] = []
    scalars = {k: [] for k in ("episode_index", "block", "band", "tilt_label_deg", "length")}
    index = []
    for ep_dir in eps:
        meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
        arr = np.load(ep_dir / "arrays.npz")
        priv = arr["privileged"].astype(np.float64)
        T = len(priv)
        if T == 0:
            continue
        o = G.outcome_series_from_privileged(priv)
        K = meta["intrinsics"]
        cam_poses = {c["name"]: (np.array(c["pos"], float), G.quat_to_rotmat(c["rot_xyzw"]))
                     for c in meta["camera_poses"]}
        fixed_pos = priv[:, 0:3]
        a_h = np.stack([G.quat_to_rotmat(q) @ G.Z for q in priv[:, 3:7]])
        centre = fixed_pos + G.H_HOLE * a_h
        in_view = np.ones(T, bool)
        for _name, (pos, R) in cam_poses.items():
            u, v, d = G.project(K, R, pos, centre)
            in_view &= (u > 4) & (u < K["width"] - 5) & (v > 4) & (v < K["height"] - 5) & (d > 0.05)
        ph = np.array([phase_of(d, l) for d, l in zip(o["insertion_depth_mm"],
                                                     o["lateral_offset_mm"])])
        scalars["episode_index"].append(meta["episode_index"])
        scalars["block"].append(meta["block"])
        scalars["band"].append(meta["band"])
        scalars["tilt_label_deg"].append(float(np.mean(o["axis_error_tot_deg"])))
        scalars["length"].append(T)
        store["t"].append(np.arange(T))
        for k in keys_txt:
            store[k].append(o[k].astype(np.float32))
        store["phase"].append(ph)
        store["in_view"].append(in_view)
        store["success"].append(arr["success"].astype(np.float32))
        store["action_ema"].append(arr["action_ema"].astype(np.float32))
        store["proprio"].append(arr["proprio"].astype(np.float32))
        store["fingertip_pose_fk"].append(priv[:, 14:21].astype(np.float32))
        store["hole_pos_gt"].append(fixed_pos.astype(np.float32))
        store["hole_axis_gt"].append(a_h.astype(np.float32))
        index.append({"row": len(index), "dir": str(ep_dir),
                      "episode_index": int(meta["episode_index"]), "block": meta["block"],
                      "band": int(meta["band"]),
                      "tilt_measured_deg": float(meta["tilt_measured_deg"]),
                      "steps": int(T), "success": bool(meta["success"]),
                      "abort_reason": meta["abort_reason"],
                      "cam_read_s_mean": float(meta.get("cam_read_s_mean", 0.0)),
                      "in_view_frac": float(in_view.mean()),
                      "phase_counts": {p: int((ph == p).sum())
                                       for p in ("approach", "align", "insert")}})
        print("EP %03d T=%3d in_view=%.2f insert=%3d depth[%7.2f %7.2f] lat[%6.2f %6.2f]"
              % (meta["episode_index"], T, in_view.mean(), int((ph == "insert").sum()),
                 o["insertion_depth_mm"].min(), o["insertion_depth_mm"].max(),
                 o["lateral_offset_mm"].min(), o["lateral_offset_mm"].max()), flush=True)

    cat = dict(scalars)
    for k, v in store.items():
        cat[k] = np.concatenate(v)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / ("outcome_dataset_%s.npz" % a.stage), **cat)
    summ = {"stage": a.stage, "n_episodes": len(index),
            "n_steps": int(sum(i["steps"] for i in index)),
            "n_success": int(sum(i["success"] for i in index)),
            "components": {}, "phases": {}, "episodes": index}
    for k in keys_txt:
        v = cat[k].astype(float)
        summ["components"][k] = {"min": float(v.min()), "p05": float(np.percentile(v, 5)),
                                 "median": float(np.median(v)),
                                 "p95": float(np.percentile(v, 95)),
                                 "max": float(v.max()), "std": float(v.std())}
    for p in ("approach", "align", "insert"):
        summ["phases"][p] = int((cat["phase"] == p).sum())
    (out / ("outcome_index_%s.json" % a.stage)).write_text(json.dumps(summ, indent=1),
                                                           encoding="utf-8")
    print("PHASES", summ["phases"])
    for k, v in summ["components"].items():
        print("%-22s min=%8.3f med=%8.3f max=%8.3f sd=%7.3f"
              % (k, v["min"], v["median"], v["max"], v["std"]))
    print("WROTE", out / ("outcome_dataset_%s.npz" % a.stage))


if __name__ == "__main__":
    main()
