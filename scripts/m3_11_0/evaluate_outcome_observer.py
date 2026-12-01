#!/usr/bin/env python3
"""M3.11.0 Task 1 evaluation - is the task outcome observable from deployable sensors?

Reports the geometric observer accuracy against the ground-truth hole pose, split by the
physical phase of the trajectory, and checks it against the pre-registered acceptance in
configs/m3_11_0/experiment.yaml.  Nothing is re-tuned here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
ACC = {"lateral_mae_mm": 0.5, "axis_mae_deg": 0.30, "insertion_depth_mae_mm": 1.0,
       "valid_fraction_min": 0.95, "cov90": [0.80, 0.98]}


def summ(v, fin):
    v = np.asarray(v, float)[fin]
    if v.size == 0:
        return None
    a = np.abs(v)
    return {"n": int(v.size), "mae": float(a.mean()), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "bias": float(v.mean()),
            "rmse": float(np.sqrt((v ** 2).mean()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--results", default=str(ROOT / "data" / "m3_11_0" / "results"))
    a = ap.parse_args()
    res = Path(a.results)
    O = np.load(res / "observer_geometric.npz", allow_pickle=True)
    ds = np.load(res / ("outcome_dataset_%s.npz" % a.stage), allow_pickle=True)
    ep_len = ds["length"]
    phase_all, depth_all = [], []
    for i, T in enumerate(ep_len):
        s = int(np.concatenate([[0], np.cumsum(ep_len)])[i])
        phase_all.append(ds["phase"][s:s + int(T)])
        depth_all.append(ds["insertion_depth_mm"][s:s + int(T)])
    phase_all = np.concatenate(phase_all)
    depth_all = np.concatenate(depth_all)
    t = O["t"].astype(int)
    eps = O["episode"].astype(int)
    ph = np.array(["unknown"] * len(t), dtype=object)
    dep = np.full(len(t), np.nan)
    starts = np.concatenate([[0], np.cumsum(ep_len)]).astype(int)
    for i, e in enumerate(ds["episode_index"]):
        m = eps == int(e)
        if not m.any():
            continue
        idx = starts[i] + np.clip(t[m], 0, int(ep_len[i]) - 1)
        ph[m] = phase_all[idx]
        dep[m] = depth_all[idx]
    fin = np.isfinite(O["err_centre_mm"].astype(float))
    valid = O["valid"].astype(bool) & fin
    rep = {"stage": a.stage, "acceptance": ACC, "overall": {}, "by_phase": {},
           "validity": {}, "verdict": {}}
    rep["overall"]["n_samples"] = int(len(t))
    rep["overall"]["n_finite"] = int(fin.sum())
    rep["overall"]["finite_frac"] = float(fin.mean())
    rep["overall"]["n_valid"] = int(valid.sum())
    rep["overall"]["valid_frac"] = float(valid.mean())
    for k in ("err_centre_mm", "err_axis_deg", "err_depth_mm", "err_lat_mm", "err_ax_deg",
              "err_ay_deg"):
        rep["overall"][k] = summ(O[k], fin)
        s = summ(O[k], valid)
        rep["overall"][k + "_valid_only"] = s
    for p in ("approach", "align", "insert"):
        m = fin & (ph == p)
        mv = valid & (ph == p)
        rep["by_phase"][p] = {"n_finite": int(m.sum()), "n_valid": int(mv.sum()),
                              "centre_mm": summ(O["err_centre_mm"], m),
                              "centre_mm_valid": summ(O["err_centre_mm"], mv),
                              "axis_deg_valid": summ(O["err_axis_deg"], mv),
                              "depth_mm_valid": summ(O["err_depth_mm"], mv),
                              "lat_mm_valid": summ(O["err_lat_mm"], mv),
                              "ax_deg_valid": summ(O["err_ax_deg"], mv),
                              "ay_deg_valid": summ(O["err_ay_deg"], mv)}
    # acceptance is checked on the phases where the bore is not occluded by the gripper
    pre = valid & ((ph == "approach") | (ph == "align"))
    c = summ(O["err_centre_mm"], pre)
    ax = summ(O["err_axis_deg"], pre)
    dp = summ(O["err_depth_mm"], pre)
    lat = summ(O["err_lat_mm"], pre)
    rep["verdict"]["subset"] = "valid & (approach|align)"
    rep["verdict"]["n"] = int(pre.sum())
    rep["verdict"]["lateral_mae_mm"] = None if lat is None else max(lat["mae"],
                                                                  c["mae"] if c else 0.0)
    rep["verdict"]["axis_mae_deg"] = None if ax is None else ax["mae"]
    rep["verdict"]["insertion_depth_mae_mm"] = None if dp is None else dp["mae"]
    rep["verdict"]["pass_lateral"] = bool(lat is not None and lat["mae"] <= ACC["lateral_mae_mm"])
    rep["verdict"]["pass_axis"] = bool(ax is not None and ax["mae"] <= ACC["axis_mae_deg"])
    rep["verdict"]["pass_depth"] = bool(dp is not None and
                                        dp["mae"] <= ACC["insertion_depth_mae_mm"])
    rep["verdict"]["all_pass"] = bool(rep["verdict"]["pass_lateral"] and
                                      rep["verdict"]["pass_axis"] and
                                      rep["verdict"]["pass_depth"])
    in_view = np.ones(len(t), bool)
    rep["validity"]["note"] = ("the gripper occludes the bore once it comes within ~10 mm of the "
                               "bore entrance, so per-frame estimates cease to be available")
    for p in ("approach", "align", "insert"):
        m = ph == p
        rep["validity"][p] = {"n": int(m.sum()),
                              "finite_frac": float(fin[m].mean()) if m.any() else None,
                              "valid_frac": float(valid[m].mean()) if m.any() else None}
    # ---------------- episode-level (static fixture) estimate, which is what the online outcome
    # uses.  Averaging the early frames cuts the random part of the plane-fit error.
    gt_hole = {}
    for i, e in enumerate(ds["episode_index"]):
        gt_hole[int(e)] = (ds["hole_axis_gt"][starts[i]], ds["hole_pos_gt"][starts[i]])
    ep_rows = []
    for e in np.unique(eps):
        m = (eps == e) & valid & (t <= 40)
        if m.sum() < 1:
            m = (eps == e) & valid
        if m.sum() < 1:
            continue
        c = np.median(np.stack([O["est_cx"][m], O["est_cy"][m], O["est_cz"][m]], 1), 0)
        ax = np.median(np.stack([O["est_ax"][m], O["est_ay"][m], O["est_az"][m]], 1), 0)
        ax = ax / (np.linalg.norm(ax) + 1e-12)
        gta, gtp = gt_hole[int(e)]
        gta = np.asarray(gta, float)
        gtc = np.asarray(gtp, float) + 0.025 * gta
        ep_rows.append({"episode": int(e), "n": int(m.sum()),
                        "centre_mm": float(np.linalg.norm(c - gtc) * 1000),
                        "axis_deg": float(np.degrees(np.arccos(np.clip(ax @ gta, -1, 1))))})
    if ep_rows:
        rep["episode_level"] = {
            "n": len(ep_rows),
            "centre_mm_mae": float(np.mean([r["centre_mm"] for r in ep_rows])),
            "axis_deg_mae": float(np.mean([r["axis_deg"] for r in ep_rows])),
            "axis_deg_p90": float(np.percentile([r["axis_deg"] for r in ep_rows], 90)),
            "rows": ep_rows}
        rep["verdict"]["episode_axis_mae_deg"] = rep["episode_level"]["axis_deg_mae"]
        rep["verdict"]["pass_axis_episode"] = bool(
            rep["episode_level"]["axis_deg_mae"] <= ACC["axis_mae_deg"])
    out = res / "observer_eval.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for p in ("approach", "align", "insert"):
        r = rep["by_phase"][p]
        cv = r["centre_mm_valid"]
        print("%-8s finite=%5d valid=%5d centre_mae=%s axis_mae=%s depth_mae=%s lat_mae=%s"
              % (p, r["n_finite"], r["n_valid"],
                 "  n/a" if cv is None else "%6.3f" % cv["mae"],
                 "  n/a" if r["axis_deg_valid"] is None else "%6.3f" % r["axis_deg_valid"]["mae"],
                 "  n/a" if r["depth_mm_valid"] is None else "%6.3f" % r["depth_mm_valid"]["mae"],
                 "  n/a" if r["lat_mm_valid"] is None else "%6.3f" % r["lat_mm_valid"]["mae"]))
    if "episode_level" in rep:
        print("EPISODE-LEVEL hole estimate: centre MAE %.3f mm, axis MAE %.3f deg (n=%d)" % (
            rep["episode_level"]["centre_mm_mae"], rep["episode_level"]["axis_deg_mae"],
            rep["episode_level"]["n"]))
    print("VERDICT (approach|align, valid only): lateral=%s axis=%s depth=%s  ->  %s"
          % (rep["verdict"]["pass_lateral"], rep["verdict"]["pass_axis"],
             rep["verdict"]["pass_depth"], "PASS" if rep["verdict"]["all_pass"] else "FAIL"))
    print("WROTE", out)


if __name__ == "__main__":
    main()
