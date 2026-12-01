#!/usr/bin/env python3
"""M3.11.0 Task 0 - ground-truth task-outcome scan on the existing M3.10.2 episodes.

No simulator, no collection: it only re-derives the physical task-outcome quantities from the
privileged record already stored for the 120 formal + 12 pilot episodes, to establish
  (a) the dynamic range of every outcome component,
  (b) whether the components are non-degenerate for this protocol,
  (c) the per-step resolution the observer would have to resolve.
Privileged data is used ONLY as a supervision/label source here; it is never a model input.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
Z = np.array([0.0, 0.0, 1.0])
HOLE_HEIGHT_M = 0.025  # Hole8mm.height + base_height


def quat_to_rotmat(q):
    x, y, z, w = np.asarray(q, float) / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def outcome_series(priv):
    T = priv.shape[0]
    fixed_pos, fixed_quat = priv[:, 0:3], priv[:, 3:7]
    tip, peg_quat = priv[:, 7:10], priv[:, 10:14]
    a_h = np.stack([quat_to_rotmat(fixed_quat[t]) @ Z for t in range(T)])
    a_p = np.stack([quat_to_rotmat(peg_quat[t]) @ Z for t in range(T)])
    entrance = fixed_pos + HOLE_HEIGHT_M * a_h
    v = tip - entrance
    depth = np.einsum("ij,ij->i", v, a_h) * 1000.0
    vperp = v - depth[:, None] / 1000.0 * a_h
    lat = np.linalg.norm(vperp, axis=1) * 1000.0
    c = np.einsum("ij,ij->i", a_p, a_h)
    tau = a_h - c[:, None] * a_p
    ax = np.degrees(np.arcsin(np.clip(tau[:, 0], -1, 1)))
    ay = np.degrees(np.arcsin(np.clip(tau[:, 1], -1, 1)))
    tot = np.degrees(np.arccos(np.clip(c, -1, 1)))
    return dict(depth=depth, lat=lat, ax=ax, ay=ay, tot=tot,
                lat_x=vperp[:, 0] * 1000.0, lat_y=vperp[:, 1] * 1000.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data" / "m3_10_2" / "raw"))
    ap.add_argument("--out", default=str(ROOT / "data" / "m3_11_0" / "results" / "task0_outcome_scan.json"))
    a = ap.parse_args()
    raw = Path(a.raw)
    rows = []
    for split in ("pilot", "formal"):
        for mp in sorted((raw / split).rglob("meta.json")):
            meta = json.loads(mp.read_text(encoding="utf-8"))
            arr = np.load(mp.parent / "arrays.npz")
            o = outcome_series(arr["privileged"].astype(np.float64))
            rows.append(dict(split=split, episode_index=meta.get("episode_index"), block=meta.get("block"),
                             band=meta.get("band"), tilt_requested=meta.get("tilt_requested_deg"),
                             tilt_measured=meta.get("tilt_measured_deg"),
                             descend_steps=meta.get("descend_steps"),
                             phase=list(map(str, arr["phase"])), **o))
    print("N episodes", len(rows))
    rep = {"n_episodes": len(rows), "components": {}}
    for k in ("depth", "lat", "lat_x", "lat_y", "ax", "ay", "tot"):
        v = np.concatenate([r[k] for r in rows]).astype(float)
        rep["components"][k] = {kk: float(fn(v)) for kk, fn in
                                (("min", np.min), ("p05", lambda x: np.percentile(x, 5)),
                                 ("median", np.median), ("p95", lambda x: np.percentile(x, 95)),
                                 ("max", np.max), ("std", np.std))}
        print(f"{k:6s} n={v.size:6d} min={v.min():9.3f} p05={np.percentile(v,5):9.3f} "
              f"med={np.median(v):9.3f} p95={np.percentile(v,95):9.3f} max={v.max():9.3f} sd={v.std():8.3f}")
    phase_counts = collections.Counter(p for r in rows for p in r["phase"])
    print("phases:", dict(phase_counts))
    rep["phases"] = dict(phase_counts)

    fin = {k: np.array([r[k][-1] for r in rows]) for k in ("depth", "lat", "tot")}
    tilt = np.array([r["tilt_measured"] for r in rows], float)
    rep["final"] = {k: {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
                    for k, v in fin.items()}
    rep["correlations"] = {
        "tilt_vs_final_tot": float(np.corrcoef(tilt, fin["tot"])[0, 1]),
        "tilt_vs_final_depth": float(np.corrcoef(tilt, fin["depth"])[0, 1]),
        "tilt_vs_final_lat": float(np.corrcoef(tilt, fin["lat"])[0, 1]),
    }
    for k, v in rep["final"].items():
        print(f"final {k}: med={v['median']:.3f} [{v['min']:.3f}, {v['max']:.3f}]")
    print("corr(tilt, final tot/depth/lat) = %.3f / %.3f / %.3f" % (
        rep["correlations"]["tilt_vs_final_tot"], rep["correlations"]["tilt_vs_final_depth"],
        rep["correlations"]["tilt_vs_final_lat"]))
    dd = np.concatenate([np.diff(r["depth"]) for r in rows])
    rep["per_step_depth_delta_mm"] = {kk: float(fn(dd)) for kk, fn in
                                      (("p05", lambda x: np.percentile(x, 5)), ("median", np.median),
                                       ("p95", lambda x: np.percentile(x, 95)), ("p01", lambda x: np.percentile(x, 1)),
                                       ("p99", lambda x: np.percentile(x, 99)))}
    print("per-step depth delta mm:", rep["per_step_depth_delta_mm"])
    dl = np.concatenate([np.diff(r["lat"]) for r in rows])
    rep["per_step_lat_delta_mm"] = {kk: float(fn(dl)) for kk, fn in
                                    (("p05", lambda x: np.percentile(x, 5)), ("median", np.median),
                                     ("p95", lambda x: np.percentile(x, 95)))}
    print("per-step lateral delta mm:", rep["per_step_lat_delta_mm"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
