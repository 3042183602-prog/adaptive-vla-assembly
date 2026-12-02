#!/usr/bin/env python3
"""M3.12.2 - exploratory (NOT a gate) analysis of the physical meaning of the measured response.

Two questions that the gate decision does not depend on but that a physical report must answer:

 1. Is the lateral response anisotropic, and does its direction track the environment?  The bore is
    round, so an isotropic contact would give a response along the input axis for every environment.
    Any consistent deviation from the input axis, correlated with the bore tilt azimuth, would be
    evidence that the seated contact transmits the environment's geometry.  The response direction
    is defined mod 180 deg by the structure tensor of the complex 2-D response, and the test is a
    Rayleigh test on the doubled angles, plus a permutation test against the tilt azimuth.

 2. Does the response scale with the environment at all - i.e. does its between-environment spread
    exceed the spread measured between two identical no-probe runs (the null pairs)?
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data" / "m3_12_2"


def rayleigh_deg(deg, double=True):
    a = np.radians(np.asarray([v for v in deg if np.isfinite(v)], float))
    if double:
        a = 2.0 * a
    n = len(a)
    if n < 4:
        return {"R": float("nan"), "p": float("nan"), "n": n}
    R = float(np.abs(np.mean(np.exp(1j * a))))
    Z = n * R * R
    return {"R": R, "p": float(np.exp(-Z) * (1 + (2 * Z - Z * Z) / (4 * n))), "n": n,
            "mean_dir_deg": float(np.degrees(np.angle(np.mean(np.exp(1j * a)))) / (2 if double else 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--n-perm", type=int, default=5000)
    a = ap.parse_args()
    idx = json.loads((OUT / "results" / ("freq_dataset_index_%s.json" % a.stage)).read_text())
    rows = [r for r in idx["pairs"] if "theta_gt" in r]
    nseg = len(idx["segments"])
    rep = {"stage": a.stage, "n_pairs": len(rows), "note": "exploratory, not a gate", "segments": {}}
    rng = np.random.default_rng(0)
    for si in range(nseg):
        d = {}
        dirs = np.array([r.get("seg%d_P_lat_dir" % si, np.nan) for r in rows], float)
        gains = np.array([r.get("seg%d_P_lat_gain" % si, np.nan) for r in rows], float)
        az = np.degrees(np.arctan2([r["theta_gt"][1] for r in rows],
                                   [r["theta_gt"][0] for r in rows]))
        mag = np.degrees(np.arccos(np.clip([np.cos(np.radians(t)) for t in
                                           np.linalg.norm(
                                               np.array([r["theta_gt"] for r in rows], float)
                                               / 57.29578, axis=1)], -1, 1)))
        m = np.isfinite(dirs)
        d["n"] = int(m.sum())
        if m.sum() >= 4:
            d["direction_rayleigh"] = rayleigh_deg(dirs[m], double=True)
            d["relative_to_azimuth"] = rayleigh_deg(dirs[m] - az[m], double=True)
            d["relative_to_azimuth_plus_90"] = rayleigh_deg(dirs[m] - az[m] - 90.0, double=True)
            obs = float(np.abs(np.mean(np.exp(2j * np.radians(dirs[m] - az[m])))))
            null = []
            for _ in range(a.n_perm):
                pm = rng.permutation(len(dirs[m]))
                null.append(float(np.abs(np.mean(np.exp(
                    2j * np.radians(dirs[m] - az[m][pm]))))))
            null = np.asarray(null)
            d["alignment_R"] = obs
            d["alignment_perm_p"] = float((1 + np.sum(null >= obs)) / (1 + len(null)))
            d["directionIQR_deg"] = float(np.percentile(dirs[m], 75) - np.percentile(dirs[m], 25))
            gm = np.isfinite(gains) & np.isfinite(mag)
            if gm.sum() >= 4:
                from scipy.stats import spearmanr
                rho, pv = spearmanr(np.log(gains[gm] + 1e-30), mag[gm])
                d["gain_vs_tilt_spearman"] = {"rho": float(rho), "p": float(pv),
                                              "n": int(gm.sum())}
        rep["segments"]["seg%d" % si] = d
    o = OUT / "results" / ("anisotropy_%s.json" % a.stage)
    o.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k, v in rep["segments"].items():
        if "direction_rayleigh" in v:
            print("%s n=%d  dir Rayleigh R=%.3f p=%.3f  alignment R=%.3f perm_p=%.4f  "
                  "dirIQR=%.1f deg"
                  % (k, v["n"], v["direction_rayleigh"]["R"], v["direction_rayleigh"]["p"],
                     v["alignment_R"], v["alignment_perm_p"], v["directionIQR_deg"]))
        else:
            print("%s n=%d (too few)" % (k, v["n"]))
    print("WROTE", o)


if __name__ == "__main__":
    main()
