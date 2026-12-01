#!/usr/bin/env python3
"""M3.11.1 - posterior calibration report.

The temperature is fitted during training on 5-fold out-of-fold predictions inside the TRAINING
block only.  This script re-derives the coverage on those OOF predictions and on the test block
and writes the numbers the calibration gate is checked against.  No re-calibration happens here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import belief_lib as L

RES = L.RES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(RES / "predictions" / "belief_predictions.npz"))
    ap.add_argument("--meta", default=str(RES / "predictions" / "train_meta.json"))
    ap.add_argument("--out", default=str(RES / "results" / "calibration.json"))
    a = ap.parse_args()
    P = np.load(a.pred, allow_pickle=True)
    meta = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    rep = {"fitted_on": "5-fold out-of-fold predictions inside the training block only",
           "methods": {}}
    for direction, rec in meta["directions"].items():
        lens = P["%s|seqlen" % direction]
        gt = P["%s|theta_gt_seq" % direction]
        S0 = P["%s|S0" % direction]
        scale = dict(zip(("C_history", "D_innovation", "G_full_innovation"),
                         P["%s|cal_scale" % direction]))
        d = {"observer_sigma0_deg": rec["observer_sigma0_deg"]}
        # observer calibration reference
        S = np.stack([S0] * len(lens))
        idx0 = lens.astype(int) - 1
        rows0 = np.arange(len(lens))
        d["B_observer"] = {
            "cov90": L.interior_coverage(P["%s|theta_obs" % direction], S, gt[rows0, idx0], 0.90),
            "cov50": L.interior_coverage(P["%s|theta_obs" % direction], S, gt[rows0, idx0], 0.50),
            "note": "sigma_0 is the training-block observer error covariance"}
        for m in ("C_history", "D_innovation", "G_full_innovation"):
            fac = float(np.sqrt(scale[m]))
            # final-step posterior of every test episode
            idx = lens.astype(int) - 1
            rows = np.arange(len(lens))
            s0 = P["%s|%s|test_s0_raw" % (direction, m)][rows, idx] * fac
            s1 = P["%s|%s|test_s1_raw" % (direction, m)][rows, idx] * fac
            rho = P["%s|%s|test_rho_raw" % (direction, m)][rows, idx]
            Sm = L.cov_mat(np.maximum(s0, 0.02), np.maximum(s1, 0.02), rho)
            mu = P["%s|%s|test_mu" % (direction, m)][rows, idx]
            y = gt[rows, idx]
            d[m] = {"cov90": L.interior_coverage(mu, Sm, y, 0.90),
                    "cov50": L.interior_coverage(mu, Sm, y, 0.50),
                    "nll": float(np.mean(L.gaussian_nll(mu, Sm, y))),
                    "calibration": rec[m]["calibration"],
                    "mean_sigma_deg": [float(np.mean(s0)), float(np.mean(s1))],
                    "mean_width90_deg": [float(np.mean(2 * 1.6449 * s0)),
                                         float(np.mean(2 * 1.6449 * s1))]}
        rep["methods"][direction] = d
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for direction, d in rep["methods"].items():
        print(direction)
        for m, v in d.items():
            if m in ("observer_sigma0_deg",):
                continue
            print("  %-20s cov90 joint=%.3f  cov50 joint=%.3f" %
                  (m, v["cov90"]["joint"], v["cov50"]["joint"]))
    print("WROTE", out)


if __name__ == "__main__":
    main()
