#!/usr/bin/env python3
"""M3.11.1 - component / horizon ablation of the innovation channel.

M3.11.0 showed that only insertion depth at H=4 and H=8 beats a deployable baseline in both
block directions; lateral offsets and axis errors do not.  This script trains the same updater
on restricted innovation subsets on the training block and evaluates them once on the test block.

It is a SECONDARY analysis: the primary method was pre-registered as the insertion-depth H=4/H=8
channel, so nothing here can promote a subset that was chosen after seeing the test block.  All
p-values get Holm correction in statistical_analysis.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import belief_lib as L
from train_belief_updater import Ep, cv_folds, calibrate_cov, apply_cal

RES = L.RES
SUBSETS = {
    "depth_h4": [("insertion_depth_mm", 4)],
    "depth_h8": [("insertion_depth_mm", 8)],
    "depth_h4_h8": [("insertion_depth_mm", 4), ("insertion_depth_mm", 8)],
    "depth_h1_h4_h8_h15": [("insertion_depth_mm", h) for h in L.HORIZONS],
    "lateral_h4_h8": [("lateral_offset_x_mm", 4), ("lateral_offset_y_mm", 4),
                      ("lateral_offset_x_mm", 8), ("lateral_offset_y_mm", 8)],
    "axis_h4_h8": [("axis_error_x_deg", 4), ("axis_error_y_deg", 4),
                   ("axis_error_x_deg", 8), ("axis_error_y_deg", 8)],
    "all_components_h4_h8": [(c, h) for c in L.FIVE for h in (4, 8)],
    "full20": [(c, h) for c in L.FIVE for h in L.HORIZONS],
}
COMP_IDX = {c: i for i, c in enumerate(L.FIVE)}


def subset_features(D, subset):
    cols, masks = [], []
    for comp, h in subset:
        r = D["innov"][h][:, COMP_IDX[comp]].copy()
        s = D["sigma"][h][:, COMP_IDX[comp]].copy()
        r = np.nan_to_num(r / np.maximum(s, 1e-6), nan=0.0)
        cols += [r[:, None], np.nan_to_num(s, nan=0.0)[:, None]]
        masks.append(D["valid"][h])
    return np.concatenate(cols, 1).astype(np.float32), np.any(np.stack(masks, 1), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default=str(RES / "results" / "ablation.json"))
    a = ap.parse_args()
    D = L.load_belief_dataset()
    E = Ep(D)
    rep = {}
    for direction, tr_block, te_block in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        tr_ids, te_ids = E.ids_with_block(tr_block), E.ids_with_block(te_block)
        cmu = D["ctx"][E.rows(tr_ids)].mean(0)
        csd = D["ctx"][E.rows(tr_ids)].std(0) + 1e-6
        lens = np.array([(E.span(e)[1] - 1) // a.stride + 1 +
                         (1 if (E.span(e)[1] - 1) % a.stride else 0) for e in te_ids])
        gt_final = np.stack([D["theta_gt_ep"][e] for e in te_ids])
        obs = np.stack([D["theta_obs"][E.span(e)[0]] for e in te_ids])
        base = np.linalg.norm(obs - gt_final, axis=1)
        d = {"observer_rmse": float(np.sqrt(np.mean(base ** 2))), "subsets": {}}
        for name, subset in SUBSETS.items():
            X, m = subset_features(D, subset)
            Xs, Cs, Ms, Ys, OBs = L.build_sequences(D, tr_ids, X, m, cmu, csd, a.stride)
            Xe, Ce, Me, Ye, OBe = L.build_sequences(D, te_ids, X, m, cmu, csd, a.stride)
            ps, oof_mu = [], None
            for sd in a.seeds:
                mdl = L.train_one(Xs, Cs, Ms, Ys, OBs, seed=sd, hidden=16, epochs=a.epochs)
                ps.append(L.predict(mdl, Xe, Ce, OBe))
            pr = {"mu": np.mean([p["mu"] for p in ps], 0),
                  "s0": np.mean([p["s0"] for p in ps], 0),
                  "s1": np.mean([p["s1"] for p in ps], 0),
                  "rho": np.mean([p["rho"] for p in ps], 0)}
            pred_final = np.stack([pr["mu"][i, lens[i] - 1] for i in range(len(lens))])
            err = np.linalg.norm(pred_final - gt_final, axis=1)
            boot = L.episode_bootstrap_paired(base, err)
            d["subsets"][name] = {
                "n_features": int(X.shape[1]),
                "rmse2_deg": float(np.sqrt(np.mean(err ** 2))),
                "relative_improvement": float((base.mean() - err.mean()) / base.mean()),
                "bootstrap": boot}
            print("%-7s %-22s rel %+6.2f%%  CI[%+.4f %+.4f]"
                  % (direction, name, 100 * d["subsets"][name]["relative_improvement"],
                     boot["ci"][0], boot["ci"][1]), flush=True)
        rep[direction] = d
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
