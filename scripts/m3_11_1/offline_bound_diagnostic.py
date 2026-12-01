#!/usr/bin/env python3
"""M3.11.1 - diagnostic (NOT a method): the privileged-measurement upper bound.

M3.11.0 reported delta-R2 = +0.11 / +0.16 for theta from innovations built with the GT outcome.
The deployable innovation replaces that GT outcome with the observer outcome.  Both terms of the
deployable innovation are computed from the SAME hole estimate, so the environment error largely
cancels inside the difference and the innovation becomes nearly blind to it.

This script tests that explanation directly: it trains the identical updater on the
privileged-measurement innovation (r_offline) and reports what it achieves.  It is an UPPER BOUND
DIAGNOSTIC ONLY - it can never be deployed, is not one of the preregistered methods, and no gate
depends on it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import belief_lib as L
from train_belief_updater import Ep, cv_folds, calibrate_cov

RES = L.RES


def feats_from(D, key, subset=None):
    cols, masks = [], []
    hs = L.RELIABLE_H
    for h in hs:
        r = np.nan_to_num(D[key][h] / np.maximum(D["sigma"][h], 1e-6), nan=0.0)
        cols += [r, np.nan_to_num(D["sigma"][h], nan=0.0)]
        masks.append(D["valid"][h])
    return np.concatenate(cols, 1).astype(np.float32), np.any(np.stack(masks, 1), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default=str(RES / "results" / "offline_bound.json"))
    a = ap.parse_args()
    D = L.load_belief_dataset()
    E = Ep(D)
    rep = {"status": "diagnostic upper bound, never deployable",
           "explanation": ("the deployable innovation is built from two quantities that share the "
                           "same hole estimate, so the environment error cancels inside the "
                           "difference; with a privileged outcome it does not"),
           "directions": {}}
    for direction, tr_block, te_block in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        tr_ids, te_ids = E.ids_with_block(tr_block), E.ids_with_block(te_block)
        cmu = D["ctx"][E.rows(tr_ids)].mean(0)
        csd = D["ctx"][E.rows(tr_ids)].std(0) + 1e-6
        lens = np.array([(E.span(e)[1] - 1) // a.stride + 1 +
                         (1 if (E.span(e)[1] - 1) % a.stride else 0) for e in te_ids])
        gt_final = np.stack([D["theta_gt_ep"][e] for e in te_ids])
        obs = np.stack([D["theta_obs"][E.span(e)[0]] for e in te_ids])
        base = np.linalg.norm(obs - gt_final, axis=1)
        out = {"observer_rmse": float(np.sqrt(np.mean(base ** 2))), "variants": {}}
        for key, label in (("innov", "deployable_online"), ("innov_gt", "privileged_offline")):
            X, m = feats_from(D, key)
            Xs, Cs, Ms, Ys, OBs = L.build_sequences(D, tr_ids, X, m, cmu, csd, a.stride)
            Xe, Ce, Me, Ye, OBe = L.build_sequences(D, te_ids, X, m, cmu, csd, a.stride)
            ps = []
            for sd in a.seeds:
                mdl = L.train_one(Xs, Cs, Ms, Ys, OBs, seed=sd, hidden=16, epochs=a.epochs)
                ps.append(L.predict(mdl, Xe, Ce, OBe))
            mu = np.mean([p["mu"] for p in ps], 0)
            pf = np.stack([mu[i, lens[i] - 1] for i in range(len(lens))])
            err = np.linalg.norm(pf - gt_final, axis=1)
            boot = L.episode_bootstrap_paired(base, err)
            out["variants"][label] = {"rmse2_deg": float(np.sqrt(np.mean(err ** 2))),
                                      "relative_improvement": float((base.mean() - err.mean())
                                                                   / base.mean()),
                                      "bootstrap": boot}
            print("%-7s %-20s rel %+6.2f%%  CI[%+.4f %+.4f]"
                  % (direction, label, 100 * out["variants"][label]["relative_improvement"],
                     boot["ci"][0], boot["ci"][1]), flush=True)
        rep["directions"][direction] = out
    p = Path(a.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("WROTE", p)


if __name__ == "__main__":
    main()
