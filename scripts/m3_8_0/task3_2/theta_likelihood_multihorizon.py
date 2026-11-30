#!/usr/bin/env python3
"""M3.8.0 Task 3.2 - Task 4E: counterfactual theta likelihood over multiple horizons.

For the same observation and the same executed action, the theta-conditioned model is evaluated
under the TRUE tilt and under wrong tilts. Delta NLL = NLL(wrong) - NLL(true); a POSITIVE value
means the model supports the true environment.

Reported per horizon (1, 2, 4, 8, 15) and per deployable phase (pre / interaction / post):
  * Delta NLL and its episode-level bootstrap 95% CI (5000 resamples)
  * Delta NLL per step (Delta NLL / H), so long windows cannot win by sample count
  * ranking accuracy (truth first among 17 candidates)
  * the prediction spread across candidates (does the model react to theta at all)

Usage
  python scripts/m3_8_0/task3_2/theta_likelihood_multihorizon.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent
                   / "models" / "m3_8_0" / "world_model"))
import common  # noqa: E402
from ensemble import TrainConfig, train_ensemble  # noqa: E402

STATE, ACTION, THETA = slice(0, 30), slice(30, 36), slice(36, 38)
NBOOT, SEED, K_WRONG = 5000, 7, 16


def boot(v, seed=SEED):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(NBOOT, len(v)))
    m = v[idx].mean(1)
    return {"mean": float(v.mean()), "ci_lo": float(np.percentile(m, 2.5)),
            "ci_hi": float(np.percentile(m, 97.5)), "n_episodes": int(len(v))}


def main():
    eps = common.load_episodes()
    rng_choice = np.random.default_rng(SEED)
    out = {"horizons": {}, "K_wrong": K_WRONG, "bootstrap": NBOOT}
    train_thetas = np.unique(np.round(np.stack([e["theta"] for e in eps.values()
                                                if e["split"] == "train"]), 6), axis=0)
    for H in common.HORIZONS:
        z = np.load(common.RES / ("multihorizon_H%d.npz" % H))
        Xtr, Ytr, eptr = z["X_train"], z["Y_train"], z["ep_train"]
        Xte, Yte, epte = z["X_test"], z["Y_test"], z["ep_test"]
        phte = z["phase_test"]
        y_mean, y_std = Ytr.mean(0), Ytr.std(0) + 1e-8
        xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-8
        ens = train_ensemble((Xtr - xm) / xs, (Ytr - y_mean) / y_std, eptr,
                             (Xte - xm) / xs, (Yte - y_mean) / y_std,
                             TrainConfig(epochs=250, n_members=5, seed=0), log=lambda *a: None)

        def nll_with_theta(X, Y, th_norm, mask):
            Z = ((X - xm) / xs).copy()
            Z[:, THETA] = th_norm
            p = ens.predict(Z)
            mu = p["mu"] * y_std + y_mean
            var = p["var_total"] * (y_std ** 2)
            nll = 0.5 * (np.log(2 * np.pi * var) + (Y - mu) ** 2 / np.maximum(var, 1e-12))
            return nll.mean(1), mu

        ep_thetas = {}
        for e in np.unique(epte):
            ep_thetas[e] = Xte[epte == e][0, THETA].copy()
        rows = []
        phases = ("all", "pre", "interaction", "post")
        acc = {p: [] for p in phases}
        dnll = {p: [] for p in phases}
        spread = {p: [] for p in phases}
        for e, th_true in ep_thetas.items():
            m_ep = epte == e
            cands = [th_true] + [train_thetas[i] for i in
                                 rng_choice.choice(len(train_thetas), K_WRONG, replace=False)]
            cand_nll = {}
            cand_mu = {}
            for ci, th in enumerate(cands):
                th_n = (np.asarray(th) - xm[THETA]) / xs[THETA]
                n, mu = nll_with_theta(Xte[m_ep], Yte[m_ep], th_n, None)
                cand_nll[ci] = n
                cand_mu[ci] = mu
            order = np.argsort([cand_nll[i].mean() for i in range(len(cands))])
            rank = int(np.where(order == 0)[0][0]) + 1
            nll_matrix = np.stack([cand_nll[i] for i in range(len(cands))])
            mu_stack = np.stack([cand_mu[i] for i in range(len(cands))])
            sp = float(np.std(mu_stack, axis=0).mean())
            for p in phases:
                sel = np.ones(m_ep.sum(), bool) if p == "all" else (phte[m_ep] == p)
                if sel.sum() < 5:
                    continue
                acc[p].append(1.0 if rank == 1 else 0.0)
                dnll[p].append(float(nll_matrix[order[1]][sel].mean()
                                     - nll_matrix[0][sel].mean()))
                spread[p].append(sp)
            rows.append({"episode": e, "rank_of_truth": rank,
                         "theta_true": [float(x) for x in th_true]})
        entry = {"H": H, "dt_s": H * common.DT, "phases": {}}
        for p in phases:
            if not dnll[p]:
                continue
            entry["phases"][p] = {
                "n_episodes": len(dnll[p]),
                "delta_nll": boot(dnll[p]),
                "delta_nll_per_step": boot(np.asarray(dnll[p]) / H),
                "ranking_accuracy": float(np.mean(acc[p])),
                "chance_accuracy": 1.0 / (K_WRONG + 1),
                "prediction_spread_across_candidates": float(np.mean(spread[p]))}
        entry["per_episode"] = rows
        out["horizons"][str(H)] = entry
        d = entry["phases"]["all"]
        print("H=%2d  dNLL(all)=%+.4f [%+.4f,%+.4f]  per-step %+.5f  acc=%.2f | "
              "interaction dNLL=%+.4f [%+.4f,%+.4f]"
              % (H, d["delta_nll"]["mean"], d["delta_nll"]["ci_lo"], d["delta_nll"]["ci_hi"],
                 d["delta_nll_per_step"]["mean"], d["ranking_accuracy"],
                 entry["phases"]["interaction"]["delta_nll"]["mean"],
                 entry["phases"]["interaction"]["delta_nll"]["ci_lo"],
                 entry["phases"]["interaction"]["delta_nll"]["ci_hi"]))
    (common.RES / "theta_multihorizon.json").write_text(json.dumps(out, indent=1, default=str),
                                                        encoding="utf-8")
    print("WROTE", common.RES / "theta_multihorizon.json")


if __name__ == "__main__":
    main()
