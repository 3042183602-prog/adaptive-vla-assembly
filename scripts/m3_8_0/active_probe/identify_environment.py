#!/usr/bin/env python3
"""M3.8.0 active probe - environment identification with the pre-registered gate.

For each horizon H in {1,2,4,8,15} and each scripted phase (probe_free, probe_contact, descend):
  * train the world-model ensemble on ONE seed block, evaluate on the OTHER (and vice versa)
  * linear information budget: how much variance does the tilt explain?
  * counterfactual theta likelihood: rank the true tilt against wrong tilts, per episode
  * episode-level bootstrap (5000) for Delta NLL, Holm correction across the 10 tests per block

Gate (from configs/m3_8_0/task3_2_preregistration.yaml, unchanged):
  Delta R2 >= 0.10, Delta NLL 95% CI excluding 0, ranking accuracy >= 0.80, and both seed blocks
  must reproduce, with a Holm correction over the horizon x phase grid.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT / "models" / "m3_8_0" / "world_model"))
RES = ROOT / "data" / "m3_8_0" / "active_probe"
from ensemble import TrainConfig, train_ensemble  # noqa: E402

STATE, ACTION, THETA = slice(0, 30), slice(30, 36), slice(36, 38)
HORIZONS = (1, 2, 4, 8, 15)
PHASES = ("probe_free", "probe_contact", "descend")
NBOOT, SEED, K_WRONG = 5000, 7, 16
CFG = TrainConfig(epochs=250, n_members=5, seed=0)


def r2(X, Y):
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    W = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    return float(1 - ((Yc - Xc @ W) ** 2).sum() / (Yc ** 2).sum())


def boot_onesided(v, seed=SEED):
    """episode-level bootstrap of the mean and a one-sided p-value for mean <= 0."""
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(NBOOT, len(v)))
    m = v[idx].mean(1)
    return {"mean": float(v.mean()), "ci_lo": float(np.percentile(m, 2.5)),
            "ci_hi": float(np.percentile(m, 97.5)),
            "p_one_sided_le0": float((m <= 0).mean()), "n_episodes": int(len(v))}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.ones(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


def evaluate_cell(d, H, phase, train_block, test_block, rng):
    tr = (d["phase"] == phase) & (d["block"] == train_block)
    te = (d["phase"] == phase) & (d["block"] == test_block)
    if tr.sum() < 200 or te.sum() < 40:
        return None
    Xtr, Ytr, eptr = d["X"][tr], d["Y"][tr], d["ep"][tr]
    Xte, Yte, epte = d["X"][te], d["Y"][te], d["ep"][te]
    y_mean, y_std = Ytr.mean(0), Ytr.std(0) + 1e-8
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-8
    # information budget (model free)
    base = np.concatenate([Xte[:, STATE], Xte[:, ACTION]], 1)
    info = {"r2_state_action": r2(base, Yte),
            "r2_with_theta": r2(np.concatenate([base, Xte[:, THETA]], 1), Yte)}
    info["delta_r2_from_theta"] = info["r2_with_theta"] - info["r2_state_action"]
    ens = train_ensemble((Xtr - xm) / xs, (Ytr - y_mean) / y_std, eptr,
                         (Xte - xm) / xs, (Yte - y_mean) / y_std, CFG, log=lambda *a: None)
    # counterfactual theta likelihood, per episode
    train_thetas = np.unique(np.round(Xtr[:, THETA], 6), axis=0)
    ep_thetas = {e: Xte[epte == e][0, THETA].copy() for e in np.unique(epte)}
    per_ep, ranks, dnll = [], [], []
    for e, th_true in ep_thetas.items():
        m = epte == e
        cands = [th_true] + [train_thetas[i] for i in
                             rng.choice(len(train_thetas), min(K_WRONG, len(train_thetas)),
                                        replace=False)]
        nlls = []
        for c in cands:
            Z = ((Xte[m] - xm) / xs).copy()
            Z[:, THETA] = (np.asarray(c) - xm[THETA]) / xs[THETA]
            p = ens.predict(Z)
            mu = p["mu"] * y_std + y_mean
            var = p["var_total"] * (y_std ** 2)
            nlls.append(float((0.5 * (np.log(2 * np.pi * var)
                                      + (Yte[m] - mu) ** 2 / np.maximum(var, 1e-12))).mean()))
        order = np.argsort(nlls)
        rank = int(np.where(order == 0)[0][0]) + 1
        ranks.append(rank)
        dnll.append(float(nlls[order[1]] - nlls[0]))
        per_ep.append({"episode": int(e), "rank": rank, "n_rows": int(m.sum()),
                       "delta_nll": dnll[-1]})
    res = {"n_train_rows": int(tr.sum()), "n_test_rows": int(te.sum()),
           "n_test_episodes": len(per_ep), "information_budget": info,
           "ranking_accuracy": float(np.mean([r == 1 for r in ranks])),
           "mean_rank": float(np.mean(ranks)), "chance_accuracy": 1.0 / (len(cands)),
           "delta_nll": boot_onesided(dnll), "per_episode": per_ep,
           "rmse_test": float(np.sqrt(((ens.predict((Xte - xm) / xs)["mu"] * y_std + y_mean
                                        - Yte) ** 2).mean()))}
    return res


def main():
    out = {"gate_criteria": {"delta_r2_min": 0.10, "delta_nll_ci_must_exclude_0": True,
                             "ranking_accuracy_min": 0.80,
                             "both_seed_blocks_must_reproduce": True,
                             "holm_correction": True},
           "cells": {}, "blocks": {}}
    for H in HORIZONS:
        p = RES / ("dataset_H%d.npz" % H)
        if not p.exists():
            continue
        z = np.load(p)
        d = {k: z[k] for k in z.files}
        for phase in PHASES:
            if not (d["phase"] == phase).any():
                continue
            for train_block, test_block in (("A", "B"), ("B", "A")):
                key = "H%d_%s_train%s" % (H, phase, train_block)
                rng = np.random.default_rng(SEED + H * 31 + len(phase))
                try:
                    r = evaluate_cell(d, H, phase, train_block, test_block, rng)
                except Exception as exc:
                    r = {"error": repr(exc)[:200]}
                if r is None:
                    continue
                out["cells"][key] = r
                if "error" not in r:
                    print("%-28s rows=%5d eps=%3d dR2=%+.4f dNLL=%+.4f CI[%+.4f,%+.4f] p=%.3f acc=%.2f"
                          % (key, r["n_test_rows"], r["n_test_episodes"],
                             r["information_budget"]["delta_r2_from_theta"],
                             r["delta_nll"]["mean"], r["delta_nll"]["ci_lo"],
                             r["delta_nll"]["ci_hi"], r["delta_nll"]["p_one_sided_le0"],
                             r["ranking_accuracy"]))
    # Holm correction inside each trained-on block
    for tb in ("A", "B"):
        keys = [k for k in out["cells"] if k.endswith("train" + tb) and "error" not in out["cells"][k]]
        if not keys:
            continue
        ps = [out["cells"][k]["delta_nll"]["p_one_sided_le0"] for k in keys]
        adj = holm(ps)
        for k, pa in zip(keys, adj):
            out["cells"][k]["delta_nll"]["p_holm"] = float(pa)
        out["blocks"][tb] = {"n_tests": len(keys), "min_p_holm": float(min(adj)),
                             "cells_holm_significant": [k for k, pa in zip(keys, adj) if pa < 0.05]}
    # gate
    cells = {k: v for k, v in out["cells"].items() if "error" not in v}
    def block_pass(tb):
        ks = [k for k in cells if k.endswith("train" + tb)]
        if not ks:
            return {"pass": False, "reason": "no cells"}
        dr2 = max(cells[k]["information_budget"]["delta_r2_from_theta"] for k in ks)
        acc = max(cells[k]["ranking_accuracy"] for k in ks)
        sig = [k for k in ks if cells[k]["delta_nll"]["ci_lo"] > 0
               and cells[k]["delta_nll"].get("p_holm", 1.0) < 0.05]
        return {"pass": bool(dr2 >= 0.10 and acc >= 0.80 and len(sig) > 0),
                "max_delta_r2": dr2, "max_ranking_accuracy": acc,
                "holm_significant_cells": sig}
    blk = {tb: block_pass(tb) for tb in ("A", "B")}
    out["gate"] = {"blocks": blk,
                   "PASS": bool(blk.get("A", {}).get("pass") and blk.get("B", {}).get("pass")),
                   "note": ("all four pre-registered criteria must hold in BOTH independent seed "
                            "blocks; nothing is rounded up")}
    (RES / "identification.json").write_text(json.dumps(out, indent=1, default=str),
                                             encoding="utf-8")
    print("\nGATE PASS =", out["gate"]["PASS"])
    print(json.dumps(blk, indent=1))
    print("WROTE", RES / "identification.json")


if __name__ == "__main__":
    main()
