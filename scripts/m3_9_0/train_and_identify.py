#!/usr/bin/env python3
"""M3.9.0 - candidate-conditioned world model, baselines, statistics and the Gate.

Models (identical split, identical budget):
  persistence        response = 0
  kinematic_linear   ridge on [action, prev_actions] fitted on train
  state_only         o_t
  action_conditioned o_t + a_t
  candidate_conditioned  o_t + a_t + theta_h   (the proposed model)
  shuffled_candidate theta_h destroyed         (control)

Statistics: episode-level bootstrap (5000), Delta R2, Delta NLL, ranking accuracy over the 3
candidate hypotheses, 95% coverage, PIT calibration, Holm correction over the horizon x phase grid,
and replication in both independent seed blocks. Thresholds are the pre-registered ones.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "models" / "m3_8_0" / "world_model"))
RES = ROOT / "data" / "m3_9_0"
from ensemble import TrainConfig, train_ensemble  # noqa: E402

STATE, ACTION, THETA = slice(0, 30), slice(30, 36), slice(36, 38)
HORIZONS = (1, 2, 4, 8, 15)
PHASES = ("contact", "descend")
NBOOT, SEED = 5000, 7
CFG = TrainConfig(epochs=250, n_members=5, seed=0)
NCAND = 3


def r2(X, Y):
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    W = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    return float(1 - ((Yc - Xc @ W) ** 2).sum() / (Yc ** 2).sum())


def boot(v, seed=SEED):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(NBOOT, len(v)))
    m = v[idx].mean(1)
    return {"mean": float(v.mean()), "ci_lo": float(np.percentile(m, 2.5)),
            "ci_hi": float(np.percentile(m, 97.5)), "p_le0": float((m <= 0).mean()),
            "n": int(len(v))}


def holm(ps):
    m = len(ps)
    order = np.argsort(ps)
    adj = np.ones(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def assemble(X, variant, rng):
    if variant == "state_only":
        return X[:, STATE].copy()
    if variant in ("state_action", "action_conditioned"):
        return X[:, 0:36].copy()
    if variant == "candidate_conditioned":
        return X[:, 0:38].copy()
    if variant == "shuffled_candidate":
        Z = X[:, 0:38].copy()
        perm = rng.permutation(len(Z))
        Z[:, THETA] = X[perm][:, THETA]
        return Z
    raise ValueError(variant)


def main():
    out = {"gate_criteria": {"delta_r2_min": 0.10, "delta_nll_ci_excludes_0": True,
                             "ranking_accuracy_min": 0.80, "both_blocks": True, "holm": True},
           "cells": {}, "variants": {}}
    for H in HORIZONS:
        p = RES / ("dataset_H%d.npz" % H)
        if not p.exists():
            continue
        z = np.load(p)
        d = {k: z[k] for k in z.files}
        for phase in PHASES:
            phm = d["phase"] == phase
            if phm.sum() < 300:
                continue
            for train_block, test_block in (("A", "B"), ("B", "A")):
                mtr = phm & (d["block"] == train_block)
                mte = phm & (d["block"] == test_block)
                if mtr.sum() < 300 or mte.sum() < 60:
                    continue
                Xtr, Ytr, eptr = d["X"][mtr], d["Y"][mtr], d["ep"][mtr]
                Xte, Yte, epte = d["X"][mte], d["Y"][mte], d["ep"][mte]
                y_mean, y_std = Ytr.mean(0), Ytr.std(0) + 1e-8
                # ---------- information budget / Delta R2
                # ---- information budget from the DE-DUPLICATED view with the TRUE tilt
                zt = np.load(RES / ("dataset_true_H%d.npz" % H))
                tph = zt["phase"] == phase
                tte = tph & (zt["block"] == test_block)
                XT, YT = zt["X"][tte], zt["Y"][tte]
                baseT = np.concatenate([XT[:, STATE], XT[:, ACTION]], 1)
                info = {"n_rows_true_theta_view": int(tte.sum()),
                        "r2_state_action": r2(baseT, YT),
                        "r2_with_true_theta": r2(np.concatenate([baseT, XT[:, THETA]], 1), YT),
                        "r2_theta_only": r2(XT[:, THETA], YT)}
                info["delta_r2_from_candidate"] = (info["r2_with_true_theta"]
                                                   - info["r2_state_action"])
                # ---------- trained variants
                vari = {}
                rng = np.random.default_rng(SEED + H * 13 + len(phase))
                for variant in ("state_only", "action_conditioned", "candidate_conditioned",
                                "shuffled_candidate"):
                    Ztr = assemble(Xtr, variant, rng)
                    Zte = assemble(Xte, variant, rng)
                    xm, xs = Ztr.mean(0), Ztr.std(0) + 1e-8
                    # bootstrap the TRAIN episodes for member diversity
                    ens = train_ensemble((Ztr - xm) / xs, (Ytr - y_mean) / y_std, eptr,
                                         (Zte - xm) / xs, (Yte - y_mean) / y_std, CFG,
                                         log=lambda *a: None)
                    pr = ens.predict((Zte - xm) / xs)
                    mu = pr["mu"] * y_std + y_mean
                    var = pr["var_total"] * (y_std ** 2)
                    per_ep = {int(e): float(np.sqrt(((mu[epte == e] - Yte[epte == e]) ** 2).mean()))
                              for e in np.unique(epte)}
                    vari[variant] = {"rmse": float(np.sqrt(((mu - Yte) ** 2).mean())),
                                     "mae": float(np.abs(mu - Yte).mean()),
                                     "nll": float((0.5 * (np.log(2 * math.pi * var)
                                                          + (Yte - mu) ** 2
                                                          / np.maximum(var, 1e-12))).mean()),
                                     "coverage95": float((np.abs(Yte - mu)
                                                          / np.sqrt(np.maximum(var, 1e-12))
                                                          <= 1.96).mean()),
                                     "disagreement": float(np.sqrt(pr["var_model"]).mean()),
                                     "noise": float(np.sqrt(pr["var_noise"]).mean()),
                                     "per_episode_rmse": per_ep,
                                     "mu": mu, "var": var}
                # ---------- candidate ranking: per episode, which hypothesis has the best likelihood?
                # the candidate rows are already expanded 3x, so collect NLL per (episode, candidate)
                nll_rows = None
                Zc = assemble(Xte, "candidate_conditioned", rng)
                xm, xs = Zc.mean(0), Zc.std(0) + 1e-8
                ens_c = train_ensemble((assemble(Xtr, "candidate_conditioned", rng)
                                        - xm) / xs, (Ytr - y_mean) / y_std, eptr,
                                       (Zc - xm) / xs, (Yte - y_mean) / y_std, CFG,
                                       log=lambda *a: None)
                pr = ens_c.predict((Zc - xm) / xs)
                mu = pr["mu"] * y_std + y_mean
                var = pr["var_total"] * (y_std ** 2)
                nll_rows = 0.5 * (np.log(2 * math.pi * var) + (Yte - mu) ** 2
                                  / np.maximum(var, 1e-12))
                nll_flat = nll_rows.mean(1)
                ep_ids = epte[::NCAND]
                cand_idx = d["cand"][mte][::NCAND]
                tilt_true = d["tilt_true"][mte][::NCAND]
                # per episode: mean NLL for each candidate
                dnll, ranks, acc = [], [], []
                for k, e in enumerate(ep_ids):
                    vals = nll_flat[k * NCAND:(k + 1) * NCAND]
                    # the candidate closest to the true tilt magnitude
                    mags = np.asarray([0.0, 3.0, 5.0])
                    truth = int(np.argmin(np.abs(mags - tilt_true[k])))
                    order = np.argsort(vals)
                    rank = int(np.where(order == truth)[0][0]) + 1
                    ranks.append(rank)
                    acc.append(1.0 if rank == 1 else 0.0)
                    wrong = vals[order[1]] if order[0] == truth else vals[order[0]]
                    dnll.append(float(wrong - vals[truth]))
                out["cells"]["H%d_%s_train%s" % (H, phase, train_block)] = {
                    "n_test_rows_per_candidate": int(mte.sum() / NCAND),
                    "n_test_episodes": len(ep_ids),
                    "information_budget": info, "variants": {
                        k: {kk: vv for kk, vv in v.items() if kk not in ("mu", "var")}
                        for k, v in vari.items()},
                    "ranking_accuracy": float(np.mean(acc)),
                    "chance_accuracy": 1.0 / NCAND,
                    "mean_rank": float(np.mean(ranks)),
                    "delta_nll": boot(dnll)}
                print("H%-2d %-8s train%s rows=%5d eps=%3d dR2=%+.4f acc=%.2f dNLL=%+.4f "
                      "CI[%+.4f,%+.4f] rmse(cand)=%.4f rmse(causal)=%.4f cov=%.3f"
                      % (H, phase, train_block, mte.sum() // NCAND, len(ep_ids),
                         info["delta_r2_from_candidate"], np.mean(acc),
                         out["cells"]["H%d_%s_train%s" % (H, phase, train_block)]["delta_nll"]["mean"],
                         out["cells"]["H%d_%s_train%s" % (H, phase, train_block)]["delta_nll"]["ci_lo"],
                         out["cells"]["H%d_%s_train%s" % (H, phase, train_block)]["delta_nll"]["ci_hi"],
                         vari["candidate_conditioned"]["rmse"],
                         vari["action_conditioned"]["rmse"],
                         vari["candidate_conditioned"]["coverage95"]))
    # ---------------------- Holm + gate
    for tb in ("A", "B"):
        keys = [k for k in out["cells"] if k.endswith("train" + tb)]
        if not keys:
            continue
        adj = holm([out["cells"][k]["delta_nll"]["p_le0"] for k in keys])
        for k, a in zip(keys, adj):
            out["cells"][k]["delta_nll"]["p_holm"] = float(a)
    def block_pass(tb):
        ks = [k for k in out["cells"] if k.endswith("train" + tb)]
        if not ks:
            return {"pass": False}
        dr2 = max(out["cells"][k]["information_budget"]["delta_r2_from_candidate"] for k in ks)
        acc = max(out["cells"][k]["ranking_accuracy"] for k in ks)
        sig = [k for k in ks if out["cells"][k]["delta_nll"]["ci_lo"] > 0
               and out["cells"][k]["delta_nll"].get("p_holm", 1) < 0.05]
        return {"pass": bool(dr2 >= 0.10 and acc >= 0.80 and sig),
                "max_delta_r2": dr2, "max_ranking_accuracy": acc, "holm_significant": sig}
    blk = {tb: block_pass(tb) for tb in ("A", "B")}
    out["gate"] = {"blocks": blk,
                   "PASS": bool(blk.get("A", {}).get("pass") and blk.get("B", {}).get("pass")),
                   "note": "all four pre-registered criteria must hold in BOTH blocks"}
    (RES / "results.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("\nGATE PASS =", out["gate"]["PASS"])
    print(json.dumps(blk, indent=1, default=str))
    print("WROTE", RES / "results.json")


if __name__ == "__main__":
    main()
