#!/usr/bin/env python3
"""M3.8.0 Task 3.1 - can the world model tell environment hypotheses apart?  (Gate 4)

For the same observation and the same executed action, the model is evaluated under several
candidate tilts theta_k. If the model has learned the physics of the tilt, the likelihood under the
TRUE tilt must be higher than under wrong tilts.

Two tests
  A  fine grained : truth vs 16 tilts drawn from other episodes   -> ranking accuracy
  B  group level  : tilt magnitude in {0, 3, 5} deg x 8 azimuths   -> which magnitude wins

The likelihood is the ensemble predictive NLL in physical units (mixture variance). Everything is
averaged per episode first, then bootstrapped over episodes.

Usage
  python scripts/m3_8_0/theta_likelihood_analysis.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "m3_8_0"))
sys.path.insert(0, str(ROOT / "models" / "m3_8_0" / "world_model"))

from world_model_dataset import build  # noqa: E402
from ensemble import load_ensemble  # noqa: E402

RES = ROOT / "data" / "m3_8_0" / "results" / "task3_1"
WM = ROOT / "models" / "m3_8_0" / "world_model"
THETA = slice(36, 38)
NBOOT, SEED = 5000, 7


def log(*xs):
    print(*xs, flush=True)


def nll_rows(ens, Xn, Y, y_mean, y_std, theta_norm):
    """NLL per row for a fixed candidate theta (already normalised)."""
    X = Xn.copy()
    X[:, 0:2] = theta_norm if Xn.shape[1] == 2 else Xn[:, 0:2]
    X[:, THETA.start:THETA.stop] = theta_norm
    p = ens.predict(X)
    mu = p["mu"] * y_std + y_mean
    var = p["var_total"] * (y_std ** 2)
    return 0.5 * (np.log(2 * math.pi * var) + (Y - mu) ** 2 / np.maximum(var, 1e-12))


def boot_ci(v, nboot=NBOOT, seed=SEED):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(nboot, len(v)))
    m = v[idx].mean(1)
    return {"mean": float(v.mean()), "ci_lo": float(np.percentile(m, 2.5)),
            "ci_hi": float(np.percentile(m, 97.5)), "n_episodes": int(len(v))}


def main():
    data = build()
    tr, te = data["train"], data["test"]
    ens = load_ensemble(WM / "main")
    nz = json.loads((WM / "main" / "normalizer.json").read_text(encoding="utf-8"))
    x_mean, x_std = np.asarray(nz["x_mean"]), np.asarray(nz["x_std"])
    y_mean, y_std = np.asarray(nz["y_mean"]), np.asarray(nz["y_std"])
    Xn = (te["X"] - x_mean) / x_std
    Y = te["Y"]

    # per-episode true theta (constant inside an episode) and train thetas for wrong candidates
    ep_theta = {}
    for e in np.unique(te["ep"]):
        ep_theta[int(e)] = te["X"][te["ep"] == e][0, THETA.start:THETA.stop].copy()
    train_thetas = np.unique(np.round(tr["X"][:, THETA.start:THETA.stop], 6), axis=0)
    rng = np.random.default_rng(SEED)

    # ---------------------------------------------------------------- test A
    rows, ranks, nll_true, nll_best_wrong, sens = [], [], [], [], []
    K = 16
    for e in sorted(ep_theta):
        m = te["ep"] == e
        th_true = ep_theta[e]
        cands = [th_true] + [train_thetas[i] for i in
                             rng.choice(len(train_thetas), size=K, replace=False)]
        nlls, mus = [], []
        for th in cands:
            th_n = (np.asarray(th) - x_mean[THETA.start:THETA.stop]) / x_std[THETA.start:THETA.stop]
            r = nll_rows(ens, Xn[m], Y[m], y_mean, y_std, th_n)
            nlls.append(float(r.mean()))
            Xc = Xn[m].copy()
            Xc[:, THETA.start:THETA.stop] = th_n
            mus.append(ens.predict(Xc)["mu"] * y_std + y_mean)
        nlls = np.array(nlls)
        order = np.argsort(nlls)
        rank = int(np.where(order == 0)[0][0]) + 1
        ranks.append(rank)
        nll_true.append(nlls[0])
        nll_best_wrong.append(nlls[order[1]])
        sens.append(float(np.std(np.stack(mus), axis=0).mean()))
        rows.append({"episode": int(e), "rank_of_truth": rank, "nll_true": nlls[0],
                     "nll_best_wrong": float(nlls[order[1]]),
                     "delta_best_wrong_minus_true": float(nlls[order[1]] - nlls[0]),
                     "prediction_spread_across_candidates": sens[-1],
                     "true_theta": list(map(float, th_true))})
    acc = [1.0 if r == 1 else 0.0 for r in ranks]
    testA = {
        "n_candidates": K + 1, "n_episodes": len(ranks),
        "rank_of_truth": ranks, "mean_rank": float(np.mean(ranks)),
        "ranking_accuracy": float(np.mean(acc)), "chance_accuracy": 1.0 / (K + 1),
        "nll_true": boot_ci(nll_true),
        "delta_nll_wrong_minus_true": boot_ci(np.array(nll_best_wrong) - np.array(nll_true)),
        "prediction_spread_across_candidates": boot_ci(sens),
        "per_episode": rows}
    log("TEST A  ranking accuracy=%.3f (chance %.3f)  mean rank=%.2f  dNLL(wrong-true)=%+.4f [%+.4f,%+.4f]"
        % (testA["ranking_accuracy"], testA["chance_accuracy"], testA["mean_rank"],
           testA["delta_nll_wrong_minus_true"]["mean"],
           testA["delta_nll_wrong_minus_true"]["ci_lo"],
           testA["delta_nll_wrong_minus_true"]["ci_hi"]))

    # ---------------------------------------------------------------- test B
    mags = [0.0, 3.0, 5.0]
    azi = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    grid = []
    for mag in mags:
        for a in azi:
            grid.append((mag * math.cos(a), mag * math.sin(a)))
    group_nll = {m: [] for m in mags}
    winners, true_mag = [], []
    for e in sorted(ep_theta):
        m = te["ep"] == e
        per_mag = {}
        for mag in mags:
            vals = []
            for (ax, ay) in [g for g in grid if abs(math.hypot(*g) - mag) < 1e-6]:
                th_n = (np.array([ax, ay]) - x_mean[THETA.start:THETA.stop]) / x_std[THETA.start:THETA.stop]
                vals.append(float(nll_rows(ens, Xn[m], Y[m], y_mean, y_std, th_n).mean()))
            per_mag[mag] = float(np.mean(vals))
            group_nll[mag].append(per_mag[mag])
        win = min(per_mag, key=per_mag.get)
        winners.append(win)
        # the true magnitude of this episode
        tt = ep_theta[e]
        true_mag.append(float(round(math.hypot(*tt), 1)))
    tm = np.array(true_mag)
    testB = {"grid": [list(g) for g in grid], "magnitudes_tested": mags,
             "nll_by_magnitude": {str(k): {"mean": float(np.mean(v)), "per_episode": v}
                                  for k, v in group_nll.items()},
             "winner_per_episode": winners, "true_magnitude_per_episode": [float(x) for x in true_mag],
             "accuracy_picking_the_true_magnitude": float(np.mean([w == round(t, 1)
                                                                   for w, t in zip(winners, tm)])),
             "chance": 1.0 / 3}
    log("TEST B  magnitude pick accuracy=%.3f (chance 0.333)  winners=%s  true magnitudes=%s"
        % (testB["accuracy_picking_the_true_magnitude"], winners, sorted(set(true_mag))))

    # theta-free control: the same test on a model without theta must be degenerate
    ens_tf = load_ensemble(WM / "theta_free")
    nz_tf = json.loads((WM / "theta_free" / "normalizer.json").read_text(encoding="utf-8"))
    xm2, xs2 = np.asarray(nz_tf["x_mean"]), np.asarray(nz_tf["x_std"])
    Xn2 = (te["X"][:, 0:36] - xm2) / xs2
    spread_tf = []
    for e in sorted(ep_theta):
        m = te["ep"] == e
        mus = [ens_tf.predict(Xn2[m])["mu"] * y_std + y_mean for _ in range(3)]
        spread_tf.append(float(np.std(np.stack(mus), axis=0).mean()))
    testA["theta_free_prediction_spread"] = float(np.mean(spread_tf))

    # ---------------------------------------------------------------- Gate 4
    d = testA["delta_nll_wrong_minus_true"]
    gate4 = bool(d["ci_lo"] > 0 and testA["ranking_accuracy"] > 0.5)
    out = {"testA_fine_grained": testA, "testB_group_level": testB,
           "gate4_theta_identifiable": gate4,
           "gate4_criteria": ("the 95% episode-bootstrap CI of NLL(wrong) - NLL(true) must be "
                              "strictly positive AND the ranking accuracy must exceed 0.5"),
           "note": ("the theta-conditioned model is also compared against theta_free in "
                    "comparison.json; if theta_free is better, the conditioning carries no "
                    "predictive value at all")}
    (RES / "theta_likelihood.json").write_text(json.dumps(out, indent=1, default=str),
                                               encoding="utf-8")
    log("GATE4 theta identifiable = %s (dNLL ci_lo=%.4f, acc=%.3f)"
        % (gate4, d["ci_lo"], testA["ranking_accuracy"]))
    log("WROTE %s" % (RES / "theta_likelihood.json"))


if __name__ == "__main__":
    main()
