#!/usr/bin/env python3
"""M3.8.0 Task 3.2 - Task 4 A-D: action leakage audit.

Question: when a model separates tilt environments, is that because the robot sensed a different
physical world, or because the demonstrating policy produced different actions in different worlds?

A  action only   : can the tilt be recovered from the action sequence alone?
B  state only    : can it be recovered from the deployable state alone?
C  state+action  : does adding the action change the separability?
D  action match  : are the actions of different tilt groups actually comparable? and is the
                   (small) theta likelihood gain concentrated in action-mismatched episodes?

Every classifier is episode-level with leave-one-episode-out, so no frame ever leaks between the
train and the evaluation of a split.

Usage
  python scripts/m3_8_0/task3_2/action_leakage_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent
                   / "models" / "m3_8_0" / "world_model"))
import common  # noqa: E402
from ensemble import TrainConfig, train_ensemble  # noqa: E402

STATE, THETA = slice(0, 30), slice(36, 38)
WINDOW = 30          # action/state summary over the first 30 steps (pre + interaction)


def episode_features(eps, which):
    ids, feats, tilts, splits = [], [], [], []
    for ep_id, e in eps.items():
        n = min(WINDOW, e["steps"])
        if which == "action":
            A = e["action"][:n]
            f = np.concatenate([A.mean(0), A.std(0), np.abs(A).mean(0)])
        elif which == "state":
            S = e["proprio"][:n]
            f = np.concatenate([S.mean(0), S.std(0)])
        else:
            A, S = e["action"][:n], e["proprio"][:n]
            f = np.concatenate([A.mean(0), A.std(0), np.abs(A).mean(0), S.mean(0), S.std(0)])
        ids.append(ep_id)
        feats.append(f)
        tilts.append(e["theta_mag"])
        splits.append(e["split"])
    return np.asarray(ids), np.asarray(feats, float), np.asarray(tilts), np.asarray(splits)


def loo_knn_classify(F, label):
    mu, sd = F.mean(0), F.std(0) + 1e-8
    Z = (F - mu) / sd
    ok, preds = 0, []
    for i in range(len(Z)):
        d = np.linalg.norm(Z - Z[i], axis=1)
        d[i] = np.inf
        j = int(np.argmin(d))
        preds.append(label[j])
        ok += int(label[j] == label[i])
    return ok / len(Z), np.asarray(preds)


def loo_ridge_reg(F, y):
    mu, sd = F.mean(0), F.std(0) + 1e-8
    Z = (F - mu) / sd
    pred = np.zeros(len(Z))
    for i in range(len(Z)):
        m = np.ones(len(Z), bool)
        m[i] = False
        W = np.linalg.lstsq(np.c_[Z[m], np.ones(m.sum())], y[m], rcond=None)[0]
        pred[i] = float(np.dot(np.r_[Z[i], 1.0], W))
    ss = 1 - ((pred - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return float(ss), float(np.abs(pred - y).mean())


def main():
    eps = common.load_episodes()
    out = {"window_steps": WINDOW, "unit": "episode (leave-one-episode-out)"}
    feats = {}
    for which in ("action", "state", "both"):
        ids, F, tilt, split = episode_features(eps, which)
        feats[which] = (ids, F, tilt, split)
        cls = np.round(tilt).astype(int)                 # 0 / 3 / 5
        acc, preds = loo_knn_classify(F, cls)
        r2, mae = loo_ridge_reg(F, tilt)
        out[which] = {"tilt_class_accuracy": float(acc), "chance": 1 / 3,
                      "tilt_regression_r2": r2, "tilt_regression_mae_deg": mae,
                      "n_episodes": int(len(F))}
    print("A action-only  tilt class acc=%.3f (chance .333)  R2=%.3f MAE=%.2f deg"
          % (out["action"]["tilt_class_accuracy"], out["action"]["tilt_regression_r2"],
             out["action"]["tilt_regression_mae_deg"]))
    print("B state-only   tilt class acc=%.3f  R2=%.3f MAE=%.2f deg"
          % (out["state"]["tilt_class_accuracy"], out["state"]["tilt_regression_r2"],
             out["state"]["tilt_regression_mae_deg"]))
    print("C state+action tilt class acc=%.3f  R2=%.3f MAE=%.2f deg"
          % (out["both"]["tilt_class_accuracy"], out["both"]["tilt_regression_r2"],
             out["both"]["tilt_regression_mae_deg"]))

    # ---------------------------------------------------------------- D action matching
    ids, Fa, tilt, split = feats["action"]
    cls = np.round(tilt).astype(int)
    mu, sd = Fa.mean(0), Fa.std(0) + 1e-8
    Za = (Fa - mu) / sd
    tr = split == "train"
    te = split == "test"
    pairs = []
    for i in np.where(te)[0]:
        d = np.linalg.norm(Za[tr] - Za[i], axis=1)
        same = cls[tr] == cls[i]
        cross = ~same
        d_same = float(d[same].min()) if same.any() else None
        d_cross = float(d[cross].min()) if cross.any() else None
        j_cross = int(np.where(tr)[0][cross][np.argmin(d[cross])]) if cross.any() else -1
        pairs.append({"test_episode": ids[i], "tilt_class": int(cls[i]),
                      "nearest_train_same_class_dist": d_same,
                      "nearest_train_cross_class_dist": d_cross,
                      "cross_partner": ids[j_cross] if j_cross >= 0 else None,
                      "ratio_cross_over_same": (d_cross / d_same if (d_same and d_cross) else None)})
    ratios = [p["ratio_cross_over_same"] for p in pairs if p["ratio_cross_over_same"]]
    out["D_action_matching"] = {
        "pairs": pairs,
        "cross_over_same_distance_median": float(np.median(ratios)) if ratios else None,
        "cross_over_same_distance_mean": float(np.mean(ratios)) if ratios else None,
        "interpretation": ("ratio near 1 means the cross-tilt action sequences are as close as the "
                           "within-tilt ones, i.e. the action stream does NOT trivially reveal the "
                           "tilt; a large ratio means the actions differ strongly between tilts")}

    # ---- is the (small) theta likelihood gain concentrated in action-mismatched episodes?
    H = 15
    z = np.load(common.RES / ("multihorizon_H%d.npz" % H))
    Xtr, Ytr, eptr = z["X_train"], z["Y_train"], z["ep_train"]
    Xte, Yte, epte = z["X_test"], z["Y_test"], z["ep_test"]
    y_mean, y_std = Ytr.mean(0), Ytr.std(0) + 1e-8
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-8
    ens = train_ensemble((Xtr - xm) / xs, (Ytr - y_mean) / y_std, eptr,
                         (Xte - xm) / xs, (Yte - y_mean) / y_std,
                         TrainConfig(epochs=250, n_members=5, seed=0), log=lambda *a: None)
    train_thetas = np.unique(np.round(Xtr[:, THETA], 6), axis=0)
    rng = np.random.default_rng(7)
    per_ep = []
    for e in np.unique(epte):
        m = epte == e
        th = Xte[m][0, THETA]
        cands = [th] + [train_thetas[i] for i in rng.choice(len(train_thetas), 16, replace=False)]
        nlls = []
        for c in cands:
            Zx = ((Xte[m] - xm) / xs).copy()
            Zx[:, THETA] = (np.asarray(c) - xm[THETA]) / xs[THETA]
            p = ens.predict(Zx)
            mu = p["mu"] * y_std + y_mean
            var = p["var_total"] * (y_std ** 2)
            nlls.append(float((0.5 * (np.log(2 * np.pi * var)
                                      + (Yte[m] - mu) ** 2 / np.maximum(var, 1e-12))).mean()))
        per_ep.append({"episode": e, "delta_nll": float(min(nlls[1:]) - nlls[0])})
    dist = {p["test_episode"]: p["nearest_train_cross_class_dist"] for p in pairs}
    joined = [{"episode": r["episode"], "delta_nll": r["delta_nll"],
               "cross_class_action_distance": dist.get(r["episode"])} for r in per_ep]
    vals = [(j["delta_nll"], j["cross_class_action_distance"]) for j in joined
            if j["cross_class_action_distance"] is not None]
    if vals:
        dn = np.array([v[0] for v in vals])
        dd = np.array([v[1] for v in vals])
        med = np.median(dd)
        well = dn[dd <= med]
        poor = dn[dd > med]
        out["D_theta_gain_by_action_match"] = {
            "H": H, "n": int(len(vals)),
            "well_matched_mean_delta_nll": float(well.mean()),
            "poorly_matched_mean_delta_nll": float(poor.mean()),
            "spearman_like_corr": float(np.corrcoef(np.argsort(np.argsort(dd)),
                                                    np.argsort(np.argsort(dn)))[0, 1]),
            "per_episode": joined}
        print("D deltaNLL(H=15) well-matched=%.4f vs poorly-matched=%.4f (rank corr %.2f)"
              % (well.mean(), poor.mean(), out["D_theta_gain_by_action_match"]["spearman_like_corr"]))
    print("D action matching median cross/same distance ratio = %.3f"
          % (out["D_action_matching"]["cross_over_same_distance_median"] or float("nan")))
    (common.RES / "action_leakage.json").write_text(json.dumps(out, indent=1, default=str),
                                                    encoding="utf-8")
    print("WROTE", common.RES / "action_leakage.json")


if __name__ == "__main__":
    main()
