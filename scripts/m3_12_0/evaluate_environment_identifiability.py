#!/usr/bin/env python3
"""M3.12.0-F Tasks 6-7 - does the frequency-domain content identify the environment?

Ridge regression only (120 episodes; a large model would be a way of hiding, not finding).  The
primary comparison is pre-registered: static + action versus static + action + frequency.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F

OUT = F.OUT
GROUPS = {"static": r"^(theta_obs_|band$)", "action": r"^(pos_|rot_)", "time": r"^time_",
          "psd": r"^psd_", "cross": r"^cross_"}
METHODS = {
    "A_static": ["static"],
    "B_action": ["action"],
    "C_time": ["time"],
    "D_psd": ["psd"],
    "E_cross": ["cross"],
    "AB": ["static", "action"],
    "ABD": ["static", "action", "psd"],
    "ABE": ["static", "action", "cross"],
    "ABDE": ["static", "action", "psd", "cross"],
    "AB_time": ["static", "action", "time"],
    "F_full": ["static", "action", "time", "psd", "cross"],
}


def select(rows, groups):
    keys = []
    for g in groups:
        pat = GROUPS[g]
        ks = [k for k in rows[0] if re.search(pat, k)]
        # 'band' is the *requested* tilt interval, i.e. a coarse copy of the label.  It must never
        # be an input, or the model would be reading the answer off the experimental design.
        ks = [k for k in ks if k != "band"]
        keys += [k for k in ks if k not in keys]
    return keys


def build(rows, keys):
    X = np.array([[r.get(k, 0.0) for k in keys] for r in rows], float)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def pca_reduce(Xtr, Xte, k):
    mu = Xtr.mean(0)
    U, S, Vt = np.linalg.svd(Xtr - mu, full_matrices=False)
    V = Vt[:k]
    return (Xtr - mu) @ V.T, (Xte - mu) @ V.T


def fit_report(rows, keys, direction, n_boot=5000, seed=0):
    blocks = np.array([r["block"] for r in rows])
    Y = np.array([r["theta_gt"] for r in rows], float)
    tr_b, te_b = ("A", "B") if direction == "A_to_B" else ("B", "A")
    mtr, mte = blocks == tr_b, blocks == te_b
    X, _ = rows_to_X(rows, keys)
    pred, alpha = F.ridge_fit_predict(X[mtr], Y[mtr], X[mte])
    return pred, Y[mte], alpha, mtr, mte


def rows_to_X(rows, keys):
    X = np.array([[r.get(k, 0.0) for k in keys] for r in rows], float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, keys


def metrics(pred, y):
    e = pred - y
    return {"rmse2_deg": float(np.sqrt(np.mean(np.sum(e ** 2, 1)))),
            "mae2_deg": float(np.mean(np.linalg.norm(e, axis=1))),
            "r2_joint": F.r2(pred, y),
            "r2_axis0": float(1 - ((pred[:, 0] - y[:, 0]) ** 2).sum() /
                              max(1e-12, ((y[:, 0] - y[:, 0].mean()) ** 2).sum())),
            "r2_axis1": float(1 - ((pred[:, 1] - y[:, 1]) ** 2).sum() /
                              max(1e-12, ((y[:, 1] - y[:, 1].mean()) ** 2).sum())),
            "direction_err_deg": (float(np.nanmean(F.direction_error_deg(pred, y)))
                                  if np.isfinite(F.direction_error_deg(pred, y)).any() else None)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--pca-k", type=int, default=8)
    ap.add_argument("--out", default=str(OUT / "results" / "identifiability.json"))
    a = ap.parse_args()
    rows = json.loads((OUT / "spectral_features" / "features.json").read_text(encoding="utf-8"))
    blocks = np.array([r["block"] for r in rows])
    Y = np.array([r["theta_gt"] for r in rows], float)
    rep = {"n_episodes": len(rows), "note": "ridge regression, alpha by inner episode-level CV "
                                            "on the training block only",
           "methods": {}}
    preds = {}
    for direction in ("A_to_B", "B_to_A"):
        tr_b, te_b = ("A", "B") if direction == "A_to_B" else ("B", "A")
        mtr, mte = blocks == tr_b, blocks == te_b
        d = {}
        for name, groups in METHODS.items():
            keys = select(rows, groups)
            X, _ = rows_to_X(rows, keys)
            pred, alpha = F.ridge_fit_predict(X[mtr], Y[mtr], X[mte])
            preds["%s|%s" % (direction, name)] = pred
            d[name] = dict(metrics(pred, Y[mte]), n_features=len(keys), alpha=alpha)
        # dimensionality-controlled spectral variants (secondary, clearly labelled)
        kk_static_action = select(rows, ["static", "action"])
        Xs, _ = rows_to_X(rows, kk_static_action)
        Xf, _ = rows_to_X(rows, select(rows, ["time", "psd", "cross"]))
        Xtr_s, Xte_s = pca_reduce(Xf[mtr], Xf[mte], a.pca_k)
        Xa = np.c_[Xs[:, :], np.zeros((len(rows), 0))]
        for nm, cols in (("AB_pca", None), ("F_pca", None)):
            pass
        X_ab = Xs
        X_fp = np.c_[Xs, np.zeros((len(rows), Xf.shape[1]))]
        X_fp[:, Xs.shape[1]:] = Xf
        # reduce only the spectral block
        Xtr_full = np.c_[Xs[mtr], Xf[mtr]]
        Xte_full = np.c_[Xs[mte], Xf[mte]]
        mu = Xf[mtr].mean(0)
        U, S, Vt = np.linalg.svd(Xf[mtr] - mu, full_matrices=False)
        V = Vt[:a.pca_k]
        Xtr_p = np.c_[Xs[mtr], (Xf[mtr] - mu) @ V.T]
        Xte_p = np.c_[Xs[mte], (Xf[mte] - mu) @ V.T]
        pred_p, alpha_p = F.ridge_fit_predict(Xtr_p, Y[mtr], Xte_p)
        preds["%s|AB_pca%d" % (direction, a.pca_k)] = pred_p
        d["AB_pca%d" % a.pca_k] = dict(metrics(pred_p, Y[mte]),
                                       n_features=Xtr_p.shape[1], alpha=alpha_p)
        rep["methods"][direction] = d
        print("%-7s %-16s rmse2 %.3f  r2 joint %+.3f  nfeat %3d"
              % (direction, "AB", d["AB"]["rmse2_deg"], d["AB"]["r2_joint"], d["AB"]["n_features"]),
              flush=True)
        for nm in ("ABD", "ABE", "ABDE", "F_full", "AB_pca%d" % a.pca_k, "C_time"):
            if nm in d:
                print("        %-16s rmse2 %.3f  r2 joint %+.3f  nfeat %3d"
                      % (nm, d[nm]["rmse2_deg"], d[nm]["r2_joint"], d[nm]["n_features"]),
                      flush=True)

    # ---- incremental comparisons with episode bootstrap
    rep["incremental"] = {}
    for direction in ("A_to_B", "B_to_A"):
        blk = "B" if direction == "A_to_B" else "A"
        mte = blocks == blk
        y = Y[mte]
        base = preds["%s|AB" % direction]
        err_base = np.linalg.norm(base - y, axis=1)
        for nm in ("ABD", "ABE", "ABDE", "F_full", "AB_pca%d" % a.pca_k, "AB_time"):
            if "%s|%s" % (direction, nm) not in preds:
                continue
            p = preds["%s|%s" % (direction, nm)]
            err = np.linalg.norm(p - y, axis=1)
            boot = F.boot_paired(err_base, err, n=a.n_boot)
            dr2 = rep["methods"][direction][nm]["r2_joint"] - rep["methods"][direction]["AB"]["r2_joint"]
            rep["incremental"]["%s|%s" % (direction, nm)] = {
                "delta_r2": float(dr2), "rmse_base": float(np.sqrt((err_base ** 2).mean())),
                "rmse_method": float(np.sqrt((err ** 2).mean())),
                "bootstrap": boot,
                "pass": bool(dr2 >= 0.10 and boot["ci"][1] < 0.0)}
    (Path(a.out)).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "results" / "identifiability_preds.npz",
                        **{k.replace("|", "__"): v for k, v in preds.items()})
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("incremental (AB -> AB+frequency):")
    for k, v in rep["incremental"].items():
        print("  %-24s dR2 %+.3f  rmse %.3f -> %.3f  CI[%+.4f %+.4f]  %s"
              % (k, v["delta_r2"], v["rmse_base"], v["rmse_method"],
                 v["bootstrap"]["ci"][0], v["bootstrap"]["ci"][1],
                 "PASS" if v["pass"] else "fail"))
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
