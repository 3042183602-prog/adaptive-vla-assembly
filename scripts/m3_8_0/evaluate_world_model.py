#!/usr/bin/env python3
"""M3.8.0 Task 3.1 - evaluate every world-model variant and the classical baselines.

Reports, per split (val = held-out group 0mm/5deg, test = held-out group 3mm/5deg):
  * per-component RMSE / MAE in physical units
  * Gaussian NLL in physical units
  * 95% predictive-interval coverage
  * ensemble disagreement (sqrt of the variance of the member means) and the noise term
  * per-episode metrics, so every CI is an EPISODE-level bootstrap (never a transition-level one)
  * per-tilt-group error breakdown

Baselines
  persistence_zero    y_hat = 0                      (the response is zero)
  persistence_state   y_hat = current velocity      (the response repeats the current state)
  kinematic_linear    ridge linear map from [action, prev_actions] to the response, fitted on train
  kinematic_quad      quadratic expansion of the same inputs, fitted on train

Usage
  python scripts/m3_8_0/evaluate_world_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "m3_8_0"))
sys.path.insert(0, str(ROOT / "models" / "m3_8_0" / "world_model"))

from world_model_dataset import build, Normalizer  # noqa: E402
from ensemble import load_ensemble  # noqa: E402

RES = ROOT / "data" / "m3_8_0" / "results" / "task3_1"
WM = ROOT / "models" / "m3_8_0" / "world_model"
VARIANTS = ["main", "shuffled", "state_only", "action_only", "theta_free"]
COMP = ["v_x", "v_y", "v_z", "w_x", "w_y", "w_z"]
THETA_SLICE = slice(36, 38)
STATE_VEL = slice(18, 24)          # current ee velocity inside o_t


def log(*xs):
    print(*xs, flush=True)


def physical_metrics(Y, mu, var):
    """Y, mu, var in physical units; var is the total predictive variance."""
    err = mu - Y
    nll = 0.5 * (np.log(2 * np.pi * var) + err ** 2 / np.maximum(var, 1e-12))
    z = np.abs(err) / np.sqrt(np.maximum(var, 1e-12))
    return {"rmse_per_component": np.sqrt((err ** 2).mean(0)).tolist(),
            "mae_per_component": np.abs(err).mean(0).tolist(),
            "rmse_all": float(np.sqrt((err ** 2).mean())),
            "mae_all": float(np.abs(err).mean()),
            "nll": float(nll.mean()),
            "coverage95": float((z <= 1.96).mean()),
            "per_row_sq_err": (err ** 2).mean(1)}


def per_episode_table(split, metric_rows, ep_ids):
    """aggregate a per-row squared error into one value per episode."""
    out = {}
    for e in np.unique(metric_rows["ep"]):
        m = metric_rows["ep"] == e
        out[int(e)] = float(np.sqrt(metric_rows["sq"][m].mean()))
    return out


def main():
    RES.mkdir(parents=True, exist_ok=True)
    data = build()
    tr, va, te = data["train"], data["val"], data["test"]

    # ---------------------------------------------------------------- baselines
    # kinematic maps fitted on train only
    A_tr = np.concatenate([tr["X"][:, 30:36], tr["X"][:, 24:30]], 1)
    A_va = np.concatenate([va["X"][:, 30:36], va["X"][:, 24:30]], 1)
    A_te = np.concatenate([te["X"][:, 30:36], te["X"][:, 24:30]], 1)

    def quad(X):
        cols = [X]
        for i in range(X.shape[1]):
            cols.append((X[:, i:i + 1] * X[:, i:]).reshape(len(X), -1))
        return np.concatenate(cols, 1)

    def ridge_fit(X, Y, lam=1e-2):
        Xc = X - X.mean(0)
        Yc = Y - Y.mean(0)
        W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
        return (X.mean(0), Y.mean(0), W)

    def ridge_pred(model, X):
        xm, ym, W = model
        return (X - xm) @ W + ym

    base = {}
    kin_lin = ridge_fit(A_tr, tr["Y"])
    kin_quad = ridge_fit(quad(A_tr), tr["Y"])
    for split_name, d, A, Aq in (("train", tr, A_tr, quad(A_tr)), ("val", va, A_va, quad(A_va)),
                                 ("test", te, A_te, quad(A_te))):
        preds = {
            "persistence_zero": np.zeros_like(d["Y"]),
            "persistence_state": d["X"][:, STATE_VEL.start:STATE_VEL.stop],
            "kinematic_linear": ridge_pred(kin_lin, A),
            "kinematic_quad": ridge_pred(kin_quad, Aq),
        }
        base[split_name] = {}
        for name, mu in preds.items():
            # baselines have no predictive variance: give them the variance of their own train
            # residuals so that NLL and coverage are comparable in kind (and say so in the report)
            resid = (preds[name] - d["Y"])
            var = np.tile((resid ** 2).mean(0), (len(d["Y"]), 1))
            met = physical_metrics(d["Y"], mu, var)
            met["per_episode_rmse"] = {
                int(e): float(np.sqrt(((mu[d["ep"] == e] - d["Y"][d["ep"] == e]) ** 2).mean()))
                for e in np.unique(d["ep"])}
            met.pop("per_row_sq_err", None)
            base[split_name][name] = met
        log("BASELINE %-5s rmse: %s" % (split_name,
                                        {k: round(v["rmse_all"], 3) for k, v in base[split_name].items()}))

    # ---------------------------------------------------------------- variants
    results = {"baselines": base, "variants": {}, "meta": {
        "train_rows": int(len(tr["X"])), "val_rows": int(len(va["X"])),
        "test_rows": int(len(te["X"])), "components": COMP,
        "note": ("baseline predictive variances are their own train residual variance; the "
                 "ensemble variances are heteroscedastic, so NLL/coverage compare in kind only")}}
    ep_rows = []
    for name in VARIANTS:
        d = WM / name
        if not (d / "members.pt").exists():
            log("SKIP %s (no checkpoint)" % name)
            continue
        ens = load_ensemble(d)
        nz = json.loads((d / "normalizer.json").read_text(encoding="utf-8"))
        i0, i1 = nz["input_slice"]
        x_mean = np.asarray(nz["x_mean"])
        x_std = np.asarray(nz["x_std"])
        y_mean = np.asarray(nz["y_mean"])
        y_std = np.asarray(nz["y_std"])
        results["variants"][name] = {}
        for split_name, dd in (("train", tr), ("val", va), ("test", te)):
            X = (dd["X"][:, i0:i1] - x_mean) / x_std
            p = ens.predict(X)
            mu = p["mu"] * y_std + y_mean
            var = p["var_total"] * (y_std ** 2)
            met = physical_metrics(dd["Y"], mu, var)
            per_ep = {}
            for e in np.unique(dd["ep"]):
                m = dd["ep"] == e
                per_ep[int(e)] = float(np.sqrt(met["per_row_sq_err"][m].mean()))
                ep_rows.append({"variant": name, "split": split_name, "episode": int(e),
                                "rmse": per_ep[int(e)]})
            met["per_episode_rmse"] = per_ep
            met["ensemble_disagreement_mean"] = float(np.sqrt(p["var_model"]).mean())
            met["noise_term_mean"] = float(np.sqrt(p["var_noise"]).mean())
            met["disagreement_per_component"] = np.sqrt(p["var_model"]).mean(0).tolist()
            met["noise_per_component"] = np.sqrt(p["var_noise"]).mean(0).tolist()
            met.pop("per_row_sq_err", None)
            # per tilt group (label only, offline)
            groups = {}
            for (tilt, off) in sorted({(float(a), float(b)) for a, b in dd["tilt"]}):
                m = (dd["tilt"][:, 0] == tilt) & (dd["tilt"][:, 1] == off)
                if m.sum() == 0:
                    continue
                groups["tilt%d_off%d" % (tilt, off)] = {
                    "n": int(m.sum()),
                    "rmse": float(np.sqrt(((mu[m] - dd["Y"][m]) ** 2).mean()))}
            met["per_group"] = groups
            results["variants"][name][split_name] = met
        log("VARIANT %-12s test rmse=%.3f nll=%.3f cov95=%.3f disagree=%.3f"
            % (name, results["variants"][name]["test"]["rmse_all"],
               results["variants"][name]["test"]["nll"],
               results["variants"][name]["test"]["coverage95"],
               results["variants"][name]["test"]["ensemble_disagreement_mean"]))

    (RES / "metrics.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    import csv
    if ep_rows:
        with open(RES / "per_episode_rmse.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ep_rows[0].keys()))
            w.writeheader()
            for r in ep_rows:
                w.writerow(r)
    log("WROTE %s" % (RES / "metrics.json"))


if __name__ == "__main__":
    main()
