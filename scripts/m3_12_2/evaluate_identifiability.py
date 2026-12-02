#!/usr/bin/env python3
"""M3.12.2 Task 3 - does the frequency-resolved probe response identify the environment?

Endpoint (unchanged from M3.12.1 so the two stages are comparable):
    residual = theta_gt - theta_visual_initial        (2-D bore tilt, degrees)
    prediction theta_hat = theta_visual + f(deployable features), scored as 2-D RMSE against theta_gt
so the persistence model reproduces the visual prior exactly and every improvement is an improvement
over vision.

Pre-registered comparison ladder: persist / state / action / state+action / state+action+response.
Pre-registered controls on the response features, all keeping the marginal distribution:
  zero      - the response features set to zero (identical to state+action)
  shift     - the input shifted by a third of a cycle within each segment
  surrogate - the output phase-randomised, preserving its power spectrum
  shuffle   - the 20-value response vector permuted across episodes (200 permutations)
Only if the real response beats all four does it carry information rather than fit the training data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = ROOT / "data" / "m3_12_2"
ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def ridge(Z, Y, al):
    return np.linalg.solve(Z.T @ Z + al * np.eye(Z.shape[1]), Z.T @ Y)


def ridge_fit_predict(Xtr, Ytr, Xte, alphas=ALPHAS):
    """Ridge whose penalty is chosen by generalised cross-validation on the TRAINING block only.

    The earlier implementation chose alpha on the last 20% of the training block.  Validated on
    synthetic data with a known dR2 (data/m3_12_2/results/pipeline_validation.json), that selector
    collapsed to the largest alpha with 60 training pairs and 23 features and destroyed a real
    dR2 = 0.19 down to 0.026, because a 12-pair inner validation set cannot rank 6 penalties whose
    predictions differ by less than their noise.  GCV uses every training pair, has a closed form for
    ridge, and is applied identically to every method and every control, so nothing is favoured.
    """
    mu, sd0 = Xtr.mean(0), Xtr.std(0)
    keep = sd0 > 1e-9                      # decided by the TRAINING block only
    if not keep.any():
        return np.zeros((len(Xte), Ytr.shape[1])), alphas[0]
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = (Xtr - mu) / sd
    n, p = Z.shape
    best_a, best_gcv = alphas[0], float("inf")
    for al in alphas:
        A = Z.T @ Z + al * np.eye(p)
        W = np.linalg.solve(A, Z.T @ Ytr)
        h = np.einsum("ij,jk,ik->i", Z, np.linalg.inv(A), Z)
        resid = Ytr - Z @ W
        denom = max(1e-9, float(n - h.sum())) ** 2
        gcv = float((resid ** 2).sum()) / denom
        if gcv < best_gcv:
            best_gcv, best_a = gcv, al
    A = Z.T @ Z + best_a * np.eye(p)
    W = np.linalg.solve(A, Z.T @ Ytr)
    return ((Xte - mu) / sd) @ W, best_a


def rmse2(p, y):
    return float(np.sqrt(np.mean(np.sum((p - y) ** 2, -1))))


def boot_paired(base, alt, n=5000, seed=0):
    d = np.asarray(alt, float) - np.asarray(base, float)
    d = d[np.isfinite(d)]
    if len(d) < 3:
        return {"mean_delta": float("nan"), "ci": [float("nan")] * 2, "p": float("nan"),
                "n": int(len(d))}
    rng = np.random.default_rng(seed)
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return {"mean_delta": float(d.mean()), "ci": [float(np.percentile(b, 2.5)),
                                                  float(np.percentile(b, 97.5))],
            "p": float((1 + np.sum(b >= 0.0)) / (1 + len(b))), "n": int(len(d))}


def to_matrix(rows, prefixes):
    keys = []
    for r in rows:
        for k in r:
            if any(k.startswith(p) for p in prefixes) and k not in keys:
                keys.append(k)
    keys = sorted(keys)
    X = np.array([[r.get(k, 0.0) for k in keys] for r in rows], float)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    idx = json.loads((OUT / "results" / ("freq_dataset_index_%s.json" % a.stage)).read_text())
    rows = idx["pairs"]
    nseg = len(idx["segments"])
    ok = [r for r in rows if np.isfinite(r.get("theta_visual", [np.nan])).all()]
    rep = {"stage": a.stage, "n_pairs": len(rows), "n_with_visual_prior": len(ok),
           "n_segments": nseg,
           "note": "target is residual = theta_gt - theta_visual_initial; a prediction is ADDED to "
                   "the visual prior before scoring",
           "methods": {}, "primary": {}}
    def wrap(prefix):
        k = []
        for i in range(nseg):
            k += ["seg%d_%s_wrap_gain" % (i, prefix), "seg%d_%s_wrap_dir" % (i, prefix)]
        return k

    def lat(prefix):
        k = []
        for i in range(nseg):
            k += ["seg%d_%s_lat_gain" % (i, prefix), "seg%d_%s_lat_dir" % (i, prefix)]
        return k

    # The response features that enter the PRIMARY model.  Their number is a capacity decision that
    # was measured before any formal result (data/m3_12_2/results/pipeline_validation.json): with 60
    # training pairs the out-of-sample dR2 of a p-feature ridge recovers only a fraction of the truth,
    # 0.14 of a true 0.19 at p=4 but 0.06 at p=23.  The primary model therefore uses the three
    # physically primary quantities and one deployable context feature, and the richer variants are
    # reported as secondary with their measured power.
    PRIMARY_RESP = ["seg%d_P_wrap_gain" % (nseg - 1), "seg%d_P_wrap_gain" % (nseg - 3),
                    "seg%d_P_wrap_dir" % (nseg - 1)]
    PRIMARY_RESP_S = [s.replace("_P_", "_S_") for s in PRIMARY_RESP]
    PRIMARY_RESP_G = [s.replace("_P_", "_G_") for s in PRIMARY_RESP]
    PRIMARY_RESP_D = [s.replace("_P_", "_D_") for s in PRIMARY_RESP]
    CTX_SMALL = ["state_axis_tilt"]
    P, S, G, D = wrap("P"), wrap("S"), wrap("G"), wrap("D")
    groups = {
        "A_persist": [],
        "B_state": ["state_"],
        "C_action": ["action_"],
        "BC_state_action": ["state_", "action_"],
        "BC_probe": CTX_SMALL + PRIMARY_RESP,
        "BC_probe_mid": ["state_", "action_"] + PRIMARY_RESP,
        "BC_probe_full": ["state_", "action_"] + P + lat("P"),
        "BC_probe_diff": CTX_SMALL + PRIMARY_RESP_D,
        "BC_probe_shift": CTX_SMALL + PRIMARY_RESP_S,
        "BC_probe_surrogate": CTX_SMALL + PRIMARY_RESP_G,
    }
    blocks = np.array([r["block"] for r in ok])
    Yvis = np.array([r["theta_visual"] for r in ok], float)
    Ygt = np.array([r["theta_gt"] for r in ok], float)
    Yres = Ygt - Yvis
    if not np.isfinite(Yres).any():
        sys.exit("no theta_gt in the index")
    rep["residual_sd_deg"] = float(np.sqrt(np.nanmean(np.sum(Yres ** 2, 1))))
    rep["visual_prior_error_deg"] = float(np.sqrt(np.nanmean(np.sum(Yres ** 2, 1))))
    for direction in ("A_to_B", "B_to_A"):
        tr_b, te_b = ("A", "B") if direction == "A_to_B" else ("B", "A")
        mtr, mte = blocks == tr_b, blocks == te_b
        if mtr.sum() < 4 or mte.sum() < 4:
            rep["methods"][direction] = {"skipped": "block too small"}
            continue
        d, err_of = {}, {}
        for name, prefixes in groups.items():
            if not prefixes:
                err_of[name] = np.linalg.norm(Yvis[mte] - Ygt[mte], axis=1)
                d[name] = {"features": 0, "rmse2_deg": rmse2(Yvis[mte], Ygt[mte]),
                           "delta_r2": 0.0, "note": "predicted residual identically zero"}
                continue
            X, keys = to_matrix(ok, prefixes)
            pred, alpha = ridge_fit_predict(X[mtr], Yres[mtr], X[mte])
            err_of[name] = np.linalg.norm(Yvis[mte] + pred - Ygt[mte], axis=1)
            ss = float(np.sum((Yres[mte] - pred) ** 2))
            tot = float(np.sum(Yres[mte] ** 2)) + 1e-12
            d[name] = {"features": len(keys), "alpha": alpha,
                       "rmse2_deg": rmse2(Yvis[mte] + pred, Ygt[mte]),
                       "delta_r2": float(1.0 - ss / tot),
                       "pred_sd_deg": float(np.sqrt(np.mean(np.sum(pred ** 2, 1))))}
        base = err_of["A_persist"]
        for name in groups:
            if name not in err_of:
                continue
            b = boot_paired(base, err_of[name])
            rel = (base.mean() - err_of[name].mean()) / base.mean()
            d[name].update({"relative_improvement": float(rel), "bootstrap": b})
            d[name]["pass_delta_r2_10pct"] = bool(d[name]["delta_r2"] >= 0.10)
            d[name]["pass_rel_10pct"] = bool(rel >= 0.10 and b["ci"][1] < 0.0)
        rep["methods"][direction] = d
        print(direction)
        for name in groups:
            if name not in d:
                continue
            e = d[name]
            print("  %-20s feats %3d  dR2 %+6.3f  rmse2 %6.3f  rel %+6.2f%%  CI[%+.3f %+.3f]"
                  % (name, e["features"], e["delta_r2"], e["rmse2_deg"],
                     100 * e["relative_improvement"], e["bootstrap"]["ci"][0],
                     e["bootstrap"]["ci"][1]), flush=True)
        # shuffle control: permute the response-feature rows across episodes
        rng = np.random.default_rng(7)
        Xbc, _ = to_matrix(ok, CTX_SMALL)
        Xp, kp = to_matrix(ok, PRIMARY_RESP)
        perms = []
        for _ in range(a.n_perm):
            pi = rng.permutation(len(ok))
            Xall = np.concatenate([Xbc, Xp[pi]], 1)
            pred, _al = ridge_fit_predict(Xall[mtr], Yres[mtr], Xall[mte])
            err = np.linalg.norm(Yvis[mte] + pred - Ygt[mte], axis=1)
            perms.append((base.mean() - err.mean()) / base.mean())
        perms = np.asarray(perms)
        real = d["BC_probe"]["relative_improvement"]
        rep["methods"][direction]["BC_probe_shuffled"] = {
            "features": int(Xp.shape[1]), "rel_mean": float(perms.mean()),
            "rel_p95": float(np.percentile(perms, 95)), "rel_max": float(perms.max()),
            "perm_p": float((1 + np.sum(perms >= real)) / (1 + len(perms))),
            "real_rel": float(real)}
        print("  %-20s perm mean %+6.2f%% p95 %+6.2f%%  perm_p %.4f"
              % ("BC_probe_shuffled", 100 * perms.mean(), 100 * np.percentile(perms, 95),
                 rep["methods"][direction]["BC_probe_shuffled"]["perm_p"]), flush=True)
        m = rep["methods"][direction]
        rep["primary"][direction] = {
            "delta_r2_probe": m["BC_probe"]["delta_r2"],
            "rel_probe": m["BC_probe"]["relative_improvement"],
            "ci_probe": m["BC_probe"]["bootstrap"]["ci"],
            "beats_persist": bool(m["BC_probe"]["relative_improvement"] > 0
                                  and m["BC_probe"]["bootstrap"]["ci"][1] < 0.0),
            "beats_state_action": bool(m["BC_probe"]["relative_improvement"]
                                       - m["BC_state_action"]["relative_improvement"] > 0.02),
            "beats_shift": bool(m["BC_probe"]["rmse2_deg"] < m["BC_probe_shift"]["rmse2_deg"]),
            "beats_surrogate": bool(m["BC_probe"]["rmse2_deg"]
                                    < m["BC_probe_surrogate"]["rmse2_deg"]),
            "beats_shuffle": bool(m["BC_probe_shuffled"]["perm_p"] < 0.05),
        }
    o = Path(a.out) if a.out else OUT / "results" / ("identifiability_%s.json" % a.stage)
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("visual prior error %.3f deg  (n=%d)" % (rep["visual_prior_error_deg"], len(ok)))
    print(json.dumps(rep["primary"], indent=1))
    print("WROTE", o)


if __name__ == "__main__":
    main()
