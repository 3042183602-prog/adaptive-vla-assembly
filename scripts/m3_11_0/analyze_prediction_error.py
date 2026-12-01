#!/usr/bin/env python3
"""M3.11.0 Task 4 - does the prediction error carry environment information?

The residual of a horizon-H prediction made at step t is only known at step t+H.  What a
belief updater can actually consume at step t is therefore the set of already-resolved
innovations

    r(t, h) = Y_t - Yhat_{t | t-h}        h in {1, 4, 8, 15}

which are exactly the realised multi-step prediction errors whose evaluation time has arrived.
The question this script answers is whether those innovations explain an offline environment
label better than the deployable observation and the action already do.

Offline environment labels (never model inputs):
  theta  the bore tilt (axis_error_x_deg, axis_error_y_deg) of the true hole pose at t
  gain   the episode-level physical response gain, i.e. the least-squares slope of the realised
         outcome change against the commanded change.  This is a contact/compliance property,
         not a geometric one, and no observation exposes it directly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

HORIZONS = (1, 4, 8, 15)
FIVE = ("insertion_depth_mm", "lateral_offset_x_mm", "lateral_offset_y_mm",
        "axis_error_x_deg", "axis_error_y_deg")


def ridge_fit_predict(Xtr, Ytr, Xte, alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Ridge with the penalty chosen on an inner tail split of the training block."""
    n = len(Xtr)
    k = max(1, int(0.2 * n))
    Xa, Ya, Xb, Yb = Xtr[:-k], Ytr[:-k], Xtr[-k:], Ytr[-k:]
    mu, s = Xa.mean(0), Xa.std(0) + 1e-9
    best, best_a = -1e18, alphas[0]
    for al in alphas:
        W = _ridge(Xa, Ya, al, mu, s)
        p = _apply(Xb, mu, s, W)
        sc = -float(((p - Yb) ** 2).mean())
        if sc > best:
            best, best_a = sc, al
    mu2, s2 = Xtr.mean(0), Xtr.std(0) + 1e-9
    W = _ridge(Xtr, Ytr, best_a, mu2, s2)
    return _apply(Xte, mu2, s2, W), best_a


def _ridge(X, Y, al, mu, s):
    Z = (X - mu) / s
    A = Z.T @ Z + al * np.eye(Z.shape[1])
    return np.linalg.solve(A, Z.T @ Y)


def _apply(X, mu, s, W):
    return ((X - mu) / s) @ W


def r2(pred, y):
    ss_res = ((pred - y) ** 2).sum()
    ss_tot = ((y - y.mean(0)) ** 2).sum()
    return float(1.0 - ss_res / max(1e-12, ss_tot))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--results", default=str(ROOT / "data" / "m3_11_0" / "results"))
    ap.add_argument("--model-variant", default="multimodal")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    res = Path(a.results)
    d = dict(np.load(res / ("wm_dataset_%s.npz" % a.stage), allow_pickle=True))
    P = np.load(res / ("wm_predictions_%s.npz" % a.stage), allow_pickle=True)
    ds = np.load(res / ("outcome_dataset_%s.npz" % a.stage), allow_pickle=True)
    ep = d["episode"]
    _epb = dict(zip([int(x) for x in d["episode_index"]], [str(x) for x in d["block"]]))
    blocks = np.array([_epb[int(e)] for e in ep])
    t = d["t"]
    A = d["action"].astype(np.float64)
    obs = d["obs"].astype(np.float64)
    fk = d["fk"].astype(np.float64)
    Yh = d["Yhat"].astype(np.float64)
    theta = np.stack([ds["axis_error_x_deg"], ds["axis_error_y_deg"]], 1).astype(np.float64)
    depth = ds["insertion_depth_mm"].astype(np.float64)
    latx = ds["lateral_offset_x_mm"].astype(np.float64)
    laty = ds["lateral_offset_y_mm"].astype(np.float64)
    ctrl = A[:, 0:3] * 0.02 * 1000.0
    d_depth = np.append(np.diff(depth), 0.0)
    d_latx = np.append(np.diff(latx), 0.0)
    d_laty = np.append(np.diff(laty), 0.0)
    same_ep = np.append(ep[1:] == ep[:-1], False)
    gains = np.zeros((len(ep), 2))
    for e in np.unique(ep):
        m = (ep == e) & same_ep
        if m.sum() < 20:
            continue
        Xg = np.c_[ctrl[m, 2], np.ones(m.sum())]
        sol, *_ = np.linalg.lstsq(Xg, d_depth[m], rcond=None)
        Xg2 = np.c_[ctrl[m, 0], np.ones(m.sum())]
        sol2, *_ = np.linalg.lstsq(Xg2, d_latx[m], rcond=None)
        gains[m, 0] = sol[0]
        gains[m, 1] = sol2[0]
    out = {"stage": a.stage, "model_variant": a.model_variant, "targets": {}}
    for direction, tr_block, te_block in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        # resolved innovations at every step
        innov = []
        ok = np.ones(len(ep), bool)
        for H in HORIZONS:
            mu = P["%s|%s|H%d||mu" % (a.model_variant, direction, H)]
            m = d["mask_H%d" % H]
            # mu[i] predicts Y at absolute step i+H; the residual realised at step t is
            # Y_t - mu[t-H]
            r = np.full((len(ep), 5), np.nan)
            Yt = d["Y_H%d" % H]
            for i in range(len(ep) - H):
                if ep[i] == ep[i + H] and m[i]:
                    r[i + H] = Yt[i + H] - mu[i]
            innov.append(r)
            ok &= np.isfinite(r).all(1)
        R = np.concatenate(innov, 1)
        F_obs = np.c_[obs, fk, Yh]
        F_act = A
        sets = {"obs": F_obs, "action": F_act, "obs_action": np.c_[F_obs, F_act],
                "obs_action_residual": np.c_[F_obs, F_act, R]}
        for tname, Y in (("theta", theta), ("gain", gains)):
            good = ok & np.isfinite(Y).all(1) & np.isfinite(F_obs).all(1)
            lo = (blocks == tr_block) & good
            hi = (blocks == te_block) & good
            if lo.sum() < 200 or hi.sum() < 100:
                continue
            rec = {"n_train": int(lo.sum()), "n_test": int(hi.sum()), "r2_test": {},
                   "r2_train": {}, "alpha": {}}
            for sname, F in sets.items():
                p, al = ridge_fit_predict(F[lo], Y[lo], F[hi])
                rec["r2_test"][sname] = r2(p, Y[hi])
                pt, _ = ridge_fit_predict(F[lo], Y[lo], F[lo])
                rec["r2_train"][sname] = r2(pt, Y[lo])
                rec["alpha"][sname] = float(al)
            rec["delta_r2_residual"] = rec["r2_test"]["obs_action_residual"] - \
                rec["r2_test"]["obs_action"]
            # episode bootstrap of the delta
            rng = np.random.default_rng(7)
            ids = np.unique(ep[hi])
            deltas = []
            Fb = sets["obs_action"]
            Fr = sets["obs_action_residual"]
            for _ in range(a.n_boot):
                pick = rng.choice(ids, len(ids))
                sel = np.concatenate([np.where(hi & (ep == e))[0] for e in pick])
                if len(sel) < 50:
                    continue
                try:
                    p1, _ = ridge_fit_predict(Fb[lo], Y[lo], Fb[sel])
                    p2, _ = ridge_fit_predict(Fr[lo], Y[lo], Fr[sel])
                except np.linalg.LinAlgError:
                    continue
                deltas.append(r2(p2, Y[sel]) - r2(p1, Y[sel]))
            rec["delta_r2_ci"] = ([float(np.percentile(deltas, 2.5)),
                                   float(np.percentile(deltas, 97.5))] if deltas else None)
            rec["pass"] = bool(rec["delta_r2_residual"] >= 0.10 and rec["delta_r2_ci"] and
                               rec["delta_r2_ci"][0] > 0.0)
            out["targets"].setdefault(tname, {})[direction] = rec
            print("%-6s %-7s  r2 obs=%.3f act=%.3f obs+act=%.3f +res=%.3f  dR2=%+.3f  %s"
                  % (tname, direction, rec["r2_test"]["obs"], rec["r2_test"]["action"],
                     rec["r2_test"]["obs_action"], rec["r2_test"]["obs_action_residual"],
                     rec["delta_r2_residual"], "PASS" if rec["pass"] else "fail"))
    verdicts = []
    for tname, per in out["targets"].items():
        dirs = list(per.values())
        verdicts.append(bool(len(dirs) == 2 and all(r["pass"] for r in dirs)))
    out["verdict"] = ("PASS" if verdicts and all(verdicts) else "FAIL")
    (res / "residual_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("RESIDUAL-INFORMATION VERDICT", out["verdict"])
    print("WROTE", res / "residual_analysis.json")


if __name__ == "__main__":
    main()
