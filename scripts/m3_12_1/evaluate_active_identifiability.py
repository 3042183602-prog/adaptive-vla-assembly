#!/usr/bin/env python3
"""M3.12.1 Tasks 4-5 - physical response to the probe, and whether it identifies the environment.

Two questions, in order:
  (i)  does the probe produce a real, repeatable physical response that depends on the environment?
  (ii) does that response predict the RESIDUAL of the deployable visual prior, i.e. add
       environment information that vision did not already provide?

The response is measured as a short FIR from the desired applied probe signal to the realized
end-effector displacement (both deployable: the probe is what the robot commanded, the displacement
is forward kinematics of the measured joint state).  Controls break the temporal correspondence
without changing the marginal distribution of the probe.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_lib as PL  # noqa: E402

OUT = ROOT / "data" / "m3_12_1"
MAXLAG = 6


def fir_taps(dp, p, maxlag=MAXLAG):
    """Least-squares FIR taps from the probe p to the per-step displacement dp, plus fit quality."""
    n = len(p) - maxlag
    if n < 8:
        return None
    X = np.stack([p[maxlag - k - 1: len(p) - 1 - k][:n] for k in range(maxlag)], 1)
    Y = dp[maxlag:maxlag + n]
    XtX = X.T @ X + 1e-9 * np.eye(maxlag)
    W = np.linalg.solve(XtX, X.T @ Y)
    pred = X @ W
    ss = float(((Y - pred) ** 2).sum())
    tot = float(((Y - Y.mean(0)) ** 2).sum()) + 1e-12
    return W, 1.0 - ss / tot


def response_features(ee, p_des, active, maxlag=MAXLAG, shift=0, alt_seed=None):
    """FIR response features of the realized tip motion to the probe signal."""
    idx = np.where(active > 0.5)[0]
    if len(idx) < maxlag + 10:
        return {}
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    dp = np.diff(ee[lo:hi + 1], axis=0)                 # per-step realized displacement (mm)
    p = p_des[lo:hi].copy()
    if alt_seed is not None:
        seq = PL.prbs(6, alt_seed)
        p = np.asarray([p[0] * seq[k % len(seq)] if p_des[lo] != 0 else 0.0
                        for k in range(len(p))])
        m = np.max(np.abs(p)) + 1e-12
        p = p / m * np.max(np.abs(p_des[lo:hi]))
    elif shift:
        p = np.roll(p, int(shift))
    out = {}
    for a_i, ax in enumerate(("x", "y", "z")):
        r = fir_taps(dp[:, a_i], p, maxlag)
        if r is None:
            continue
        W, r2 = r
        out["gain_%s" % ax] = float(W.sum())
        out["lat_%s" % ax] = int(np.argmax(np.abs(W)))
        out["r2_%s" % ax] = float(r2)
        out["absgain_%s" % ax] = float(np.abs(W.sum()))
        for k in range(maxlag):
            out["tap_%s_%d" % (ax, k)] = float(W[k])
    return out


def ridge_fit_predict(Xtr, Ytr, Xte, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)):
    n = len(Xtr)
    k = max(1, int(0.2 * n))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    best, best_a = -1e18, alphas[0]
    for al in alphas:
        W = _ridge((Xtr[:-k] - mu) / sd, Ytr[:-k], al)
        p = ((Xtr[-k:] - mu) / sd) @ W
        sc = -float(((p - Ytr[-k:]) ** 2).mean())
        if sc > best:
            best, best_a = sc, al
    mu2, sd2 = Xtr.mean(0), Xtr.std(0) + 1e-9
    W = _ridge((Xtr - mu2) / sd2, Ytr, best_a)
    return ((Xte - mu2) / sd2) @ W, best_a


def _ridge(Z, Y, al):
    return np.linalg.solve(Z.T @ Z + al * np.eye(Z.shape[1]), Z.T @ Y)


def rmse2(p, y):
    return float(np.sqrt(np.mean(np.sum((p - y) ** 2, -1))))


def boot_paired(base, alt, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(alt, float) - np.asarray(base, float)
    d = d[np.isfinite(d)]
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return {"mean_delta": float(d.mean()),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p": float((1 + np.sum(boots >= 0.0)) / (1 + len(boots)))}


def to_matrix(rows, prefix_keys):
    keys = []
    for r in rows:
        for k in r:
            # prefix match, not exact membership: the groups are prefixes like "state_"/"resp_"
            if any(k.startswith(p) for p in prefix_keys) and k not in keys:
                keys.append(k)
    keys = sorted(keys)
    X = np.array([[r.get(k, 0.0) for k in keys] for r in rows], float)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--n-shift", type=int, default=20)
    ap.add_argument("--out", default=str(OUT / "results" / "identifiability.json"))
    a = ap.parse_args()
    idx = json.loads((OUT / "results" / ("probe_dataset_index_%s.json" % a.stage)).read_text())
    D = np.load(OUT / "results" / ("probe_dataset_%s.npz" % a.stage))
    pairs = idx["pairs"]
    rows = []
    for r in pairs:
        i = r["pair_index"]
        for member in ("baseline", "probe"):
            if member not in r:
                continue
        st = {}
        ee_p = D["%d|probe|ee" % i].astype(np.float64)
        p_des = D["%d|probe|probe_desired" % i].astype(np.float64)
        act = D["%d|probe|probe_active" % i].astype(np.float64)
        a_ema = D["%d|probe|action_ema" % i].astype(np.float64)
        gt = D["%d|probe|theta_gt" % i].astype(np.float64)
        vis = np.asarray(r["probe"].get("theta_visual", [np.nan, np.nan]), float)
        rec = {"pair_index": i, "block": r["block"], "band": r["band"],
               "theta_gt": gt.tolist(), "theta_visual": vis.tolist(),
               "residual": (gt - vis).tolist(),
               "probe_start": r["probe"].get("probe_start", -1),
               "depth_at_probe": float(D["%d|probe|depth" % i].max()),
               "success_baseline": bool(r["baseline"]["success"]),
               "success_probe": bool(r["probe"]["success"])}
        rec.update({"resp_" + k: v for k, v in
                    response_features(ee_p, p_des, act).items()})
        rec.update({"tshift_" + k: v for k, v in
                    response_features(ee_p, p_des, act, shift=5).items()})
        rec.update({"shuf_" + k: v for k, v in
                    response_features(ee_p, p_des, act, alt_seed=1234).items()})
        # state / action context, deployable, taken for the whole probe episode
        pre = max(0, int(r["probe"].get("probe_start", 0) or 0))
        rec["state_ee_std"] = float(np.std(np.diff(ee_p[:pre + 1], axis=0))) if pre > 2 else 0.0
        rec["action_std_x"] = float(np.std(a_ema[:, 0]))
        rec["action_std_z"] = float(np.std(a_ema[:, 2]))
        rec["action_sat_x"] = float(np.mean(np.abs(a_ema[:, 0]) > 0.98))
        rec["probe_len"] = int(act.sum())
        rows.append(rec)
    ok = [r for r in rows if np.isfinite(r["residual"]).all()]
    rep = {"stage": a.stage, "n_pairs": len(rows), "n_with_visual_prior": len(ok),
           "note": "target is residual = theta_gt - theta_visual_initial; prediction is ADDED to "
                   "the visual prior before scoring, so the persistence model reproduces the "
                   "visual prior exactly",
           "methods": {}, "primary": {}}
    groups = {
        "A_persist": [],
        "B_state": ["state_"],
        "C_action": ["action_"],
        "BC_state_action": ["state_", "action_"],
        "BC_probe": ["state_", "action_", "resp_"],
        "BC_timeshift": ["state_", "action_", "tshift_"],
        "BC_shuffled": ["state_", "action_", "shuf_"],
    }
    blocks = np.array([r["block"] for r in ok])
    Yvis = np.array([r["theta_visual"] for r in ok], float)
    Ygt = np.array([r["theta_gt"] for r in ok], float)
    Yres = Ygt - Yvis
    for direction in ("A_to_B", "B_to_A"):
        tr_b, te_b = ("A", "B") if direction == "A_to_B" else ("B", "A")
        mtr, mte = blocks == tr_b, blocks == te_b
        d = {}
        err_of = {}
        for name, prefixes in groups.items():
            if not prefixes:
                pred_res = np.zeros_like(Yres[mte])
                d[name] = {"features": 0, "rmse2_deg": rmse2(Yvis[mte], Ygt[mte]),
                           "note": "predicted residual identically zero"}
                err_of[name] = np.linalg.norm(Yvis[mte] - Ygt[mte], axis=1)
                continue
            X, keys = to_matrix(ok, prefixes)
            pred, alpha = ridge_fit_predict(X[mtr], Yres[mtr], X[mte])
            est = Yvis[mte] + pred
            err_of[name] = np.linalg.norm(est - Ygt[mte], axis=1)
            d[name] = {"features": len(keys), "alpha": alpha,
                       "rmse2_deg": rmse2(est, Ygt[mte]),
                       "residual_r2": float(1 - ((pred - Yres[mte]) ** 2).sum() /
                                            max(1e-12, ((Yres[mte] - Yres[mtr].mean(0)) ** 2).sum()))}
        base = err_of["A_persist"]
        for name in groups:
            b = boot_paired(base, err_of[name])
            rel = (base.mean() - err_of[name].mean()) / base.mean()
            d[name].update({"relative_improvement": float(rel), "bootstrap": b,
                            "pass_10pct": bool(rel >= 0.10 and b["ci"][1] < 0.0)})
        rep["methods"][direction] = d
        print(direction)
        for name in groups:
            print("  %-16s rmse2 %.3f  rel %+6.2f%%  feats %3d  CI[%+.4f %+.4f]"
                  % (name, d[name]["rmse2_deg"], 100 * d[name]["relative_improvement"],
                     d[name]["features"], d[name]["bootstrap"]["ci"][0],
                     d[name]["bootstrap"]["ci"][1]), flush=True)
    # causality: probe response must beat the two negatives
    for direction in ("A_to_B", "B_to_A"):
        d = rep["methods"][direction]
        for ctrl in ("BC_timeshift", "BC_shuffled"):
            b = boot_paired([d["BC_probe"]["rmse2_deg"]] * 1, [d[ctrl]["rmse2_deg"]] * 1, n=10)
            rep["primary"]["%s|probe_vs_%s" % (direction, ctrl)] = {
                "rmse_probe": d["BC_probe"]["rmse2_deg"], "rmse_control": d[ctrl]["rmse2_deg"],
                "probe_better": bool(d["BC_probe"]["rmse2_deg"] < d[ctrl]["rmse2_deg"])}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
