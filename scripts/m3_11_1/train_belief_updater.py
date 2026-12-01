#!/usr/bin/env python3
"""M3.11.1 Task 3/4 - train the Innovation-Gated Recurrent Belief Updater and its controls.

For each block direction:
  1. build the deployable feature streams,
  2. 5-fold stratified cross-validation INSIDE the training block (one episode per tilt band
     held out per fold) -> out-of-fold predictions,
  3. fit the covariance calibration on those OOF predictions only,
  4. refit on the whole training block with the frozen configuration,
  5. predict the held-out TEST block once,
  6. run the 100-draw shuffled-innovation control with identical architecture and budget.
Nothing about the test block is used before step 5.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import belief_lib as L

RES = L.RES
FLOOR_DEG = 0.02


class Ep:
    """Fast per-episode index into the flat step arrays."""

    def __init__(self, D):
        self.D = D
        self.row = {int(e): i for i, e in enumerate(D["episode_index"])}

    def span(self, e):
        i = self.row[int(e)]
        s = int(self.D["offsets"][i])
        return s, int(self.D["length"][i])

    def rows(self, ids):
        out = []
        for e in ids:
            s, T = self.span(e)
            out.append(np.arange(s, s + T))
        return np.concatenate(out) if out else np.zeros(0, int)

    def band(self, e):
        s, _ = self.span(e)
        return int(self.D["band"][s])

    def block(self, e):
        s, _ = self.span(e)
        return str(self.D["block"][s])

    def ids_with_block(self, b):
        return [int(e) for e in self.D["episode_index"] if self.block(e) == b]


def cv_folds(E, ids, n_folds=5, seed=0):
    by_band = {}
    for e in ids:
        by_band.setdefault(E.band(e), []).append(e)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]
    for _b, lst in sorted(by_band.items()):
        lst = [lst[k] for k in rng.permutation(len(lst))]
        for k, e in enumerate(lst):
            folds[k % n_folds].append(e)
    return folds


def calibrate_cov(mu, s0, s1, rho, Y, target=0.90):
    def _b(x):
        x = np.asarray(x, float)
        if x.ndim == 1:
            x = x[:, None]
        return np.broadcast_to(x, Y.shape[:2])
    d = Y - mu
    S = L.cov_mat(_b(s0), _b(s1), _b(rho))
    Si = L.inv2(S)
    quad = np.einsum("...i,...ij,...j->...", d, Si, d)
    # the temperature tau^2 must satisfy P(quad / tau^2 <= chi2_q(level)) = level, i.e. it is the
    # LEVEL QUANTILE of quad divided by the chi-square quantile -- using the median here would
    # shrink a well-calibrated 2-D Gaussian by a factor of 3 and destroy coverage
    chi90 = -2.0 * np.log(1.0 - target)
    chi50 = -2.0 * np.log(0.5)
    s2 = float(np.clip(np.quantile(quad, target) / chi90, 0.02, 400.0))
    return {"cov_scale_s2": s2, "chi2_90": chi90,
            "cov90_joint_before": float(np.mean(quad <= chi90)),
            "cov50_joint_before": float(np.mean(quad <= chi50)),
            "n": int(quad.size), "rule": "level-quantile of the Mahalanobis^2 / chi2_q(level)"}


def apply_cal(p, cal, floor=FLOOR_DEG):
    s = float(np.sqrt(cal["cov_scale_s2"]))
    return {"mu": p["mu"], "s0": np.maximum(p["s0"] * s, floor),
            "s1": np.maximum(p["s1"] * s, floor), "rho": p["rho"], "gate": p["gate"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-shuffle", type=int, default=100)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--cv-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--shuffle-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default=str(RES / "predictions" / "belief_predictions.npz"))
    a = ap.parse_args()
    t0 = time.time()
    D = L.load_belief_dataset(a.stage)
    E = Ep(D)
    print("dataset: %d steps, %d episodes" % (D["n"], len(D["episode_index"])), flush=True)

    feats = {}
    for mode in ("reliable", "full", "zero", "none"):
        feats[mode] = L.feature_block(D, mode)

    store, meta = {}, {"stage": a.stage, "epochs": a.epochs, "hidden": a.hidden,
                       "seeds": a.seeds, "n_shuffle": a.n_shuffle, "floor_deg": FLOOR_DEG,
                       "directions": {}}

    for direction, tr_block, te_block in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
        tr_ids = E.ids_with_block(tr_block)
        te_ids = E.ids_with_block(te_block)
        cmu = D["ctx"][E.rows(tr_ids)].mean(0)
        csd = D["ctx"][E.rows(tr_ids)].std(0) + 1e-6
        print("%s train=%d test=%d" % (direction, len(tr_ids), len(te_ids)), flush=True)

        def run(mode, train_ids, eval_ids, X_override=None, seeds=None):
            X, m = feats[mode]
            if X_override is not None:
                X = X_override
            Xs, Cs, Ms, Ys, OBs = L.build_sequences(D, train_ids, X, m, cmu, csd, a.stride)
            Xe, Ce, Me, Ye, OBe = L.build_sequences(D, eval_ids, X, m, cmu, csd, a.stride)
            ps = []
            for sd in (a.seeds if seeds is None else seeds):
                mdl = L.train_one(Xs, Cs, Ms, Ys, OBs, seed=sd, hidden=a.hidden, epochs=a.epochs)
                ps.append(L.predict(mdl, Xe, Ce, OBe))
            return {"mu": np.mean([p["mu"] for p in ps], 0),
                    "s0": np.mean([p["s0"] for p in ps], 0),
                    "s1": np.mean([p["s1"] for p in ps], 0),
                    "rho": np.mean([p["rho"] for p in ps], 0),
                    "gate": np.mean([p["gate"] for p in ps], 0)}

        rec = {"n_train": len(tr_ids), "n_test": len(te_ids)}
        obs_err = np.stack([D["theta_obs"][E.span(e)[0]] - D["theta_gt"][E.span(e)[0]]
                            for e in tr_ids])
        S0 = np.cov(obs_err.T) + np.eye(2) * FLOOR_DEG ** 2
        rec["observer_sigma0_deg"] = [float(np.sqrt(S0[0, 0])), float(np.sqrt(S0[1, 1]))]
        rec["observer_mean_err_deg"] = float(np.mean(np.linalg.norm(obs_err, axis=1)))
        mu_A = np.mean(np.stack([D["theta_gt_ep"][e] for e in tr_ids]), 0)
        rec["prior_mean"] = mu_A.tolist()

        folds = cv_folds(E, tr_ids)
        for name, mode in (("C_history", "none"), ("D_innovation", "reliable"),
                           ("G_full_innovation", "full")):
            oof = {}
            for fold in folds:
                inner = [e for e in tr_ids if e not in fold]
                p = run(mode, inner, fold, seeds=a.cv_seeds)
                for b, e in enumerate(fold):
                    oof[e] = (p["mu"][b], p["s0"][b], p["s1"][b], p["rho"][b])
            oof_mu = np.stack([oof[e][0] for e in tr_ids])
            oof_y = np.stack([np.repeat(D["theta_gt_ep"][e][None, :],
                                        oof_mu.shape[1], 0) for e in tr_ids])
            cal = calibrate_cov(oof_mu, np.array([oof[e][1] for e in tr_ids]),
                                np.array([oof[e][2] for e in tr_ids]),
                                np.array([oof[e][3] for e in tr_ids]), oof_y)
            p_raw = run(mode, tr_ids, te_ids)
            p_te = apply_cal(p_raw, cal)
            rec[name] = {"calibration": cal,
                         "oof_final_rmse": L.rmse2(oof_mu[:, -1],
                                                   np.stack([D["theta_gt_ep"][e] for e in tr_ids]))}
            store["%s|%s|test_mu" % (direction, name)] = p_te["mu"].astype(np.float32)
            store["%s|%s|test_s0_raw" % (direction, name)] = p_raw["s0"].astype(np.float32)
            store["%s|%s|test_s1_raw" % (direction, name)] = p_raw["s1"].astype(np.float32)
            store["%s|%s|test_rho_raw" % (direction, name)] = p_raw["rho"].astype(np.float32)
            store["%s|%s|test_gate" % (direction, name)] = p_te["gate"].astype(np.float32)
            store["%s|%s|oof_mu" % (direction, name)] = oof_mu.astype(np.float32)
            store["%s|%s|oof_s0" % (direction, name)] = np.array(
                [oof[e][1] for e in tr_ids], np.float32)
            store["%s|%s|oof_s1" % (direction, name)] = np.array(
                [oof[e][2] for e in tr_ids], np.float32)
            store["%s|%s|oof_rho" % (direction, name)] = np.array(
                [oof[e][3] for e in tr_ids], np.float32)
            print("  %-18s s2=%.3f cov90(oof)=%.3f oof_rmse=%.3f  %.0fs"
                  % (name, cal["cov_scale_s2"], cal["cov90_joint_before"],
                     rec[name]["oof_final_rmse"], time.time() - t0), flush=True)

        calD = rec["D_innovation"]["calibration"]
        p_z = run("zero", tr_ids, te_ids)
        p_e = apply_cal(p_z, calD)
        store["%s|E_zero_innovation|test_mu" % direction] = p_e["mu"].astype(np.float32)
        store["%s|E_zero_innovation|test_s0_raw" % direction] = p_z["s0"].astype(np.float32)
        store["%s|E_zero_innovation|test_s1_raw" % direction] = p_z["s1"].astype(np.float32)
        store["%s|E_zero_innovation|test_rho_raw" % direction] = p_z["rho"].astype(np.float32)

        Xr, mr = feats["reliable"]
        rng = np.random.default_rng(20270501)
        finals = []
        for draw in range(a.n_shuffle):
            Xsh = Xr.copy()
            for split in (tr_ids, te_ids):
                perm = [split[k] for k in rng.permutation(len(split))]
                for e, src in zip(split, perm):
                    si, Ti = E.span(e)
                    sj, Tj = E.span(src)
                    dst = np.arange(si, si + Ti)
                    keep = mr[dst]
                    src_rows = sj + (np.arange(Ti) % Tj)
                    Xsh[dst[keep]] = Xr[src_rows[keep]]
                    Xsh[dst[~keep]] = 0.0
            # one seed per draw: the 100 draws already average out the seed noise, and this keeps
            # the control's total compute comparable to the main method's three-seed ensemble
            p = run("reliable", tr_ids, te_ids, X_override=Xsh, seeds=a.shuffle_seeds)
            finals.append([float(np.linalg.norm(p["mu"][b, -1] - D["theta_gt_ep"][e]))
                           for b, e in enumerate(te_ids)])
        finals = np.asarray(finals)
        store["%s|F_shuffled_final_rmse" % direction] = finals
        rec["F_shuffled_innovation"] = {"n_draws": a.n_shuffle,
                                        "per_episode_mean": finals.mean(0).tolist()}
        print("  F_shuffled mean final RMSE %.4f  %.0fs"
              % (float(finals.mean()), time.time() - t0), flush=True)

        lens = np.array([E.span(e)[1] for e in te_ids])
        store["%s|episode" % direction] = np.array(te_ids)
        store["%s|length" % direction] = lens
        store["%s|seqlen" % direction] = np.array(
            [int(D["length"][E.row[e]] - 1) // a.stride + 1 +
             (1 if (int(D["length"][E.row[e]]) - 1) % a.stride else 0) for e in te_ids])
        store["%s|band" % direction] = np.array([E.band(e) for e in te_ids])
        store["%s|theta_gt_seq" % direction] = np.stack(
            [D["theta_gt"][E.span(e)[0]:E.span(e)[0] + E.span(e)[1]] for e in te_ids]).astype(np.float32)
        store["%s|theta_obs" % direction] = np.stack(
            [D["theta_obs"][E.span(e)[0]] for e in te_ids]).astype(np.float32)
        store["%s|S0" % direction] = S0.astype(np.float32)
        store["%s|cal_scale" % direction] = np.array(
            [float(rec[m]["calibration"]["cov_scale_s2"]) for m in
             ("C_history", "D_innovation", "G_full_innovation")], np.float32)
        store["%s|prior_mean" % direction] = mu_A.astype(np.float32)
        store["%s|obs_spread" % direction] = np.array([D["obs_spread"].get(e, np.nan)
                                                       for e in te_ids], np.float32)
        meta["directions"][direction] = rec

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **store)
    (out.parent / "train_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print("WROTE", out, "%.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
