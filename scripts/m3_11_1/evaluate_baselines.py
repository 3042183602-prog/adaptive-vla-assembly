#!/usr/bin/env python3
"""M3.11.1 Task 6 - evaluate every belief method on the held-out block.

One primary endpoint (final 2-D posterior RMSE vs Observer) with an episode-level paired
bootstrap, plus the probabilistic and directional secondary metrics.  No number here is typed by
hand; everything is recomputed from data/m3_11_1/predictions/belief_predictions.npz.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import belief_lib as L

RES = L.RES
METHODS = ("A_prior", "B_observer", "C_history", "D_innovation", "E_zero_innovation",
           "G_full_innovation")


def final_of(seq, lengths):
    return np.stack([seq[i, int(lengths[i]) - 1] for i in range(len(lengths))])


def direction_error_deg(pred, true):
    """Angular error of the tilt direction (deg) where both vectors are non-degenerate."""
    a = np.arctan2(pred[:, 1], pred[:, 0])
    b = np.arctan2(true[:, 1], true[:, 0])
    d = np.degrees(np.abs(np.arctan2(np.sin(a - b), np.cos(a - b))))
    mag = np.minimum(np.linalg.norm(pred, axis=1), np.linalg.norm(true, axis=1))
    d = np.where(mag > 0.3, d, np.nan)
    return d


def method_metrics(pred_final, theta_gt, S=None):
    out = {"n": int(len(theta_gt))}
    d = pred_final - theta_gt
    out["rmse2_deg"] = float(np.sqrt(np.mean(np.sum(d ** 2, 1))))
    out["mae2_deg"] = float(np.mean(np.linalg.norm(d, axis=1)))
    out["amp_mae_deg"] = float(np.mean(np.abs(np.linalg.norm(pred_final, axis=1)
                                              - np.linalg.norm(theta_gt, axis=1))))
    de = direction_error_deg(pred_final, theta_gt)
    out["direction_err_deg"] = float(np.nanmean(de)) if np.isfinite(de).any() else None
    out["bias_deg"] = np.mean(d, 0).tolist()
    if S is not None:
        S = np.asarray(S, float)
        out["nll"] = float(np.mean(L.gaussian_nll(pred_final, S, theta_gt)))
        cov90 = L.interior_coverage(pred_final, S, theta_gt, 0.90)
        cov50 = L.interior_coverage(pred_final, S, theta_gt, 0.50)
        out["cov90_joint"] = cov90["joint"]
        out["cov90_axis0"] = cov90["axis0"]
        out["cov90_axis1"] = cov90["axis1"]
        out["cov50_joint"] = cov50["joint"]
        out["cov50_axis0"] = cov50["axis0"]
        out["cov50_axis1"] = cov50["axis1"]
        w = []
        for k in range(2):
            w.append(float(np.mean(2.0 * 1.6449 * np.sqrt(S[:, k, k]))))
        out["mean_interval_width_90_deg"] = w
        sign, logdet = np.linalg.slogdet(S)
        out["posterior_entropy"] = float(np.mean(0.5 * logdet + np.log(2 * np.pi * np.e)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(RES / "predictions" / "belief_predictions.npz"))
    ap.add_argument("--out", default=str(RES / "results" / "baseline_eval.json"))
    ap.add_argument("--n-boot", type=int, default=5000)
    a = ap.parse_args()
    P = np.load(a.pred, allow_pickle=True)
    rep = {"methods": {}, "primary": {}}
    for direction in ("A_to_B", "B_to_A"):
        # predictions are produced on the replay grid (stride 2), so the last VALID index of an
        # episode is seqlen-1, not length-1
        lens = P["%s|seqlen" % direction]
        gt = P["%s|theta_gt_seq" % direction]
        gt_final = final_of(gt, lens)
        scale = dict(zip(("C_history", "D_innovation", "G_full_innovation"),
                         P["%s|cal_scale" % direction]))
        obs = P["%s|theta_obs" % direction]
        prior = P["%s|prior_mean" % direction]
        S0 = P["%s|S0" % direction]
        rep["methods"][direction] = {}
        per_ep = {}
        for m in METHODS:
            if m == "A_prior":
                pf = np.repeat(prior[None, :], len(lens), 0)
                rep["methods"][direction][m] = method_metrics(pf, gt_final, np.stack(
                    [S0] * len(lens)))
                per_ep[m] = np.linalg.norm(pf - gt_final, axis=1)
                continue
            if m == "B_observer":
                pf = obs
                rep["methods"][direction][m] = method_metrics(pf, gt_final, np.stack(
                    [S0] * len(lens)))
                per_ep[m] = np.linalg.norm(pf - gt_final, axis=1)
                continue
            mu = P["%s|%s|test_mu" % (direction, m)]
            pf = final_of(mu, lens)
            if m in ("D_innovation", "C_history", "G_full_innovation"):
                fac = float(np.sqrt(scale[m]))
                s0 = P["%s|%s|test_s0_raw" % (direction, m)][:, -1] * fac
                s1 = P["%s|%s|test_s1_raw" % (direction, m)][:, -1] * fac
                rho = P["%s|%s|test_rho_raw" % (direction, m)][:, -1]
                S = L.cov_mat(np.maximum(s0, 0.02), np.maximum(s1, 0.02), rho)
            else:
                S = np.stack([S0] * len(lens))
            rep["methods"][direction][m] = method_metrics(pf, gt_final, S)
            per_ep[m] = np.linalg.norm(pf - gt_final, axis=1)
        # shuffled control: per-draw final RMSE per episode, compared as its mean over draws
        F = P["%s|F_shuffled_final_rmse" % direction]
        rep["methods"][direction]["F_shuffled_innovation"] = {
            "n_draws": int(F.shape[0]),
            "rmse2_deg": float(np.sqrt(np.mean(F ** 2))),
            "per_episode_rmse_mean": float(F.mean()),
        }
        per_ep["F_shuffled_innovation"] = F.mean(0)
        rep.setdefault("per_episode_error_deg", {})[direction] = {
            k: v.tolist() for k, v in per_ep.items()}
        rep.setdefault("episode_ids", {})[direction] = P["%s|episode" % direction].tolist()
        # primary endpoint
        base = per_ep["B_observer"]
        for m in ("C_history", "D_innovation", "E_zero_innovation", "G_full_innovation",
                  "F_shuffled_innovation"):
            boot = L.episode_bootstrap_paired(base, per_ep[m], n=a.n_boot)
            rel = (float(np.mean(base)) - float(np.mean(per_ep[m]))) / float(np.mean(base))
            rep["primary"]["%s|%s" % (direction, m)] = {
                "observer_mean_deg": float(np.mean(base)),
                "method_mean_deg": float(np.mean(per_ep[m])),
                "relative_improvement": rel, "bootstrap": boot,
                "pass_10pct": bool(rel >= 0.10 and boot["ci"][1] < 0.0)}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k, v in rep["primary"].items():
        print("%-38s obs %.4f  method %.4f  rel %+6.2f%%  CI[%+.4f %+.4f]  %s"
              % (k, v["observer_mean_deg"], v["method_mean_deg"], 100 * v["relative_improvement"],
                 v["bootstrap"]["ci"][0], v["bootstrap"]["ci"][1],
                 "PASS" if v["pass_10pct"] else "fail"))
    print("WROTE", out)


if __name__ == "__main__":
    main()
