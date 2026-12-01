#!/usr/bin/env python3
"""M3.11.1 - figures.  Every panel is drawn from the files the other scripts wrote."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import belief_lib as L

RES = L.RES


def load(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(RES / "results"))
    ap.add_argument("--rec", default=str(RES / "predictions" / "replay_records.npz"))
    ap.add_argument("--pred", default=str(RES / "predictions" / "belief_predictions.npz"))
    ap.add_argument("--outdir", default=str(RES / "plots"))
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    R = Path(a.results)
    B = load(R / "baseline_eval.json")
    S = load(R / "statistics.json")
    C = load(R / "calibration.json")
    Q = load(R / "sequential_replay.json")
    # the replay records carry the calibrated per-step posterior; the prediction archive carries
    # the episode-level labels and the calibration scales
    REC = np.load(a.rec, allow_pickle=True)
    P = np.load(a.pred, allow_pickle=True)

    # ---- 1. primary endpoint with CI
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels, vals, los, his = [], [], [], []
    for direction in ("A_to_B", "B_to_A"):
        for m in ("C_history", "D_innovation", "E_zero_innovation", "G_full_innovation",
                  "F_shuffled_innovation"):
            k = "%s|%s" % (direction, m)
            if k not in B["primary"]:
                continue
            v = B["primary"][k]
            labels.append("%s\n%s" % (direction, m.replace("_", " ")))
            vals.append(100 * v["relative_improvement"])
            # the bootstrap CI is on the delta (deg); convert it to the relative scale
            hi = -100.0 * v["bootstrap"]["ci"][1] / v["observer_mean_deg"]
            lo = -100.0 * v["bootstrap"]["ci"][0] / v["observer_mean_deg"]
            los.append(lo)
            his.append(hi)
    x = np.arange(len(labels))
    ax.bar(x, vals, color=["#4c72b0" if v < 10 else "#55a868" for v in vals])
    lo_e = np.maximum(0.0, np.array(vals) - np.array(los))
    hi_e = np.maximum(0.0, np.array(his) - np.array(vals))
    ax.errorbar(x, vals, yerr=[lo_e, hi_e], fmt="none", ecolor="k", capsize=3, lw=1)
    ax.axhline(10, color="r", ls="--", lw=1, label="pre-registered 10% threshold")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6, rotation=45, ha="right")
    ax.set_ylabel("final 2-D RMSE improvement vs Observer (%)")
    ax.set_title("M3.11.1 primary endpoint (episode-level paired bootstrap, 5000)")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "fig1_primary_endpoint.png", dpi=140); plt.close(fig)

    # ---- 2. error accumulation over the trajectory
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, direction in zip(axes, ("A_to_B", "B_to_A")):
        lens = REC["%s|length" % direction]
        gt = P["%s|theta_gt_seq" % direction]
        for m, col in (("B_observer", "k"), ("D_innovation", "#4c72b0"),
                       ("G_full_innovation", "#55a868"), ("C_history", "#c44e52")):
            key = "%s|%s|mu" % (direction, m)
            if key not in REC.files:
                continue
            mu = REC[key]
            T = int(np.max(lens))
            err = np.full(T, np.nan)
            for t in range(T):
                idx = [i for i in range(len(lens)) if lens[i] > t]
                if not idx:
                    break
                e = [np.linalg.norm(mu[i, t] - gt[i, t]) for i in idx]
                err[t] = np.mean(e)
            ax.plot(err, label=m.replace("_", " "), color=col, lw=1.4)
        ax.set_xlabel("replay step t"); ax.set_ylabel("mean 2-D error (deg)")
        ax.set_title(direction); ax.legend(fontsize=7)
    fig.suptitle("posterior error along the causal replay", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig2_error_accumulation.png", dpi=140); plt.close(fig)

    # ---- 3. calibration
    fig, ax = plt.subplots(figsize=(5, 4))
    names, c90, c50 = [], [], []
    for direction in ("A_to_B", "B_to_A"):
        for m in ("B_observer", "C_history", "D_innovation", "G_full_innovation"):
            if m not in C["methods"][direction]:
                continue
            names.append("%s\n%s" % (direction, m.replace("_", " ")))
            c90.append(C["methods"][direction][m]["cov90"]["joint"])
            c50.append(C["methods"][direction][m]["cov50"]["joint"])
    x = np.arange(len(names))
    ax.bar(x - 0.2, c90, 0.4, label="90% coverage")
    ax.bar(x + 0.2, c50, 0.4, label="50% coverage")
    ax.axhline(0.90, color="r", ls="--", lw=1)
    ax.axhline(0.50, color="b", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=6, rotation=45, ha="right")
    ax.set_ylabel("empirical coverage (final posterior)")
    ax.set_title("credible-interval calibration")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "fig3_calibration.png", dpi=140); plt.close(fig)

    # ---- 4. uncertainty and gate dynamics
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, direction in zip(axes, ("A_to_B", "B_to_A")):
        lens = REC["%s|length" % direction]
        T = int(np.max(lens))
        for m, col in (("D_innovation", "#4c72b0"), ("G_full_innovation", "#55a868")):
            k = "%s|%s|s0" % (direction, m)
            if k not in REC.files:
                continue
            s0 = REC[k]
            sig = np.array([np.mean(s0[i, :min(T, int(lens[i]))]) for i in range(len(lens))])
            ax.plot(sig, label="%s sigma_0" % m.replace("_", " "), color=col, lw=1.3)
        ax.set_xlabel("episode"); ax.set_ylabel("mean posterior sigma (deg)")
        ax.set_title(direction); ax.legend(fontsize=7)
    fig.suptitle("posterior uncertainty per episode", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig4_uncertainty.png", dpi=140); plt.close(fig)

    # ---- 5. per-band error
    fig, ax = plt.subplots(figsize=(7, 3.8))
    direction = "A_to_B"
    lens = P["%s|seqlen" % direction]; gt = P["%s|theta_gt_seq" % direction]
    band = P["%s|band" % direction]
    for m, col in (("B_observer", "k"), ("D_innovation", "#4c72b0"),
                   ("E_zero_innovation", "#c44e52"), ("F_shuffled_innovation", "#8172b2")):
        if m == "B_observer":
            f = P["%s|theta_obs" % direction]
        elif m == "F_shuffled_innovation":
            f = None
        else:
            f = np.stack([P["%s|%s|test_mu" % (direction, m)][i, lens[i] - 1]
                          for i in range(len(lens))])
        if m == "F_shuffled_innovation":
            # the control is stored as per-draw final RMSE, so use the per-episode mean as a proxy
            continue
        ys = []
        for b in range(12):
            idx = [i for i in range(len(lens)) if band[i] == b]
            if not idx:
                ys.append(np.nan); continue
            gt_b = gt[idx, lens[idx] - 1]
            ys.append(np.mean(np.linalg.norm(f[idx] - gt_b, axis=1)))
        ax.plot(range(12), ys, marker="o", ms=3, label=m.replace("_", " "), color=col)
    ax.set_xlabel("tilt band"); ax.set_ylabel("mean final 2-D error (deg)")
    ax.set_title("error by environment band (%s)" % direction)
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "fig5_per_band.png", dpi=140); plt.close(fig)
    print("WROTE 5 figures to", out)


if __name__ == "__main__":
    main()
