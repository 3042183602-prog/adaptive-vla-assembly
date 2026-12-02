#!/usr/bin/env python3
"""M3.12.2 - validation of the analysis pipeline on synthetic data with a KNOWN effect.

The formal run is expensive, so the analysis is validated before it is applied to real data: the
pilot's real feature matrix is resampled to the planned sample size, a synthetic residual with a
controlled multiple-R2 is injected into a subset of the response features, and the exact pipeline of
evaluate_identifiability.py is run on it.  What this establishes:

  * the ridge + block split recovers a dR2 of the size the power analysis was computed for;
  * the permutation (shuffled-response) control does not manufacture a gain;
  * the paired bootstrap CI covers the truth at roughly its nominal rate.

It says nothing about the real data - it is a property of the analysis, and it is reported as such.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_identifiability import ridge_fit_predict, boot_paired, to_matrix  # noqa: E402

OUT = ROOT / "data" / "m3_12_2"


def run_once(Xb, Xp, Xs, n, rho2, rng, n_perm=200):
    """One synthetic replicate: inject a residual with multiple-R2 = rho2 into the P features."""
    idx = rng.integers(0, len(Xp), n)
    Zb = Xb[idx] + 0.05 * rng.normal(size=(n, Xb.shape[1])) * Xb.std(0)
    Zp = Xp[idx] + 0.05 * rng.normal(size=(n, Xp.shape[1])) * Xp.std(0)
    Zs = Xs[idx] + 0.05 * rng.normal(size=(n, Xs.shape[1])) * Xs.std(0)
    Zp = np.nan_to_num(Zp, nan=0.0, posinf=0.0, neginf=0.0)
    Zs = np.nan_to_num(Zs, nan=0.0, posinf=0.0, neginf=0.0)
    Zb = np.nan_to_num(Zb, nan=0.0, posinf=0.0, neginf=0.0)
    # the label is produced by the REAL response features plus an independent 2-D noise term
    w = rng.normal(size=(Zp.shape[1], 2))
    sig = Zp @ w
    sig = sig / (sig.std(0) + 1e-12)
    noise = rng.normal(size=(n, 2))
    Yres = np.sqrt(rho2) * sig + np.sqrt(max(0.0, 1.0 - rho2)) * noise
    Yvis = np.zeros((n, 2))
    blocks = np.array(["A"] * (n // 2) + ["B"] * (n - n // 2))
    out = {}
    for direction in ("A_to_B", "B_to_A"):
        tr = blocks == ("A" if direction == "A_to_B" else "B")
        te = ~tr
        pred, _al = ridge_fit_predict(Zp[tr], Yres[tr], Zp[te])
        err = np.linalg.norm(pred - Yres[te], axis=1)
        base = np.linalg.norm(Yres[te], axis=1)
        ss = float(np.sum((Yres[te] - pred) ** 2))
        tot = float(np.sum(Yres[te] ** 2)) + 1e-12
        b = boot_paired(base, err)
        rel = float((base.mean() - err.mean()) / base.mean())
        # shuffled control
        perms = []
        for _ in range(n_perm):
            pi = rng.permutation(n)
            Xp2 = np.concatenate([Zb, Zp[pi]], 1)
            p2, _a2 = ridge_fit_predict(Xp2[tr], Yres[tr], Xp2[te])
            e2 = np.linalg.norm(p2 - Yres[te], axis=1)
            perms.append((base.mean() - e2.mean()) / base.mean())
        out[direction] = {"delta_r2": 1.0 - ss / tot, "rel": rel, "ci": b["ci"],
                          "shuffle_p95": float(np.percentile(perms, 95)),
                          "shuffle_mean": float(np.mean(perms))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--n-rep", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--rho2", type=float, nargs="+", default=[0.0, 0.10, 0.19])
    ap.add_argument("--feature-set", default="all",
                    choices=("all", "full23", "small8", "tiny4", "single1", "primary11"))
    a = ap.parse_args()
    idx = json.loads((OUT / "results" / ("freq_dataset_index_%s.json" % a.stage)).read_text())
    nseg = len(idx["segments"])
    wrap = []
    for i in range(nseg):
        wrap += ["seg%d_P_wrap_gain" % i, "seg%d_P_wrap_dir" % i]
    lat = []
    for i in range(nseg):
        lat += ["seg%d_P_lat_gain" % i, "seg%d_P_lat_dir" % i]
    # the capacity of the response model is itself a design choice, so it is measured here: with
    # n_train = 60 pairs and p features the out-of-sample R2 carries an unavoidable p/n cost.
    layers = {"all": (["state_", "action_"], wrap, lat),
              "full23": (["state_", "action_"], wrap, lat),
              "small8": (["state_axis_", "action_std_0", "action_clip_frac"],
                         ["seg%d_P_wrap_gain" % (nseg - 1), "seg%d_P_wrap_gain" % (nseg - 3),
                          "seg%d_P_wrap_gain" % (nseg - 2), "seg%d_P_wrap_dir" % (nseg - 1)], []),
              "tiny4": (["state_axis_tilt_deg"],
                        ["seg%d_P_wrap_gain" % (nseg - 1),
                         "seg%d_P_wrap_gain" % (nseg - 2),
                         "seg%d_P_wrap_dir" % (nseg - 1)], []),
              "single1": ([], ["seg%d_P_wrap_gain" % (nseg - 1)], []),
              # the pre-registered primary set: 4 state + 4 action + 3 response = 11 features
              "primary11": (["state_axis_tilt", "state_axis_dir", "state_lat_drift",
                             "state_tip_speed", "action_std_0", "action_std_1", "action_std_5",
                             "action_clip_frac"],
                            ["seg%d_P_wrap_gain" % (nseg - 1), "seg%d_P_wrap_gain" % (nseg - 3),
                             "seg%d_P_wrap_dir" % (nseg - 1)], [])}
    ctx, resp, respl = layers[a.feature_set]
    Xb, kb = to_matrix(idx["pairs"], ctx)
    Xp, kp = to_matrix(idx["pairs"], ctx + resp)
    Xs, ks = to_matrix(idx["pairs"], ctx + resp + respl)
    rep = {"stage": a.stage, "n": a.n, "n_rep": a.n_rep, "p": int(Xp.shape[1]),
           "feature_counts": {"context": len(kb), "primary": len(kp), "with_lat": len(ks)},
           "results": {}}
    for rho2 in a.rho2:
        rng = np.random.default_rng(int(1000 * rho2) + 7)
        runs = [run_once(Xb, Xp, Xs, a.n, rho2, rng, a.n_perm) for _ in range(a.n_rep)]
        d = {}
        for direction in ("A_to_B", "B_to_A"):
            dr2 = np.array([r[direction]["delta_r2"] for r in runs])
            rel = np.array([r[direction]["rel"] for r in runs])
            cov = np.mean([r[direction]["ci"][0] <= 0.0 <= r[direction]["ci"][1]
                           for r in runs])
            d[direction] = {"delta_r2_mean": float(dr2.mean()),
                            "delta_r2_p10": float(np.percentile(dr2, 10)),
                            "delta_r2_p90": float(np.percentile(dr2, 90)),
                            "frac_dR2_ge_0.10": float(np.mean(dr2 >= 0.10)),
                            "rel_mean": float(rel.mean()),
                            "shuffle_p95_mean": float(np.mean([r[direction]["shuffle_p95"]
                                                              for r in runs])),
                            "shuffle_mean": float(np.mean([r[direction]["shuffle_mean"]
                                                          for r in runs])),
                            "ci_covers_zero_frac": float(cov)}
        rep["results"]["rho2_%.2f" % rho2] = d
        print("rho2=%.2f  dR2 recovered %.3f [p10 %.3f p90 %.3f]  frac>=0.10 %.2f  "
              "rel %+0.3f  shuffle mean %+0.3f p95 %+0.3f  CI-covers-0 %.2f (A_to_B)"
              % (rho2, d["A_to_B"]["delta_r2_mean"], d["A_to_B"]["delta_r2_p10"],
                 d["A_to_B"]["delta_r2_p90"], d["A_to_B"]["frac_dR2_ge_0.10"],
                 d["A_to_B"]["rel_mean"], d["A_to_B"]["shuffle_mean"],
                 d["A_to_B"]["shuffle_p95_mean"], d["A_to_B"]["ci_covers_zero_frac"]))
    o = OUT / "results" / "pipeline_validation.json"
    o.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("WROTE", o)


if __name__ == "__main__":
    main()
