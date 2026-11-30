#!/usr/bin/env python3
"""M3.9.0 - analyse the online prediction records (recomputed from the saved arrays).

The first version of online_prediction_test.py stored a degenerate per-candidate NLL (it collapsed
the six response components before storing), so the ranking reported there is meaningless. The saved
arrays still contain the per-candidate predictive mean and variance and the realised response, so
the correct statistics are recomputed here. The collector bug is fixed in the script as well.
"""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "data" / "m3_9_0" / "online"
CAND = (0.0, 3.0, 5.0)


def main():
    eps = []
    for d in sorted(RES.rglob("ep_*")):
        if not (d / "online.npz").exists():
            continue
        z = np.load(d / "online.npz")
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        mu = np.asarray(z["mu_per_candidate"], float)     # (n, 3, 6)
        var = np.asarray(z["var_per_candidate"], float)   # (n, 3, 6)
        y = np.asarray(z["actual_response"], float)       # (n, 6)
        if mu.size == 0 or y.size == 0:
            continue
        n = min(len(mu), len(y))
        nll = 0.5 * (np.log(2 * math.pi * var[:n])
                     + (y[:n][:, None, :] - mu[:n]) ** 2 / np.maximum(var[:n], 1e-12))
        per_cand_nll = nll.mean(axis=(0, 2))              # (3,)
        per_cand_err = np.linalg.norm(mu[:n] - y[:n][:, None, :], axis=2).mean(0)  # (3,)
        theta = np.asarray(z["theta_true"][0], float)
        mag = float(np.linalg.norm(theta))
        truth = int(np.argmin(np.abs(np.asarray(CAND) - mag)))
        rank = int(np.where(np.argsort(per_cand_nll) == truth)[0][0]) + 1
        eps.append({"cell": m["cell"], "ep": m["episode_index"], "n_predictions": int(n),
                    "tilt_true_magnitude_deg": mag, "true_candidate_index": truth,
                    "mean_nll_per_candidate": per_cand_nll.tolist(),
                    "mean_err_norm_per_candidate": per_cand_err.tolist(),
                    "best_candidate_index": int(np.argmin(per_cand_nll)),
                    "rank_of_true_candidate": rank})
    # the true-hypothesis advantage
    dnll = [e["mean_nll_per_candidate"][e["best_candidate_index"]]
            - e["mean_nll_per_candidate"][e["true_candidate_index"]] for e in eps]
    acc = [1.0 if e["rank_of_true_candidate"] == 1 else 0.0 for e in eps]
    out = {"n_episodes": len(eps), "candidates_tilt_deg": list(CAND),
           "ranking_accuracy": float(np.mean(acc)) if eps else None, "chance": 1.0 / 3,
           "delta_nll_mean": float(np.mean(dnll)) if eps else None,
           "episodes": eps,
           "note": ("recomputed from the stored per-candidate mean/variance and the realised "
                    "response; the per-candidate NLL stored by the first version of the collector "
                    "was degenerate and is not used")}
    (RES / "online_analysis.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("episodes=%d  ranking_accuracy=%.3f (chance 0.333)  mean dNLL=%+.4f"
          % (len(eps), out["ranking_accuracy"], out["delta_nll_mean"]))
    for e in eps:
        print("  %-12s ep%d n=%2d truth=%d best=%d rank=%d nll=%s"
              % (e["cell"], e["ep"], e["n_predictions"], e["true_candidate_index"],
                 e["best_candidate_index"], e["rank_of_true_candidate"],
                 np.round(e["mean_nll_per_candidate"], 4)))
    print("WROTE", RES / "online_analysis.json")


if __name__ == "__main__":
    main()
