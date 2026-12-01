#!/usr/bin/env python3
"""M3.12.0-F Task 3 - static vs dynamic decomposition and its effect on autocorrelation.

Question 1 of the stage: is the near-unit autocorrelation that M3.11.1 measured produced by a
static offset, or by genuinely slow dynamics?  The answer is measured, not assumed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F

OUT = F.OUT
REPRS = ("raw", "demean", "detrend_linear", "diff1")


def main():
    eps = F.load_episodes()
    chans = [c for c in F.OUTPUT_CHANNELS]
    rep = {"representations": list(REPRS), "max_lag": 20, "per_channel": {},
           "identity_note": (
               "the sample autocorrelation is invariant to adding a constant, so 'raw' and "
               "'demean' have IDENTICAL autocorrelation by construction; demeaning can only "
               "change the PSD at f=0.  Only detrending and differencing can alter the shape. "
               "This is reported as the measured fact rather than as a finding.")}
    for ch in chans:
        rec = {}
        for r in REPRS:
            lags = []
            for e in eps:
                x = F.channel(e, ch)[0]
                y = F.apply_repr(x, r)
                if len(y) <= 20:
                    continue
                lags.append(F.autocorr(y, 20))
            A = np.asarray(lags)
            rec[r] = {"acf_mean": [float(x) for x in np.nanmean(A, 0)],
                      "acf_sd": [float(x) for x in np.nanstd(A, 0)],
                      "lag1_mean": float(np.nanmean(A[:, 1])),
                      "lag4_mean": float(np.nanmean(A[:, 4])),
                      "lag8_mean": float(np.nanmean(A[:, 8])) if A.shape[1] > 8 else None,
                      "lag20_mean": float(np.nanmean(A[:, 20])),
                      "n_episodes": int(A.shape[0])}
        # how much of the episode-to-episode variance of the level is static?
        lv = np.array([np.mean(F.channel(e, ch)[0]) for e in eps])
        rec["between_episode_level_sd"] = float(np.std(lv))
        inside = np.mean([np.std(F.channel(e, ch)[0]) for e in eps])
        rec["within_episode_sd_mean"] = float(inside)
        rec["static_variance_fraction"] = float(np.std(lv) ** 2 /
                                                (np.std(lv) ** 2 + inside ** 2 + 1e-12))
        rep["per_channel"][ch] = rec
        print("%-20s acf1 raw %.3f demean %.3f detrend %.3f diff %.3f | lag4 raw %.3f diff %.3f | "
              "static var frac %.3f"
              % (ch, rec["raw"]["lag1_mean"], rec["demean"]["lag1_mean"],
                 rec["detrend_linear"]["lag1_mean"], rec["diff1"]["lag1_mean"],
                 rec["raw"]["lag4_mean"], rec["diff1"]["lag4_mean"],
                 rec["static_variance_fraction"]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results").mkdir(exist_ok=True)
    (OUT / "results" / "autocorrelation.json").write_text(json.dumps(rep, indent=1),
                                                         encoding="utf-8")
    print("WROTE", OUT / "results" / "autocorrelation.json")


if __name__ == "__main__":
    main()
