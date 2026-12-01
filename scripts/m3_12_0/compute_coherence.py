#!/usr/bin/env python3
"""M3.12.0-F Task 4.3 - magnitude-squared coherence between action and response.

Every coherence is reported against the measured finite-average null (see signal_quality.json):
with 8 segments two independent signals already show a mean coherence of ~0.125 and a 95th
percentile of ~0.37, so only values well above that mean anything.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F

OUT = F.OUT


def main():
    eps = F.load_episodes()
    q = json.loads((OUT / "signal_quality.json").read_text(encoding="utf-8"))
    null_mean = q["estimator_variance"]["null_coherence_mean"]
    null_p95 = q["estimator_variance"]["null_coherence_p95"]
    rep = {"null_mean": null_mean, "null_p95": null_p95,
           "criterion": "a pair is called coherent in a band only when the episode-mean coherence "
                        "exceeds the null p95 in that band and a paired sign test on "
                        "coherence-minus-null favours the signal",
           "pairs": {}}
    for ci, inn in enumerate(F.INPUT_CHANNELS):
        for ch in F.OUTPUT_CHANNELS:
            rows = []
            for e in eps:
                u = F.apply_repr(e["action_exec"][:, ci], "demean")
                y = F.apply_repr(F.channel(e, ch)[0], "demean")
                f, g2 = F.coherence(u, y)
                if g2 is not None:
                    rows.append(g2)
            if not rows:
                continue
            A = np.asarray(rows)
            feats = F.coherence_features(f, A.mean(0))
            bands = {}
            for k, mk in enumerate(F.band_masks(f)):
                if not mk.any():
                    continue
                v = A[:, mk].mean(1)
                bands[str(k)] = {"mean": float(v.mean()), "sd": float(v.std()),
                                 "frac_above_null_p95": float(np.mean(v > null_p95)),
                                 "exceeds_null": bool(v.mean() > null_p95 and
                                                      np.mean(v > null_p95) > 0.5)}
            rep["pairs"]["%s->%s" % (inn, ch)] = {"f_hz": f.tolist(),
                                                 "mean_curve": A.mean(0).tolist(),
                                                 "sd_curve": A.std(0).tolist(),
                                                 "bands": bands, "features": feats,
                                                 "n": int(len(A))}
    (OUT / "results" / "coherence.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    def _score(item):
        bands = item[1]["bands"]
        return -max((bands[b]["mean"] for b in bands), default=0.0)

    best = sorted(rep["pairs"].items(), key=_score)
    print("null mean %.3f p95 %.3f" % (null_mean, null_p95))
    for k, v in best[:6]:
        bb = max(v["bands"], key=lambda b: v["bands"][b]["mean"])
        print("  %-28s best band %s mean %.3f (null p95 %.3f) exceeds=%s"
              % (k, bb, v["bands"][bb]["mean"], null_p95, v["bands"][bb]["exceeds_null"]))
    print("pairs exceeding null in >=1 band:",
          sum(1 for v in rep["pairs"].values() if any(b["exceeds_null"] for b in v["bands"].values())),
          "/", len(rep["pairs"]))
    print("WROTE", OUT / "results" / "coherence.json")


if __name__ == "__main__":
    main()
