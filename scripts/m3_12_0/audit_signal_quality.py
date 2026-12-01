#!/usr/bin/env python3
"""M3.12.0-F Task 1/Gate 1-2 - signal quality and spectral estimability audit.

Answers, with numbers, whether these signals can support a frequency-domain analysis at all:
effective window length, frequency resolution, per-band excitation, action saturation, phase
segment sizes, and the variance of the spectral estimator.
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
    rep = {"sampling": {"rate_hz": F.FS, "samples_per_episode": int(eps[0]["T"]),
                        "duration_s": float(eps[0]["T"] / F.FS),
                        "nyquist_hz": F.FS / 2, "df_hz": F.FS / F.NPERSEG,
                        "n_segments": 1 + (int(eps[0]["T"]) - F.NPERSEG) // (F.NPERSEG - F.NOVERLAP),
                        "zero_padding": False},
           "phase_segments": {}, "action": {}, "excitation": {}, "estimator_variance": {}}

    # ---- phase segment sizes
    ph = {"approach": [], "align": [], "insert": []}
    for e in eps:
        for p in ph:
            ph[p].append(int(np.sum(e["phase"] == p)))
    for p, v in ph.items():
        rep["phase_segments"][p] = {"mean": float(np.mean(v)), "max": int(np.max(v)),
                                    "min": int(np.min(v)),
                                    "episodes_with_at_least_nperseg":
                                        int(np.sum(np.array(v) >= F.NPERSEG))}

    # ---- action statistics and saturation
    u = np.stack([e["action_exec"] for e in eps])
    rep["action"] = {
        "dims": 6,
        "semantics": "position-target displacement, normalised; 0.02 m/unit and 0.097 rad/unit",
        "std_per_dim": [float(x) for x in u.std(axis=(0, 1))],
        "saturation_frac_per_dim": [float(x) for x in (np.abs(u) > 0.98).mean(axis=(0, 1))],
        "mean_zero_crossing_rate": [float(np.mean([np.mean(np.diff(np.sign(e["action_exec"][:, i])) != 0)
                                                  for e in eps])) for i in range(6)],
        "note": "a saturated dimension is a rail, not an excitation",
    }

    # ---- per-band excitation of the input spectrum, in absolute and relative terms
    band_ex = {k: [] for k in range(len(F.BANDS))}
    band_frac = {k: [] for k in range(len(F.BANDS))}
    for e in eps:
        acc = None
        for i in range(6):
            f, P = F.welch(F.apply_repr(e["action_exec"][:, i], "demean"))
            if f is None:
                continue
            acc = P if acc is None else acc + P
        if acc is None:
            continue
        m = f > 0
        tot = acc[m].sum() + 1e-30
        for k, mk in enumerate(F.band_masks(f[m])):
            band_ex[k].append(float(acc[m][mk].mean()) if mk.any() else 0.0)
            band_frac[k].append(float(acc[m][mk].sum() / tot) if mk.any() else 0.0)
    rep["excitation"] = {
        "input_band_mean_psd": {str(k): float(np.mean(v)) for k, v in band_ex.items()},
        "input_band_energy_fraction": {str(k): float(np.mean(v)) for k, v in band_frac.items()},
        "bands_hz": [list(b) for b in F.BANDS],
        "criterion": "a band is treated as identifiable only if it carries >= 5% of the input "
                     "energy on average and >= 1% in at least 80% of the episodes",
        "band_identifiable": {},
    }
    for k in range(len(F.BANDS)):
        fr = np.asarray(band_frac[k])
        rep["excitation"]["band_identifiable"][str(k)] = bool(
            np.mean(fr) >= 0.05 and np.mean(fr >= 0.01) >= 0.80)

    # ---- estimator variance: coherence of white noise pairs as a null reference
    rng = np.random.default_rng(0)
    null_coh = []
    for _ in range(200):
        x = F.apply_repr(rng.normal(size=149), "demean")
        y = F.apply_repr(rng.normal(size=149), "demean")
        f, g2 = F.coherence(x, y)
        if g2 is not None:
            null_coh.append(g2[f > 0])
    null_coh = np.asarray(null_coh)
    rep["estimator_variance"] = {
        "n_segments_per_estimate": rep["sampling"]["n_segments"],
        "null_coherence_mean": float(null_coh.mean()),
        "null_coherence_p95": float(np.percentile(null_coh, 95)),
        "null_coherence_p99": float(np.percentile(null_coh, 99)),
        "note": "with 8 averages the expected coherence of two independent signals is 1/8 = 0.125; "
                "any reported coherence must be compared against this null, not against zero"}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signal_quality.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("sampling", rep["sampling"])
    print("phase segments", rep["phase_segments"])
    print("action saturation", [round(x, 3) for x in rep["action"]["saturation_frac_per_dim"]])
    print("input band energy fraction", {k: round(v, 4) for k, v in
                                         rep["excitation"]["input_band_energy_fraction"].items()})
    print("band identifiable", rep["excitation"]["band_identifiable"])
    print("null coherence mean %.4f p95 %.4f" % (rep["estimator_variance"]["null_coherence_mean"],
                                                 rep["estimator_variance"]["null_coherence_p95"]))
    print("WROTE", OUT / "signal_quality.json")


if __name__ == "__main__":
    main()
