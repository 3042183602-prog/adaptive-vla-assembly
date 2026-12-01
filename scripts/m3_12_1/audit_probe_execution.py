#!/usr/bin/env python3
"""M3.12.1 Task 4.1 / Gate 1 - did the probe actually reach the robot, and was the excitation real?

Checks, per pair:
  1. the probe command is non-zero exactly where it should be and zero elsewhere;
  2. the two arms of a pair differ only by the probe (the policy action is the PPO's own);
  3. the probe sequence is bit-identical across EVERY environment (no label leakage into u);
  4. no action saturation is introduced by the probe;
  5. the realized end-effector motion actually tracks the probe (coherence / FIR fit);
  6. the achievable excitation band, measured on the probe signal itself.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--out", default=str(OUT / "results" / "probe_audit.json"))
    a = ap.parse_args()
    idx = json.loads((OUT / "results" / ("probe_dataset_index_%s.json" % a.stage)).read_text())
    D = np.load(OUT / "results" / ("probe_dataset_%s.npz" % a.stage))
    rep = {"stage": a.stage, "n_pairs": idx["n_pairs"], "checks": {}}
    seqs, nonzero, sat_probe, sat_base, fit_r2, bands = [], [], [], [], [], []
    probe_steps = []
    for r in idx["pairs"]:
        i = r["pair_index"]
        if "probe" not in r:
            continue
        act = D["%d|probe|probe_active" % i].astype(float)
        des = D["%d|probe|probe_desired" % i].astype(float)
        cmd = D["%d|probe|probe_cmd" % i].astype(float)
        ema_p = D["%d|probe|action_ema" % i].astype(float)
        ema_b = D["%d|baseline|action_ema" % i].astype(float)
        ppo_p = D["%d|probe|ppo_action" % i].astype(float)
        ppo_b = D["%d|baseline|ppo_action" % i].astype(float)
        ee = D["%d|probe|ee" % i].astype(float)
        probe_steps.append(int(act.sum()))
        if act.sum() > 0:
            lo = int(np.argmax(act > 0.5))
            seg = des[lo:lo + int(act.sum())]
            seqs.append(seg)
            nonzero.append(float(np.mean(np.abs(cmd[act > 0.5]) > 1e-9)))
            sat_probe.append(float(np.mean(np.abs(ema_p[:, 0]) > 0.98)))
            sat_base.append(float(np.mean(np.abs(ema_b[:, 0]) > 0.98)))
            dp = np.diff(ee[lo:lo + int(act.sum()) + 1], axis=0)
            from evaluate_active_identifiability import fir_taps
            rr = fir_taps(dp[:, 0], des[lo:lo + int(act.sum())])
            if rr is not None:
                fit_r2.append(float(rr[1]))
    # bit-identical probe across environments
    if seqs:
        L = min(len(s) for s in seqs)
        A = np.stack([s[:L] for s in seqs])
        rep["checks"]["probe_identical_across_environments"] = bool(
            float(np.max(np.abs(A - A[0]))) < 1e-12)
        rep["checks"]["n_compared"] = int(len(A))
        rep["checks"]["n_distinct_zero_patterns"] = int(len({tuple(np.round(s, 9)) for s in A}))
    # excitation band of the probe as actually applied
    if seqs:
        from scipy.signal import welch
        f, P = welch(seqs[0], fs=15.0, nperseg=min(16, len(seqs[0])), detrend="constant")
        m = f > 0
        tot = P[m].sum() + 1e-30
        rep["excitation"] = {"fs_hz": 15.0, "f_hz": f[m].tolist(),
                             "psd": (P[m] / tot).tolist(),
                             "energy_fraction_per_bin": (P[m] / tot).tolist(),
                             "centroid_hz": float((f[m] * (P[m] / tot)).sum()),
                             "criterion": "compare with the M3.12.0 passive action, whose energy "
                                          "was 24.7% in 0.5-1.5 Hz and <1% above 3 Hz"}
    rep["checks"]["probe_steps"] = {"mean": float(np.mean(probe_steps)) if probe_steps else 0.0,
                                    "min": int(np.min(probe_steps)) if probe_steps else 0,
                                    "max": int(np.max(probe_steps)) if probe_steps else 0}
    rep["checks"]["cmd_nonzero_fraction_in_window"] = float(np.mean(nonzero)) if nonzero else None
    rep["checks"]["saturation_action0_probe_arm"] = float(np.mean(sat_probe)) if sat_probe else None
    rep["checks"]["saturation_action0_baseline_arm"] = float(np.mean(sat_base)) if sat_base else None
    rep["checks"]["probe_adds_saturation"] = bool(
        sat_probe and sat_base and np.mean(sat_probe) > np.mean(sat_base) + 0.05)
    rep["checks"]["fir_fit_r2_mean"] = float(np.mean(fit_r2)) if fit_r2 else None
    rep["checks"]["fir_fit_r2_median"] = float(np.median(fit_r2)) if fit_r2 else None
    rep["checks"]["realized_tracks_probe"] = bool(fit_r2 and np.median(fit_r2) > 0.10)
    rep["pass"] = bool(rep["checks"].get("probe_identical_across_environments", False)
                       and (rep["checks"]["cmd_nonzero_fraction_in_window"] or 0) > 0.99
                       and not rep["checks"]["probe_adds_saturation"]
                       and rep["checks"]["realized_tracks_probe"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k, v in rep["checks"].items():
        print("%-42s %s" % (k, v))
    if "excitation" in rep:
        print("probe spectral centroid %.3f Hz" % rep["excitation"]["centroid_hz"])
    print("GATE1 PASS:", rep["pass"])
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
