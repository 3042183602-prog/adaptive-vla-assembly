#!/usr/bin/env python3
"""M3.12.2 Task 0c - which action channel can carry a probe while the frozen policy is seated?

The probe is added to the policy action and the wrapper then clamps the SUM to [-1, 1]
(rl_games.py:303).  A first M3.12.2 smoke episode showed the policy riding +-1 on action[0] during
the seated phase, so a positive probe excursion was silently deleted and the realised input at the
probe frequency came out at 12.8% of the design - exactly the EMA attenuation of an uncompensated
sine, i.e. the probe was being removed by the clamp rather than by the filter.

This script measures, on the existing 96 formal M3.12.1 episodes (no new simulation), per channel
and per phase:
  * the headroom 1 - |a_ppo| (how large a probe can be added before the clamp bites);
  * the fraction of steps whose |a_ppo| exceeds several thresholds;
  * the high-frequency content of the policy's own action, which is the noise the probe has to beat;
so that the probe channel and amplitude are chosen from data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as FL  # noqa: E402

RAW = ROOT / "data" / "m3_12_1" / "raw"
OUT = ROOT / "data" / "m3_12_2" / "results"
JOINTS = ["action[0]", "action[1]", "action[2]", "action[3]", "action[4]", "action[5]"]
SEATED = (40, 140)
ENTRY = (10, 40)


def band_energy(x, fs=FL.FS):
    x = np.asarray(x, float)
    if len(x) < 16:
        return {}
    from scipy.signal import welch
    f, P = welch(x, fs=fs, nperseg=min(64, len(x)), detrend="constant")
    m = f > 0
    tot = P[m].sum() + 1e-30
    return {"centroid_hz": float((f[m] * (P[m] / tot)).sum()),
            "frac_gt_3hz": float((P[m][f[m] > 3.0] / tot).sum()),
            "frac_gt_1.5hz": float((P[m][f[m] > 1.5] / tot).sum())}


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "formal"
    man = json.loads((RAW / ("manifest_%s.json" % stage)).read_text())
    P_seat, P_entry, ALL = [], [], []
    for pair in man["pairs"]:
        tag = pair["baseline"]["tag"]
        f = RAW / stage / tag / "arrays.npz"
        if not f.is_file():
            continue
        A = np.load(f)
        P = A["ppo_action"].astype(np.float64)
        ALL.append(P)
        P_seat.append(P[SEATED[0]:SEATED[1]])
        P_entry.append(P[ENTRY[0]:ENTRY[1]])
    Ps = np.concatenate(P_seat, 0)
    Pe = np.concatenate(P_entry, 0)
    rep = {"n_episodes": len(P_seat), "seated_steps": list(SEATED), "entry_steps": list(ENTRY),
           "channels": {}}
    for c, name in enumerate(JOINTS):
        x = np.abs(Ps[:, c])
        xe = np.abs(Pe[:, c])
        rep["channels"][name] = {
            "seated_abs_p50": float(np.median(x)), "seated_abs_p95": float(np.percentile(x, 95)),
            "seated_frac_gt_0.9": float(np.mean(x > 0.9)),
            "seated_frac_gt_0.99": float(np.mean(x > 0.99)),
            "seated_frac_gt_0.95": float(np.mean(x > 0.95)),
            "seated_headroom_p50": float(np.median(1.0 - x)),
            "entry_abs_p95": float(np.percentile(xe, 95)),
            "entry_frac_gt_0.9": float(np.mean(xe > 0.9)),
            "clip_bite_frac_amp": {"%.4f" % a: float(np.mean(x > 1.0 - a))
                                   for a in (0.002, 0.004, 0.006, 0.010, 0.020)},
        }
    # high-frequency content of the policy action in the seated phase (the noise floor for a probe)
    sp = {}
    for c, name in enumerate(JOINTS):
        acc = []
        for P in P_seat:
            e = band_energy(P[:, c])
            if e:
                acc.append(e)
        if acc:
            sp[name] = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
    rep["seated_spectra"] = sp
    # same for the tip motion and the wrench, to see what the observables look like with no probe
    tip_speed, wr_hf = [], []
    for pair in man["pairs"]:
        tag = pair["baseline"]["tag"]
        A = np.load(RAW / stage / tag / "arrays.npz")
        priv = A["privileged"].astype(np.float64)
        tip = priv[SEATED[0]:SEATED[1], 14:17]
        v = np.linalg.norm(np.diff(tip, axis=0), axis=1)
        tip_speed.append(v)
        if "action_ema" in A:
            pass
    V = np.concatenate(tip_speed, 0)
    rep["seated_tip_speed_mm"] = {"p50": float(np.median(V) * 1e3),
                                 "p95": float(np.percentile(V, 95) * 1e3),
                                 "max": float(V.max() * 1e3)}
    (OUT / "channel_headroom.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("%-11s %8s %8s %8s %8s %8s | %8s %8s" % ("channel", "med|a|", "p95", ">0.9", ">0.99",
                                                   "clip.006", "entry>0.9", "centroid"))
    for c, name in enumerate(JOINTS):
        d = rep["channels"][name]
        print("%-11s %8.3f %8.3f %8.3f %8.3f %8.3f | %8.3f %8.2f"
              % (name, d["seated_abs_p50"], d["seated_abs_p95"], d["seated_frac_gt_0.9"],
                 d["seated_frac_gt_0.99"], d["clip_bite_frac_amp"]["0.0060"],
                 d["entry_frac_gt_0.9"], sp.get(name, {}).get("centroid_hz", float("nan"))))
    print("seated tip speed mm/step:", rep["seated_tip_speed_mm"])
    print("WROTE", OUT / "channel_headroom.json")


if __name__ == "__main__":
    main()
