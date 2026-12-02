#!/usr/bin/env python3
"""M3.12.2 - Gate 1 audit: was the probe actually executed, and was the input identical everywhere?

Reads the raw arrays of the probe and baseline arms and reports, without any model:
  * the design amplitude and the realised applied residual per segment, so the input that reached
    the controller is compared with the design and with the EMA attenuation that an uncompensated
    probe would have suffered;
  * the fraction of steps whose action was clamped by the RlGames wrapper (the only way the probe
    can be silently deleted);
  * whether the designed probe sequence is bit-identical across all probe episodes (it must be: it
    is a function of the control-step index only);
  * aborts, success, and the paired success difference (McNemar exact test).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as FL  # noqa: E402

OUT = ROOT / "data" / "m3_12_2"
RAW = OUT / "raw"


def mcnemar_exact(b, c):
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return float(min(1.0, sum(comb(n, i) for i in range(k + 1)) / 2.0 ** (n - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    a = ap.parse_args()
    man = json.loads((RAW / ("manifest_%s.json" % a.stage)).read_text())
    segs = [tuple(s) for s in man["segments"]]
    start = int(man["probe_start"])
    ch = int(man["probe_channel"])
    amp = float(man["probe_amplitude"])
    seqs, bite, act_frac = [], [], []
    idmax, idstep0, idstep9 = [], [], []
    succ_b, succ_p = [], []
    per_seg = {i: [] for i in range(len(segs))}
    aborts = 0
    for pair in man["pairs"]:
        Ap = np.load(RAW / a.stage / pair["probe"]["tag"] / "arrays.npz")
        Ab = np.load(RAW / a.stage / pair["baseline"]["tag"] / "arrays.npz")
        mp = json.loads((RAW / a.stage / pair["probe"]["tag"] / "meta.json").read_text())
        if mp.get("probe_killed"):
            aborts += 1
        seqs.append(Ap["probe_desired"].astype(np.float64))
        act = Ap["probe_active"].astype(np.float64)
        act_frac.append(float(np.mean(act[start:start + 120] > 0.5)))
        cmd = Ap["action_cmd"][:, ch].astype(np.float64)
        bite.append(float(np.mean(np.abs(cmd[start:start + 120]) > 1.0)))
        succ_b.append(bool(pair["baseline"]["success"]))
        succ_p.append(bool(pair["probe"]["success"]))
        # the realised input is read from the probe arm itself: the harmonic of the POST-EMA applied
        # action at that segment's frequency, i.e. what actually reached the controller.  The
        # baseline arm supplies the same quantity with no probe, i.e. the policy's own content at
        # that frequency.
        up = Ap["action_ema"][:, ch].astype(np.float64)
        ub = Ab["action_ema"][:, ch].astype(np.float64)
        s = 0
        for i, (f, n) in enumerate(segs):
            sl = slice(start + s, start + s + n)
            per_seg[i].append((float(np.abs(FL.harmonic(up[sl], f))),
                               float(np.abs(FL.harmonic(ub[sl], f)))))
            s += n
        idmax.append(float(np.max(np.abs(Ap["privileged"][:start, 14:17].astype(np.float64)
                                       - Ab["privileged"][:start, 14:17].astype(np.float64)))))
        idstep0.append(float(np.max(np.abs(Ap["privileged"][0, 14:17].astype(np.float64)
                                           - Ab["privileged"][0, 14:17].astype(np.float64)))))
        idstep9.append(float(np.max(np.abs(Ap["privileged"][9, 14:17].astype(np.float64)
                                           - Ab["privileged"][9, 14:17].astype(np.float64)))))
    L = min(len(s) for s in seqs)
    S = np.stack([s[:L] for s in seqs])
    identical = bool(float(np.max(np.abs(S - S[0]))) < 1e-12)
    b = sum(1 for x, y in zip(succ_b, succ_p) if x and not y)
    c = sum(1 for x, y in zip(succ_b, succ_p) if y and not x)
    rep = {"stage": a.stage, "design_amplitude": amp, "probe_start": start,
           "probe_channel": ch, "n_pairs": len(man["pairs"]),
           "identical_across_environments": identical,
           "n_distinct_probe_patterns": int(len({tuple(np.round(s, 9)) for s in seqs})),
           "clamp_bite_frac": float(np.mean(bite)),
           "clamp_bite_frac_max": float(np.max(bite)),
           "probe_active_frac_min": float(np.min(act_frac)),
           "n_aborts": int(aborts),
           "success_baseline": float(np.mean(succ_b)), "success_probe": float(np.mean(succ_p)),
           "success_discordant_pairs": int(b + c),
           "mcnemar_p": mcnemar_exact(b, c),
           "realised_residual_per_segment": {}}
    rep["pair_identity"] = {
        "step0_max_diff_m": float(np.max(idstep0)) if idstep0 else float("nan"),
        "step0_exact_pairs": int(sum(1 for v in idstep0 if v == 0.0)),
        "step9_max_diff_m": float(np.max(idstep9)) if idstep9 else float("nan"),
        "pre_probe_median_max_diff_m": float(np.median(idmax)) if idmax else float("nan"),
        "pre_probe_max_diff_m": float(np.max(idmax)) if idmax else float("nan"),
        "note": "the pair seeds make the reset deterministic: half of the pilot pairs are bit "
                "identical for all pre-probe steps, the rest diverge only through the contact "
                "solver's own sensitivity"}
    for i, (f, n) in enumerate(segs):
        vals = per_seg[i]
        vp = float(np.median([v[0] for v in vals])) if vals else float("nan")
        vb = float(np.median([v[1] for v in vals])) if vals else float("nan")
        rep["realised_residual_per_segment"]["seg%d" % i] = {
            "f_hz": float(f),
            "median_abs": vp,
            "median_abs_no_probe": vb,
            "design_amplitude": amp,
            "ratio_to_design": float(vp / amp) if (vals and amp > 0) else float("nan"),
            "input_snr_vs_policy": float(vp / (vb + 1e-30)) if vals else float("nan"),
            "ema_uncompensated_ratio": float(abs(0.2 / (1 - 0.8 * np.exp(
                -1j * 2 * np.pi * f / FL.FS))))}
    o = OUT / "results" / ("probe_execution_%s.json" % a.stage)
    o.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("identical across envs %s (%d distinct patterns)  clamp bite %.3f (max %.3f)  "
          "active_frac_min %.3f  aborts %d"
          % (identical, rep["n_distinct_probe_patterns"], rep["clamp_bite_frac"],
             rep["clamp_bite_frac_max"], rep["probe_active_frac_min"], aborts))
    print("pair identity: step0 max %.2e m (exact pairs %d/%d)  step9 max %.2e m  "
          "pre-probe median %.2e m max %.2e m"
          % (rep["pair_identity"]["step0_max_diff_m"], rep["pair_identity"]["step0_exact_pairs"],
             len(idstep0), rep["pair_identity"]["step9_max_diff_m"],
             rep["pair_identity"]["pre_probe_median_max_diff_m"],
             rep["pair_identity"]["pre_probe_max_diff_m"]))
    print("success baseline %.3f probe %.3f  discordant %d  McNemar p %.3f"
          % (rep["success_baseline"], rep["success_probe"], b + c, rep["mcnemar_p"]))
    for k, v in rep["realised_residual_per_segment"].items():
        print("  %s f=%.3f realised |U| %.5f (%.2f x design, uncompensated %.2f x)  "
              "policy-only |U| %.5f  input SNR %.2f"
              % (k, v["f_hz"], v["median_abs"], v["ratio_to_design"],
                 v["ema_uncompensated_ratio"], v["median_abs_no_probe"],
                 v["input_snr_vs_policy"]))
    print("WROTE", o)


if __name__ == "__main__":
    main()
