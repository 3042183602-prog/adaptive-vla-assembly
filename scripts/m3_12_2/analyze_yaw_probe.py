#!/usr/bin/env python3
"""M3.12.2 - pilot-only feasibility test of the yaw channel (action[5]) as an independent probe.

The brief allows evaluating the yaw channel but forbids mixing unverified channels.  Six episodes
were collected with the identical stepped-sine design applied to action[5] instead of action[0].
There is no matched baseline arm, so this can say nothing about a noise floor; it only reports
whether the channel can be driven with the required fidelity and whether the response is coherent
enough to justify a matched-pair experiment later.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="yaw")
    ap.add_argument("--amplitude", type=float, default=0.010)
    a = ap.parse_args()
    mpath = RAW / ("manifest_%s.json" % a.stage)
    if mpath.is_file():
        man = json.loads(mpath.read_text())
        segs = [tuple(s) for s in man["segments"]]
        start = int(man["probe_start"])
        n_ep = len(man["pairs"])
    else:
        # the pilot yaw arm writes no manifest: fall back to the pre-registered design
        segs = [(float(f), int(n)) for f, n in FL.SEGMENTS]
        start = int(FL.PROBE_START)
        n_ep = len(sorted((RAW / a.stage).glob("yaw_p*")))
    rows = []
    for i in range(n_ep):
        d = RAW / a.stage / ("yaw_p%03d" % i)
        if not (d / "arrays.npz").is_file():
            continue
        A = np.load(d / "arrays.npz")
        meta = json.loads((d / "meta.json").read_text())
        a_ema = A["action_ema"].astype(np.float64)
        priv = A["privileged"].astype(np.float64)
        yaw = np.unwrap(np.arctan2(2 * (priv[:, 20] * priv[:, 17] + priv[:, 18] * priv[:, 19]),
                                   1 - 2 * (priv[:, 18] ** 2 + priv[:, 19] ** 2)))
        wr = A["wrench"].astype(np.float64)
        tip = priv[:, 14:17]
        s = 0
        for si, (f, n) in enumerate(segs):
            lo, hi = start + s, start + s + n
            s += n
            u = a_ema[lo:hi, 5]
            U = float(np.abs(FL.harmonic(u, f)))
            ry = FL.response(yaw[lo:hi], u, f)
            rt = FL.response(np.diff(wr[lo:hi, 3]), u, f)
            rp = FL.response(np.diff(tip[lo:hi, 0]), u, f)
            rows.append({"pair": i, "seg": si, "f_hz": float(f), "U": U,
                         "U_over_design": U / a.amplitude,
                         "clip_bite": float(np.mean(np.abs(A["action_cmd"][lo:hi]) > 1.0)),
                         "yaw_coh": ry["coh"], "yaw_gain": ry["gain"],
                         "yaw_cycle_cv": ry["cycle_gain_cv"],
                         "tau_x_coh": rt["coh"], "dx_coh": rp["coh"],
                         "success": bool(meta["success"]),
                         "killed": meta["probe_killed"]})
    agg = {}
    for si, (f, n) in enumerate(segs):
        sub = [r for r in rows if r["seg"] == si]
        if not sub:
            continue
        agg["seg%d" % si] = {
            "f_hz": float(f),
            "U_over_design_median": float(np.median([r["U_over_design"] for r in sub])),
            "clip_bite_median": float(np.median([r["clip_bite"] for r in sub])),
            "yaw_coherence_median": float(np.nanmedian([r["yaw_coh"] for r in sub])),
            "yaw_cycle_cv_median": float(np.nanmedian([r["yaw_cycle_cv"] for r in sub])),
            "tau_x_coherence_median": float(np.nanmedian([r["tau_x_coh"] for r in sub])),
            "dx_coherence_median": float(np.nanmedian([r["dx_coh"] for r in sub]))}
    rep = {"stage": a.stage, "n_episodes": len({r["pair"] for r in rows}),
           "amplitude": a.amplitude, "segments": agg,
           "success": float(np.mean([r["success"] for r in rows])) if rows else None,
           "aborts": int(sum(1 for r in rows if r["killed"])),
           "note": "pilot only, no matched baseline arm: no noise floor and therefore no claim about "
                   "identifiability of the yaw channel"}
    o = OUT / "results" / ("yaw_channel_%s.json" % a.stage)
    o.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("episodes %d  success %.2f  aborts %d" % (rep["n_episodes"], rep["success"] or 0,
                                                    rep["aborts"]))
    for k, v in agg.items():
        print("%s f=%.3f U/design %.2f clip %.3f yaw_coh %.3f yaw_cv %.3f tau_x_coh %.3f "
              "dx_coh %.3f" % (k, v["f_hz"], v["U_over_design_median"], v["clip_bite_median"],
                               v["yaw_coherence_median"], v["yaw_cycle_cv_median"],
                               v["tau_x_coherence_median"], v["dx_coherence_median"]))
    print("WROTE", o)


if __name__ == "__main__":
    main()
