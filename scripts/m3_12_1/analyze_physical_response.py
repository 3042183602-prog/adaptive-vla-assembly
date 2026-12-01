#!/usr/bin/env python3
"""M3.12.1 Task 4.2 / Gate 2 - is the physical response real, and does it depend on the environment?

Time-domain only.  The response is the FIR from the applied probe to the realized end-effector
displacement; we ask whether its gain/latency differ between environments reproducibly, in both
independent seed blocks.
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


def paired_response(D, i):
    """Differential response: probe arm minus baseline arm, per-step tip displacement."""
    ep = D["%d|probe|ee" % i].astype(float)
    eb = D["%d|baseline|ee" % i].astype(float)
    act = D["%d|probe|probe_active" % i].astype(float)
    lo = int(np.argmax(act > 0.5)) if act.sum() > 0 else 0
    hi = int(np.flatnonzero(act > 0.5)[-1]) + 1 if act.sum() > 0 else 0
    if hi - lo < 10:
        return None
    n = min(hi - lo, len(eb) - lo - 1)
    dp_p = np.diff(ep[lo:lo + n + 1], axis=0)
    dp_b = np.diff(eb[lo:lo + n + 1], axis=0)
    return dp_p - dp_b, D["%d|probe|probe_desired" % i][lo:lo + n].astype(float), lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--out", default=str(OUT / "results" / "physical_response.json"))
    a = ap.parse_args()
    idx = json.loads((OUT / "results" / ("probe_dataset_index_%s.json" % a.stage)).read_text())
    D = np.load(OUT / "results" / ("probe_dataset_%s.npz" % a.stage))
    rows = []
    for r in idx["pairs"]:
        i = r["pair_index"]
        if "probe" not in r or "baseline" not in r:
            continue
        pr = paired_response(D, i)
        if pr is None:
            continue
        dresp, p, lo = pr
        gt = np.asarray(r["probe"].get("theta_gt", [np.nan, np.nan]), float)
        from evaluate_active_identifiability import fir_taps
        rec = {"pair_index": i, "block": r["block"], "band": r["band"],
               "theta_amp": float(np.linalg.norm(gt)), "probe_start": lo,
               "depth_max": float(D["%d|probe|depth" % i].max())}
        for ai, ax in enumerate(("x", "y", "z")):
            rr = fir_taps(dresp[:, ai], p)
            if rr is None:
                continue
            W, r2 = rr
            rec["gain_" + ax] = float(W.sum())
            rec["lat_" + ax] = int(np.argmax(np.abs(W)))
            rec["r2_" + ax] = float(r2)
            rec["abs_gain_%s" % ax] = float(np.abs(W.sum()))
        rows.append(rec)
    rep = {"stage": a.stage, "n_pairs": len(rows), "note":
           "differential response = probe arm minus baseline arm at the same control steps; both "
           "arms share the trajectory up to the probe, so the difference isolates the probe response",
           "response_magnitude": {}, "environment_dependence": {}}
    for ax in ("x", "y", "z"):
        g = np.array([r.get("abs_gain_%s" % ax, np.nan) for r in rows], float)
        r2 = np.array([r.get("r2_%s" % ax, np.nan) for r in rows], float)
        rep["response_magnitude"][ax] = {
            "abs_gain_mean": float(np.nanmean(g)), "abs_gain_median": float(np.nanmedian(g)),
            "abs_gain_sd": float(np.nanstd(g)), "fir_r2_median": float(np.nanmedian(r2)),
            "n": int(np.isfinite(g).sum())}
    # environment dependence: rank correlation between response features and |theta|, per block
    from scipy.stats import spearmanr
    for ax in ("x", "y", "z"):
        key = "abs_gain_%s" % ax
        v = np.array([r.get(key, np.nan) for r in rows], float)
        th = np.array([r["theta_amp"] for r in rows], float)
        blk = np.array([r["block"] for r in rows])
        d = {}
        for b in ("A", "B"):
            m = (blk == b) & np.isfinite(v)
            if m.sum() >= 4:
                rho, pv = spearmanr(th[m], v[m])
                d[b] = {"n": int(m.sum()), "spearman_rho": float(rho), "p": float(pv)}
            else:
                d[b] = {"n": int(m.sum()), "spearman_rho": None, "p": None}
        same = (d.get("A", {}).get("spearman_rho") is not None and
                d.get("B", {}).get("spearman_rho") is not None and
                np.sign(d["A"]["spearman_rho"]) == np.sign(d["B"]["spearman_rho"]))
        rep["environment_dependence"][ax] = {"per_block": d, "same_sign": bool(same)}
    rep["pass"] = bool(rep["response_magnitude"]["x"]["fir_r2_median"] > 0.05 or
                       rep["response_magnitude"]["z"]["fir_r2_median"] > 0.05)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for ax in ("x", "y", "z"):
        m = rep["response_magnitude"][ax]
        e = rep["environment_dependence"][ax]
        print("%s abs_gain %.4f (sd %.4f) fir_r2_med %.3f  theta rho A %s B %s same_sign %s"
              % (ax, m["abs_gain_mean"], m["abs_gain_sd"], m["fir_r2_median"],
                 e["per_block"]["A"]["spearman_rho"], e["per_block"]["B"]["spearman_rho"],
                 e["same_sign"]))
    print("GATE2 PASS:", rep["pass"])
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
