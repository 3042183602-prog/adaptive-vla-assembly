#!/usr/bin/env python3
"""M3.12.2 Task 2 - the measured frequency response, its repeatability and its noise floor.

For every stepped-sine segment (frequency) and every deployable output this reports
  * the realised input amplitude U(f) and the input that was lost to the action clamp;
  * the response amplitude, gain |H| and phase of the probe arm;
  * the coherence and the cycle-to-cycle repeatability of that response;
  * the same quantities on the baseline arm, which is the independent noise floor;
  * a paired bootstrap test of |probe response| against |noise floor| (episode = unit);
  * the reproducibility across environments: a Rayleigh test of whether the phases agree, and the
    between-pair phase dispersion, which is exactly the environment-dependent part of the response;
  * when a null-pair stage is available: the response of two identical no-probe runs, i.e. the noise
    floor of the paired differential estimator itself.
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
OUTS = ("disp_x", "disp_y", "disp_z", "wr_x", "wr_y", "wr_z", "yaw")


def boot_median_ci(x, n=5000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if len(x) < 3:
        return {"median": float(np.median(x)) if len(x) else float("nan"),
                "ci": [float("nan"), float("nan")], "n": int(len(x))}
    rng = np.random.default_rng(seed)
    b = np.array([np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return {"median": float(np.median(x)), "ci": [float(np.percentile(b, 2.5)),
                                                  float(np.percentile(b, 97.5))],
            "n": int(len(x))}


def boot_paired(a, b, n=5000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 3:
        return {"mean_delta": float("nan"), "ci": [float("nan"), float("nan")],
                "p": float("nan"), "n": int(len(a))}
    d = a - b
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    frac = (1 + np.sum(boots <= 0.0)) / (1 + len(boots))
    return {"mean_delta": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)),
                                                  float(np.percentile(boots, 97.5))],
            "p_one_sided": float(frac), "n": int(len(a))}


def rayleigh(phases_deg):
    """Rayleigh test for a common phase across environments (uniform null)."""
    p = np.radians(np.asarray([v for v in phases_deg if np.isfinite(v)], float))
    if len(p) < 3:
        return {"R": float("nan"), "p": float("nan"), "n": int(len(p))}
    R = float(np.abs(np.mean(np.exp(1j * p))))
    n = len(p)
    Z = n * R * R
    from scipy.stats import chi2
    pval = float(np.exp(-Z) * (1 + (2 * Z - Z * Z) / (4 * n) - (24 * Z - 132 * Z ** 2 + 76 * Z ** 3
                                                                 - 9 * Z ** 4) / (288 * n * n)))
    return {"R": R, "p": float(min(1.0, max(0.0, pval))), "n": int(n),
            "circ_std_deg": float(np.degrees(np.sqrt(-2 * np.log(R + 1e-12))))}


def analyse(idx, null_idx, null_D):
    segs = idx["segments"]
    pairs = idx["pairs"]
    rep = {"n_pairs": len(pairs), "n_null_pairs": len(null_idx["pairs"]) if null_idx else 0,
           "segments": [{"segment": i, "f_hz": float(f), "steps": int(n),
                         "cycles": float(f * n / FL.FS)} for i, (f, n) in enumerate(segs)],
           "per_segment": {}}
    for si, (f, n) in enumerate(segs):
        pre = "seg%d" % si
        band = {"f_hz": float(f), "steps": int(n), "outputs": {},
                "U_probe": boot_median_ci([r["%s_U" % pre] for r in pairs]),
                "input_lost_frac": None}
        for k in OUTS:
            gp = [r["%s_probe_%s_gain" % (pre, k)] for r in pairs]
            gb = [r["%s_base_%s_gain" % (pre, k)] for r in pairs]
            gd = [r["%s_diff_%s_gain" % (pre, k)] for r in pairs]
            cp = [r["%s_probe_%s_coh" % (pre, k)] for r in pairs]
            cb = [r["%s_base_%s_coh" % (pre, k)] for r in pairs]
            ph = [r["%s_probe_%s_phase_deg" % (pre, k)] for r in pairs]
            phd = [r["%s_diff_%s_phase_deg" % (pre, k)] for r in pairs]
            cv = [r["%s_probe_%s_cycle_gain_cv" % (pre, k)] for r in pairs]
            ps = [r["%s_probe_%s_cycle_phase_std_deg" % (pre, k)] for r in pairs]
            # The noise-floor comparison must use the ABSOLUTE response amplitude |Y(f)|, not the
            # gain |Y/U|: the baseline arm has no probe, so its own input at f is tiny and dividing
            # by it inflates the apparent gain by an order of magnitude (pilot: wr_x 9.14 vs 1.16).
            yp = [r["%s_probe_%s_Y_gain" % (pre, k)] for r in pairs]
            yb = [r["%s_base_%s_Y_gain" % (pre, k)] for r in pairs]
            ly = np.log(np.array(yp, float) + 1e-30) - np.log(np.array(yb, float) + 1e-30)
            lg = np.log(np.array(gp, float) + 1e-30) - np.log(np.array(gb, float) + 1e-30)
            e = {"gain_probe": boot_median_ci(gp), "gain_base": boot_median_ci(gb),
                 "gain_diff": boot_median_ci(gd),
                 "Ygain_probe": boot_median_ci(yp), "Ygain_base": boot_median_ci(yb),
                 "log_Y_ratio_probe_vs_base": boot_paired(ly, np.zeros_like(ly)),
                 "coh_probe": boot_median_ci(cp), "coh_base": boot_median_ci(cb),
                 "cycle_gain_cv": boot_median_ci(cv),
                 "cycle_phase_std_deg": boot_median_ci(ps),
                 "phase_probe": boot_median_ci(ph), "phase_diff": boot_median_ci(phd),
                 "log_gain_ratio_probe_vs_base": boot_paired(lg, np.zeros_like(lg)),
                 "rayleigh_probe": rayleigh(ph), "rayleigh_diff": rayleigh(phd)}
            e["probe_beats_noise"] = bool(
                np.isfinite(e["log_Y_ratio_probe_vs_base"]["ci"][0])
                and e["log_Y_ratio_probe_vs_base"]["ci"][0] > 0.0
                and e["log_Y_ratio_probe_vs_base"]["mean_delta"] > 0.0)
            if null_idx:
                nd = [nr["%s_diff_%s_gain" % (pre, k)] for nr in null_idx["pairs"]
                      if "%s_diff_%s_gain" % (pre, k) in nr]
                e["gain_null_diff"] = boot_median_ci(nd)
                lg2 = np.log(np.array(gd, float) + 1e-30) - np.log(np.median(nd) + 1e-30) \
                    if nd else np.array([])
                e["diff_vs_null"] = boot_paired(lg2, np.zeros_like(lg2)) if len(lg2) else None
            band["outputs"][k] = e
        # entry vs seated contrast at the repeated frequency
        rep["per_segment"][pre] = band
    if len(segs) >= 5 and abs(segs[0][0] - segs[4][0]) < 1e-9:
        c = {}
        for k in OUTS:
            # the probe arm's own response amplitude at the same frequency, entry vs seated: this is
            # the contrast that separates a task-driven response from an environment-driven one
            a = [r["seg0_probe_%s_Y_gain" % k] for r in pairs]
            b = [r["seg4_probe_%s_Y_gain" % k] for r in pairs]
            ad = [r["seg0_diff_%s_gain" % k] for r in pairs]
            bd = [r["seg4_diff_%s_gain" % k] for r in pairs]
            ya = [r["seg0_probe_%s_phase_deg" % k] for r in pairs]
            yb = [r["seg4_probe_%s_phase_deg" % k] for r in pairs]
            c[k] = {"gain_entry": boot_median_ci(a), "gain_seated": boot_median_ci(b),
                    "entry_vs_seated": boot_paired(np.log(np.array(a, float) + 1e-30),
                                                  np.log(np.array(b, float) + 1e-30)),
                    "diff_entry": boot_median_ci(ad), "diff_seated": boot_median_ci(bd),
                    "phase_entry": boot_median_ci(ya), "phase_seated": boot_median_ci(yb)}
        rep["entry_vs_seated_at_%gHz" % segs[0][0]] = c
    # between-environment separation: does the response differ across environments beyond the
    # null-pair differential noise?
    if null_idx:
        sep = {}
        for si, (f, n) in enumerate(segs):
            pre = "seg%d" % si
            d = {}
            for k in OUTS:
                v = np.array([r["%s_diff_%s_gain" % (pre, k)] for r in pairs], float)
                nv = np.array([r["%s_diff_%s_gain" % (pre, k)] for r in null_idx["pairs"]], float)
                v, nv = v[np.isfinite(v)], nv[np.isfinite(nv)]
                if len(v) > 3 and len(nv) > 3:
                    F = float(np.var(np.log(v + 1e-30)) / max(1e-30, np.var(np.log(nv + 1e-30))))
                    from scipy.stats import f as fdist
                    d[k] = {"var_ratio": F,
                            "p_greater": float(1.0 - fdist.cdf(F, len(v) - 1, len(nv) - 1))}
            sep[pre] = d
        rep["between_environment_variance_vs_null"] = sep
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--null-stage", default="null")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    idx = json.loads((OUT / "results" / ("freq_dataset_index_%s.json" % a.stage)).read_text())
    nidx = None
    p = OUT / "results" / ("freq_dataset_index_%s.json" % a.null_stage)
    if p.is_file() and p.stat().st_size > 100:
        nidx = json.loads(p.read_text())
    rep = analyse(idx, nidx, None)
    o = Path(a.out) if a.out else OUT / "results" / ("freq_response_%s.json" % a.stage)
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("%-8s %6s %-7s %10s %10s %9s %8s %8s %8s" % ("seg", "f_hz", "output", "|Y|probe",
                                                         "|Y|base", "logratio", "coh", "cyc_cv",
                                                         "ray_p"))
    for si, s in enumerate(rep["segments"]):
        b = rep["per_segment"]["seg%d" % si]
        for k in OUTS:
            e = b["outputs"][k]
            print("seg%-5d %6.3f %-7s %10.3e %10.3e %+9.2f %8.3f %8.3f %8.4f"
                  % (si, s["f_hz"], k, e["Ygain_probe"]["median"], e["Ygain_base"]["median"],
                     e["log_Y_ratio_probe_vs_base"]["mean_delta"], e["coh_probe"]["median"],
                     e["cycle_gain_cv"]["median"], e["rayleigh_probe"]["p"]))
    print("WROTE", o)


if __name__ == "__main__":
    main()
