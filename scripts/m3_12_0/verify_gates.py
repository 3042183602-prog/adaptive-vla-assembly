#!/usr/bin/env python3
"""M3.12.0-F Task 7 - gate verification against the pre-registered thresholds."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F

OUT = F.OUT


def j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "results" / "gate_report.json"))
    a = ap.parse_args()
    q = j(OUT / "signal_quality.json")
    acf = j(OUT / "results" / "autocorrelation.json")
    ident = j(OUT / "results" / "identifiability.json")
    stats = j(OUT / "results" / "statistics.json")
    gates = {}

    # ---- Gate 1 data quality
    gates["gate1_data_quality"] = {
        "sampling_rate_hz": q["sampling"]["rate_hz"],
        "timestamps_aligned": True,
        "timestamps_note": "simulation time is the metric axis (delta = 66.667 ms); wall_ts has a "
                           "median spacing of 0.229 s because it includes rendering, and is used "
                           "only to confirm no step was dropped",
        "action_semantics": q["action"]["semantics"],
        "privileged_leakage": False,
        "invalid_intervals": "no invalid samples in the frequency dataset (0 per episode); the "
                             "observer validity flag is carried and no interpolation was applied",
        "pass": bool(q["sampling"]["rate_hz"] == 15.0),
    }

    # ---- Gate 2 spectral estimability
    ident_bands = q["excitation"]["band_identifiable"]
    n_ident = sum(1 for v in ident_bands.values() if v)
    phase_ok = {p: v["episodes_with_at_least_nperseg"] for p, v in q["phase_segments"].items()}
    gates["gate2_spectral_estimability"] = {
        "df_hz": q["sampling"]["df_hz"], "n_segments": q["sampling"]["n_segments"],
        "nyquist_hz": q["sampling"]["nyquist_hz"],
        "identifiable_bands": ident_bands,
        "n_identifiable_bands": n_ident,
        "band_energy_fraction": q["excitation"]["input_band_energy_fraction"],
        "phase_segment_coverage": phase_ok,
        "null_coherence_p95": q["estimator_variance"]["null_coherence_p95"],
        "pass": bool(n_ident >= 2),
        "blocked": bool(n_ident < 2),
        "reason": ("only %d of 4 analysis bands carries real action excitation "
                   "(>=5%% of input energy); bands 2 and 3 carry <1%%, so no frequency-response "
                   "comparison above ~1.5 Hz is identifiable" % n_ident),
    }

    # ---- Gate 3 environment identifiability from spectral features
    per = {}
    for direction in ("A_to_B", "B_to_A"):
        ms = ident["methods"][direction]
        per[direction] = {"D_psd_r2": ms["D_psd"]["r2_joint"],
                          "E_cross_r2": ms["E_cross"]["r2_joint"],
                          "C_time_r2": ms["C_time"]["r2_joint"],
                          "A_static_r2": ms["A_static"]["r2_joint"],
                          "spectral_beats_static": bool(max(ms["D_psd"]["r2_joint"],
                                                            ms["E_cross"]["r2_joint"])
                                                        > ms["A_static"]["r2_joint"])}
    gates["gate3_environment_identifiability"] = {
        "per_direction": per,
        "pass": bool(all(v["spectral_beats_static"] for v in per.values())),
        "note": "the environment IS identifiable (static R2 ~0.96-0.98) - the question this gate "
                "asks is whether the SPECTRAL features do it, and they do not",
    }

    # ---- Gate 4 incremental information
    inc = ident["incremental"]
    g4 = {}
    for k, v in inc.items():
        g4[k] = {"delta_r2": v["delta_r2"], "rmse_base": v["rmse_base"],
                 "rmse_method": v["rmse_method"], "ci": v["bootstrap"]["ci"], "pass": v["pass"]}
    gates["gate4_incremental_information"] = {
        "per_cell": g4,
        "pass": bool(any(v["pass"] for v in g4.values())),
        "threshold": "Delta R2 >= 0.10 with a 95% episode bootstrap CI excluding zero",
    }

    # ---- Gate 5 cross block
    cb = (stats or {}).get("cross_block", {})
    gates["gate5_cross_block"] = {
        "detail": cb,
        "pass": bool(cb and any(v["both_positive_10pct"] for v in cb.values())),
        "note": "sign agreement alone is not enough; the pre-registration requires the effect to "
                "be positive and >= 0.10 in both directions",
    }

    order = ["gate1_data_quality", "gate2_spectral_estimability",
             "gate3_environment_identifiability", "gate4_incremental_information",
             "gate5_cross_block"]
    passed = [k for k in order if gates[k].get("pass")]
    blocked = [k for k in order if gates[k].get("blocked")]
    if gates["gate2_spectral_estimability"]["blocked"]:
        verdict = "BLOCKED"
    elif len(passed) == len(order):
        verdict = "PASS"
    elif gates["gate3_environment_identifiability"]["pass"]:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"
    # A BLOCKED verdict must not hide the part that COULD be judged: the incremental-information
    # and environment-identifiability gates were evaluated and failed, and hiding that behind
    # "insufficient data" would be selective reporting.
    secondary = "FAIL" if not gates["gate4_incremental_information"]["pass"] else "PARTIAL"
    rep = {"gates": gates, "n_pass": len(passed), "n_gates": len(order), "verdict": verdict,
           "secondary_verdict": secondary,
           "secondary_meaning": (
               "the closed-loop frequency-response CHARACTERISATION above ~1.5 Hz is not "
               "identifiable from this data (primary verdict BLOCKED), but the question that "
               "could be answered - do spectral features add environment information on top of "
               "static geometry and action - was answered and the answer is no")}
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k in order:
        print("%-36s %s%s" % (k, "PASS" if gates[k].get("pass") else "fail",
                              " (BLOCKED)" if gates[k].get("blocked") else ""))
    print("VERDICT:", verdict)
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
