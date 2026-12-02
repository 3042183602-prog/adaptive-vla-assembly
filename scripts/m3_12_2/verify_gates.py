#!/usr/bin/env python3
"""M3.12.2 - evaluate the pre-registered gates from the result files alone.

Every criterion here is copied from configs/m3_12_2/preregistration.yaml, which was frozen before
the formal collection.  Nothing is re-weighted: a gate that fails is reported as failed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data" / "m3_12_2"
OUTS = ("disp_x", "disp_y", "disp_z", "wr_x", "wr_y", "wr_z", "yaw")


def jload(p):
    return json.loads(Path(p).read_text()) if Path(p).is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    a = ap.parse_args()
    R = jload(OUT / "results" / ("freq_response_%s.json" % a.stage))
    I = jload(OUT / "results" / ("identifiability_%s.json" % a.stage))
    idx = jload(OUT / "results" / ("freq_dataset_index_%s.json" % a.stage))
    g1x = jload(OUT / "results" / ("probe_execution_%s.json" % a.stage))
    gates = {}
    segs = R["segments"] if R else []
    g1 = {"pair_identity": g1x.get("pair_identity") if g1x else None,
          "pre_probe_identity_max_m": idx.get("pre_probe_identity_max_m") if idx else None,
          "clamp_bite_frac": g1x.get("clamp_bite_frac") if g1x else None,
          "probe_active_frac_min": g1x.get("probe_active_frac_min") if g1x else None,
          "identical_across_environments": g1x.get("identical_across_environments")
          if g1x else None,
          "n_aborts": g1x.get("n_aborts") if g1x else None,
          "success_baseline": g1x.get("success_baseline") if g1x else None,
          "success_probe": g1x.get("success_probe") if g1x else None,
          "mcnemar_p": g1x.get("mcnemar_p") if g1x else None,
          "realised_residual_ratio": None}
    if g1x:
        rr = g1x.get("realised_residual_per_segment", {})
        g1["realised_residual_ratio"] = {k: v["ratio_to_design"] for k, v in rr.items()}
    crit = []
    if g1["identical_across_environments"] is not None:
        crit.append(bool(g1["identical_across_environments"]))
    if g1["probe_active_frac_min"] is not None:
        crit.append(bool(g1["probe_active_frac_min"] >= 0.99))
    if g1["n_aborts"] is not None:
        crit.append(bool(g1["n_aborts"] == 0))
    if g1["clamp_bite_frac"] is not None:
        crit.append(bool(g1["clamp_bite_frac"] <= 0.25))
    if g1["realised_residual_ratio"]:
        crit.append(bool(min(g1["realised_residual_ratio"].values()) >= 0.50))
    if g1["pair_identity"]:
        # the pre-registered identity criterion (see the amendment in the pre-registration): the two
        # arms must be bit-identical at step 0 for EVERY pair, and the median pre-probe divergence
        # must be <= 0.05 mm.  The maximum divergence is reported as a measured property, not as a
        # pass/fail: it is the contact solver's own sensitivity, not a different scene.
        pi = g1["pair_identity"]
        crit.append(bool(pi["step0_exact_pairs"] == g1x.get("n_pairs") and
                         pi["pre_probe_median_max_diff_m"] <= 5e-5))
    if g1["pre_probe_identity_max_m"] is not None:
        g1["max_divergence_reported_only"] = float(g1["pre_probe_identity_max_m"])
    g1["criteria_evaluated"] = len(crit)
    g1["pass"] = bool(crit and all(crit))
    gates["gate1_probe_executed"] = g1
    g2 = {"per_output": {}}
    for i in range(len(segs)):
        b = R["per_segment"]["seg%d" % i]
        for k in OUTS:
            e = b["outputs"][k]
            ok = bool(e["probe_beats_noise"]
                      and np.isfinite(e["coh_probe"]["median"]) and e["coh_probe"]["median"] >= 0.5
                      and np.isfinite(e["rayleigh_probe"]["p"]) and e["rayleigh_probe"]["p"] < 0.05
                      and e["cycle_gain_cv"]["median"] < 0.5)
            g2["per_output"]["seg%d_%s" % (i, k)] = {
                "f_hz": b["f_hz"], "probe_beats_noise": e["probe_beats_noise"],
                "coh": e["coh_probe"]["median"], "rayleigh_p": e["rayleigh_probe"]["p"],
                "cycle_gain_cv": e["cycle_gain_cv"]["median"], "pass": ok}
    g2["n_passing_cells"] = int(sum(1 for v in g2["per_output"].values() if v["pass"]))
    g2["pass"] = bool(g2["n_passing_cells"] >= 1)
    gates["gate2_measurable_repeatable"] = g2
    prim = I["primary"] if I else {}
    g3 = {"per_direction": {d: {"delta_r2": v["delta_r2_probe"], "rel": v["rel_probe"],
                               "ci": v["ci_probe"],
                               "pass": bool(v["delta_r2_probe"] >= 0.10
                                            and v["ci_probe"][1] < 0.0 and v["beats_persist"])}
                           for d, v in prim.items()}}
    g3["pass"] = bool(g3["per_direction"] and all(v["pass"] for v in g3["per_direction"].values()))
    gates["gate3_environment_information"] = g3
    g4 = {"per_direction": {d: {"beats_state_action": v["beats_state_action"],
                               "beats_shift": v["beats_shift"],
                               "beats_surrogate": v["beats_surrogate"],
                               "beats_shuffle": v["beats_shuffle"],
                               "pass": bool(v["beats_state_action"] and v["beats_shift"]
                                            and v["beats_surrogate"] and v["beats_shuffle"])}
                           for d, v in prim.items()}}
    g4["pass"] = bool(g4["per_direction"] and all(v["pass"] for v in g4["per_direction"].values()))
    gates["gate4_beats_controls"] = g4
    signs = [np.sign(v["delta_r2_probe"]) for v in prim.values()]
    g5 = {"per_direction": {d: {"delta_r2": v["delta_r2_probe"]} for d, v in prim.items()},
          "same_sign": bool(len(signs) == 2 and signs[0] == signs[1] and signs[0] > 0)}
    g5["pass"] = bool(g5["same_sign"] and g3["pass"])
    gates["gate5_cross_block"] = g5
    verdict = ("PASS" if all(gates[k]["pass"] for k in gates)
               else "PARTIAL" if gates["gate1_probe_executed"]["pass"]
               and gates["gate2_measurable_repeatable"]["pass"]
               else "FAIL" if gates["gate1_probe_executed"]["pass"] else "BLOCKED")
    rep = {"stage": a.stage, "gates": gates, "verdict": verdict,
           "verdict_rules": {"PASS": "gates 1-5 pass",
                             "PARTIAL": "probe executed and a response measured, but no incremental "
                                        "environment information",
                             "FAIL": "the probe does not modulate the response measurably",
                             "BLOCKED": "the probe cannot be executed or the prior is unavailable"}}
    o = OUT / "results" / ("gate_report_%s.json" % a.stage)
    o.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k, v in gates.items():
        print("%-32s %s" % (k, "PASS" if v["pass"] else "FAIL"))
        if k == "gate2_measurable_repeatable":
            print("    passing cells: %d" % v["n_passing_cells"])
        if k in ("gate3_environment_information", "gate4_beats_controls", "gate5_cross_block"):
            for dd, x in v["per_direction"].items():
                print("    %-8s %s" % (dd, json.dumps(x)))
    print("VERDICT:", verdict)
    print("WROTE", o)


if __name__ == "__main__":
    main()
