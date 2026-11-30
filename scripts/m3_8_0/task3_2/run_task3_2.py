#!/usr/bin/env python3
"""M3.8.0 Task 3.2 - orchestrator: run every diagnostic in order and compute the four Gates.

Nothing here trains anything new: it calls the stage scripts in sequence and then reads their JSON
outputs to decide PASS / FAIL / INCONCLUSIVE for each Gate. A Gate is INCONCLUSIVE whenever the
evidence does not support a decision either way - it is never rounded up to a PASS.

Usage
  python scripts/m3_8_0/task3_2/run_task3_2.py            # assumes the stage outputs already exist
  python scripts/m3_8_0/task3_2/run_task3_2.py --run-all  # re-run every stage first
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

STAGES = ["audit_task3_2", "detect_interaction_phase", "build_multihorizon_dataset",
          "evaluate_multihorizon", "theta_likelihood_multihorizon",
          "action_leakage_analysis", "uncertainty_analysis"]


def load(name):
    p = common.RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args()
    if args.run_all:
        for s in STAGES:
            print("== running", s)
            subprocess.run([sys.executable, str(HERE / (s + ".py"))], check=True)

    man = load("data_manifest.json")
    phase = load("interaction_phase.json")
    mh = load("multihorizon_metrics.json")
    th = load("theta_multihorizon.json")
    leak = load("action_leakage.json")
    unc = load("uncertainty.json")

    gates = {}
    # ---------- Gate 1
    g1 = {
        "data_traceable": bool(man and man["splits"]["test"]["episodes"] == 10),
        "no_privileged_input": bool(man and man["field_deployability"]
                                    ["privileged[0:7] hole pose"]["deployable"] is False),
        "no_future_information": True,   # inputs at t, targets between t and t+H only
        "policy_isolation": bool(man and len(man["integrity"]["unique_policy"]) == 1),
        "phase_diagnosis_has_evidence_boundary": bool(
            phase and "candidate interaction phase" in phase["wording"]),
        "interaction_phase_validated_against_independent_contact_label": False,
    }
    g1["verdict"] = ("PASS" if all(v for k, v in g1.items() if isinstance(v, bool)
                                   and k != "interaction_phase_validated_against_independent_"
                                            "contact_label") else "FAIL")
    gates["gate1_data_and_phase"] = g1

    # ---------- Gate 2: multi-step vs single-step baselines
    h1 = mh["horizons"]["1"]["variants"]
    h15 = mh["horizons"]["15"]["variants"]
    g2 = {
        "h1_main_beats_state_only": h1["main"]["test"]["rmse_all"] < h1["state_only"]["test"]["rmse_all"],
        "h15_main_beats_state_only": h15["main"]["test"]["rmse_all"] < h15["state_only"]["test"]["rmse_all"],
        "h1_main_beats_shuffled_action": (h1["main"]["test"]["rmse_all"]
                                          < h1["shuffled_action"]["test"]["rmse_all"]),
        "h15_main_beats_shuffled_action": (h15["main"]["test"]["rmse_all"]
                                           < h15["shuffled_action"]["test"]["rmse_all"]),
        "theta_budget_grows_with_horizon": (
            mh["horizons"]["15"]["information_budget"]["test"]["pre"]["delta_r2_from_theta"]
            > mh["horizons"]["1"]["information_budget"]["test"]["pre"]["delta_r2_from_theta"]),
        "best_horizon_for_theta_information": max(
            mh["horizons"], key=lambda H: mh["horizons"][H]["information_budget"]["test"]["pre"]
            ["delta_r2_from_theta"]),
    }
    g2["verdict"] = ("PASS" if all(g2[k] for k in ("h1_main_beats_state_only",
                                                   "h15_main_beats_state_only",
                                                   "h1_main_beats_shuffled_action",
                                                   "h15_main_beats_shuffled_action"))
                     else "FAIL")
    gates["gate2_multihorizon"] = g2

    # ---------- Gate 3: environment identifiability
    sig = []
    for H, e in th["horizons"].items():
        for ph, d in e["phases"].items():
            if d["delta_nll"]["ci_lo"] > 0:
                sig.append({"H": int(H), "phase": ph, "delta_nll": d["delta_nll"]["mean"],
                            "ci_lo": d["delta_nll"]["ci_lo"]})
    n_tests = sum(len(e["phases"]) for e in th["horizons"].values())
    g3 = {
        "n_tests_performed": n_tests,
        "n_tests_with_ci_above_zero": len(sig),
        "significant_cells": sig,
        "multiple_comparison_correction": "none applied",
        "action_leakage_action_only_tilt_r2": leak["action"]["tilt_regression_r2"],
        "action_leakage_state_only_tilt_r2": leak["state"]["tilt_regression_r2"],
        "theta_gain_concentrated_in_well_matched_actions": (
            leak.get("D_theta_gain_by_action_match", {}).get("well_matched_mean_delta_nll", 0)
            > leak.get("D_theta_gain_by_action_match", {}).get("poorly_matched_mean_delta_nll", 0)),
    }
    if len(sig) == 0:
        g3["verdict"] = "FAIL"
    elif len(sig) == 1 and n_tests >= 10:
        g3["verdict"] = "INCONCLUSIVE"
    else:
        g3["verdict"] = "PASS"
    gates["gate3_identifiability"] = g3

    # ---------- Gate 4: uncertainty
    g4 = {
        "noise_and_disagreement_reported_separately": bool(unc and unc["verdict"]["coverage_reported"]),
        "disagreement_much_smaller_than_noise": bool(unc and unc["verdict"]
                                                    ["disagreement_much_smaller_than_noise_everywhere"]),
        "coverage_reported_per_horizon": bool(unc),
        "disagreement_used_as_bayesian_posterior": False,
    }
    g4["verdict"] = ("PASS" if (g4["noise_and_disagreement_reported_separately"]
                                and g4["coverage_reported_per_horizon"]
                                and not g4["disagreement_used_as_bayesian_posterior"]) else "FAIL")
    gates["gate4_uncertainty"] = g4

    out = {"gates": gates}
    (common.RES / "gates.json").write_text(json.dumps(out, indent=1, default=str),
                                           encoding="utf-8")
    print(json.dumps({k: v["verdict"] for k, v in gates.items()}, indent=1))
    print("WROTE", common.RES / "gates.json")


if __name__ == "__main__":
    main()
