#!/usr/bin/env python3
"""M3.11.1 Task 7 - pre-registered gate verification.

Reads only files produced by the other scripts.  No threshold here is chosen after seeing a
test number: every bound is copied from configs/m3_11_1/preregistration.yaml.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import belief_lib as L

RES = L.RES
BOUNDS = {"min_rel_improvement": 0.10, "cov90": (0.85, 0.95), "cov50": (0.40, 0.60),
          "min_evidence_events": 2}


def load(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(RES))
    ap.add_argument("--out", default=str(RES / "results" / "gate_report.json"))
    a = ap.parse_args()
    R = Path(a.res)
    FC = load(R / "field_contract.json")
    B = load(R / "results" / "baseline_eval.json")
    C = load(R / "results" / "calibration.json")
    S = load(R / "results" / "statistics.json")
    Q = load(R / "results" / "sequential_replay.json")
    gates = {}

    # ---- Gate 0
    opp = FC["update_opportunities"]["summary"] if FC else {}
    deployable_ok = all(FC["fields"][k]["deployable"] or not FC["fields"][k]["inference_input"]
                        for k in FC["fields"]) if FC else False
    priv_used = [k for k, v in FC["fields"].items()
                 if v.get("inference_input") and not v.get("deployable")] if FC else ["?"]
    events_ok = opp.get("fraction_ge2_blocks", 0.0) >= 0.5 if opp else False
    gates["gate0_data_availability"] = {
        "deployable_inputs_only": bool(deployable_ok),
        "privileged_fields_used_for_inference": priv_used,
        "update_opportunity_summary": opp,
        "at_least_two_independent_events": bool(events_ok),
        "pass": bool(deployable_ok and not priv_used and events_ok),
        "blocked": bool(deployable_ok and not priv_used and not events_ok),
    }

    # ---- Gate 1
    g1 = {}
    for direction in ("A_to_B", "B_to_A"):
        v = B["primary"].get("%s|D_innovation" % direction) if B else None
        g1[direction] = {"relative_improvement": v["relative_improvement"],
                         "ci": v["bootstrap"]["ci"],
                         "pass": bool(v["relative_improvement"] >= BOUNDS["min_rel_improvement"]
                                      and v["bootstrap"]["ci"][1] < 0.0)} if v else None
    gates["gate1_accuracy"] = {"per_direction": g1,
                               "pass": bool(g1["A_to_B"] and g1["A_to_B"]["pass"]
                                            and g1["B_to_A"] and g1["B_to_A"]["pass"])}

    # ---- Gate 2
    g2 = {}
    for direction in ("A_to_B", "B_to_A"):
        row = {}
        for m in ("C_history", "D_innovation", "G_full_innovation"):
            if not C or m not in C["methods"][direction]:
                continue
            v = C["methods"][direction][m]
            c90 = v["cov90"]["joint"]; c50 = v["cov50"]["joint"]
            row[m] = {"cov90": c90, "cov50": c50,
                      "pass": bool(BOUNDS["cov90"][0] <= c90 <= BOUNDS["cov90"][1]
                                   and BOUNDS["cov50"][0] <= c50 <= BOUNDS["cov50"][1])}
        g2[direction] = row
    gates["gate2_calibration"] = {"per_direction": g2,
                                  "pass": bool(g2.get("A_to_B", {}).get("D_innovation", {})
                                               .get("pass") and
                                               g2.get("B_to_A", {}).get("D_innovation", {})
                                               .get("pass"))}

    # ---- Gate 3
    g3 = {}
    if S and "causality" in S:
        for direction in ("A_to_B", "B_to_A"):
            row = {}
            for ctrl in ("E_zero_innovation", "F_shuffled_innovation"):
                k = "%s|D_vs_%s" % (direction, ctrl)
                if k in S["causality"]:
                    v = S["causality"][k]
                    row[ctrl] = {"delta": v["delta"]["mean_delta"], "ci": v["delta"]["ci"],
                                 "pass": bool(v["delta"]["mean_delta"] < 0.0
                                              and v["delta"]["ci"][1] < 0.0)}
            g3[direction] = row
    gates["gate3_innovation_causality"] = {
        "per_direction": g3,
        "pass": bool(g3.get("A_to_B") and all(v["pass"] for v in g3["A_to_B"].values()) and
                     g3.get("B_to_A") and all(v["pass"] for v in g3["B_to_A"].values()))}

    # ---- Gate 4
    cb = S["cross_block"].get("D_innovation") if S else None
    gates["gate4_cross_block"] = {"detail": cb,
                                  "pass": bool(cb and cb["same_sign"] and cb["both_ci_exclude_zero"])}

    # ---- Gate 5
    if not events_ok:
        gates["gate5_sequential_update"] = {
            "status": "BLOCKED",
            "reason": ("every episode contains exactly %d contiguous evidence block(s); the "
                       "innovation stream is a single strongly autocorrelated measurement "
                       "(lag-1 0.998), so sequential accumulation of INDEPENDENT evidence "
                       "cannot be validated on this data"
                       % int(opp.get("median_blocks", 0) or 0)),
            "pass": False, "blocked": True,
            "observed": Q["per_direction"] if Q else None}
    else:
        gates["gate5_sequential_update"] = {"status": "evaluated", "pass": None, "blocked": False}

    order = ["gate0_data_availability", "gate1_accuracy", "gate2_calibration",
             "gate3_innovation_causality", "gate4_cross_block", "gate5_sequential_update"]
    passed = [k for k in order if gates[k].get("pass")]
    blocked = [k for k in order if gates[k].get("blocked")]
    if blocked and not passed[1:]:
        verdict = "BLOCKED"
    elif len(passed) == len(order):
        verdict = "PASS"
    elif gates["gate1_accuracy"]["pass"] or gates["gate3_innovation_causality"]["pass"]:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"
    rep = {"bounds": BOUNDS, "gates": gates, "n_pass": len(passed), "n_gates": len(order),
           "blocked": blocked, "verdict": verdict}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k in order:
        print("%-32s %s%s" % (k, "PASS" if gates[k].get("pass") else "fail",
                              " (BLOCKED)" if gates[k].get("blocked") else ""))
    print("VERDICT:", verdict)
    print("WROTE", out)


if __name__ == "__main__":
    main()
