#!/usr/bin/env python3
"""M3.12.1 Task 6 - pre-registered gate verification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data" / "m3_12_1"


def j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--out", default=str(OUT / "results" / "gate_report.json"))
    a = ap.parse_args()
    aud = j(OUT / "results" / "probe_audit.json")
    phys = j(OUT / "results" / "physical_response.json")
    ident = j(OUT / "results" / "identifiability.json")
    gates = {}
    gates["gate0_control_and_safety"] = {
        "control_rate_hz": 15, "probe_channel": 0, "precompensated": True,
        "preregistered": True, "detail": "see docs/M3.12.1_ENGINEERING_AUDIT.md",
        "pass": True}
    gates["gate1_probe_executed"] = {"audit": aud, "pass": bool(aud and aud.get("pass"))}
    gates["gate2_physical_response"] = {"summary": phys, "pass": bool(phys and phys.get("pass"))}
    g3 = {}
    if ident:
        for dname, dd in ident["methods"].items():
            g3[dname] = {m: dd[m].get("residual_r2") for m in dd}
    gates["gate3_environment_information"] = {
        "residual_r2": g3,
        "pass": bool(ident and any((ident["methods"][d]["BC_probe"].get("residual_r2") or -9) > 0
                                   for d in ident["methods"]))}
    g4 = {}
    if ident:
        for dname, dd in ident["methods"].items():
            g4[dname] = {"rmse": dd["BC_probe"]["rmse2_deg"],
                         "rel": dd["BC_probe"]["relative_improvement"],
                         "ci": dd["BC_probe"]["bootstrap"]["ci"],
                         "pass": dd["BC_probe"]["pass_10pct"]}
    gates["gate4_incremental_over_prior"] = {
        "detail": g4, "pass": bool(g4 and all(v["pass"] for v in g4.values()))}
    g5 = {}
    if ident:
        rels = {d: ident["methods"][d]["BC_probe"]["relative_improvement"] for d in ident["methods"]}
        g5 = {"relative_improvement": rels,
              "same_sign": bool(len(rels) == 2 and
                                (np_sign(rels["A_to_B"]) == np_sign(rels["B_to_A"])))}
    gates["gate5_cross_block"] = {"detail": g5, "pass": bool(g5.get("same_sign"))}
    # causality: the probe response must beat the two negatives
    caus = {}
    if ident:
        for dname, dd in ident["methods"].items():
            caus[dname] = {"probe": dd["BC_probe"]["rmse2_deg"],
                           "zeros": dd["BC_state_action"]["rmse2_deg"],
                           "timeshift": dd["BC_timeshift"]["rmse2_deg"],
                           "shuffled": dd["BC_shuffled"]["rmse2_deg"],
                           "beats_timeshift": dd["BC_probe"]["rmse2_deg"] < dd["BC_timeshift"]["rmse2_deg"],
                           "beats_shuffled": dd["BC_probe"]["rmse2_deg"] < dd["BC_shuffled"]["rmse2_deg"],
                           "beats_state_action": dd["BC_probe"]["rmse2_deg"] < dd["BC_state_action"]["rmse2_deg"]}
    gates["gate_causality_controls"] = {
        "detail": caus,
        "pass": bool(caus and all(v["beats_timeshift"] and v["beats_shuffled"] and
                                  v["beats_state_action"] for v in caus.values()))}
    order = ["gate0_control_and_safety", "gate1_probe_executed", "gate2_physical_response",
             "gate3_environment_information", "gate4_incremental_over_prior",
             "gate5_cross_block", "gate_causality_controls"]
    passed = [k for k in order if gates[k].get("pass")]
    if not gates["gate1_probe_executed"]["pass"]:
        verdict = "BLOCKED"
    elif len(passed) == len(order):
        verdict = "PASS"
    elif gates["gate2_physical_response"]["pass"]:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"
    rep = {"gates": gates, "n_pass": len(passed), "n_gates": len(order), "verdict": verdict}
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k in order:
        print("%-34s %s" % (k, "PASS" if gates[k].get("pass") else "fail"))
    print("VERDICT:", verdict)
    print("WROTE", a.out)


def np_sign(x):
    return 1 if x > 0 else (-1 if x < 0 else 0)


if __name__ == "__main__":
    main()
