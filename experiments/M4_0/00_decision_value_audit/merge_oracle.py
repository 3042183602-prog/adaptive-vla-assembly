#!/usr/bin/env python3
"""Merge Review-4 per-environment JSON into the required oracle_belief.json."""
from __future__ import annotations

import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    envs = []
    for p in args.files:
        with open(p, encoding="utf-8") as f:
            envs.append(json.load(f))
    per = []
    for e in envs:
        per.append({"env_id": e.get("env_id"), "status": e.get("status"),
                    "truth": e.get("env_truth"),
                    "oracle_belief_3d": e.get("oracle_belief_3d"),
                    "estimated_belief_3d": e.get("estimated_belief_3d"),
                    "findings": e.get("findings"), "comparison": e.get("comparison"),
                    "conclusion": e.get("conclusion")})
    findings = [e.get("findings") or {} for e in envs]
    def anyf(k):
        return bool(any(bool(f.get(k)) for f in findings))
    oracle_changes = anyf("oracle_changes_action")
    oracle_improves = anyf("oracle_improves_peak_force") or anyf("oracle_improves_depth") or anyf("oracle_enters_where_raw_does_not")
    estimated_changes = anyf("estimated_changes_action")
    estimated_improves = anyf("estimated_improves_peak_force")
    # aggregate counts and belief->action sensitivity
    comps = [x for e in envs for x in (e.get("comparison") or [])]
    better = sum(1 for x in comps if x["oracle_peak_force_n"] < x["raw_peak_force_n"] - 1e-9)
    worse = sum(1 for x in comps if x["oracle_peak_force_n"] > x["raw_peak_force_n"] + 1e-9)
    est_better = sum(1 for x in comps if x["estimated_peak_force_n"] < x["raw_peak_force_n"] - 1e-9)
    entered = sum(1 for x in comps if x["raw_entered"] or x["oracle_entered"] or x["estimated_entered"])
    success = sum(1 for x in comps if x["raw_success"] or x["oracle_success"] or x["estimated_success"])
    pairs = [(abs(x["belief_gap_um"]), abs(x["same_state_delta_oracle_norm"] - x["same_state_delta_estimated_norm"])) for x in comps]
    def corr(a, b):
        n=len(a)
        if n < 2: return None
        ma=sum(a)/n; mb=sum(b)/n
        va=sum((x-ma)**2 for x in a); vb=sum((x-mb)**2 for x in b)
        return None if va<=0 or vb<=0 else sum((x-ma)*(y-mb) for x,y in zip(a,b))/(va*vb)**0.5
    out = {
        "schema": "m4_0.review4.oracle_belief.merged.v1",
        "stage": "M4.0-0 Review 4 (diagnostic offline simulation)",
        "generated_unix": time.time(),
        "purpose": ("Can a perfect physical belief change or improve the frozen pi0.5 policy? "
                    "The residual is a fixed diagnostic rule, NOT a trained Adapter."),
        "envs": per,
        "aggregate": {
            "oracle_changes_action": oracle_changes,
            "estimated_changes_action": estimated_changes,
            "oracle_improves_any_physical_metric": oracle_improves,
            "estimated_improves_peak_force": estimated_improves,
            "any_success": anyf("any_condition_success"),
            "max_pi05_residual_norm": max([f.get("max_pi05_residual_norm") or 0.0
                                           for f in findings] or [0.0]),
            "n_state_env": len(comps),
            "oracle_peak_force_better_than_raw": better,
            "oracle_peak_force_worse_than_raw": worse,
            "estimated_peak_force_better_than_raw": est_better,
            "n_entered_any_condition": entered,
            "n_success_any_condition": success,
            "corr_abs_belief_gap_vs_oracle_est_action_difference": corr([p[0] for p in pairs], [p[1] for p in pairs]),
            "oracle_improvement_consistent": bool(better == len(comps)),
        },
        "status": ("PASS" if oracle_improves else "FAIL"),
        "strategy_status": ("FAIL" if entered == 0 and success == 0 else "PASS"),
    }
    if not oracle_changes:
        out["conclusion"] = ("Oracle belief does not change any executed action. The bottleneck is "
                             "before belief: the policy/executor or the residual rule has no authority.")
    elif not oracle_improves:
        out["conclusion"] = ("Oracle belief changes the action but improves no measured physical "
                             "quantity (peak force / depth / entry). The bottleneck is the policy or "
                             "the executor, not belief estimation.")
    else:
        out["conclusion"] = ("Oracle belief changes the action and improves peak force in %d/%d "
                             "state-env cases, but worsens it in %d/%d; entry=%d and success=%d across "
                             "all conditions. This PASSES the narrow decision-value criterion (an Oracle "
                             "can change and sometimes improve a physical quantity), but FAILS the "
                             "strategy-improvement criterion: perfect belief plus this fixed rule does "
                             "not produce insertion. The dominant bottleneck is the policy/executor and "
                             "the limited rule authority, not belief estimation alone." % (better, len(comps), worse, len(comps), entered, success))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(out, indent=1)[:8000])


if __name__ == "__main__":
    main()