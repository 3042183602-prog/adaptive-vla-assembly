#!/usr/bin/env python3
"""Finalize Review 2: separate the primary (peak-force argmin) criterion from the secondary
depth ordering, and add rank-correlation / rank-reversal diagnostics.

The depth values in the near-mouth scan are mostly negative (tip above the entrance plane), so
depth ordering alone is not evidence of a changed insertion optimum.  The report must not count
that as a force-optimum change.
"""
from __future__ import annotations

import argparse
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average ties
    for v in np.unique(x):
        idx = np.where(x == v)[0]
        if len(idx) > 1:
            ranks[idx] = ranks[idx].mean()
    return ranks


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra = ra - ra.mean(); rb = rb - rb.mean()
    den = np.linalg.norm(ra) * np.linalg.norm(rb)
    return float(np.dot(ra, rb) / den) if den > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(HERE))),
        "results", "M4_0", "decision_value_audit", "physics_changes_action"))
    args = ap.parse_args()
    main_path = os.path.join(args.dir, "physics_changes_action.json")
    report = json.load(open(main_path, encoding="utf-8"))
    force_changes, depth_changes = [], []
    for pair in report["pairs"]:
        for st in pair["states"]:
            cmp = st["comparison"]
            if "scan" not in cmp:
                continue
            sa, sb = cmp["scan"]["a"], cmp["scan"]["b"]
            fa = [x["peak_force_n"] for x in sa["candidates"]]
            fb = [x["peak_force_n"] for x in sb["candidates"]]
            da = [x["max_depth_mm"] for x in sa["candidates"]]
            db = [x["max_depth_mm"] for x in sb["candidates"]]
            names = [x["candidate"] for x in sa["candidates"]]
            f_same = sa["best_force"]["index"] == sb["best_force"]["index"]
            d_same = sa["best_depth"]["index"] == sb["best_depth"]["index"]
            reversals = 0
            for i in range(len(fa)):
                for j in range(i + 1, len(fa)):
                    if (fa[i] - fa[j]) * (fb[i] - fb[j]) < 0:
                        reversals += 1
            cmp["scan"]["best_force_same"] = bool(f_same)
            cmp["scan"]["best_depth_same"] = bool(d_same)
            cmp["scan"]["force_argmin_changes"] = bool(not f_same)
            cmp["scan"]["depth_argmin_changes"] = bool(not d_same)
            cmp["scan"]["spearman_peak_force"] = spearman(fa, fb)
            cmp["scan"]["spearman_max_depth"] = spearman(da, db)
            cmp["scan"]["n_pairwise_force_rank_reversals"] = int(reversals)
            cmp["scan"]["n_candidate_pairs"] = int(len(fa) * (len(fa) - 1) // 2)
            cmp["scan"]["force_span_a_n"] = float(max(fa) - min(fa))
            cmp["scan"]["force_span_b_n"] = float(max(fb) - min(fb))
            force_changes.append(not f_same)
            depth_changes.append(not d_same)
            # persist the enriched per-state file
            state_path = os.path.join(args.dir, "%s__%s.json" % (pair["id"], st["spec"]["name"]))
            if os.path.exists(state_path):
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump(st, f, indent=1)
                    f.write("\n")
    policy = []
    replay_final = []
    for pair in report["pairs"]:
        for st in pair["states"]:
            cmp = st["comparison"]
            if cmp["policy_rows"]:
                policy.append(cmp["policy_rows"][0]["action_delta"]["max_abs"])
            if cmp["replay_rows"]:
                replay_final.extend(abs(r["force_delta_n"]) for r in cmp["replay_rows"])
    report["summary"] = {
        "n_pairs": len(report["pairs"]),
        "n_states": sum(len(p["states"]) for p in report["pairs"]),
        "policy_action_max_abs_diff_t0": float(max(policy)) if policy else None,
        "policy_action_identical_t0": bool(policy and max(policy) <= 1e-6),
        "max_abs_force_delta_same_action_n": float(max(replay_final)) if replay_final else None,
        "n_scans": len(force_changes),
        "n_scans_force_argmin_changes": int(sum(force_changes)),
        "n_scans_depth_argmin_changes": int(sum(depth_changes)),
        "force_argmin_changes_any": bool(any(force_changes)),
        "depth_argmin_changes_any": bool(any(depth_changes)),
        "primary_criterion": "argmin peak contact force over 13 lateral candidates",
        "secondary_criterion": "argmax max depth; only meaningful if a candidate actually enters",
        "premise_negated": bool((not any(force_changes)) and policy
                                and max(policy) <= 1e-6),
    }
    report["pairs"][0]["states"][0].setdefault("note", "")
    report["status"] = "PASS" if report["summary"]["force_argmin_changes_any"] else "FAIL"
    with open(main_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    parent = os.path.dirname(args.dir)
    with open(os.path.join(parent, "physics_changes_action.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
        f.write("\n")
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()