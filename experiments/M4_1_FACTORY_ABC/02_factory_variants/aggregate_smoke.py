#!/usr/bin/env python3
"""M4.1 Stage 2 / T4 - aggregate the frozen-PPO smoke runs.

Writes results/M4_1/factory_variants/smoke_ppo.json and decides:
  T4a baseline reproduction : on the ORIGINAL friction 0.75 the frozen PPO still succeeds
                              (the M4.0-R reference is 10/10 on the same asset)
  T4b friction observability: the low / high friction variants show an observable difference
                              (success rate, final depth, or contact force) vs 0.75
If T4a fails the environment construction broke the frozen configuration -> FAIL (and the
geometry/success criterion must NOT be edited to "fix" it).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import variant_common as V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expected-episodes", type=int, default=2)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    reg = json.load(open(os.path.join(out, "registry.json"), encoding="utf-8"))
    by_id = {e["env_id"]: e for e in reg["environments"]}

    runs = {}
    for f in sorted(glob.glob(os.path.join(out, "smoke_ppo", "*_ep*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        s = d["summary"]
        runs.setdefault(s["env_id"], []).append(s)

    table = []
    for env_id, eps in sorted(runs.items()):
        eps = sorted(eps, key=lambda s: s["episode"])
        n = len(eps)
        succ = sum(1 for s in eps if s["success_official"])
        table.append({
            "env_id": env_id,
            "friction": by_id[env_id]["friction"],
            "split": by_id[env_id]["split"],
            "seed": by_id[env_id]["seed"],
            "episodes": n,
            "successes_official": succ,
            "success_rate": round(succ / n, 4) if n else None,
            "max_depth_mm": [s["max_depth_mm"] for s in eps],
            "min_lateral_mm": [s["min_lateral_mm"] for s in eps],
            "max_force_n": [s["max_force_n"] for s in eps],
            "first_success_k": [s["success_first_k"] for s in eps],
            "mean_first_success_k": (sum(s["success_first_k"] for s in eps) / n
                                     if all(s["success_first_k"] is not None for s in eps) else None),
            "reward_sum": [s["reward_sum"] for s in eps],
            "checkpoint_sha256": eps[0].get("checkpoint_sha256"),
            "asset_sha256": eps[0].get("asset_sha256"),
        })

    base = [r for r in table if abs(r["friction"] - 0.75) < 1e-9]
    others = [r for r in table if abs(r["friction"] - 0.75) >= 1e-9]
    t4a = bool(base and all(r["episodes"] >= args.expected_episodes and r["successes_official"] == r["episodes"]
                            for r in base))
    def mean(vals):
        vals = [v for v in vals if v is not None]
        return (sum(vals) / len(vals)) if vals else None

    diffs = []
    b = base[0] if base else None
    for r in others:
        if not b:
            continue
        depth_delta = None
        force_delta = None
        first_delta = None
        if r["max_depth_mm"] and b["max_depth_mm"]:
            depth_delta = round(max(r["max_depth_mm"]) - max(b["max_depth_mm"]), 4)
        if r["max_force_n"] and b["max_force_n"]:
            force_delta = round(max(r["max_force_n"]) - max(b["max_force_n"]), 4)
        if r["first_success_k"] and b["first_success_k"]:
            first_delta = round(mean(r["first_success_k"]) - mean(b["first_success_k"]), 3)
        diffs.append({"env_id": r["env_id"], "friction": r["friction"],
                      "success_rate": r["success_rate"],
                      "success_rate_delta_vs_075": (round(r["success_rate"] - b["success_rate"], 4)
                                                    if r["success_rate"] is not None and b["success_rate"] is not None else None),
                      "mean_first_success_k": mean(r["first_success_k"]),
                      "first_success_k_delta_vs_075": first_delta,
                      "max_depth_delta_mm_vs_075": depth_delta,
                      "max_force_delta_n_vs_075": force_delta})
    t4b = any((d["success_rate_delta_vs_075"] not in (None, 0))
              or (d["first_success_k_delta_vs_075"] is not None and abs(d["first_success_k_delta_vs_075"]) >= 5.0)
              or (d["max_depth_delta_mm_vs_075"] is not None and abs(d["max_depth_delta_mm_vs_075"]) >= 1.0)
              or (d["max_force_delta_n_vs_075"] is not None and abs(d["max_force_delta_n_vs_075"]) >= 1.0)
              for d in diffs)

    report = {
        "schema": "m4_1.factory_variants.smoke_ppo.v1",
        "generated_unix": V.time.time(),
        "protocol": ("frozen Factory.pth (not pi0.5), rl_games player, num_envs=1, max 149 steps, "
                     "official success = env._get_curr_successes(success_threshold) with check_rot=False, "
                     "episodes are not filtered and no seed is selected after the fact"),
        "reference": {"m4_0_r_original_hole": "10/10 success, max depth 24.92 mm",
                      "nominal_friction": 0.75},
        "table": table,
        "checks": {
            "T4a_baseline_0.75_success": {"PASS": t4a,
                                          "detail": [{"env_id": r["env_id"],
                                                      "successes": r["successes_official"],
                                                      "episodes": r["episodes"]} for r in base]},
            "T4b_friction_observable_difference": {"PASS": bool(t4b), "diffs_vs_0.75": diffs},
        },
    }
    ok = all(c["PASS"] for c in report["checks"].values())
    report["overall_status"] = "PASS" if ok else "FAIL"
    V.write_json(os.path.join(out, "smoke_ppo.json"), report)
    print("SMOKE " + json.dumps(report["checks"], indent=1))
    print("OVERALL " + report["overall_status"])


if __name__ == "__main__":
    main()
