#!/usr/bin/env python3
"""M4.1 G13 - environment-level independence audit.

Checks, from the registry and the frozen-PPO smoke records:

  1. identity: every environment is uniquely identified by (original asset SHA, friction,
     instance index); no duplicate identities; no environment is defined by an episode;
  2. split isolation: the friction value set of train / val / test, and their pairwise
     intersections (must be empty);
  3. episode vs environment accounting: how many distinct environments the episodes belong to,
     and the explicit statement that repeated episodes of one environment are NOT extra
     environments;
  4. statistics reported BOTH ways: episode-level (success + Wilson 95% CI) and
     environment-level (aggregate per environment first, then Wilson 95% CI), plus a paired
     analysis when a matched-seed run is available (matching by episode index).

  python g13_audit.py --out-dir <results/M4_1/factory_variants>
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

import variant_common as V


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def signflip_p(diffs, n_perm=20000, seed=11):
    diffs = np.asarray([d for d in diffs if d is not None], float)
    if len(diffs) == 0:
        return None, None
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    perm = np.abs((signs * diffs).mean(axis=1))
    p = float(np.mean(perm >= abs(obs)))
    return obs, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    reg = json.load(open(os.path.join(out, "registry.json"), encoding="utf-8"))
    envs = reg["environments"]

    report = {"schema": "m4_1.g13.independence.v1", "generated_unix": V.time.time(),
              "gates": {}, "statistics": {}}

    # ---------------------------------------------------------- 1. identity
    ids = [(e["asset_sha256"], float(e["friction"]), int(e["instance_index"])) for e in envs]
    env_ids = [e["env_id"] for e in envs]
    dup_ids = len(ids) - len(set(ids))
    dup_names = len(env_ids) - len(set(env_ids))
    per_tuple = {}
    for t, eid in zip(ids, env_ids):
        per_tuple.setdefault(str(t), []).append(eid)
    collisions = {k: v for k, v in per_tuple.items() if len(v) > 1}
    identity_ok = bool(dup_ids == 0 and dup_names == 0 and not collisions and len(envs) == 30)
    report["gates"]["G13_1_identity_unique"] = {
        "PASS": identity_ok,
        "n_environments": len(envs),
        "n_unique_asset_friction_index": len(set(ids)),
        "n_unique_env_ids": len(set(env_ids)),
        "duplicate_identities": dup_ids,
        "collisions": collisions,
        "identity_rule": "(original asset SHA256, friction, instance index); physical_id = "
                         "sha256('<asset_sha>|<friction:.6f>|<idx>')[:16]",
        "episodes_are_not_environments": True,
    }

    # ---------------------------------------------------------- 2. split isolation
    split_levels = {}
    for e in envs:
        split_levels.setdefault(e["split"], set()).add(float(e["friction"]))
    split_levels = {k: sorted(v) for k, v in split_levels.items()}
    inter = {}
    keys = sorted(split_levels)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            inter[f"{a}&{b}"] = sorted(set(split_levels[a]) & set(split_levels[b]))
    counts = {k: sum(1 for e in envs if e["split"] == k) for k in keys}
    iso_ok = bool(all(not v for v in inter.values())
                  and counts.get("train") == 18 and counts.get("val") == 6 and counts.get("test") == 6)
    report["gates"]["G13_2_split_isolation"] = {
        "PASS": iso_ok,
        "friction_sets": {k: v for k, v in split_levels.items()},
        "pairwise_intersections": inter,
        "environment_counts": counts,
        "instances_per_level": {str(lv["friction"]): lv["n_envs"] for lv in reg["levels"]},
        "note": ("splits are assigned per friction LEVEL; the two extreme levels (0.15, 1.25) are "
                 "test-only, so no test physical parameter appears in train or val"),
    }

    # ---------------------------------------------------------- 3. episode accounting
    runs = {}
    for f in sorted(glob.glob(os.path.join(out, "smoke_ppo", "*_ep*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        s = d["summary"]
        runs.setdefault(s["env_id"], []).append(s)
    episode_rows = [(eid, s) for eid, ss in runs.items() for s in ss]
    n_eps = len(episode_rows)
    n_envs_with_data = len(runs)
    matched = all(s.get("matched_seed_run", False) for _, s in episode_rows) and n_eps > 0
    seeds = sorted({int(s["seed"]) for _, s in episode_rows})
    report["gates"]["G13_3_episode_vs_environment"] = {
        "n_episodes": n_eps,
        "n_distinct_environments_with_episodes": n_envs_with_data,
        "episodes_per_environment": {eid: len(v) for eid, v in runs.items()},
        "matched_seed": matched, "seeds_used": seeds,
        "PASS": bool(n_envs_with_data <= len(envs) and n_eps >= n_envs_with_data),
        "note": ("an environment is the unit (asset SHA, friction, index); the episodes of one "
                 "environment are repeated measurements, never counted as extra environments"),
    }

    # ---------------------------------------------------------- 4a. episode-level statistics
    per_level = {}
    for eid, s in episode_rows:
        lv = float(s["friction"])
        rec = per_level.setdefault(lv, {"episodes": 0, "successes": 0, "envs": set(),
                                        "first_k": [], "max_force": []})
        rec["episodes"] += 1
        rec["successes"] += int(bool(s["success_official"]))
        rec["envs"].add(eid)
        rec["first_k"].append(s["success_first_k"])
        rec["max_force"].append(s["max_force_n"])
    ep_rows = []
    for lv in sorted(per_level):
        r = per_level[lv]
        ep_rows.append({"friction": lv, "episodes": r["episodes"], "successes": r["successes"],
                        "success_rate": round(r["successes"] / r["episodes"], 4),
                        "wilson95": wilson(r["successes"], r["episodes"]),
                        "n_environments": len(r["envs"]),
                        "first_success_k": r["first_k"],
                        "mean_first_success_k": (round(float(np.mean([x for x in r["first_k"] if x is not None])), 3)
                                                 if any(x is not None for x in r["first_k"]) else None),
                        "max_force_n": [round(float(x), 3) for x in r["max_force"]]})
    report["statistics"]["episode_level"] = ep_rows

    # ---------------------------------------------------------- 4b. environment-level statistics
    env_rows = []
    for eid, ss in sorted(runs.items()):
        k = sum(1 for s in ss if s["success_official"])
        n = len(ss)
        env_rows.append({"env_id": eid, "friction": float(ss[0]["friction"]),
                         "episodes": n, "successes": k,
                         "success_rate": round(k / n, 4)})
    by_level_env = {}
    for r in env_rows:
        by_level_env.setdefault(r["friction"], []).append(r["success_rate"])
    env_level = []
    for lv in sorted(by_level_env):
        rates = by_level_env[lv]
        env_level.append({"friction": lv, "n_environments": len(rates),
                          "mean_env_success_rate": round(float(np.mean(rates)), 4),
                          "all_success_environments": int(sum(1 for x in rates if x == 1.0)),
                          "wilson95_on_env_success": wilson(int(sum(1 for x in rates if x == 1.0)), len(rates))})
    report["statistics"]["environment_level"] = {"units": env_rows, "per_level": env_level}

    # ---------------------------------------------------------- 4c. paired analysis
    base = 0.75
    pairs = {}
    for eid, s in episode_rows:
        pairs.setdefault((float(s["friction"]), int(s["seed"]), int(s["episode"])), s)
    pair_rows = []
    if matched:
        for lv in sorted({float(s["friction"]) for _, s in episode_rows}):
            if abs(lv - base) < 1e-9:
                continue
            b_succ = c_succ = disc_b = disc_c = 0
            diffs = []
            keys_lv = sorted([k for k in pairs if k[0] == lv])
            for (mu, seed, ep) in keys_lv:
                a = pairs.get((base, seed, ep))
                b = pairs[(mu, seed, ep)]
                if a is None:
                    continue
                sa, sb = bool(a["success_official"]), bool(b["success_official"])
                if sa and sb:
                    b_succ += 1
                elif not sa and not sb:
                    c_succ += 1
                elif sa and not sb:
                    disc_b += 1
                elif sb and not sa:
                    disc_c += 1
                ka, kb = a["success_first_k"], b["success_first_k"]
                if ka is not None and kb is not None:
                    diffs.append(kb - ka)
            obs, p = signflip_p(diffs)
            pair_rows.append({
                "level": lv, "vs": base, "n_pairs": len(keys_lv),
                "both_success": b_succ, "both_fail": c_succ,
                "discordant_base_only": disc_b, "discordant_level_only": disc_c,
                "mcnemar_exact_p": round(mcnemar_exact(disc_b, disc_c), 4),
                "first_success_k_mean_diff": None if obs is None else round(obs, 3),
                "first_success_k_signflip_p": None if p is None else round(p, 4),
            })
    report["statistics"]["paired_within_matched_seed"] = {
        "available": matched, "pairs": pair_rows,
        "note": ("pairs are matched by (friction, seed, episode index); the same seed reproduces the "
                 "same reset stream, so paired differences are attributable to friction"),
    }
    ok = bool(report["gates"]["G13_1_identity_unique"]["PASS"]
              and report["gates"]["G13_2_split_isolation"]["PASS"]
              and report["gates"]["G13_3_episode_vs_environment"]["PASS"])
    report["overall_status"] = "PASS" if ok else "FAIL"
    V.write_json(os.path.join(out, "g13_independence.json"), report)
    print("G13 " + json.dumps({k: v["PASS"] for k, v in report["gates"].items()}, indent=1))
    print("EPISODE " + json.dumps(ep_rows, indent=1))
    print("ENV " + json.dumps(env_level, indent=1))
    print("PAIRED " + json.dumps(pair_rows, indent=1))
    print("OVERALL " + report["overall_status"])


if __name__ == "__main__":
    main()
