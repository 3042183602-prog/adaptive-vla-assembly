#!/usr/bin/env python3
"""Aggregate per-environment Track A result folders into one index/summary.

Usage:
  python aggregate_results.py --root results/M4_0/trackA/a3_baseline --mode a3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--mode", required=True, choices=("a3", "shadow"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    root = Path(args.root)
    episodes = []
    for dpath in sorted(p for p in root.iterdir() if p.is_dir()):
        sp = dpath / "summary.json"
        jp = dpath / "index.json"
        if sp.exists():
            d = json.loads(sp.read_text(encoding="utf-8"))
            episodes.extend(d.get("episodes", []))
        elif jp.exists():
            d = json.loads(jp.read_text(encoding="utf-8"))
            episodes.extend(d.get("episodes", []))
    # also accept a single-directory summary
    if not episodes:
        sp = root / "summary.json"
        if sp.exists():
            episodes = json.loads(sp.read_text(encoding="utf-8")).get("episodes", [])
    by_env = {}
    for e in episodes:
        by_env.setdefault(e["environment_id"], []).append(e)
    per_env = {}
    for eid, es in sorted(by_env.items()):
        per_env[eid] = {
            "n_episodes": len(es),
            "n_success": int(sum(1 for e in es if e.get("success"))),
            "success_rate": float(np.mean([1.0 if e.get("success") else 0.0 for e in es])),
            "steps_mean": float(np.mean([e.get("steps_executed", 0) for e in es])),
            "max_contact_force_n_max": float(max(e.get("max_contact_force_n") or 0.0 for e in es)),
            "downstroke_mm_mean": float(np.mean([e.get("downstroke_mm") or 0.0 for e in es])),
            "lateral_mm_last_mean": float(np.mean([e.get("lateral_mm_last") or 0.0 for e in es])),
            "contact_episodes": int(sum(1 for e in es if e.get("ever_in_contact"))),
        }
    out = {
        "mode": args.mode,
        "root": str(root),
        "n_episodes": len(episodes),
        "n_success": int(sum(1 for e in episodes if e.get("success"))),
        "n_envs": len(by_env),
        "per_env": per_env,
        "episodes": episodes,
    }
    if args.mode == "shadow":
        out["shadow"] = {
            "belief_calls_total": int(sum(e.get("belief_calls", 0) for e in episodes)),
            "ood_rows_total": int(sum(e.get("ood_rows", 0) for e in episodes)),
            "candidate_not_executed_all": bool(all(e.get("candidate_not_executed_all", False)
                                                   for e in episodes)),
            "mu_first_mean": float(np.mean([e.get("belief_mu_first") or 0.0 for e in episodes])) if episodes else None,
            "mu_last_mean": float(np.mean([e.get("belief_mu_last") or 0.0 for e in episodes])) if episodes else None,
        }
    p = Path(args.out) if args.out else root / ("aggregate_%s.json" % args.mode)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("mode", "n_episodes", "n_success", "n_envs")}, indent=1))


if __name__ == "__main__":
    main()
