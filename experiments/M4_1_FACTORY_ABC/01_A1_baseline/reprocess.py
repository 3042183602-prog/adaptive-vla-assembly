#!/usr/bin/env python3
"""Recompute M4.1 Stage 1 episode summaries from the saved step JSONL.

This exists because the failure-stage thresholds are a post-hoc descriptive layer, not part of
the executed control or the official success rule.  The raw env.step data (JSONL) is never
modified.  It also makes the stage definition explicit after the run:

    Approach        max depth < -5 mm (never reached the mouth-plane vicinity)
    Alignment       reached the mouth plane but neither aligned (depth>=-2 mm, lateral<=1.0 mm)
                    nor made an acceptable mouth contact (force>0.2 N, lateral<=5.5 mm)
    First Contact   aligned or acceptable mouth contact, but never >=1 mm inside the bore
    Insertion       >=1 mm inside the bore, but max inside-bore depth <24 mm
    Final Completion >=24 mm inside the bore but official success never true
    Success         official success true (failure_stage null)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from stage import aggregate, episode_summary


def jd(obj):
    if isinstance(obj, dict):
        return {str(k): jd(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jd(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jd(obj), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()
    out = Path(args.out_dir)
    seeds_doc = json.loads(Path(args.seeds).read_text(encoding="utf-8"))
    seeds = [int(x) for x in seeds_doc["seeds"]]

    summaries = []
    initial_states = []
    for ep in range(args.episodes):
        stem = "a1_baseline_ep%03d" % ep
        jp = out / (stem + ".json")
        lp = out / (stem + ".jsonl")
        if not jp.exists() or not lp.exists():
            print("[skip] missing " + stem, flush=True)
            continue
        doc = json.loads(jp.read_text(encoding="utf-8"))
        old = doc["summary"]
        rows = [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]
        payload = {
            "episode_id": old.get("episode_id", ep),
            "seed": old.get("seed", seeds[ep]),
            "max_steps": old.get("max_steps", len(rows)),
            "wall_seconds": doc.get("wall_seconds", old.get("completion_time_wall_s")),
            "success": bool(old.get("success", False)),
            "ema_contract_max_abs": old.get("ema_contract_max_abs"),
            "rows": rows,
        }
        s = episode_summary(payload, 1.0 / 15.0)
        s["shadow"] = old.get("shadow")
        s["initial_checks"] = old.get("initial_checks")
        s["wall_seconds"] = doc.get("wall_seconds", old.get("completion_time_wall_s"))
        s["steps_executed"] = len(rows)
        s["recomputed_summary"] = True
        doc["summary"] = s
        write_json(jp, doc)
        summaries.append(s)
        initial_states.append(doc.get("initial"))
        print("[ok] %s success=%s stage=%s depth=%s lat=%s"
              % (stem, s["success"], s["failure_stage"], s["insertion_depth_mm"],
                 s["lateral_error_mm"]), flush=True)

    agg = aggregate(summaries, seeds[:len(summaries)])
    run_meta = {}
    rp = out / "run_meta.json"
    if rp.exists():
        run_meta = json.loads(rp.read_text(encoding="utf-8"))
    payload = {
        "experiment": "M4.1 Stage1 A1 baseline",
        "n_episodes_completed": len(summaries),
        "n_episodes_planned": len(seeds),
        "success": {"n": sum(1 for s in summaries if s["success"]),
                    "rate": (sum(1 for s in summaries if s["success"]) / len(summaries)
                             if summaries else None)},
        "failure_stage_distribution": agg["failure_stage_distribution"],
        "aggregate": agg,
        "episodes": summaries,
        "initial_states": initial_states,
        "seeds": seeds,
        "run_meta": run_meta,
        "stage_rules": {
            "Approach": "max depth < -5 mm (never reached mouth-plane vicinity)",
            "Alignment": "reached mouth plane but neither aligned (lateral<=1.0 mm) nor acceptable mouth contact (lateral<=5.5 mm, F>0.2 N)",
            "First Contact": "aligned or acceptable mouth contact, but never >=1 mm inside bore",
            "Insertion": ">=1 mm inside bore, max inside-bore depth <24 mm",
            "Final Completion": ">=24 mm inside bore but official success never true",
            "Success": "official success true (failure_stage null)",
            "note": "descriptive only; official success is unchanged and remains primary",
        },
        "measurement": {"peg_tip": "held_pos (lower face, 32.306 mm below fingertip at seed 20270601)",
                        "check_rot": False,
                        "official_success_is_primary": True,
                        "legacy_fingertip_depth_kept_only_as_audit": True},
        "caveat": ("vision channel is a real M3.12.1 recording, not a render of the current "
                   "simulator state; state/action loop is closed-loop and real"),
        "recomputed_unix": time.time(),
    }
    write_json(out / "summary.json", payload)
    write_json(out / "initial_states.json", initial_states)
    write_json(out / "shadow_summary.json", {
        "per_episode": [s.get("shadow") for s in summaries],
        "all_candidate_not_executed": all(
            (s.get("shadow", {}).get("candidate_not_executed_all", True)) for s in summaries),
    })
    print(json.dumps({"n": len(summaries), "stages": agg["failure_stage_distribution"],
                      "success": payload["success"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
