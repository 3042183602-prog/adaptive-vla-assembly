#!/usr/bin/env python3
"""T3 evidence extraction from the saved M4.1 Stage 1 JSONL (read-only).

Answers, without changing any control or success logic:
  * Did A1 reach the hole/chamfer, or only the block top?
  * First contact step/lateral/depth and post-contact depth gain per episode.
  * Did any episode enter the bore (lateral <=1 mm, depth >=1 mm)?
  * e_x / e_R / tracking ratio / joint margin / EMA / env-clip rates, split into
    pre-contact and contact windows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stage import trajectory


def stats(vals):
    v = [float(x) for x in vals if x is not None and np.isfinite(float(x))]
    if not v:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    a = np.asarray(v)
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = Path(args.out_dir)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    episodes = []
    all_pre, all_contact, all_rows = [], [], []
    for ep in summary["episodes"]:
        epi = int(ep["episode_id"])
        rows = [json.loads(x) for x in
                (out / ("a1_baseline_ep%03d.jsonl" % epi)).read_text(encoding="utf-8").splitlines()
                if x.strip()]
        traj = trajectory(rows)
        min_state = min(traj, key=lambda t: t[1]["lateral_mm"]) if traj else None
        max_inside = None
        for k, s, phase in traj:
            if s["lateral_mm"] <= 1.0:
                if max_inside is None or s["depth_mm"] > max_inside["depth_mm"]:
                    max_inside = {"k": k, "depth_mm": s["depth_mm"],
                                  "lateral_mm": s["lateral_mm"], "phase": phase}
        ck = ep.get("first_contact_k")
        pre = [r for r in rows if (ck is None or int(r["k"]) < int(ck))]
        contact = [r for r in rows if (ck is not None and int(r["k"]) >= int(ck)
                                       and (r.get("state_after") or {}).get("in_contact"))]
        all_pre.extend(pre)
        all_contact.extend(contact)
        all_rows.extend(rows)

        def vals(rs, path):
            outv = []
            for r in rs:
                cur = r
                for key in path:
                    if isinstance(cur, dict):
                        cur = cur.get(key)
                    else:
                        cur = None
                        break
                outv.append(cur)
            return outv

        def action_abs(rs):
            return [max(abs(float(x)) for x in r["action"]["base_action"]) for r in rs]

        episodes.append({
            "episode_id": epi, "seed": ep["seed"], "failure_stage": ep["failure_stage"],
            "success": ep["success"], "reward": ep["reward"], "steps": ep["steps"],
            "wall_seconds": ep["completion_time_wall_s"],
            "first_contact_k": ck,
            "first_contact_lateral_mm": ep["first_contact_lateral_mm"],
            "first_contact_depth_mm": ep["first_contact_depth_mm"],
            "first_contact_outside_bore": ep["first_contact_outside_bore"],
            "post_contact_depth_gain_mm": ep["post_contact_depth_gain_mm"],
            "contact_ok": ep["contact_ok"], "aligned_at_mouth": ep["aligned_at_mouth"],
            "inserted_ge_1mm": ep["inserted_ge_1mm"],
            "min_lateral_mm": ep["lateral_error_mm"],
            "min_lateral_k": (min_state[0] if min_state else None),
            "min_lateral_depth_mm": (min_state[1]["depth_mm"] if min_state else None),
            "max_inside_bore": max_inside,
            "n_contact_steps": ep["n_contact_steps"],
            "n_contact_steps_outside_bore": ep["n_contact_steps_outside_bore"],
            "peak_force_n": ep["peak_force_n"],
            "force_integral_n_s": ep["force_integral_n_s"],
            "e_x_median_mm": ep["e_x_mm"]["median"],
            "e_x_max_mm": ep["e_x_mm"]["max"],
            "e_R_median_deg": ep["e_R_deg"]["median"],
            "e_R_max_deg": ep["e_R_deg"]["max"],
            "tracking_ratio_median": ep["tracking_ratio"]["median"],
            "joint_margin_min_rad": ep["joint_limit_margin_rad"]["min"],
            "n_env_clip_steps": ep["n_env_clip_steps"],
            "n_action_box_violations": ep["n_action_unit_box_violations"],
        })

    def window(rs):
        return {
            "n_rows": len(rs),
            "e_x_mm": stats([r.get("tracking", {}).get("e_x_mm") for r in rs]),
            "e_R_deg": stats([r.get("tracking", {}).get("e_R_deg") for r in rs]),
            "tracking_ratio": stats([r.get("tracking", {}).get("tracking_ratio") for r in rs]),
            "commanded_delta_mm": stats([r.get("target", {}).get("applied_target_delta_mm")
                                         for r in rs]),
            "joint_margin_rad": stats([(r.get("state_after") or r.get("state_before") or {})
                                       .get("joint_limit_margin_rad") for r in rs]),
            "ema_lag_norm": stats([r.get("action", {}).get("ema_lag_norm") for r in rs]),
            "base_abs_max": stats([max(abs(float(x)) for x in r["action"]["base_action"])
                                   for r in rs]),
            "base_z": stats([float(r["action"]["base_action"][2]) for r in rs]),
            "env_clip_steps": int(sum(1 for r in rs
                                      if r.get("target", {}).get("env_pos_clip_count", 0) > 0)),
            "box_violations": int(sum(1 for r in rs
                                      if r.get("action", {}).get("base_exceeds_unit_box"))),
        }

    mouth = [e for e in episodes if e["contact_ok"]]
    outside = [e for e in episodes if e["first_contact_k"] is not None and not e["contact_ok"]]
    no_contact = [e for e in episodes if e["first_contact_k"] is None]
    payload = {
        "experiment": "M4.1 Stage1 A1 baseline - T3 evidence",
        "n_episodes": len(episodes),
        "failure_stage_distribution": summary["failure_stage_distribution"],
        "contact_summary": {
            "n_ever_in_contact": int(sum(e["first_contact_k"] is not None for e in episodes)),
            "n_no_contact": len(no_contact),
            "n_contact_at_mouth_or_chamfer": len(mouth),
            "n_contact_outside_bore": len(outside),
            "n_aligned_at_mouth": int(sum(e["aligned_at_mouth"] for e in episodes)),
            "n_inserted_ge_1mm": int(sum(e["inserted_ge_1mm"] for e in episodes)),
            "n_inside_bore_state": int(sum(e["max_inside_bore"] is not None for e in episodes)),
            "first_contact_k": stats([e["first_contact_k"] for e in episodes]),
            "first_contact_lateral_mm": stats([e["first_contact_lateral_mm"] for e in episodes]),
            "first_contact_depth_mm": stats([e["first_contact_depth_mm"] for e in episodes]),
            "post_contact_depth_gain_mm": stats([e["post_contact_depth_gain_mm"] for e in episodes]),
            "min_lateral_mm": stats([e["min_lateral_mm"] for e in episodes]),
        },
        "insertion_summary": {
            "n_episodes_with_any_state_lateral_le_1mm": int(sum(
                e["max_inside_bore"] is not None for e in episodes)),
            "n_episodes_with_insertion_ge_1mm": int(sum(e["inserted_ge_1mm"] for e in episodes)),
            "max_inside_bore_depth_mm": stats([e["max_inside_bore"]["depth_mm"]
                                               for e in episodes if e["max_inside_bore"]]),
            "note": ("insertion_depth_mm is null for every episode: no measured state had "
                     "lateral <= 1.0 mm. Overall depth can be large because the peg descends "
                     "outside the block; that is not insertion."),
        },
        "action_interface": {
            "all_rows": window(all_rows),
            "pre_contact": window(all_pre),
            "contact_window": window(all_contact),
            "n_env_clip_steps_all": int(sum(e["n_env_clip_steps"] for e in episodes)),
            "n_env_clip_steps_total_rows": len(all_rows),
            "n_action_box_violations_total": int(sum(
                e["n_action_box_violations"] for e in episodes)),
            "n_bridge_would_clamp": summary["aggregate"].get("n_bridge_would_clamp"),
            "final_equals_base_all": summary["aggregate"].get("final_equals_base_all_episodes"),
            "ema_contract_max_abs": max((e.get("ema_contract_max_abs") or 0.0)
                                        for e in summary["episodes"]),
        },
        "episodes": episodes,
    }
    op = Path(args.out) if args.out else out / "analysis.json"
    op.write_text(json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                  encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("contact_summary", "insertion_summary")},
                     indent=1, ensure_ascii=False), flush=True)
    print("wrote " + str(op), flush=True)


if __name__ == "__main__":
    main()
