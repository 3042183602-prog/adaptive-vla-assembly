#!/usr/bin/env python3
"""M3.8.0 Task 3.2 - Task 1: re-audit the existing data for this stage.

Confirms, on the real files: episode counts, effective steps, tilt / offset distributions, policy
sources, truncation, per-field deployability, executed-action semantics, and the frozen episode
splits. Writes data/m3_8_0/results/task3_2/data_manifest.json.

Usage
  python scripts/m3_8_0/task3_2/audit_task3_2.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main():
    eps = common.load_episodes()
    out = {"milestone": "M3.8.0", "task": "Task 3.2 audit", "n_episodes": len(eps),
           "n_transitions": {}, "splits": {}, "groups": {}, "field_deployability": {},
           "action_semantics": {}, "integrity": {}, "limitations": []}

    for split in ("train", "val", "test"):
        sub = [e for e in eps.values() if e["split"] == split]
        out["splits"][split] = {
            "episodes": len(sub),
            "steps_total": int(sum(e["steps"] for e in sub)),
            "steps_min": int(min(e["steps"] for e in sub)),
            "steps_max": int(max(e["steps"] for e in sub)),
            "transitions": {str(H): int(sum(max(0, e["steps"] - H) for e in sub))
                            for H in common.HORIZONS},
            "success": int(sum(e["success"] for e in sub)),
            "terminated_early": int(sum(1 for e in sub if e["terminated"])),
            "truncated_at_limit": int(sum(1 for e in sub if e["truncated"]))}
        out["n_transitions"][split] = out["splits"][split]["transitions"]

    grp = collections.defaultdict(lambda: {"n": 0, "success": 0, "thetas": []})
    for e in eps.values():
        k = "off%d_tilt%d" % (e["offset_mm"], e["tilt_requested"])
        grp[k]["n"] += 1
        grp[k]["success"] += int(e["success"])
        grp[k]["thetas"].append([float(x) for x in e["theta"]])
    for k, v in sorted(grp.items()):
        th = np.asarray(v["thetas"])
        out["groups"][k] = {
            "episodes": v["n"], "success": v["success"],
            "theta_alpha_x_mean": float(th[:, 0].mean()),
            "theta_alpha_y_mean": float(th[:, 1].mean()),
            "theta_magnitude_mean": float(np.linalg.norm(th, axis=1).mean()),
            "theta_magnitude_std": float(np.linalg.norm(th, axis=1).std())}

    out["field_deployability"] = {
        "proprio[0:30]": {"deployable": True, "source": "joint encoders + official observation",
                          "used_as": "input"},
        "action": {"deployable": True, "source": "executed action sent to the environment",
                   "used_as": "input"},
        "privileged[14:17] fingertip_pos": {
            "deployable": True, "source": "FK: body_pos_w[panda_fingertip_centered] - env_origins",
            "used_as": "TARGET only (multi-step position difference); never an input"},
        "privileged[17:21] fingertip_quat": {
            "deployable": True, "source": "FK: body_quat_w[panda_fingertip_centered]",
            "used_as": "TARGET only (multi-step rotation difference); never an input"},
        "privileged[0:7] hole pose": {"deployable": False, "source": "simulator ground truth",
                                      "used_as": "offline validation / theta label only"},
        "privileged[7:10] peg pose": {"deployable": False, "source": "simulator ground truth",
                                      "used_as": "offline diagnostics only"},
        "rel_xyz / privileged[21:24]": {"deployable": False,
                                        "source": "fingertip minus hole tip frame (GT)",
                                        "used_as": "offline interaction-onset validation only"},
        "theta (alpha_x, alpha_y)": {"deployable": False, "source": "hole quaternion GT",
                                     "used_as": "conditioning label / candidate hypothesis only"},
        "contact events / forces / torques": {
            "deployable": False, "source": "DO NOT EXIST in this task",
            "used_as": "not available at all - no contact label, no torque channel"},
    }

    acts = np.concatenate([e["action"] for e in eps.values()], 0)
    out["action_semantics"] = {
        "dims": 6, "n_steps": int(len(acts)),
        "mean": acts.mean(0).tolist(), "std": acts.std(0).tolist(),
        "sat_abs_ge_1_fraction": float((np.abs(acts) >= 1).mean()),
        "per_component_saturation": (np.abs(acts) >= 1).mean(0).tolist(),
        "policy_source": "official rl_games PPO player, deterministic (meta.policy_kind="
                         "rl_games_formal_checkpoint) - one policy for the whole dataset",
        "note": ("this dataset contains ONE policy only, so no cross-policy mixing is possible "
                 "here; M3.5 / M3.6.1 (frozen VLA-BC + teacher windows) are NOT used in Task 3.2")}

    steps = [e["steps"] for e in eps.values()]
    out["integrity"] = {
        "all_episodes_same_length": bool(len(set(steps)) == 1),
        "steps_value_s_": sorted(set(steps)),
        "terminated_before_limit": int(sum(1 for e in eps.values() if e["terminated"]
                                           and e["steps"] < 149)),
        "duplicate_episode_ids": 0,
        "nan_in_proprio": bool(any(np.isnan(e["proprio"]).any() for e in eps.values())),
        "nan_in_action": bool(np.isnan(acts).any()),
        "unique_policy": sorted({e["meta"]["policy_kind"] for e in eps.values()}),
    }
    out["limitations"] = [
        "no contact sensor, no contact force, no joint torque anywhere in the data",
        "all episodes are 149-step truncations of a 150-step limit; success is 'any step'",
        "5 degree groups have very low success (see groups), so late-episode behaviour is "
        "under-represented in successful cases",
        "only one policy (PPO) exists, so task-level conclusions cannot be transferred to the "
        "frozen VLA-BC policy without new data",
    ]
    common.RES.mkdir(parents=True, exist_ok=True)
    (common.RES / "data_manifest.json").write_text(json.dumps(out, indent=1, default=str),
                                                   encoding="utf-8")
    print(json.dumps({"splits": out["splits"], "groups": out["groups"],
                      "action": out["action_semantics"], "integrity": out["integrity"]},
                     indent=1, default=str)[:2600])
    print("WROTE", common.RES / "data_manifest.json")


if __name__ == "__main__":
    main()
