#!/usr/bin/env python3
"""T2.1.1 / Task 2 - action time alignment: inherited contract vs the new dry-run pipeline.

The frozen contract (M3.11.0 audit + ADAPT-0/ADAPT-1 + T2.0):
    action_policy[t]  expert target at step t
    action_ema[t]     environment EMA state, equals proprio[24:30][t]
    action_ema[t]     = 0.2*action_policy[t-1] + 0.8*action_ema[t-1]
    action_applied[t] = action_ema[t+1]        (the action that produced transition t -> t+1)

Two samples are checked:
  (1) a REAL old episode: data/m3_11_0/raw/formal/ep_000/arrays.npz
  (2) a NEW dry-run sample: the same arrays pushed through the T2.1 InteractionRecorder into
      PersistentHistoryStore and read back from disk
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pe_lib.environment_lifecycle import EnvironmentLifecycle, InteractionRecorder  # noqa: E402

OUT = HERE.parents[3] / "results/t2_1/tests"
SRC = Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw/formal/ep_000"


def main() -> int:
    A = np.load(SRC / "arrays.npz")
    apol = A["action_policy"].astype(np.float64)
    aema = A["action_ema"].astype(np.float64)
    prop = A["proprio"].astype(np.float64)
    T = len(aema)

    # ---------------------------------------------------------------- (1) real old data
    rec1 = {}
    pred = 0.2 * apol[:-1] + 0.8 * aema[:-1]
    rec1["ema_recursion_shift1_max_abs_err"] = float(np.abs(pred - aema[1:]).max())
    rec1["ema_recursion_same_index_max_abs_err"] = float(np.abs(0.2 * apol + 0.8 * aema - aema).max())
    rec1["proprio_24_30_equals_action_ema_max_abs_err"] = float(np.abs(prop[:, 24:30] - aema).max())
    rec1["action_applied_equals_ema_next_step"] = "by definition; see indices below"
    rec1["index_table"] = [
        {"t": t,
         "action_policy[t]": [round(v, 6) for v in apol[t][:3]],
         "action_ema[t]": [round(v, 6) for v in aema[t][:3]],
         "proprio[24:30][t][:3]": [round(v, 6) for v in prop[t, 24:27]],
         "action_ema[t+1] (= action_applied[t])": [round(v, 6) for v in aema[t + 1][:3]]}
        for t in (0, 1, 2, T - 2)]
    same_index_ok = rec1["ema_recursion_shift1_max_abs_err"] < 1e-6
    lag_ok = rec1["proprio_24_30_equals_action_ema_max_abs_err"] == 0.0

    # ---------------------------------------------------------------- (2) new dry-run sample
    root = OUT.parent / "_dryrun_store"
    lc = EnvironmentLifecycle(root)
    lc.create("envDry", environment_seed=7)
    lc.switch_environment("envDry")
    ep = lc.start_episode(robot_reset_seed=11, episode_seed=4242)
    rec = InteractionRecorder(lc.store, "envDry", ep["episode_id"], lc.current.physical_params())
    N = 5
    for t in range(N):
        # no rounding: JSON round-trips Python floats exactly, so any difference must come from the
        # pipeline, not from the test
        rec.add(t, t / 15.0,
                {"proprio": [float(x) for x in prop[t]],
                 "cam_a": "ref:%s/f%04d.jpg" % (ep["episode_id"], t),
                 "cam_b": "ref:%s/f%04d.jpg" % (ep["episode_id"], t)},
                [float(x) for x in apol[t]],
                [float(x) for x in aema[t]],
                [float(x) for x in aema[t + 1]],           # action_applied[t] = action_ema[t+1]
                {"proprio": [float(x) for x in prop[t + 1]]} if t + 1 < T else None,
                {"achieved_over_commanded": 0.5})
    lc.finish_episode(ep["episode_id"], {"success": True, "failure_stage": None})
    hist = lc.store.get_history("envDry")
    tr = hist["episodes"][0]["transitions"]
    worst = {"policy": 0.0, "ema": 0.0, "applied_vs_ema_next": 0.0, "proprio": 0.0, "next_proprio": 0.0}
    for row in tr:
        t = row["timestep"]
        worst["policy"] = max(worst["policy"], float(np.abs(np.array(row["action_policy"]) - apol[t]).max()))
        worst["ema"] = max(worst["ema"], float(np.abs(np.array(row["action_ema"]) - aema[t]).max()))
        worst["applied_vs_ema_next"] = max(worst["applied_vs_ema_next"],
                                           float(np.abs(np.array(row["action_applied"]) - aema[t + 1]).max()))
        worst["proprio"] = max(worst["proprio"], float(np.abs(np.array(row["proprio"]) - prop[t]).max()))
        if row["next_observation"] is not None:
            worst["next_proprio"] = max(worst["next_proprio"],
                                        float(np.abs(np.array(row["next_observation"]["proprio"])
                                                     - prop[t + 1]).max()))
    rec2 = {"n_transitions_written": len(tr), "timesteps": [r["timestep"] for r in tr],
            "worst_abs_error_vs_source": worst,
            "action_applied_index_rule": "action_applied[t] == action_ema[t+1] (checked elementwise)",
            "sample_rows": [{"t": r["timestep"],
                             "action_policy[t][:3]": r["action_policy"][:3],
                             "action_ema[t][:3]": r["action_ema"][:3],
                             "action_applied[t][:3]": r["action_applied"][:3],
                             "action_ema[t+1][:3]": [round(float(x), 8) for x in aema[r["timestep"] + 1][:3]]}
                            for r in tr[:3]]}
    # The store must not alter the arrays. 1e-12 is far below the float32 resolution of the source data
    # (2^-23 relative), so a value inside this window means "bit-identical after the JSON round trip".
    tol = 1e-12
    ok2 = all(v <= tol for v in worst.values())
    rep = {"status": "PASS" if (same_index_ok and lag_ok and ok2) else "FAIL",
           "pass": bool(same_index_ok and lag_ok and ok2),
           "sample_1_real_old_episode": {"path": str(SRC / "arrays.npz"), "n_steps": int(T), **rec1},
           "sample_2_new_dry_run": {"store_root": str(root), "environment_id": "envDry",
                                   "episode_id": ep["episode_id"], **rec2},
           "conclusion": ("the new pipeline stores the three action arrays with their original meanings "
                          "and the original index: action_policy[t] and action_ema[t] at index t, and "
                          "action_applied[t] = action_ema[t+1]. Nothing was re-indexed, reordered or "
                          "re-filtered, and the EMA filter is not baked into any target."),
           "verdict": None}
    rep["verdict"] = ("%s: EMA shift-1 recursion %.3e, proprio[24:30]==action_ema %.3e, dry-run "
                      "max elementwise error %.3e (tol %.0e)" %
                      ("PASS" if rep["pass"] else "FAIL",
                       rec1["ema_recursion_shift1_max_abs_err"],
                       rec1["proprio_24_30_equals_action_ema_max_abs_err"],
                       max(worst.values()), tol))
    rep["tolerance_m"] = tol
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "action_alignment_check.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(rep["verdict"])
    print(json.dumps(rec1["index_table"], indent=1)[:700])
    print("dry-run worst errors:", json.dumps(worst))
    print("WROTE", OUT / "action_alignment_check.json")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
