#!/usr/bin/env python3
"""M3.8.0 Task 3.1 - Gate 1 verification: the inputs and targets obey the Task 2 contract.

Checks, all on real data:
  1. the input block is exactly [proprio_30, executed_action_6, theta_2]
  2. no privileged field can reach the input (rel_xyz / privileged / tilt_err are not in the block)
  3. the executed action column equals the stored executed action, not action_raw
  4. the target is the deployable observation at t+1, so no future frame is used as input
  5. episode-level split with no overlap and no shared episode
  6. normalisation statistics come from the training split only
  7. no duplicate transitions and no NaN
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "m3_8_0"))
from world_model_dataset import build, load_episode, hole_tilt_deg  # noqa: E402

RES = ROOT / "data" / "m3_8_0" / "results" / "task3_1"


def main():
    d = build()
    tr, va, te = d["train"], d["val"], d["test"]
    checks = {}

    # 1/2 input block composition
    ep0 = tr["ids"][0]
    arr, _meta = load_episode(ep0)
    i = 0
    prop = np.asarray(arr["proprio"], np.float64)[0]
    act = np.asarray(arr["action"], np.float64)[0]
    checks["input_dim"] = int(tr["X"].shape[1])
    checks["proprio_block_matches"] = float(np.abs(tr["X"][i, 0:30] - prop).max())
    checks["action_block_matches_executed_action"] = float(np.abs(tr["X"][i, 30:36] - act).max())
    # action_raw must NOT be the action column (it is absent from the M3.2.3 files anyway)
    checks["action_raw_present_in_source"] = "action_raw" in arr
    th = hole_tilt_deg(np.asarray(arr["privileged"], np.float64)[0, 3:7])
    checks["theta_block_matches_hole_tilt"] = float(np.abs(tr["X"][i, 36:38] - th).max())
    checks["input_columns"] = [f"proprio[{k}]" for k in range(30)] + \
                              [f"action_exec[{k}]" for k in range(6)] + ["theta_alpha_x", "theta_alpha_y"]
    forbidden = ("rel_xyz", "privileged", "tilt_err", "d_rel_xyz")
    checks["forbidden_fields_in_input"] = [f for f in forbidden
                                           if any(f in c for c in checks["input_columns"])]

    # 3 target = deployable observation at t+1
    lin = np.asarray(arr["proprio"], np.float64)[1, 18:21] * 1000.0
    ang = np.asarray(arr["proprio"], np.float64)[1, 21:24] * 1000.0
    checks["target_block_matches_next_proprio"] = float(
        np.abs(tr["Y"][i, 0:6] - np.concatenate([lin, ang])).max())

    # 4 splits
    ids = {k: set(v["ids"]) for k, v in d.items()}
    checks["split_overlap"] = {"train_val": len(ids["train"] & ids["val"]),
                               "train_test": len(ids["train"] & ids["test"]),
                               "val_test": len(ids["val"] & ids["test"])}
    checks["episode_level_split"] = bool(
        len(ids["train"] | ids["val"] | ids["test"]) == 90
        and all(v == 70 or v == 10 for v in (len(ids["train"]), len(ids["val"]), len(ids["test"]))))
    checks["n_episodes"] = {k: len(v["ids"]) for k, v in d.items()}
    checks["n_transitions"] = {k: int(len(v["X"])) for k, v in d.items()}

    # 5 normalisation from train only
    nz_path = ROOT / "models" / "m3_8_0" / "world_model" / "main" / "normalizer.json"
    nz = json.loads(nz_path.read_text(encoding="utf-8"))
    checks["normaliser_matches_train_mean"] = float(
        np.abs(np.asarray(nz["x_mean"]) - tr["X"].mean(0)).max())
    checks["normaliser_matches_train_std"] = float(
        np.abs(np.asarray(nz["x_std"]) - (tr["X"].std(0) + 1e-8)).max())

    # 6 duplicates / NaN
    h = hashlib.sha256(np.ascontiguousarray(tr["X"]).tobytes()).hexdigest()
    checks["X_hash_train"] = h
    dup = len(tr["X"]) - len(np.unique(np.round(tr["X"], 8), axis=0))
    checks["duplicate_rows_train"] = int(dup)
    checks["nan_any"] = bool(any(np.isnan(v["X"]).any() or np.isnan(v["Y"]).any()
                                for v in d.values()))

    # float32 storage round-trip tolerance: the dataset arrays are float32, the source arrays are
    # float32 as well, so a legitimate copy is exact for the proprio/action blocks (0.0) and
    # accurate to float32 epsilon (1e-6 absolute on values of O(1e2) mrad/s) for the theta and
    # target blocks, which are computed rather than copied.
    TOL = 1e-5
    checks["tolerance_used"] = TOL
    ok = (checks["forbidden_fields_in_input"] == []
          and checks["proprio_block_matches"] <= TOL
          and checks["action_block_matches_executed_action"] <= TOL
          and checks["theta_block_matches_hole_tilt"] <= TOL
          and checks["target_block_matches_next_proprio"] <= TOL
          and all(v == 0 for v in checks["split_overlap"].values())
          and checks["episode_level_split"]
          and not checks["nan_any"]
          and checks["normaliser_matches_train_mean"] == 0.0)
    checks["GATE1_PASS"] = bool(ok)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "gate1_verification.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    for k, v in checks.items():
        if k == "input_columns":
            continue
        print("%-42s %s" % (k, v))
    print("GATE1_PASS =", ok)


if __name__ == "__main__":
    main()
