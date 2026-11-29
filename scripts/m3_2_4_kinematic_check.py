#!/usr/bin/env python3
"""M3.2.4: how much of the prediction skill is trivial kinematics?

The 30-D proprio already contains the joint and end-effector velocities, and one
control step is 1/15 s. So "Delta position ~= velocity * dt" is a free baseline that
needs no learning at all. This script measures that ceiling per target block so the
report can separate *kinematic bookkeeping* from *contact dynamics*.

Runs with numpy only (no torch, no GPU).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
from transition_dataset import TransitionDataset  # noqa: E402

OUT = ROOT / "data" / "m3_2_4" / "results"
OUT.mkdir(parents=True, exist_ok=True)

splits = json.loads((ROOT / "data" / "m3_2_4" / "splits.json").read_text(encoding="utf-8"))
STEP_DT = 1.0 / 15.0
BLOCKS = {"d_joint_pos": slice(0, 7), "d_joint_vel": slice(7, 14),
          "d_rotvec": slice(14, 17), "d_ee_linvel": slice(17, 20),
          "d_ee_angvel": slice(20, 23)}


def collect(episode_ids):
    proprio, target = [], []
    ds = TransitionDataset(ROOT / "data" / "m3_2_3_perturb", episode_ids)
    for ep in ds.episodes:
        proprio.append(ep["proprio"][:-1])
        target.append(ep["targets"])
    return np.concatenate(proprio, 0).astype(np.float64), np.concatenate(target, 0).astype(np.float64)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def fit_scalar(pred_block, true_block):
    """Least-squares scale (no bias) plus the scale that physics suggests."""
    denom = float((pred_block ** 2).sum())
    return float((pred_block * true_block).sum() / denom) if denom > 1e-18 else float("nan")


def main() -> int:
    report = {}
    for split in ("train", "val", "test"):
        p, t = collect(splits[split])
        jp, jv, quat, lin, ang = p[:, 0:7], p[:, 7:14], p[:, 14:18], p[:, 18:21], p[:, 21:24]
        pred_jp_dt = jv * STEP_DT
        pred_rot_dt = ang * STEP_DT
        k_jp = fit_scalar(pred_jp_dt, t[:, 0:7])
        k_rot = fit_scalar(pred_rot_dt, t[:, 14:17])
        analytic = np.zeros_like(t)
        analytic[:, 0:7] = jv * STEP_DT
        analytic[:, 14:17] = ang * STEP_DT
        fitted = np.zeros_like(t)
        fitted[:, 0:7] = pred_jp_dt * k_jp
        fitted[:, 14:17] = pred_rot_dt * k_rot
        block = {
            "samples": int(t.shape[0]),
            "zero_delta": {name: rmse(np.zeros_like(t[:, sl]), t[:, sl]) for name, sl in BLOCKS.items()},
            "kinematic_dt": {name: rmse(analytic[:, sl], t[:, sl]) for name, sl in BLOCKS.items()},
            "kinematic_fitted": {name: rmse(fitted[:, sl], t[:, sl]) for name, sl in BLOCKS.items()},
            "fitted_scales": {"d_joint_pos_per_rad_per_s": k_jp, "d_rotvec_per_rad_per_s": k_rot},
            "phys_rmse": {
                "zero_delta": rmse(np.zeros_like(t), t),
                "kinematic_dt": rmse(analytic, t),
                "kinematic_fitted": rmse(fitted, t),
            },
            "ee_rmse": {
                "zero_delta": rmse(np.zeros_like(t[:, 14:23]), t[:, 14:23]),
                "kinematic_dt": rmse(analytic[:, 14:23], t[:, 14:23]),
                "kinematic_fitted": rmse(fitted[:, 14:23], t[:, 14:23]),
            },
        }
        report[split] = block

    (OUT / "kinematic_baselines.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for split in ("train", "val", "test"):
        b = report[split]
        print("== %s (n=%d) ==" % (split, b["samples"]))
        print("  phys_rmse  zero=%.5f  kinematic_dt=%.5f  kinematic_fitted=%.5f" % (
            b["phys_rmse"]["zero_delta"], b["phys_rmse"]["kinematic_dt"], b["phys_rmse"]["kinematic_fitted"]))
        print("  ee_rmse    zero=%.5f  kinematic_dt=%.5f  kinematic_fitted=%.5f" % (
            b["ee_rmse"]["zero_delta"], b["ee_rmse"]["kinematic_dt"], b["ee_rmse"]["kinematic_fitted"]))
        print("  fitted scales: d_joint_pos=%.6f s, d_rotvec=%.6f s (physics would be %.6f)" % (
            b["fitted_scales"]["d_joint_pos_per_rad_per_s"],
            b["fitted_scales"]["d_rotvec_per_rad_per_s"], STEP_DT))
        for name in BLOCKS:
            print("    %-12s zero=%.5f  kin_dt=%.5f  kin_fit=%.5f" % (
                name, b["zero_delta"][name], b["kinematic_dt"][name], b["kinematic_fitted"][name]))
    print("WROTE", OUT / "kinematic_baselines.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
