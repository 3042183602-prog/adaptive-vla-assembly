#!/usr/bin/env python3
"""M3.8.0 Task 3.1 - transition dataset for the action-conditioned world model.

What this file guarantees (see configs/m3_8_0/observation.yaml and action.yaml):

  input   x_t = [proprio_30, action_exec_6, theta_2]        (38 dims)
  target  y_{t+1} = [delta_p_mm(3), delta_r_mrad(3)]        (6 dims)

  * proprio_30 is the audited deployable observation (joint encoders + official observation).
  * action_exec is the action that was really applied (never action_raw).
  * theta = (alpha_x, alpha_y) is the yaw-free hole tilt in degrees, taken from the simulator
    label. It is a CONDITIONING LABEL for training and an offline evaluation target. It is never
    an online observation.
  * delta_p / delta_r are reconstructed from proprio ALONE:
        ee_linvel_fd[t+1] = (fingertip_pos[t+1] - fingertip_pos[t]) / dt      (env source, line 147)
        ee_angvel_fd[t+1] = rotation_vector(q[t+1] * conj(q[t])) / dt         (env source, line 156)
    so they are physically measured responses, not the 0.02*a guess, and they need no privileged
    input at deployment. A privileged cross-check is done in --selfcheck and reported.

Splits come from data/m3_2_4/splits.json (episode level, whole perturbation groups held out).

Usage
  python scripts/m3_8_0/world_model_dataset.py --selfcheck
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"
EP_ROOT = DATA / "m3_2_3_perturb"
SPLITS = DATA / "m3_2_4" / "splits.json"
POS_SCALE = 0.02
ROT_SCALE = 0.097

ap = argparse.ArgumentParser()
ap.add_argument("--selfcheck", action="store_true")
args = ap.parse_args()

PROPRIO_SLICES = {
    "joint_pos": (0, 7), "joint_vel": (7, 14), "fingertip_quat": (14, 18),
    "ee_linvel": (18, 21), "ee_angvel": (21, 24), "prev_actions": (24, 30),
}
INPUT_LAYOUT = ("proprio[0:30] (=joint_pos, joint_vel, fingertip_quat, ee_linvel, ee_angvel, "
                "prev_actions) | action_exec[0:6] | theta[0:2]=(alpha_x_deg, alpha_y_deg)")
TARGET_LAYOUT = ("ee_linvel[t+1] mm/s [0:3] | ee_angvel[t+1] mrad/s [3:6]  "
                 "(achieved end-effector response; exactly the deployable observation at t+1)")


def rotvec_from_quats(q0, q1):
    """rotation vector of q1 * conj(q0); q are xyzw, shape [N,4] -> [N,3]."""
    q0 = q0 / np.linalg.norm(q0, axis=1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=1, keepdims=True)
    x0, y0, z0, w0 = q0.T
    x1, y1, z1, w1 = q1.T
    # conj(q0) = (-x0,-y0,-z0,w0)
    nx = w1 * (-x0) + x1 * w0 + y1 * (-z0) - z1 * (-y0)
    ny = w1 * (-y0) - x1 * (-z0) + y1 * w0 + z1 * (-x0)
    nz = w1 * (-z0) + x1 * (-y0) - y1 * (-x0) + z1 * w0
    nw = w1 * w0 - x1 * (-x0) - y1 * (-y0) - z1 * (-z0)
    dq = np.stack([nx, ny, nz, nw], axis=1)
    dq = dq / np.linalg.norm(dq, axis=1, keepdims=True)
    dq = np.where(dq[:, 3:4] < 0, -dq, dq)
    n = np.linalg.norm(dq[:, :3], axis=1)
    ang = 2.0 * np.arctan2(n, np.clip(dq[:, 3], -1.0, 1.0))
    s = np.where(n > 1e-9, ang / np.maximum(n, 1e-12), 0.0)
    return dq[:, :3] * s[:, None]


def hole_tilt_deg(hole_quat):
    """yaw-free tilt: (asin(z_x), asin(z_y)) of the hole z-axis, in degrees."""
    q = hole_quat / np.linalg.norm(hole_quat, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    zx = 2 * (x * z + w * y)
    zy = 2 * (y * z - w * x)
    return np.degrees(np.stack([np.arcsin(np.clip(zx, -1, 1)),
                                np.arcsin(np.clip(zy, -1, 1))], axis=-1))


def episode_dir(ep_id):
    """'offset_3mm_tilt_3deg_ep_004' -> offset_3mm/tilt_3deg/ep_004"""
    import re
    m = re.match(r"offset_([0-9]+)mm_tilt_([0-9]+)deg_ep_([0-9]+)$", ep_id)
    if not m:
        raise ValueError("unexpected episode id: %s" % ep_id)
    return EP_ROOT / ("offset_%smm" % m.group(1)) / ("tilt_%sdeg" % m.group(2)) / (
        "ep_%s" % m.group(3))


def load_episode(ep_id):
    d = episode_dir(ep_id)
    with np.load(d / "arrays.npz") as z:
        arr = {k: z[k] for k in z.files}
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return arr, meta


def build(dt=1.0 / 15.0, verbose=False):
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    out = {}
    for split in ("train", "val", "test"):
        ids = splits[split]
        X, Y, ep, tilt, step, sens = [], [], [], [], [], []
        for eidx, ep_id in enumerate(ids):
            arr, meta = load_episode(ep_id)
            prop = np.asarray(arr["proprio"], np.float64)
            act = np.asarray(arr["action"], np.float64)          # executed action only
            priv = np.asarray(arr["privileged"], np.float64)     # labels / checks only
            n = len(prop)
            th = hole_tilt_deg(priv[0, 3:7])
            # TARGET: the achieved end-effector motion response over the NEXT control period.
            # ee_linvel_fd / ee_angvel_fd are part of the deployable 30-D proprio, so the target
            # needs no privileged information and no reconstruction guess. Units are scaled to
            # mm/s and mrad/s so the Gaussian head sees O(1) numbers.
            dp = prop[1:, 18:21] * 1000.0                        # mm/s
            dr = prop[1:, 21:24] * 1000.0                        # mrad/s
            # privileged cross-check only (never an input, never a target):
            dp_priv = (priv[1:, 14:17] - priv[:-1, 14:17]) * 1000.0 / dt      # mm/s
            dr_priv = rotvec_from_quats(priv[:-1, 17:21], priv[1:, 17:21]) * 1000.0 / dt
            for t in range(n - 1):
                X.append(np.concatenate([prop[t], act[t], th]))
                Y.append(np.concatenate([dp[t], dr[t]]))
                ep.append(eidx)
                tilt.append((meta["perturbation"]["tilt_deg_actual"],
                             meta["perturbation"]["xy_offset_mm_requested"]))
                step.append(t)
                # how far the deployable velocity is from the privileged finite difference
                sens.append([np.abs(dp[t] - dp_priv[t]).max(),
                             np.abs(dr[t] - dr_priv[t]).max()])
        out[split] = {"X": np.asarray(X, np.float32), "Y": np.asarray(Y, np.float32),
                      "ep": np.asarray(ep, np.int64), "tilt": np.asarray(tilt),
                      "step": np.asarray(step), "sens": np.asarray(sens),
                      "ids": list(ids)}
    return out


class Normalizer:
    def __init__(self, X, Y):
        self.x_mean, self.x_std = X.mean(0), X.std(0) + 1e-8
        self.y_mean, self.y_std = Y.mean(0), Y.std(0) + 1e-8

    def to_dict(self):
        return {"x_mean": self.x_mean.tolist(), "x_std": self.x_std.tolist(),
                "y_mean": self.y_mean.tolist(), "y_std": self.y_std.tolist()}


def selfcheck():
    data = build()
    print("== split sizes ==")
    for k, v in data.items():
        print("  %-5s episodes=%3d transitions=%5d  X=%s Y=%s"
              % (k, len(v["ids"]), len(v["X"]), v["X"].shape, v["Y"].shape))
    tr, va, te = (data["train"], data["val"], data["test"])
    ids = {k: set(v["ids"]) for k, v in data.items()}
    print("== split integrity ==")
    print("  overlap train/val=%d train/test=%d val/test=%d"
          % (len(ids["train"] & ids["val"]), len(ids["train"] & ids["test"]),
             len(ids["val"] & ids["test"])))
    print("  episode-level only (no episode contributes to two splits): %s"
          % (len(ids["train"] | ids["val"] | ids["test"]) == 90))
    print("== deployable response vs privileged finite difference (diagnostic) ==")
    for k, v in data.items():
        s = v["sens"]
        print("  %-5s mean |v_proprio - v_gt| = %.3f mm/s   mean |w - w_gt| = %.3f mrad/s "
              "(max %.2f / %.2f)" % (k, s[:, 0].mean(), s[:, 1].mean(), s[:, 0].max(), s[:, 1].max()))
    print("== target statistics (train) ==")
    Y = tr["Y"]
    for i, nm in enumerate(["v_x", "v_y", "v_z", "w_x", "w_y", "w_z"]):
        print("  %-5s mean=%+8.3f std=%7.3f p05=%+8.3f p95=%+8.3f"
              % (nm, Y[:, i].mean(), Y[:, i].std(), np.percentile(Y[:, i], 5),
                 np.percentile(Y[:, i], 95)))
    print("== zero-response baseline (persistence) on each split ==")
    for k, v in data.items():
        rmse = np.sqrt((v["Y"] ** 2).mean(0))
        print("  %-5s per-component RMSE of predicting zero: %s  (mean %.4f)"
              % (k, np.round(rmse, 4), rmse.mean()))
    print("== theta (yaw-free tilt) by split ==")
    for k, v in data.items():
        t = v["tilt"]
        u = sorted({(float(a), float(b)) for a, b in t})
        print("  %-5s groups=%s" % (k, u))
    print("== input sanity ==")
    print("  input layout: " + INPUT_LAYOUT)
    print("  target layout: " + TARGET_LAYOUT)
    print("  any NaN in X: %s ; in Y: %s"
          % (any(np.isnan(v["X"]).any() for v in data.values()),
             any(np.isnan(v["Y"]).any() for v in data.values())))
    # the action column in X must be the executed action, bit-identical to the stored array
    arr, _m = load_episode(data["train"]["ids"][0])
    i0 = np.where(data["train"]["ep"] == 0)[0][0]
    err = np.abs(data["train"]["X"][i0, 30:36] - np.asarray(arr["action"], np.float64)[0]).max()
    print("  X[30:36] equals stored executed action exactly: %s (err=%.1e)" % (err < 1e-6, err))


if __name__ == "__main__":
    selfcheck()
