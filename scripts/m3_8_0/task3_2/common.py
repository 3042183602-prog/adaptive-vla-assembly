#!/usr/bin/env python3
"""M3.8.0 Task 3.2 - shared data layer for the contact-conditioned multi-horizon diagnosis.

Deployability audit that this module encodes (see docs/M3.8.0_TASK3_2_DATA_AUDIT.md):

  deployable observation   proprio[0:30]  (joint encoders + official observation)
  deployable by FK         privileged[14:21] = fingertip position + quaternion
                           (factory_env.py:131  body_pos_w[fingertip_body_idx] - env_origins,
                            i.e. forward kinematics of the arm; NO hole geometry involved)
  PRIVILEGED (offline only) privileged[0:14] (hole pose, peg pose), rel_xyz, tilt labels
  NOT AVAILABLE AT ALL      contact events, contact forces, joint torques

Task 3.1 could only use velocities as the target because the 30-D proprio has no position. This
module adds the FK fingertip pose as a TARGET channel (never as an input) so that multi-step
position / orientation differences can be used exactly, instead of the 3.06 mm-inaccurate
ee_linvel*dt reconstruction that Task 3.1 rejected.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA = ROOT / "data"
EP_ROOT = DATA / "m3_2_3_perturb"
SPLITS = DATA / "m3_2_4" / "splits.json"
RES = DATA / "m3_8_0" / "results" / "task3_2"
POS_SCALE = 0.02
DT = 1.0 / 15.0
HORIZONS = (1, 2, 4, 8, 15)
THETA_TOL = 1e-5


def episode_dir(ep_id):
    m = re.match(r"offset_([0-9]+)mm_tilt_([0-9]+)deg_ep_([0-9]+)$", ep_id)
    if not m:
        raise ValueError("bad episode id: %s" % ep_id)
    return EP_ROOT / ("offset_%smm" % m.group(1)) / ("tilt_%sdeg" % m.group(2)) / (
        "ep_%s" % m.group(3))


def rotvec_from_quats(q0, q1):
    q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    x0, y0, z0, w0 = q0[..., 0], q0[..., 1], q0[..., 2], q0[..., 3]
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    dq = np.stack([w1 * (-x0) + x1 * w0 + y1 * (-z0) - z1 * (-y0),
                   w1 * (-y0) - x1 * (-z0) + y1 * w0 + z1 * (-x0),
                   w1 * (-z0) + x1 * (-y0) - y1 * (-x0) + z1 * w0,
                   w1 * w0 - x1 * (-x0) - y1 * (-y0) - z1 * (-z0)], axis=-1)
    dq = dq / np.linalg.norm(dq, axis=-1, keepdims=True)
    dq = np.where(dq[..., 3:4] < 0, -dq, dq)
    n = np.linalg.norm(dq[..., :3], axis=-1)
    ang = 2.0 * np.arctan2(n, np.clip(dq[..., 3], -1.0, 1.0))
    s = np.where(n > 1e-9, ang / np.maximum(n, 1e-12), 0.0)
    return dq[..., :3] * s[..., None]


def hole_tilt_deg(hole_quat):
    q = hole_quat / np.linalg.norm(hole_quat, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    zx = 2 * (x * z + w * y)
    zy = 2 * (y * z - w * x)
    return np.degrees(np.stack([np.arcsin(np.clip(zx, -1, 1)),
                                np.arcsin(np.clip(zy, -1, 1))], axis=-1))


def load_episodes():
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    eps = {}
    for split in ("train", "val", "test"):
        for ep_id in splits[split]:
            d = episode_dir(ep_id)
            with np.load(d / "arrays.npz") as z:
                arr = {k: z[k] for k in z.files}
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            priv = np.asarray(arr["privileged"], np.float64)
            prop = np.asarray(arr["proprio"], np.float64)
            act = np.asarray(arr["action"], np.float64)
            eps[ep_id] = {
                "id": ep_id, "split": split, "dir": d, "meta": meta,
                "proprio": prop, "action": act,
                "ftp_pos": priv[:, 14:17],           # FK, deployable
                "ftp_quat": priv[:, 17:21],          # FK, deployable
                "hole_pos": priv[:, 0:3],            # privileged, offline only
                "hole_quat": priv[:, 3:7],           # privileged, offline only
                "peg_pos": priv[:, 7:10],            # privileged, offline only
                "rel_xyz": priv[:, 21:24],           # privileged, offline only
                "theta": hole_tilt_deg(priv[0, 3:7]),
                "theta_mag": float(np.round(np.linalg.norm(hole_tilt_deg(priv[0, 3:7])), 1)),
                "offset_mm": float(meta["perturbation"]["xy_offset_mm_requested"]),
                "tilt_requested": float(meta["perturbation"]["tilt_deg_actual"]),
                "steps": int(len(prop)),
                "success": bool(np.asarray(arr["success_step"]).max() > 0),
                "terminated": bool(np.asarray(arr["terminated"])[-1] > 0),
                "truncated": bool(np.asarray(arr["truncated"])[-1] > 0),
            }
    return eps


def build(eps, horizon, split):
    """transitions with inputs at t and targets between t and t+horizon."""
    X, dp, dr, ep_idx, ids, tilt_mag = [], [], [], [], [], []
    for ep_id, e in eps.items():
        if e["split"] != split:
            continue
        n = e["steps"]
        if n <= horizon:
            continue
        p = e["ftp_pos"]
        q = e["ftp_quat"]
        for t in range(n - horizon):
            X.append(np.concatenate([e["proprio"][t], e["action"][t], e["theta"]]))
            dp.append((p[t + horizon] - p[t]) * 1000.0)
            dr.append(rotvec_from_quats(q[t:t + 1], q[t + horizon:t + horizon + 1])[0] * 1000.0)
            ep_idx.append(ep_id)
            ids.append(ep_id)
            tilt_mag.append(e["theta_mag"])
    return {"X": np.asarray(X, np.float32),
            "Y": np.concatenate([np.asarray(dp), np.asarray(dr)], 1).astype(np.float32),
            "dp": np.asarray(dp, np.float32), "dr": np.asarray(dr, np.float32),
            "ep": np.asarray(ep_idx), "tilt_mag": np.asarray(tilt_mag),
            "horizon": horizon, "split": split,
            "n_episodes": len({*ep_idx})}


TARGET_LAYOUT = ("delta_p over H steps [mm, 0:3] | delta_rotvec over H steps [mrad, 3:6] "
                 "(both from FK fingertip pose; exact, deployable, no privileged geometry)")
