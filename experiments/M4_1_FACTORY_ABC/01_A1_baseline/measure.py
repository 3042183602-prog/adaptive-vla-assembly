#!/usr/bin/env python3
"""Corrected measurement for the M4.1 A1 baseline.

The two inherited A3 bugs are fixed here:

1. The peg tip is held_pos (the peg's lower face / origin in this asset), NOT
   fingertip_midpoint_pos.  Using the fingertip puts the depth origin 44.45 mm too high.
2. Official Factory success is called with check_rot=False.  check_rot=True is only
   used by Factory's nut_thread task and adds a yaw<0 condition that can flip an official
   True to False.

This module only measures.  It never changes reward, geometry, physics, or the success rule.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

H_HOLE = 0.025           # original factory hole depth / mouth z above the hole base [m]
CONTACT_THRESHOLD_N = 0.2
SUCCESS_XY_M = 0.0025    # factory_env._get_curr_successes: xy_dist < 2.5 mm
PEG_BODY = "/World/envs/env_.*/HeldAsset/forge_round_peg_8mm"
HOLE_BODY = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"


def to_np(x) -> np.ndarray:
    """Torch tensor / warp array / list -> float64 numpy, without importing torch here."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x, dtype=np.float64)


def quat_rot(q, v) -> np.ndarray:
    """Rotate v by an xyzw quaternion (IsaacLab 3.0 order)."""
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, dtype=np.float64)
    xyz = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_mul(a, b) -> np.ndarray:
    """Hamilton product for xyzw quaternions a * b (IsaacLab 3.0 order)."""
    ax, ay, az, aw = [float(t) for t in a]
    bx, by, bz, bw = [float(t) for t in b]
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def quat_from_euler_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Same convention as isaaclab.utils.math.quat_from_euler_xyz: xyzw, extrinsic XYZ."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    return np.array([qx, qy, qz, qw], dtype=np.float64)


def euler_xyz_from_quat(q) -> tuple[float, float, float]:
    """xyzw -> roll, pitch, yaw, matching isaaclab.utils.math.euler_xyz_from_quat."""
    qx, qy, qz, qw = [float(t) for t in q]
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (qw * qy - qz * qx)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def quat_angle_deg(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a /= np.linalg.norm(a) + 1e-12
    b /= np.linalg.norm(b) + 1e-12
    c = abs(float(np.dot(a, b)))
    return float(np.degrees(2.0 * math.acos(max(-1.0, min(1.0, c)))))


def joint_limit_margin(raw) -> dict[str, Any]:
    """Smallest distance of the 7 arm joints to their position limits [rad]."""
    try:
        lim = raw._robot.data.joint_pos_limits
        if hasattr(lim, "torch"):
            lim = lim.torch
        arr = to_np(lim)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[0] < 7 or arr.shape[1] < 2:
            return {"joint_limit_margin_rad": None, "joint_limit_margin_deg": None,
                    "joint_limit_min_joint": None, "joint_limit_margin_per_joint_rad": None,
                    "joint_limit_error": "unexpected shape " + str(arr.shape)}
        arr = arr[:7, :2]
        q = to_np(raw.joint_pos)[0, :7]
        lower = q - arr[:, 0]
        upper = arr[:, 1] - q
        margins = np.minimum(lower, upper)
        i = int(np.argmin(margins))
        return {
            "joint_limit_margin_rad": float(margins[i]),
            "joint_limit_margin_deg": float(np.degrees(margins[i])),
            "joint_limit_min_joint": int(i),
            "joint_limit_margin_per_joint_rad": margins.tolist(),
            "joint_limit_error": None,
        }
    except Exception as exc:  # noqa: BLE001 - diagnostic field must not abort an episode
        return {"joint_limit_margin_rad": None, "joint_limit_margin_deg": None,
                "joint_limit_min_joint": None, "joint_limit_margin_per_joint_rad": None,
                "joint_limit_error": repr(exc)}


def measure(raw, cs=None) -> dict[str, Any]:
    """One state measurement with the corrected peg-tip convention."""
    fp = to_np(raw.fixed_pos)[0]
    fq = to_np(raw.fixed_quat)[0]
    hp = to_np(raw.held_pos)[0]
    hq = to_np(raw.held_quat)[0]
    tp = to_np(raw.fingertip_midpoint_pos)[0]
    tq = to_np(raw.fingertip_midpoint_quat)[0]

    a_h = quat_rot(fq, [0.0, 0.0, 1.0])
    a_h /= np.linalg.norm(a_h) + 1e-12
    a_p = quat_rot(hq, [0.0, 0.0, 1.0])
    a_p /= np.linalg.norm(a_p) + 1e-12
    a_t = quat_rot(tq, [0.0, 0.0, 1.0])
    a_t /= np.linalg.norm(a_t) + 1e-12
    entrance = fp + H_HOLE * a_h

    # CORRECTED peg tip: held_pos is the lower face of this peg asset.
    d = hp - entrance
    axial = float(np.dot(d, a_h))
    depth_mm = -axial * 1000.0
    lat_vec_mm = (d - axial * a_h) * 1000.0
    lat_mm = float(np.linalg.norm(lat_vec_mm))
    tilt_deg = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1.0, 1.0))))

    # Fingertip depth is retained only as the old (wrong) convention, for audit.
    depth_fingertip_mm = -float(np.dot(tp - entrance, a_h)) * 1000.0

    F = np.zeros(3, dtype=np.float64)
    if cs is not None:
        fm = cs.data.force_matrix_w
        if fm is not None:
            arr = to_np(fm).reshape(-1, 3)
            if len(arr):
                F = arr[int(np.argmax(np.linalg.norm(arr, axis=1)))].astype(np.float64)
    Fn = float(np.linalg.norm(F))
    Fax = float(np.dot(F, a_h))
    Frad = float(np.linalg.norm(F - Fax * a_h))

    # Independent recomputation of the official peg_insert test.
    xy_dist_m = float(np.linalg.norm(hp[0:2] - fp[0:2]))
    z_disp_m = float(hp[2] - fp[2])
    try:
        height_m = float(raw.cfg_task.fixed_asset_cfg.height)
        succ_thr = float(raw.cfg_task.success_threshold)
    except Exception:  # noqa: BLE001
        height_m, succ_thr = H_HOLE, 0.04
    height_threshold_m = height_m * succ_thr
    success_recomputed = bool(xy_dist_m < SUCCESS_XY_M and z_disp_m < height_threshold_m)

    q = to_np(raw.joint_pos)[0, :7]
    qd = to_np(raw.joint_vel)[0, :7]
    jl = joint_limit_margin(raw)

    return {
        "fixed_pos": fp.tolist(), "fixed_quat": fq.tolist(),
        "held_pos": hp.tolist(), "held_quat": hq.tolist(),
        "fingertip_pos": tp.tolist(), "fingertip_quat": tq.tolist(),
        "hole_axis": a_h.tolist(), "peg_axis": a_p.tolist(), "fingertip_axis": a_t.tolist(),
        "hole_entrance": entrance.tolist(),
        "depth_mm": round(depth_mm, 4),
        "lateral_mm": round(lat_mm, 4),
        "lat_vec_mm": lat_vec_mm.tolist(),
        "tilt_deg": round(tilt_deg, 4),
        "depth_fingertip_mm_legacy": round(depth_fingertip_mm, 4),
        "contact_force": F.tolist(),
        "contact_force_n": round(Fn, 6),
        "contact_force_axial_n": round(Fax, 6),
        "contact_force_radial_n": round(Frad, 6),
        "in_contact": bool(Fn > CONTACT_THRESHOLD_N),
        "success_recomputed": success_recomputed,
        "success_xy_dist_mm": round(xy_dist_m * 1000.0, 4),
        "success_z_disp_mm": round(z_disp_m * 1000.0, 4),
        "success_height_threshold_mm": round(height_threshold_m * 1000.0, 4),
        "success_xy_threshold_mm": SUCCESS_XY_M * 1000.0,
        "joint_pos_7": q.tolist(), "joint_vel_7": qd.tolist(),
        "ema_action_6": to_np(raw.actions)[0].tolist(),
        "peg_bottom_below_mouth_mm": round(depth_mm, 4),
        **jl,
    }


def control_target(raw, state_before: dict[str, Any], ema_expected) -> dict[str, Any]:
    """Reconstruct the control-step TCP target exactly from the start-of-step state.

    Factory recomputes this target at every physics substep from the then-current pose; this
    function gives the control-step-start target, which is the quantity used for e_x / e_R.
    It applies the env's own position clip relative to fixed_pos_obs_frame + noise.
    """
    ema = np.asarray(ema_expected, dtype=np.float64).reshape(6)
    pos_thr = to_np(raw.cfg.ctrl.pos_action_threshold).reshape(3)
    rot_thr = to_np(raw.cfg.ctrl.rot_action_threshold).reshape(3)
    bounds = to_np(raw.cfg.ctrl.pos_action_bounds).reshape(3)

    ft = np.asarray(state_before["fingertip_pos"], dtype=np.float64)
    fq = np.asarray(state_before["fingertip_quat"], dtype=np.float64)
    frame = to_np(raw.fixed_pos_obs_frame)[0] + to_np(raw.init_fixed_pos_obs_noise)[0]

    target_unclipped = ft + ema[0:3] * pos_thr
    delta = target_unclipped - frame
    clipped_delta = np.clip(delta, -bounds, bounds)
    target_pos = frame + clipped_delta
    clip_hits = np.abs(delta - clipped_delta) > 1e-12
    clip_count = int(np.sum(clip_hits))

    roll, pitch, yaw = euler_xyz_from_quat(fq)
    # Factory peg_insert has unidirectional_rot=False and then overrides roll=pi, pitch=0.
    target_yaw = yaw + ema[5] * float(rot_thr[2])
    target_quat = quat_from_euler_xyz(math.pi, 0.0, target_yaw)

    return {
        "ctrl_target_pos": target_pos.tolist(),
        "ctrl_target_quat": target_quat.tolist(),
        "ctrl_target_yaw_rad": float(target_yaw),
        "env_pos_clip_count": clip_count,
        "env_pos_clip_hits": [bool(x) for x in clip_hits],
        "env_pos_clip_delta_mm": (delta * 1000.0).tolist(),
        "env_pos_bounds_m": bounds.tolist(),
        "commanded_delta_m": (ema[0:3] * pos_thr).tolist(),
        "commanded_delta_mm": float(np.linalg.norm(ema[0:3] * pos_thr) * 1000.0),
        "applied_target_delta_m": (target_pos - ft).tolist(),
        "applied_target_delta_mm": float(np.linalg.norm(target_pos - ft) * 1000.0),
        "commanded_yaw_deg": float(np.degrees(ema[5] * float(rot_thr[2]))),
    }


def tracking_errors(target: dict[str, Any], state_after: dict[str, Any] | None,
                    prev_fingertip_pos=None) -> dict[str, Any]:
    """e_x / e_R between the reconstructed target and the next measured state."""
    if state_after is None:
        return {"e_x_mm": None, "e_R_deg": None, "e_x_xy_mm": None, "e_x_z_mm": None,
                "actual_delta_mm": None, "tracking_ratio": None, "yaw_error_deg": None,
                "roll_after_deg": None, "pitch_after_deg": None}
    tp = np.asarray(target["ctrl_target_pos"], dtype=np.float64)
    tq = np.asarray(target["ctrl_target_quat"], dtype=np.float64)
    ap = np.asarray(state_after["fingertip_pos"], dtype=np.float64)
    aq = np.asarray(state_after["fingertip_quat"], dtype=np.float64)
    e = ap - tp
    ex_mm = float(np.linalg.norm(e) * 1000.0)
    ex_xy = float(np.linalg.norm(e[0:2]) * 1000.0)
    ex_z = float(abs(e[2]) * 1000.0)
    cmd = np.asarray(target.get("applied_target_delta_m",
                                target["commanded_delta_m"]), dtype=np.float64)
    cmd_norm = float(np.linalg.norm(cmd))
    actual_norm = ratio = None
    if prev_fingertip_pos is not None:
        actual = ap - np.asarray(prev_fingertip_pos, dtype=np.float64)
        actual_norm = float(np.linalg.norm(actual) * 1000.0)
        if cmd_norm > 1e-12:
            ratio = float(np.dot(actual, cmd) / (cmd_norm * cmd_norm))
    roll, pitch, yaw_after = euler_xyz_from_quat(aq)
    yaw_err = float(np.degrees(wrap_angle(float(target["ctrl_target_yaw_rad"]) - yaw_after)))
    return {
        "e_x_mm": round(ex_mm, 6),
        "e_x_xy_mm": round(ex_xy, 6),
        "e_x_z_mm": round(ex_z, 6),
        "e_R_deg": round(quat_angle_deg(tq, aq), 6),
        "actual_delta_mm": (round(actual_norm, 6) if actual_norm is not None else None),
        "tracking_ratio": (round(ratio, 6) if ratio is not None else None),
        "yaw_error_deg": round(yaw_err, 6),
        "roll_after_deg": round(float(np.degrees(roll)), 6),
        "pitch_after_deg": round(float(np.degrees(pitch)), 6),
    }
