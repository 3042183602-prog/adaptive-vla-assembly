#!/usr/bin/env python3
"""M3.11.0 geometry contract: task-outcome definition + camera projection convention.

Pure numpy, no Isaac dependency, so the same code labels the dataset, drives the observer
evaluation and is importable from the analysis scripts.

TASK OUTCOME DEFINITION (task = Peg-in-Hole, hole = Hole8mm, peg = Peg8mm)
--------------------------------------------------------------------------
The hole asset root is the bottom of the bore (the block sits with its root on the table) and
the bore is H_HOLE = 0.025 m tall, so the hole entrance plane is fixed_pos + H_HOLE*a_h with
a_h = R(q_hole) @ [0,0,1].  This was verified against the environment's own success test
(_get_curr_successes): success requires |tip_xy - target_xy| < 2.5 mm and
tip_z - target_z < 0.001 m, i.e. the peg *tip* (the held asset root) has to reach the bore
bottom, which is exactly insertion_depth == 25 mm.

  insertion_depth_mm   d = -(tip - entrance) . a_h * 1000
                       > 0  tip below the entrance plane (peg inside the bore), 0 = at the
                            plane, +25 mm = tip on the bore bottom (= fully inserted)
                       < 0  tip above it (peg still outside the bore)
  lateral_offset_x/y   perpendicular part of (tip - entrance) along the WORLD x/y axes
                       (world frame because that is what the robot can act on; the bore is
                       axisymmetric so its own yaw carries no physical information)
  axis_error_x/y_deg   tilt vector tau = a_h - (a_h.a_p) a_p, projected on world x/y and
                       converted with asin: asin(tau_x), asin(tau_y).  Yaw-free by
                       construction - a rotation about an axis leaves that axis vector
                       unchanged, so the random hole yaw cannot leak into the label.  The
                       legacy tilt_err_deg (angle between the two frame quaternions) is
                       FORBIDDEN here because it contains the relative yaw.
  axis_error_tot_deg   gamma = angle(a_p, a_h)  (scalar diagnostic, |tau| for small angles)
  outcome_valid        False when the observer's hole estimate is unusable (out of frame,
                       too few valid depth pixels on the rim, occluded, or predictive
                       uncertainty above the pre-registered bound).

CAMERA PROJECTION CONVENTION (established empirically; results/camera_verification.json)
--------------------------------------------------------------------------------------------
Isaac Lab's CameraData.quat_w_opengl is the OpenGL/USD camera pose: the camera looks along its
local -Z with +Y up.  For a world point X

    p = R_opengl^T (X - pos)          d = -p_z        (d > 0 in front of the camera)
    u = cx + fx * p_x / d             v = cy - fy * p_y / d

and the inverse (used to unproject the depth image) -- established by fitting a plane to the
unprojected cloud: only this sign pair makes the ground plane come out as world normal (0,0,1)
with the block's top face parallel to the hole axis (see results/camera_verification.json).

    p_x = (u - cx) * d / fx           p_y = -(v - cy) * d / fy         p_z = -d
    X   = pos + R_opengl p

distance_to_image_plane is d itself.  fx = focal_length * width / horizontal_aperture and
cx = width / 2, cy = height / 2 (Isaac's principal point is the half-size, not half-size-1).
"""
from __future__ import annotations

import math

import numpy as np

H_HOLE = 0.025         # Hole8mm.height + base_height -> bore entrance plane above the root
R_HOLE = 0.0081 / 2.0  # Hole8mm.diameter / 2
R_PEG = 0.007986 / 2.0
PEG_LEN = 0.050        # Peg8mm.height
Z = np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------- quaternions (x, y, z, w)
def quat_normalize(q):
    q = np.asarray(q, float)
    return q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)


def quat_to_rotmat(q):
    """(x, y, z, w) -> (..., 3, 3)."""
    q = quat_normalize(q)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    row0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1)
    row1 = np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1)
    row2 = np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    return np.stack([row0, row1, row2], -2)


def rotmat_to_quat(R):
    R = np.asarray(R, float)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w, x, y, z = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                      (R[1, 0] - R[0, 1]) / s)
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x, y, z = ((R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s,
                      (R[0, 2] + R[2, 0]) / s)
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x, y, z = ((R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s,
                      (R[1, 2] + R[2, 1]) / s)
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x, y, z = ((R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s,
                      (R[1, 2] + R[2, 1]) / s, 0.25 * s)
    q = np.array([x, y, z, w], float)
    return q / (np.linalg.norm(q) + 1e-12)


# --------------------------------------------------------------------- cameras
def lookat_opengl_xyzw(cam_pos, target, up=(0.0, 0.0, 1.0)):
    """OpenGL/USD camera pose (looks along local -Z, +Y up) from cam_pos aiming at target."""
    z_axis = np.asarray(cam_pos, float) - np.asarray(target, float)
    z_axis /= (np.linalg.norm(z_axis) + 1e-12)
    up = np.asarray(up, float)
    x_axis = np.cross(up, z_axis)
    if np.linalg.norm(x_axis) < 1e-8:
        x_axis = np.cross(np.array([1.0, 0.0, 0.0]), z_axis)
    x_axis /= (np.linalg.norm(x_axis) + 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    return rotmat_to_quat(np.stack([x_axis, y_axis, z_axis], axis=1))


def intrinsics(width, height, focal_length, horizontal_aperture):
    fx = focal_length * width / horizontal_aperture
    return {"fx": float(fx), "fy": float(fx), "cx": width / 2.0, "cy": height / 2.0,
            "width": int(width), "height": int(height), "focal_length": float(focal_length),
            "horizontal_aperture": float(horizontal_aperture),
            "vertical_aperture": float(horizontal_aperture * height / width),
            "metres_per_pixel_at_1m": 1.0 / float(fx)}


def project(K, R_opengl, pos, X):
    """World point(s) -> pixel (u, v) and image-plane depth d."""
    X = np.asarray(X, float)
    p = (X - np.asarray(pos, float)) @ np.asarray(R_opengl, float)
    d = -p[..., 2]
    u = K["cx"] + K["fx"] * p[..., 0] / d
    v = K["cy"] - K["fy"] * p[..., 1] / d
    return u, v, d


def unproject(K, R_opengl, pos, depth):
    """Depth image (H, W) -> world points (H, W, 3)."""
    H, W = depth.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    px = (uu - K["cx"]) * depth / K["fx"]
    py = -(vv - K["cy"]) * depth / K["fy"]
    pz = -np.asarray(depth, float)
    pc = np.stack([px, py, pz], -1)
    return pc @ np.asarray(R_opengl, float).T + np.asarray(pos, float)


# --------------------------------------------------------------------- task outcome
def outcome_from_pose(fixed_pos, fixed_quat, tip, peg_quat):
    """Instantaneous task outcome from (hole pose, peg tip pose)."""
    R_h = quat_to_rotmat(fixed_quat)
    R_p = quat_to_rotmat(peg_quat)
    a_h = R_h @ Z
    a_p = R_p @ Z
    fixed_pos = np.asarray(fixed_pos, float)
    tip = np.asarray(tip, float)
    entrance = fixed_pos + H_HOLE * a_h
    v = tip - entrance
    proj = np.einsum("...i,...i->...", v, a_h)   # > 0 means the tip is above the plane
    depth_mm = -proj * 1000.0
    vperp = v - proj[..., None] * a_h
    c = np.clip(np.einsum("...i,...i->...", a_p, a_h), -1.0, 1.0)
    tau = a_h - c[..., None] * a_p
    ax = np.degrees(np.arcsin(np.clip(tau[..., 0], -1.0, 1.0)))
    ay = np.degrees(np.arcsin(np.clip(tau[..., 1], -1.0, 1.0)))
    tot = np.degrees(np.arccos(c))
    return {
        "insertion_depth_mm": depth_mm,
        "lateral_offset_x_mm": vperp[..., 0] * 1000.0,
        "lateral_offset_y_mm": vperp[..., 1] * 1000.0,
        "lateral_offset_mm": np.linalg.norm(vperp, axis=-1) * 1000.0,
        "axis_error_x_deg": ax,
        "axis_error_y_deg": ay,
        "axis_error_tot_deg": tot,
    }


OUTCOME_KEYS = ("insertion_depth_mm", "lateral_offset_x_mm", "lateral_offset_y_mm",
                "axis_error_x_deg", "axis_error_y_deg")
OUTCOME_UNITS = {"insertion_depth_mm": "mm", "lateral_offset_x_mm": "mm",
                 "lateral_offset_y_mm": "mm", "axis_error_x_deg": "deg",
                 "axis_error_y_deg": "deg"}


def outcome_series_from_privileged(priv):
    """priv: (T, 24) frozen privileged layout -> dict of (T,) arrays."""
    priv = np.asarray(priv, float)
    return outcome_from_pose(priv[:, 0:3], priv[:, 3:7], priv[:, 7:10], priv[:, 10:14])


def hole_axis(quat):
    return quat_to_rotmat(quat) @ Z
