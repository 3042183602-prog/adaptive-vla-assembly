#!/usr/bin/env python3
"""M4.1 Stage 2 - friction-only Factory variants: shared helpers.

Derived environments keep the ORIGINAL factory hole asset (geometry untouched) and change
exactly one physical quantity: the PhysX friction of the fixed asset, via
``cfg.task.fixed_asset_cfg.friction`` (applied at scene construction by
``factory_utils.set_friction``).

Everything here is diagnostic scaffolding around the frozen task:
  * no geometry edit, no asset rewrite, no reward/success/robot/control change;
  * matched-state placement is used only for the friction-response probe, never for grading.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")

# Frozen Stage-0 design record (authoritative paths for the original asset / frozen PPO).
DESIGN_CANDIDATES = [
    os.path.join(HOME, "experiments", "pi05_belief_adapt", "stage0", "stage0_design.json"),
    os.path.join(HERE, "..", "..", "..", "experiments", "pi05_belief_adapt",
                 "stage0", "stage0_design.json"),
]
ORIGINAL_USD_FALLBACK = ("/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/"
                         "Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_hole_8mm.usd")
PPO_CFG_FALLBACK = os.path.join(HOME, "IsaacLab", "source", "isaaclab_tasks", "isaaclab_tasks",
                                "contrib", "factory", "agents", "rl_games_ppo_cfg.yaml")
PPO_CKPT_FALLBACK = os.path.join(HOME, "IsaacLab", "logs", "rl_games", "Factory",
                                 "2026-11-27_19-38-27", "nn", "Factory.pth")

TASK = "IsaacContrib-Factory-PegInsert-Direct"
PEG_BODY = "/World/envs/env_.*/HeldAsset/forge_round_peg_8mm"
HOLE_BODY = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"

# Inherited, frozen facts about the geometry (M4.0-R); never recomputed here.
GEOMETRY_FINGERPRINT = {
    "hole_topology": "blind hole, 45deg x 1mm mouth chamfer, floor at z=0",
    "hole_radial_clearance_um": [505.9, 507.0],
    "hole_height_mm": 25.0,
    "hole_nominal_diameter_m": 0.0081,
    "hole_plate_outer_radius_mm": 20.0,
    "peg_diameter_m": 0.007986,
    "peg_body_name": "forge_round_peg_8mm",
    "peg_geometry_unchanged": True,
    "robot_unchanged": "Franka, Factory control cfg",
    "success_criterion_unchanged": "env._get_curr_successes(success_threshold) with default check_rot=False",
    "action_contract": {
        "pos_action_m": "action[0:3] * [0.02, 0.02, 0.02]",
        "rot_action_rad": "action[3:6] * 0.097",
        "ema_factor": 0.2,
        "effective_dof": 4,
    },
}


# ----------------------------------------------------------------------------- paths / hashing
def load_design():
    for p in DESIGN_CANDIDATES:
        p = os.path.abspath(p)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                return json.load(f), p
    return {}, None


def design_paths():
    d, src = load_design()
    server = (d or {}).get("server", {})
    return {
        "design_json": src,
        "original_usd": server.get("original_hole_usd") or ORIGINAL_USD_FALLBACK,
        "ppo_cfg": server.get("ppo_cfg") or PPO_CFG_FALLBACK,
        "ppo_ckpt": server.get("ppo_ckpt") or PPO_CKPT_FALLBACK,
    }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=json_default)
        f.write("\n")


def json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


# ----------------------------------------------------------------------------- math
def quat_rot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_mul(a, b):
    x1, y1, z1, w1 = [float(t) for t in a]
    x2, y2, z2, w2 = [float(t) for t in b]
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                     w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], float)


def axis_angle_quat(axis, angle_rad):
    ax = np.asarray(axis, float)
    n = np.linalg.norm(ax)
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    ax = ax / n
    s = math.sin(0.5 * angle_rad)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(0.5 * angle_rad)])


# ----------------------------------------------------------------------------- env build
def build_env(friction, usd_path, *, seed=0, num_envs=1, zero_noise=True, device="cuda:0"):
    """Build one Factory env whose ONLY change vs the frozen task is the fixed-asset friction."""
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(TASK, device=device, num_envs=num_envs)
    cfg.seed = int(seed)
    cfg.task.fixed_asset_cfg.usd_path = usd_path
    cfg.task.fixed_asset.spawn.usd_path = usd_path
    cfg.task.fixed_asset_cfg.friction = float(friction)
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    if zero_noise:
        # Deterministic task instances: required so that two variants start from the same geometry.
        cfg.task.hand_init_pos_noise = [0.0, 0.0, 0.0]
        cfg.task.hand_init_orn_noise = [0.0, 0.0, 0.0]
        cfg.task.fixed_asset_init_pos_noise = [0.0, 0.0, 0.0]
        cfg.task.fixed_asset_init_orn_range_deg = 0.0
        cfg.task.held_asset_pos_noise = [0.0, 0.0, 0.0]
        cfg.obs_rand.fixed_asset_pos = [0.0, 0.0, 0.0]
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path=PEG_BODY, filter_prim_paths_expr=[HOLE_BODY], update_period=0.0,
        history_length=0, debug_vis=False, track_air_time=False, track_contact_points=False,
        force_threshold=1e-9, max_contact_data_count_per_prim=1024)
    t0 = time.time()
    env = gym.make(TASK, cfg=cfg)
    raw = env.unwrapped
    return {"env": env, "raw": raw, "cs": raw.scene["held_contact"],
            "cfg_friction": float(friction), "usd_path": usd_path, "seed": int(seed),
            "zero_noise": bool(zero_noise), "build_seconds": round(time.time() - t0, 3)}


def reset_env(handle, seed=None):
    try:
        out = handle["env"].reset(seed=seed) if seed is not None else handle["env"].reset()
    except TypeError:
        out = handle["env"].reset()
    return out


# ----------------------------------------------------------------------------- runtime material
def read_material(asset):
    """PhysX runtime readback of a rigid asset's material properties."""
    import warp as wp
    m = wp.to_torch(asset.root_view.get_material_properties())
    arr = m.detach().cpu().numpy().reshape(-1, 3)
    uniq = {}
    for r in arr:
        key = (round(float(r[0]), 9), round(float(r[1]), 9), round(float(r[2]), 9))
        uniq[key] = uniq.get(key, 0) + 1
    return {
        "n_shape_entries": int(arr.shape[0]),
        "unique": [{"static_friction": k[0], "dynamic_friction": k[1],
                    "restitution": k[2], "count": c}
                   for k, c in sorted(uniq.items())],
    }


def material_snapshot(handle):
    raw = handle["raw"]
    return {
        "fixed_asset": read_material(raw._fixed_asset),
        "held_asset": read_material(raw._held_asset),
        "robot": read_material(raw._robot),
        "cfg_fixed_friction": float(raw.cfg_task.fixed_asset_cfg.friction),
        "cfg_held_friction": float(raw.cfg_task.held_asset_cfg.friction),
        "cfg_robot_friction": float(raw.cfg_task.robot_cfg.friction),
        "sim_gravity": [float(x) for x in raw.sim.cfg.gravity],
    }


def live_set_friction(handle, value):
    """Call the exact Factory helper used at env construction, on the live asset."""
    import isaaclab_tasks.contrib.factory.factory_utils as fu
    raw = handle["raw"]
    fu.set_friction(raw._fixed_asset, float(value), raw.num_envs)


# ----------------------------------------------------------------------------- measurement
def contact_force(handle):
    cs = handle["cs"]
    fm = cs.data.force_matrix_w
    if fm is None:
        return np.zeros(3)
    a = fm.detach().cpu().numpy().reshape(-1, 3)
    if not len(a):
        return np.zeros(3)
    return a[int(np.argmax(np.linalg.norm(a, axis=1)))].astype(float)


def measure(handle):
    raw = handle["raw"]
    fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
    fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
    hp = raw.held_pos[0].detach().cpu().numpy().astype(float)
    hq = raw.held_quat[0].detach().cpu().numpy().astype(float)
    tp = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
    H = float(raw.cfg_task.fixed_asset_cfg.height)
    a_h = quat_rot(fq, [0, 0, 1.0]);  a_h /= np.linalg.norm(a_h) + 1e-12
    a_p = quat_rot(hq, [0, 0, 1.0]);  a_p /= np.linalg.norm(a_p) + 1e-12
    entrance = fp + H * a_h
    d = hp - entrance                       # held_pos is the peg bottom face (validated in M4.0-R)
    depth = -float(np.dot(d, a_h)) * 1000.0
    latvec = (d - np.dot(d, a_h) * a_h) * 1000.0
    lat = float(np.linalg.norm(latvec))
    tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1.0, 1.0))))
    F = contact_force(handle)
    Fax = float(np.dot(F, a_h))
    Frad_vec = F - Fax * a_h
    Frad = float(np.linalg.norm(Frad_vec))
    try:
        succ = bool(raw._get_curr_successes(float(raw.cfg_task.success_threshold))[0])
    except Exception:
        succ = False
    return {
        "fixed_pos": fp.tolist(), "fixed_quat": fq.tolist(),
        "held_pos": hp.tolist(), "held_quat": hq.tolist(),
        "fingertip_pos": tp.tolist(),
        "hole_axis": a_h.tolist(), "peg_axis": a_p.tolist(), "hole_entrance": entrance.tolist(),
        "depth_mm": round(depth, 5), "lateral_mm": round(lat, 5), "lat_vec_mm": latvec.tolist(),
        "tilt_deg": round(tilt, 5),
        "contact_force": F.tolist(), "contact_force_n": round(float(np.linalg.norm(F)), 5),
        "contact_force_axial_n": round(Fax, 5),
        "contact_force_radial_n": round(Frad, 5),
        "force_ratio_radial_over_axial": round(Frad / (abs(Fax) + 1e-9), 5),
        "in_contact": bool(float(np.linalg.norm(F)) > 0.04),
        "success_official": succ,
        "ema_action_6": raw.actions[0].detach().cpu().numpy().astype(float).tolist(),
        "joint_pos_7": raw.joint_pos[0, :7].detach().cpu().numpy().astype(float).tolist(),
    }


def step(handle, action):
    import torch
    a = torch.as_tensor(np.asarray(action, np.float32).reshape(1, 6), device="cuda:0")
    with torch.no_grad():
        obs, rew, term, trunc, info = handle["env"].step(a)
    return obs, float(torch.as_tensor(rew).reshape(-1)[0]), bool(
        torch.as_tensor(term).reshape(-1)[0]), bool(torch.as_tensor(trunc).reshape(-1)[0])


# ----------------------------------------------------------------------------- matched-state reset
def reset_matched(handle, spec):
    """Place the hole relative to the LIVE peg bottom face.

    spec: lateral_um, azimuth_rad, tilt_deg, gap_um (peg-tip axial clearance above the entrance plane).
    Used only by the friction-response probe (identical geometry for every friction level).
    """
    import torch
    from isaaclab.utils import math as math_utils

    raw = handle["raw"]
    reset_env(handle)
    fixed = raw.scene["fixed_asset"]
    pb = fixed.data.root_pos_w[0].detach().clone()
    qb = fixed.data.root_quat_w[0].detach().clone()
    tip = raw.held_pos[0].detach().cpu().numpy().astype(float)
    q_ep = axis_angle_quat([1.0, 0.0, 0.0], math.radians(float(spec.get("tilt_deg", 0.0))))
    q_new = quat_mul(q_ep, [float(x) for x in qb])
    q_new = q_new / (np.linalg.norm(q_new) + 1e-12)
    a_h = quat_rot(q_new, [0.0, 0.0, 1.0]);  a_h /= np.linalg.norm(a_h) + 1e-12
    lat_um = float(spec.get("lateral_um", 0.0))
    az = float(spec.get("azimuth_rad", 0.0))
    lat = np.array([math.cos(az), math.sin(az), 0.0]) * lat_um * 1e-6
    H = float(raw.cfg_task.fixed_asset_cfg.height)
    gap = float(spec.get("gap_um", 500.0)) * 1e-6
    target = tip + lat - (gap + H) * a_h
    dev, dtp = pb.device, pb.dtype
    with torch.no_grad():
        pose = torch.cat([torch.as_tensor(target, device=dev, dtype=dtp),
                          torch.as_tensor(q_new, device=dev, dtype=dtp)]).unsqueeze(0)
        fixed.write_root_pose_to_sim(pose)
        fixed.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtp))
    raw.step_sim_no_action()
    tl = torch.zeros((1, 3), device=raw.device)
    tl[:, 2] = H
    iq = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=raw.device, dtype=raw.fixed_pos.dtype)
    tip_obs, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tl, iq)
    raw.fixed_pos_obs_frame[:] = tip_obs
    return raw._get_observations()
