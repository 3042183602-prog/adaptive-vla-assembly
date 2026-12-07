#!/usr/bin/env python3
"""Shared, diagnostic-only helpers for M4.0-0 Review 2 / Review 4.

No protected artifact is modified.  The Factory/PhysX env is built from the Stage 0 registry
rows; a row's friction and mount tilt can be overridden explicitly for a physical pair.  All
matched-state resets zero the task's reset noise so that the only difference between the two
envs of a pair is the intended physical parameter.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
HOME = os.path.expanduser("~")
DATA_ROOT = (os.path.join(HOME, "results") if os.path.isdir(os.path.join(HOME, "results", "stage0"))
             else os.path.join(REPO, "results"))
OUT_ROOT = os.path.join(REPO, "results", "M4_0", "decision_value_audit")
REGISTRY = os.path.join(DATA_ROOT, "stage0", "registry", "environments.json")
PPO_CFG = os.path.join(HOME, "IsaacLab", "source", "isaaclab_tasks", "isaaclab_tasks",
                       "contrib", "factory", "agents", "rl_games_ppo_cfg.yaml")
PPO_CKPT = os.path.join(HOME, "IsaacLab", "logs", "rl_games", "Factory",
                        "2026-11-27_19-38-27", "nn", "Factory.pth")
H_HOLE = 0.025
PEG_BODY = "/World/envs/env_.*/HeldAsset/forge_round_peg_8mm"
HOLE_BODY = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"


def load_envs():
    with open(REGISTRY, encoding="utf-8") as f:
        reg = json.load(f)
    return {e["env_id"]: e for e in reg["environments"]}, reg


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


def mount_quat(row):
    deg = float(row.get("mount_tilt_deg", 0.0))
    return axis_angle_quat([1.0, 0.0, 0.0], math.radians(deg))


def make_row(base_row, *, friction=None, mount_tilt_deg=None, env_id=None):
    r = dict(base_row)
    if friction is not None:
        r["friction"] = float(friction)
    if mount_tilt_deg is not None:
        r["mount_tilt_deg"] = float(mount_tilt_deg)
    if env_id is not None:
        r["env_id"] = str(env_id)
    return r


def build_env(row, device="cuda:0"):
    """Build a Factory PegInsert env for one registry row (or a physical override row)."""
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg("IsaacContrib-Factory-PegInsert-Direct", device=device, num_envs=1)
    cfg.seed = 0
    cfg.task.fixed_asset_cfg.usd_path = row["usd_path"]
    cfg.task.fixed_asset.spawn.usd_path = row["usd_path"]
    cfg.task.fixed_asset_cfg.friction = float(row["friction"])
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    # matched-state diagnostic: remove every reset perturbation
    cfg.task.hand_init_pos_noise = [0.0, 0.0, 0.0]
    cfg.task.hand_init_orn_noise = [0.0, 0.0, 0.0]
    cfg.task.fixed_asset_init_pos_noise = [0.0, 0.0, 0.0]
    cfg.task.fixed_asset_init_orn_range_deg = 0.0
    cfg.task.held_asset_pos_noise = [0.0, 0.0, 0.0]
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path=PEG_BODY, filter_prim_paths_expr=[HOLE_BODY], update_period=0.0,
        history_length=0, debug_vis=False, track_air_time=False, track_contact_points=False,
        force_threshold=1e-9, max_contact_data_count_per_prim=1024)
    t0 = time.time()
    env = gym.make("IsaacContrib-Factory-PegInsert-Direct", cfg=cfg)
    raw = env.unwrapped
    cs = raw.scene["held_contact"]
    return {"env": env, "raw": raw, "cs": cs, "row": row, "build_seconds": time.time() - t0}


def _vec(t):
    return t[0].detach().cpu().numpy().astype(float)


def reset_matched(handle, spec):
    """Reset one env to a state specified relative to the *live* peg tip.

    spec keys:
      lateral_um : hole entrance displacement from the peg axis, in world x (positive = hole to +x)
      tilt_deg   : hole tilt relative to the row's mount orientation, about world x
      gap_um     : peg-tip axial clearance above the entrance plane (default 500 um)
      azimuth_rad: direction of the lateral displacement (default 0 = +x)
    """
    import torch
    from isaaclab.utils import math as math_utils

    env, raw = handle["env"], handle["raw"]
    row = handle["row"]
    env.reset()
    fixed = raw.scene["fixed_asset"]
    pb = fixed.data.root_pos_w[0].detach().clone()
    qb = fixed.data.root_quat_w[0].detach().clone()
    tip = _vec(raw.held_pos)
    q_mount = mount_quat(row)
    q_ep = axis_angle_quat([1.0, 0.0, 0.0], math.radians(float(spec.get("tilt_deg", 0.0))))
    q_delta = quat_mul(q_ep, q_mount)
    q_new = quat_mul(q_delta, [float(x) for x in qb])
    q_new = q_new / (np.linalg.norm(q_new) + 1e-12)
    a_h = quat_rot(q_new, [0.0, 0.0, 1.0])
    a_h = a_h / (np.linalg.norm(a_h) + 1e-12)
    lat_um = float(spec.get("lateral_um", 0.0))
    az = float(spec.get("azimuth_rad", 0.0))
    lat = np.array([math.cos(az), math.sin(az), 0.0]) * lat_um * 1e-6
    gap = float(spec.get("gap_um", 500.0)) * 1e-6
    # entrance = tip - gap*a_h + lateral ; fixed root = entrance - H_HOLE*a_h
    target = tip + lat - (gap + H_HOLE) * a_h
    dev, dtp = pb.device, pb.dtype
    with torch.no_grad():
        pose = torch.cat([torch.as_tensor(target, device=dev, dtype=dtp),
                          torch.as_tensor(q_new, device=dev, dtype=dtp)]).unsqueeze(0)
        fixed.write_root_pose_to_sim(pose)
        fixed.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtp))
    raw.step_sim_no_action()
    tl = torch.zeros((1, 3), device=raw.device)
    tl[:, 2] = H_HOLE
    iq = torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=raw.device, dtype=raw.fixed_pos.dtype)
    tip_obs, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tl, iq)
    raw.fixed_pos_obs_frame[:] = tip_obs
    obs = raw._get_observations()
    return obs


def contact_force(cs):
    fm = cs.data.force_matrix_w
    if fm is None:
        return np.zeros(3)
    a = fm.detach().cpu().numpy().reshape(-1, 3)
    if not len(a):
        return np.zeros(3)
    return a[int(np.argmax(np.linalg.norm(a, axis=1)))].astype(float)


def measure(handle):
    raw, cs, row = handle["raw"], handle["cs"], handle["row"]
    fp = _vec(raw.fixed_pos)
    fq = _vec(raw.fixed_quat)
    hp = _vec(raw.held_pos)
    hq = _vec(raw.held_quat)
    fp_tip = _vec(raw.fingertip_midpoint_pos)
    fq_tip = _vec(raw.fingertip_midpoint_quat)
    a_h = quat_rot(fq, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h) + 1e-12
    a_p = quat_rot(hq, [0, 0, 1.0]); a_p /= np.linalg.norm(a_p) + 1e-12
    entrance = fp + H_HOLE * a_h
    d_root = hp - entrance
    depth = -float(np.dot(d_root, a_h)) * 1000.0
    latvec = (d_root - np.dot(d_root, a_h) * a_h) * 1000.0
    d_tip = fp_tip - entrance
    depth_tool = -float(np.dot(d_tip, a_h)) * 1000.0
    lat_tool = (d_tip - np.dot(d_tip, a_h) * a_h) * 1000.0
    tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1.0, 1.0))))
    F = contact_force(cs)
    try:
        succ = bool(raw._get_curr_successes(float(raw.cfg_task.success_threshold),
                                            check_rot=True)[0])
    except Exception:
        succ = False
    return {
        "depth_mm": depth,
        "lateral_mm": float(np.linalg.norm(latvec)),
        "lat_vec_mm": latvec.tolist(),
        "depth_tool_mm": depth_tool,
        "lateral_tool_mm": float(np.linalg.norm(lat_tool)),
        "tilt_deg": tilt,
        "contact_force_n": float(np.linalg.norm(F)),
        "contact_force": F.tolist(),
        "in_contact": bool(float(np.linalg.norm(F)) > 0.04),
        "entered_1mm": bool(depth > 1.0),
        "success": succ,
        "fixed_pos": fp.tolist(), "fixed_quat": fq.tolist(),
        "held_pos": hp.tolist(), "held_quat": hq.tolist(),
        "fingertip_pos": fp_tip.tolist(), "fingertip_quat": fq_tip.tolist(),
        "entrance": entrance.tolist(),
    }


def policy_obs(raw):
    import torch
    o = raw._get_observations()
    x = o["policy"] if isinstance(o, dict) else o
    x = x if torch.is_tensor(x) else torch.as_tensor(x)
    return x.detach().cpu().numpy().astype(np.float32)


def make_ppo_player(handle):
    """One frozen PPO player; the env wrapper is only needed to construct it."""
    import yaml
    from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner

    wenv = RlGamesVecEnvWrapper(handle["env"], "cuda:0", 100.0, 1.0)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper",
                                         "env_creator": lambda **kw: wenv})
    runner = Runner()
    runner.load(yaml.safe_load(open(PPO_CFG, encoding="utf-8")))
    runner.reset()
    player = runner.create_player()
    player.env = wenv
    player.restore(PPO_CKPT)
    player.is_deterministic = True
    return player


def ppo_action(player, raw):
    import torch
    op = raw._get_observations()
    op = op["policy"] if isinstance(op, dict) else op
    op = op if torch.is_tensor(op) else torch.as_tensor(op)
    with torch.no_grad():
        a = player.get_action(op, is_deterministic=True)
    a_np = a.detach().cpu().numpy().astype(np.float32).reshape(-1)[:6]
    return a_np, op.detach().cpu().numpy().astype(np.float32)[0]


def step(handle, action):
    import torch
    raw = handle["raw"]
    a = torch.as_tensor(np.asarray(action, np.float32).reshape(1, 6), device="cuda:0")
    with torch.no_grad():
        env = handle["env"]
        obs, rew, term, trunc, info = env.step(a)
    return obs, float(torch.as_tensor(rew).reshape(-1)[0]), bool(
        torch.as_tensor(term).reshape(-1)[0]), bool(torch.as_tensor(trunc).reshape(-1)[0])


def json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=json_default)
        f.write("\n")


def append_jsonl(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=json_default) + "\n")