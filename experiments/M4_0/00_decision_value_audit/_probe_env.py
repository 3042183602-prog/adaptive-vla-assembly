#!/usr/bin/env python3
"""Live introspection probe for the M4.0-0 decision-value audit.

This is a diagnostic-only script: it builds one Factory env, prints the live peg/hole
geometry and observation layout, and checks the matched-state reset used by the audit.
It never writes into any protected Stage 0 / checkpoint path.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
# m361-lab keeps the Stage-0 result tree at ~/results/stage0, while the git checkout is the repo.
DATA_ROOT = os.path.join(os.path.expanduser("~"), "results") if os.path.isdir(os.path.join(os.path.expanduser("~"), "results", "stage0")) else os.path.join(REPO, "results")

ap = argparse.ArgumentParser()
ap.add_argument("--env-id", default="L020_S0")
ap.add_argument("--friction", type=float, default=None)
ap.add_argument("--out", default=os.path.join(REPO, "results", "M4_0", "decision_value_audit", "live_probe.json"))
args = ap.parse_args()

from isaaclab.app import AppLauncher
launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app

import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import math as math_utils
from isaaclab_tasks.utils import parse_env_cfg

REG = json.load(open(os.path.join(DATA_ROOT, "stage0", "registry", "environments.json"), encoding="utf-8"))
row = {e["env_id"]: e for e in REG["environments"]}[args.env_id]
peg_body = "/World/envs/env_.*/HeldAsset/forge_round_peg_8mm"
hole_body = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"

cfg = parse_env_cfg("IsaacContrib-Factory-PegInsert-Direct", device="cuda:0", num_envs=1)
cfg.seed = 0
cfg.task.fixed_asset_cfg.usd_path = row["usd_path"]
cfg.task.fixed_asset.spawn.usd_path = row["usd_path"]
cfg.task.fixed_asset_cfg.friction = float(args.friction if args.friction is not None else row["friction"])
cfg.task.fixed_asset.spawn.activate_contact_sensors = True
cfg.task.held_asset.spawn.activate_contact_sensors = True
# zero all reset perturbations: this is a matched-state diagnostic, not a task rollout
cfg.task.hand_init_pos_noise = [0.0, 0.0, 0.0]
cfg.task.hand_init_orn_noise = [0.0, 0.0, 0.0]
cfg.task.fixed_asset_init_pos_noise = [0.0, 0.0, 0.0]
cfg.task.fixed_asset_init_orn_range_deg = 0.0
cfg.task.held_asset_pos_noise = [0.0, 0.0, 0.0]
cfg.scene.held_contact = ContactSensorCfg(
    prim_path=peg_body, filter_prim_paths_expr=[hole_body], update_period=0.0,
    history_length=0, debug_vis=False, track_air_time=False, track_contact_points=False,
    force_threshold=1e-9, max_contact_data_count_per_prim=1024)

t0 = __import__("time").time()
env = gym.make("IsaacContrib-Factory-PegInsert-Direct", cfg=cfg)
raw = env.unwrapped
cs = raw.scene["held_contact"]
build_s = __import__("time").time() - t0

t0 = __import__("time").time()
obs, _ = env.reset()
reset_s = __import__("time").time() - t0
o = raw._get_observations()
pol = o["policy"] if isinstance(o, dict) else o
pol = pol if torch.is_tensor(pol) else torch.as_tensor(pol)
pol = pol[0].detach().cpu().numpy()

def vec(t):
    return t[0].detach().cpu().numpy().astype(float)

fixed_pos = vec(raw.fixed_pos)
fixed_quat = vec(raw.fixed_quat)
held_pos = vec(raw.held_pos)
held_quat = vec(raw.held_quat)
tip_pos = vec(raw.fingertip_midpoint_pos)
tip_quat = vec(raw.fingertip_midpoint_quat)
joint_pos = raw.joint_pos[0, :7].detach().cpu().numpy().astype(float)
joint_vel = raw.joint_vel[0, :7].detach().cpu().numpy().astype(float)
fm = cs.data.force_matrix_w
force = np.zeros(3)
if fm is not None:
    a = fm.detach().cpu().numpy().reshape(-1, 3)
    if len(a):
        force = a[int(np.argmax(np.linalg.norm(a, axis=1)))].astype(float)

def quat_rot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)

H_HOLE = float(raw.cfg_task.fixed_asset_cfg.height)
a_h = quat_rot(fixed_quat, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h) + 1e-12
entrance = fixed_pos + H_HOLE * a_h
peg_axis = quat_rot(held_quat, [0, 0, 1.0]); peg_axis /= np.linalg.norm(peg_axis) + 1e-12
# Held asset root is the peg centre; its height is the task's 50 mm peg.
peg_h = float(raw.cfg_task.held_asset_cfg.height)
peg_bottom = held_pos - 0.5 * peg_h * peg_axis
report = {
    "env_id": args.env_id,
    "friction": float(cfg.task.fixed_asset_cfg.friction),
    "build_seconds": round(build_s, 3),
    "reset_seconds": round(reset_s, 3),
    "obs_policy_shape": list(pol.shape),
    "obs_policy": pol.tolist(),
    "joint_pos": joint_pos.tolist(),
    "joint_vel": joint_vel.tolist(),
    "fixed_pos": fixed_pos.tolist(),
    "fixed_quat": fixed_quat.tolist(),
    "held_pos": held_pos.tolist(),
    "held_quat": held_quat.tolist(),
    "fingertip_pos": tip_pos.tolist(),
    "fingertip_quat": tip_quat.tolist(),
    "H_HOLE": H_HOLE,
    "peg_height": peg_h,
    "entrance_world": entrance.tolist(),
    "peg_bottom_world": peg_bottom.tolist(),
    "peg_bottom_minus_entrance_mm": ((peg_bottom - entrance) * 1000.0).tolist(),
    "entrance_minus_peg_bottom_mm": ((entrance - peg_bottom) * 1000.0).tolist(),
    "contact_force_n": float(np.linalg.norm(force)),
    "contact_force": force.tolist(),
    "raw_actions": raw.actions[0].detach().cpu().numpy().astype(float).tolist(),
    "step_dt": float(raw.step_dt),
    "decimation": int(raw.cfg.decimation),
    "ema_factor": float(raw.cfg.ctrl.ema_factor),
    "pos_action_threshold": list(map(float, raw.cfg.ctrl.pos_action_threshold)),
    "rot_action_threshold": list(map(float, raw.cfg.ctrl.rot_action_threshold)),
}
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=1)
print("PROBE " + json.dumps(report, indent=1), flush=True)
app.close()