#!/usr/bin/env python3
"""M4.0-R instrumented frozen-PPO run: same startup/runner path as the historical eval,
with per-step geometry/force/action logging. No protected file is modified."""
import argparse
import json
import os
import time

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--max-steps", type=int, default=149)
ap.add_argument("--asset", default="original")
ap.add_argument("--seed", type=int, default=20270601)
ap.add_argument("--out", required=True)
a, _ = ap.parse_known_args()

from isaaclab.app import AppLauncher
launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app

import gymnasium as gym
import numpy as np
import torch
import yaml
import isaaclab_tasks  # noqa: F401
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner

HOME = os.path.expanduser("~")
DESIGN = json.load(open(HOME + "/experiments/pi05_belief_adapt/stage0/stage0_design.json"))
REG = json.load(open(HOME + "/results/stage0/registry/environments.json"))
BY_ID = {r["env_id"]: r for r in REG["environments"]}
ORIGINAL = DESIGN["server"]["original_hole_usd"]
CKPT = DESIGN["server"]["ppo_ckpt"]
CFG = DESIGN["server"]["ppo_cfg"]
TIP = 0.025


def scan_asset(name):
    if name == "original":
        return {"id": "FACTORY_NATIVE", "usd": ORIGINAL, "clearance_um": 507.0,
                "friction": 0.75, "topology": "blind, 45deg x 1mm chamfer"}
    row = BY_ID[name]
    return {"id": name, "usd": row["usd_path"], "clearance_um": row["clearance_um"],
            "friction": row["friction"], "topology": "through, no chamfer"}


asset = scan_asset(a.asset)
OUT = a.out
os.makedirs(OUT, exist_ok=True)
T0 = time.time()

cfg = parse_env_cfg("IsaacContrib-Factory-PegInsert-Direct", device="cuda:0", num_envs=1)
cfg.seed = int(a.seed)
cfg.task.fixed_asset.spawn.usd_path = asset["usd"]
cfg.task.fixed_asset_cfg.friction = float(asset["friction"])
cfg.task.fixed_asset.spawn.activate_contact_sensors = True
cfg.task.held_asset.spawn.activate_contact_sensors = True
cfg.scene.held_contact = ContactSensorCfg(
    prim_path="/World/envs/env_.*/HeldAsset/" + DESIGN["peg"]["body_name"],
    filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
    update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
    track_contact_points=False, force_threshold=1e-9)
env = gym.make("IsaacContrib-Factory-PegInsert-Direct", cfg=cfg)
raw = env.unwrapped
cs = raw.scene["held_contact"]
wenv = RlGamesVecEnvWrapper(env, "cuda:0", 100.0, 1.0)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper",
                                      "env_creator": lambda **kw: wenv})
runner = Runner()
runner.load(yaml.safe_load(open(CFG, encoding="utf-8")))
runner.reset()
player = runner.create_player()
player.restore(CKPT)
player.is_deterministic = True
player.reset()


def quat_rot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def measure():
    fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
    fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
    hp = raw.held_pos[0].detach().cpu().numpy().astype(float)
    hq = raw.held_quat[0].detach().cpu().numpy().astype(float)
    tp = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
    a_h = quat_rot(fq, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h) + 1e-12
    a_p = quat_rot(hq, [0, 0, 1.0]); a_p /= np.linalg.norm(a_p) + 1e-12
    entrance = fp + TIP * a_h
    d = hp - entrance
    depth = -float(np.dot(d, a_h)) * 1000.0
    lat = float(np.linalg.norm(d - np.dot(d, a_h) * a_h)) * 1000.0
    tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1.0, 1.0))))
    F = np.zeros(3)
    fm = cs.data.force_matrix_w
    if fm is not None:
        arr = fm.detach().cpu().numpy().reshape(-1, 3)
        if len(arr):
            F = arr[int(np.argmax(np.linalg.norm(arr, axis=1)))].astype(float)
    Fax = float(np.dot(F, a_h)); Frad = float(np.linalg.norm(F - Fax * a_h))
    return {
        "fixed_pos": fp.tolist(), "fixed_quat": fq.tolist(),
        "held_pos": hp.tolist(), "held_quat": hq.tolist(),
        "fingertip_pos": tp.tolist(),
        "hole_axis": a_h.tolist(), "peg_axis": a_p.tolist(),
        "hole_entrance": entrance.tolist(),
        "depth_mm": round(depth, 4), "lateral_mm": round(lat, 4),
        "tilt_deg": round(tilt, 4),
        "depth_fingertip_mm": round(-float(np.dot(tp - entrance, a_h)) * 1000.0, 4),
        "contact_force": F.tolist(), "contact_force_n": round(float(np.linalg.norm(F)), 4),
        "contact_force_axial_n": round(Fax, 4), "contact_force_radial_n": round(Frad, 4),
        "in_contact": bool(float(np.linalg.norm(F)) > 0.2),
        "joint_pos_7": raw.joint_pos[0, :7].detach().cpu().numpy().tolist(),
        "joint_vel_7": raw.joint_vel[0, :7].detach().cpu().numpy().tolist(),
        "ema_action_6": raw.actions[0].detach().cpu().numpy().tolist(),
    }


def unwrap_obs(obs):
    if isinstance(obs, dict):
        for key in ("policy", "obs"):
            if key in obs:
                return obs[key]
        return next(iter(obs.values()))
    return obs


def info_success(infos):
    if not isinstance(infos, dict):
        return False
    for key in ("logs_rew_curr_success", "success"):
        if key in infos:
            try:
                return bool(float(torch.as_tensor(infos[key]).reshape(-1)[0].item()) > 0.0)
            except Exception:
                return False
    return False


summaries = []
for ep in range(a.episodes):
    seed = int(a.seed + ep)
    try:
        obs = unwrap_obs(wenv.reset())
    except TypeError:
        obs = unwrap_obs(wenv.reset())
    player.reset()
    rows = []
    for k in range(a.max_steps):
        pre = measure()
        action = player.get_action(obs, is_deterministic=True)
        act = np.asarray(action.detach().cpu().reshape(-1), np.float32)[:6]
        obs_next, reward, dones, infos = wenv.step(action)
        post = measure()
        succ_info = info_success(infos)
        succ_env = bool(raw._get_curr_successes(float(raw.cfg_task.success_threshold),
                                                check_rot=True)[0])
        row = {"k": k, "episode": ep, "seed": seed,
               "policy_action_6": act.tolist(),
               "reward": float(torch.as_tensor(reward).reshape(-1)[0]),
               "success_info": bool(succ_info), "success_env": bool(succ_env),
               "done": bool(torch.as_tensor(dones).reshape(-1)[0])}
        row.update(pre)
        row.update(post)
        rows.append(row)
        obs = unwrap_obs(obs_next)
        if k % 10 == 0 or k == a.max_steps - 1:
            print("STEP " + json.dumps({kk: row[kk] for kk in (
                "k", "depth_mm", "lateral_mm", "tilt_deg", "contact_force_n",
                "success_env", "reward")}), flush=True)
        if row["done"]:
            break
    depths = [r["depth_mm"] for r in rows]
    lats = [r["lateral_mm"] for r in rows]
    forces = [r["contact_force_n"] for r in rows]
    imax = int(np.argmax(depths))
    summary = {"asset": asset["id"], "usd": asset["usd"], "clearance_um": asset["clearance_um"],
               "episode": ep, "seed": seed, "steps": len(rows),
               "reward_sum": round(sum(r["reward"] for r in rows), 6),
               "success_any_info": bool(any(r["success_info"] for r in rows)),
               "success_any_env": bool(any(r["success_env"] for r in rows)),
               "success_first_k": next((r["k"] for r in rows if r["success_env"]), None),
               "max_depth_mm": round(max(depths), 4),
               "lateral_at_max_depth_mm": round(lats[imax], 4),
               "min_lateral_mm": round(min(lats), 4),
               "final_depth_mm": depths[-1], "final_lateral_mm": lats[-1],
               "tilt_deg_last": rows[-1]["tilt_deg"],
               "max_force_n": round(max(forces), 4),
               "max_force_axial_n": max(r["contact_force_axial_n"] for r in rows),
               "max_force_radial_n": max(r["contact_force_radial_n"] for r in rows),
               "n_contact_steps": int(sum(1 for r in rows if r["in_contact"])),
               "n_steps_depth_gt_25mm": int(sum(1 for r in rows if r["depth_mm"] > 25.0)),
               "n_steps_lateral_lt_2_5mm": int(sum(1 for r in rows if r["lateral_mm"] < 2.5)),
               "max_blind_floor_penetration_mm": round(max(0.0, max(depths) - 25.0), 4),
               "wall_seconds": round(time.time() - T0, 2)}
    stem = "%s_ep%03d" % (asset["id"], ep)
    open(os.path.join(OUT, stem + ".json"), "w").write(
        json.dumps({"summary": summary, "asset": asset, "rows": rows}, indent=1))
    body = "\n".join(json.dumps(r) for r in rows) + "\n"
    open(os.path.join(OUT, stem + ".jsonl"), "w").write(body)
    summaries.append(summary)
    print("EPISODE " + json.dumps(summary), flush=True)

open(os.path.join(OUT, "index.json"), "w").write(json.dumps({
    "checkpoint": CKPT, "cfg": CFG, "asset": asset, "episodes": summaries}, indent=1))
print("SUMMARY " + json.dumps(summaries), flush=True)
env.close()
app.close()
