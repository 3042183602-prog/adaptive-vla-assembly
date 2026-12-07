#!/usr/bin/env python3
"""M4.0-R G6: external DIAGNOSTIC (Oracle) Cartesian waypoint controller.

NOT pi0.5 and NOT the frozen PPO. It reads the ground-truth hole pose from the simulator
and commands a 6-D delta action through the unmodified env.step. Physics, reward, success
criterion, action scale and geometry are untouched. It answers only:
is there a successful trajectory in the current environment under the current
4-effective-DOF action authority?

Phases: align laterally 30 mm above the mouth -> descend along the hole axis to 24.5 mm.
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--asset", default="original")
ap.add_argument("--episodes", type=int, default=1)
ap.add_argument("--max-steps", type=int, default=149)
ap.add_argument("--seed", type=int, default=20270601)
ap.add_argument("--gain", type=float, default=0.5)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

from isaaclab.app import AppLauncher
launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app

import gymnasium as gym
import numpy as np
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab.sensors import ContactSensorCfg
from isaaclab_tasks.utils import parse_env_cfg

HOME = os.path.expanduser("~")
DESIGN = json.load(open(HOME + "/experiments/pi05_belief_adapt/stage0/stage0_design.json"))
REG = json.load(open(HOME + "/results/stage0/registry/environments.json"))
BY_ID = {r["env_id"]: r for r in REG["environments"]}
ORIGINAL = DESIGN["server"]["original_hole_usd"]
TIP = 0.025

if a.asset == "original":
    asset = {"id": "FACTORY_NATIVE", "usd": ORIGINAL, "clearance_um": 507.0,
             "friction": 0.75}
else:
    row = BY_ID[a.asset]
    asset = {"id": a.asset, "usd": row["usd_path"], "clearance_um": row["clearance_um"],
             "friction": row["friction"]}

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
T0 = time.time()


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
    e = fp + TIP * a_h
    d = hp - e
    depth = -float(np.dot(d, a_h)) * 1000.0
    lat = float(np.linalg.norm(d - np.dot(d, a_h) * a_h)) * 1000.0
    tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1.0, 1.0))))
    F = np.zeros(3)
    fm = cs.data.force_matrix_w
    if fm is not None:
        arr = fm.detach().cpu().numpy().reshape(-1, 3)
        if len(arr):
            F = arr[int(np.argmax(np.linalg.norm(arr, axis=1)))].astype(float)
    return {"held_pos": hp.tolist(), "fixed_pos": fp.tolist(), "hole_entrance": e.tolist(),
            "hole_axis": a_h.tolist(), "peg_axis": a_p.tolist(),
            "depth_mm": round(depth, 4), "lateral_mm": round(lat, 4),
            "tilt_deg": round(tilt, 4), "contact_force_n": round(float(np.linalg.norm(F)), 4),
            "contact_force": F.tolist(), "fingertip_pos": tp.tolist(),
            "joint_pos_7": raw.joint_pos[0, :7].detach().cpu().numpy().tolist(),
            "joint_vel_7": raw.joint_vel[0, :7].detach().cpu().numpy().tolist(),
            "ema_action_6": raw.actions[0].detach().cpu().numpy().tolist()}


summaries = []
for ep in range(a.episodes):
    seed = int(a.seed + ep)
    env.reset(seed=seed)
    insert_started = False
    rows = []
    for k in range(a.max_steps):
        m = measure()
        e = np.asarray(m["hole_entrance"], float)
        ah = np.asarray(m["hole_axis"], float)
        p = np.asarray(m["held_pos"], float)
        d = p - e
        depth = -float(np.dot(d, ah)) * 1000.0
        lat = float(np.linalg.norm(d - np.dot(d, ah) * ah)) * 1000.0
        # Hold the current axial height while centering; once lateral < 300 um, descend
        # along the hole axis in 5 mm target increments. If contact pushes lateral error
        # above 500 um, pause the descent and re-center. This is a trajectory controller,
        # not a state machine that can chatter between align/insert.
        s = depth / 1000.0  # signed insertion coordinate: negative = above mouth, positive = inside
        # Fly directly to 5 mm above the mouth while centering; then descend in 5 mm
        # target increments. The trajectory is continuous, so it cannot chatter between
        # an align and an insert state.
        if s < -0.005:
            s_target = -0.005
        else:
            s_target = min(s + 0.005, 0.0245)
        if lat > 0.50 and s > 0.0:
            s_target = s  # contact-induced lateral error: pause the descent and re-center
            phase = "hold"
        elif s < -0.005:
            phase = "align"
        else:
            phase = "insert"
        target = e - s_target * ah
        err = target - p
        pos_action = np.clip(err / 0.02 * a.gain, -1.0, 1.0)
        if abs(float(np.dot(err, ah))) < 0.0004 and lat < 0.30:
            pos_action = np.zeros(3)
        act = np.zeros(6, np.float32)
        act[:3] = pos_action
        obs, rew, term, trunc, info = env.step(
            torch.as_tensor(act, dtype=torch.float32, device="cuda:0").reshape(1, 6))
        post = measure()
        succ = bool(raw._get_curr_successes(float(raw.cfg_task.success_threshold),
                                            check_rot=False)[0])
        row = {"k": k, "episode": ep, "seed": seed, "phase": phase,
               "target": target.tolist(), "cmd_action_6": act.tolist(),
               "reward": float(torch.as_tensor(rew).reshape(-1)[0]),
               "success": succ, "terminated": bool(torch.as_tensor(term).reshape(-1)[0]),
               "truncated": bool(torch.as_tensor(trunc).reshape(-1)[0])}
        row.update(m)
        row.update(post)
        rows.append(row)
        if k % 10 == 0 or k == a.max_steps - 1:
            print("STEP " + json.dumps({kk: row[kk] for kk in (
                "k", "phase", "depth_mm", "lateral_mm", "tilt_deg", "contact_force_n",
                "success")}), flush=True)
        if row["terminated"] or row["truncated"] or succ:
            break
    depths = [r["depth_mm"] for r in rows]
    lats = [r["lateral_mm"] for r in rows]
    forces = [r["contact_force_n"] for r in rows]
    summary = {"asset": asset["id"], "episode": ep, "seed": seed, "steps": len(rows),
               "success_any": bool(any(r["success"] for r in rows)),
               "success_first_k": next((r["k"] for r in rows if r["success"]), None),
               "max_depth_mm": round(max(depths), 4), "final_depth_mm": depths[-1],
               "min_lateral_mm": round(min(lats), 4), "final_lateral_mm": lats[-1],
               "max_force_n": round(max(forces), 4), "tilt_deg_last": rows[-1]["tilt_deg"],
               "wall_seconds": round(time.time() - T0, 2)}
    open(os.path.join(a.out, "%s_ep%03d.json" % (asset["id"], ep)), "w").write(
        json.dumps({"summary": summary, "asset": asset, "rows": rows}, indent=1))
    body = "\n".join(json.dumps(r) for r in rows) + "\n"
    open(os.path.join(a.out, "%s_ep%03d.jsonl" % (asset["id"], ep)), "w").write(body)
    summaries.append(summary)
    print("EPISODE " + json.dumps(summary), flush=True)

open(os.path.join(a.out, "index.json"), "w").write(json.dumps({"asset": asset,
                                                              "episodes": summaries}, indent=1))
print("SUMMARY " + json.dumps(summaries), flush=True)
env.close()
app.close()
