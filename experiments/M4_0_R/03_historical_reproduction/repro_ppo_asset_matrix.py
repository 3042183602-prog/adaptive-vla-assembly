#!/usr/bin/env python3
"""M4.0-R Stage 2: historical frozen-PPO reproduction on the ORIGINAL factory hole vs Stage0 assets.

Only external diagnostics: no change to reward, success criterion, physics, geometry or action scale.
Every action is executed through a real env.step(); no IK surrogate.

Outputs one summary JSON + one per-step JSONL per (asset, episode).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import numpy as np

HOME = Path(os.path.expanduser("~"))
DESIGN_PATH = HOME / "experiments/pi05_belief_adapt/stage0/stage0_design.json"
REGISTRY_PATH = HOME / "results/stage0/registry/environments.json"
DESIGN = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
REGISTRY = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
BY_ID = {r["env_id"]: r for r in REGISTRY["environments"]}
ORIGINAL_USD = DESIGN["server"]["original_hole_usd"]
TIP = 0.025
H_HOLE = 0.025

ASSETS = {
    "original": {"env_id": "FACTORY_NATIVE", "usd_path": ORIGINAL_USD,
                 "clearance_um": 507.0, "friction": 0.75, "topology": "blind, 45deg x 1mm chamfer"},
    "L020_S0": {"env_id": "L020_S0", "usd_path": BY_ID["L020_S0"]["usd_path"],
                "clearance_um": BY_ID["L020_S0"]["clearance_um"],
                "friction": BY_ID["L020_S0"]["friction"], "topology": "through, no chamfer"},
    "L070_S0": {"env_id": "L070_S0", "usd_path": BY_ID["L070_S0"]["usd_path"],
                "clearance_um": BY_ID["L070_S0"]["clearance_um"],
                "friction": BY_ID["L070_S0"]["friction"], "topology": "through, no chamfer"},
    "L700_S0": {"env_id": "L700_S0", "usd_path": BY_ID["L700_S0"]["usd_path"],
                "clearance_um": BY_ID["L700_S0"]["clearance_um"],
                "friction": BY_ID["L700_S0"]["friction"], "topology": "through, no chamfer"},
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def quat_rot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def measure(raw, cs, asset):
    fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
    fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
    hp = raw.held_pos[0].detach().cpu().numpy().astype(float)
    hq = raw.held_quat[0].detach().cpu().numpy().astype(float)
    tp = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
    tq = raw.fingertip_midpoint_quat[0].detach().cpu().numpy().astype(float)
    joint = raw.joint_pos[0, :7].detach().cpu().numpy().astype(float)
    jvel = raw.joint_vel[0, :7].detach().cpu().numpy().astype(float)
    ema = raw.actions[0].detach().cpu().numpy().astype(float)
    a_h = quat_rot(fq, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h) + 1e-12
    a_p = quat_rot(hq, [0, 0, 1.0]); a_p /= np.linalg.norm(a_p) + 1e-12
    a_t = quat_rot(tq, [0, 0, 1.0]); a_t /= np.linalg.norm(a_t) + 1e-12
    entrance = fp + H_HOLE * a_h
    # held_pos is the peg origin at the peg's lower face in this asset (validated by the 24.99 mm stock run)
    d = hp - entrance
    depth = -float(np.dot(d, a_h)) * 1000.0
    lat_vec = (d - np.dot(d, a_h) * a_h) * 1000.0
    lateral = float(np.linalg.norm(lat_vec))
    tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1.0, 1.0))))
    F = np.zeros(3)
    fm = cs.data.force_matrix_w if cs is not None else None
    if fm is not None:
        arr = fm.detach().cpu().numpy().reshape(-1, 3)
        if len(arr):
            F = arr[int(np.argmax(np.linalg.norm(arr, axis=1)))].astype(float)
    Fax = float(np.dot(F, a_h)); Frad = float(np.linalg.norm(F - Fax * a_h))
    # Is the peg tip actually over/inside the nominal bore circle at the current axial station?
    # Conservative: use the straight-wall radial clearance (not mouth/chamfer).
    inside_radial = bool(lateral <= float(asset["clearance_um"]) + 50.0)
    return {
        "fixed_pos": fp.tolist(), "fixed_quat": fq.tolist(),
        "held_pos": hp.tolist(), "held_quat": hq.tolist(),
        "fingertip_pos": tp.tolist(), "fingertip_quat": tq.tolist(),
        "joint_pos_7": joint.tolist(), "joint_vel_7": jvel.tolist(), "ema_action_6": ema.tolist(),
        "hole_axis": a_h.tolist(), "peg_axis": a_p.tolist(), "fingertip_axis": a_t.tolist(),
        "hole_entrance": entrance.tolist(),
        "depth_mm": round(depth, 4), "lateral_mm": round(lateral, 4),
        "lat_vec_mm": lat_vec.tolist(), "tilt_deg": round(tilt, 4),
        "depth_fingertip_mm": round(-float(np.dot(tp - entrance, a_h)) * 1000.0, 4),
        "contact_force": F.tolist(), "contact_force_n": round(float(np.linalg.norm(F)), 4),
        "contact_force_axial_n": round(Fax, 4), "contact_force_radial_n": round(Frad, 4),
        "in_contact": bool(float(np.linalg.norm(F)) > 0.2),
        "tip_inside_nominal_bore_circle": inside_radial,
        "peg_bottom_below_mouth_mm": round(depth, 4),
        "blind_hole_floor_penetration_mm": (round(max(0.0, depth - 25.0), 4)
                                            if asset["env_id"] == "FACTORY_NATIVE" else None),
        "through_hole_protrusion_mm": (round(max(0.0, depth - 25.0), 4)
                                       if asset["env_id"] != "FACTORY_NATIVE" else None),
    }


def build_asset(asset):
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import parse_env_cfg
    cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
    cfg.seed = int(SEED0)
    cfg.task.fixed_asset.spawn.usd_path = asset["usd_path"]
    cfg.task.fixed_asset_cfg.friction = float(asset["friction"])
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path="/World/envs/env_.*/HeldAsset/" + DESIGN["peg"]["body_name"],
        filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
        track_contact_points=False, force_threshold=1e-9)
    env = gym.make(DESIGN["task"], cfg=cfg)
    raw = env.unwrapped
    return env, raw


def make_player(env):
    import torch
    import yaml
    from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner
    wenv = RlGamesVecEnvWrapper(env, "cuda:0", 100.0, 1.0)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper",
                                          "env_creator": lambda **kw: wenv})
    runner = Runner()
    runner.load(yaml.safe_load(open(DESIGN["server"]["ppo_cfg"], encoding="utf-8")))
    runner.reset()
    player = runner.create_player()
    player.env = wenv
    player.restore(DESIGN["server"]["ppo_ckpt"])
    player.is_deterministic = True
    return player


def run_episode(env, raw, cs, player, asset, ep, out):
    import torch
    seed = int(SEED0 + ep)
    try:
        env.reset(seed=seed)
    except TypeError:
        env.reset()
    try:
        player.reset()
    except Exception:
        pass
    rows = []
    for k in range(MAX_STEPS):
        # state before action (the action is computed from this observation, then executed)
        m = measure(raw, cs, asset)
        succ_before = raw._get_curr_successes(float(raw.cfg_task.success_threshold), check_rot=True)
        o = raw._get_observations()
        o = o["policy"] if isinstance(o, dict) else o
        with torch.no_grad():
            pol = player.get_action(o, is_deterministic=True)
        pol = torch.as_tensor(pol, dtype=torch.float32, device="cuda:0").reshape(1, 6)
        obs, rew, term, trunc, info = env.step(pol)
        succ_after = raw._get_curr_successes(float(raw.cfg_task.success_threshold), check_rot=True)
        row = {"k": k, "seed": seed, "reward": float(torch.as_tensor(rew).reshape(-1)[0]),
               "success_before": bool(succ_before[0]), "success_after": bool(succ_after[0]),
               "terminated": bool(torch.as_tensor(term).reshape(-1)[0]),
               "truncated": bool(torch.as_tensor(trunc).reshape(-1)[0]),
               "policy_action_6": pol[0].detach().cpu().numpy().tolist()}
        row.update(m)
        row["depth_mm"] = round(float(row["depth_mm"]), 4)
        row["lateral_mm"] = round(float(row["lateral_mm"]), 4)
        rows.append(row)
        if k % 10 == 0 or k == MAX_STEPS - 1:
            print("STEP " + json.dumps({kk: row[kk] for kk in (
                "k", "depth_mm", "lateral_mm", "tilt_deg", "contact_force_n",
                "success_after", "reward")}), flush=True)
        if row["terminated"] or row["truncated"]:
            break
    depths = [r["depth_mm"] for r in rows]
    lats = [r["lateral_mm"] for r in rows]
    forces = [r["contact_force_n"] for r in rows]
    imax = int(np.argmax(depths)) if depths else 0
    summary = {
        "asset": asset["env_id"], "episode": ep, "seed": seed,
        "usd_path": asset["usd_path"], "usd_sha256": asset["usd_sha256"],
        "clearance_um": asset["clearance_um"], "friction": asset["friction"],
        "topology": asset["topology"],
        "checkpoint": str(DESIGN["server"]["ppo_ckpt"]),
        "checkpoint_sha256": CKPT_SHA,
        "steps_executed": len(rows),
        "reward_sum": round(sum(r["reward"] for r in rows), 6),
        "success_any_official": bool(any(r["success_after"] for r in rows)),
        "success_first_k": next((r["k"] for r in rows if r["success_after"]), None),
        "max_depth_mm": round(max(depths), 4) if depths else None,
        "lateral_at_max_depth_mm": round(lats[imax], 4) if lats else None,
        "min_lateral_mm": round(min(lats), 4) if lats else None,
        "final_depth_mm": depths[-1] if depths else None,
        "final_lateral_mm": lats[-1] if lats else None,
        "tilt_deg_last": rows[-1]["tilt_deg"] if rows else None,
        "max_force_n": round(max(forces), 4) if forces else None,
        "max_force_axial_n": round(max(r["contact_force_axial_n"] for r in rows), 4) if rows else None,
        "max_force_radial_n": round(max(r["contact_force_radial_n"] for r in rows), 4) if rows else None,
        "n_contact_steps": int(sum(1 for r in rows if r["in_contact"])),
        "n_steps_depth_gt_25mm": int(sum(1 for r in rows if r["depth_mm"] > 25.0)),
        "n_steps_inside_nominal_bore_circle": int(sum(1 for r in rows
                                                       if r["tip_inside_nominal_bore_circle"])),
        "max_blind_floor_penetration_mm": (max((r["blind_hole_floor_penetration_mm"] or 0.0)
                                               for r in rows) if rows else None),
        "max_through_protrusion_mm": (max((r["through_hole_protrusion_mm"] or 0.0)
                                          for r in rows) if rows else None),
        "wall_seconds": round(time.time() - T0, 2),
    }
    stem = f"{asset['env_id']}_ep{ep:03d}"
    (out / (stem + ".json")).write_text(json.dumps({"summary": summary, "rows": rows,
                                                       "asset": asset}, indent=1), encoding="utf-8")
    body = "\n".join(json.dumps(r) for r in rows) + "\n"
    (out / (stem + ".jsonl")).write_text(body, encoding="utf-8")
    print("EPISODE " + json.dumps(summary), flush=True)
    return summary


ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--assets", default="original,L700_S0")
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--max-steps", type=int, default=149)
ap.add_argument("--seed", type=int, default=20270601)
args = ap.parse_args()
OUT = Path(args.out_dir); OUT.mkdir(parents=True, exist_ok=True)
SEED0 = args.seed
MAX_STEPS = args.max_steps
T0 = time.time()
CKPT = DESIGN["server"]["ppo_ckpt"]
CKPT_SHA = sha256(CKPT)

for a in ASSETS.values():
    if a["env_id"] != "FACTORY_NATIVE":
        a["usd_sha256"] = BY_ID[a["env_id"]]["usd_sha256"]
    else:
        a["usd_sha256"] = sha256(a["usd_path"])
print("MANIFEST " + json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "checkpoint": CKPT, "checkpoint_sha256": CKPT_SHA,
                                "assets": ASSETS, "seed0": SEED0,
                                "episodes": args.episodes, "max_steps": MAX_STEPS}), flush=True)

from isaaclab.app import AppLauncher  # noqa: E402
launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app

summaries = []
for name in [s.strip() for s in args.assets.split(",") if s.strip()]:
    asset = dict(ASSETS[name])
    print(f"[asset] {name} usd={asset['usd_path']} sha={asset['usd_sha256']}", flush=True)
    env, raw = build_asset(asset)
    player = make_player(env)
    cs = raw.scene["held_contact"]
    try:
        for ep in range(args.episodes):
            summaries.append(run_episode(env, raw, cs, player, asset, ep, OUT))
    finally:
        try:
            env.close()
        except Exception:
            pass
OUT.joinpath("index.json").write_text(json.dumps({
    "manifest": {"checkpoint": CKPT, "checkpoint_sha256": CKPT_SHA, "seed0": SEED0,
                 "assets": {k: dict(v) for k, v in ASSETS.items()}},
    "episodes": summaries}, indent=1), encoding="utf-8")
print("SUMMARY " + json.dumps(summaries), flush=True)
app.close()
