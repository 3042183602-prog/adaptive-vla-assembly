#!/usr/bin/env python3
"""Stage 0 diagnostic - why does the frozen policy never succeed?

Runs the SAME protocol against three hole assets (the untouched original, a tight Stage 0
environment and a loose one) with NO perturbation at all, and prints the task's own success
components step by step.  The original asset is the control: if the stock asset also fails, the
problem is in the harness, not in the generated bore geometry.

    python stage0_diagnose.py --envs ORIGINAL,L020_S0,L150_S0 --steps 200
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEOM_DIR = os.environ.get("STAGE0_GEOM_DIR",
                          "/home/student4/adaptive_vla_assembly/scripts/m3_11_0")
if os.path.isdir(GEOM_DIR):
    sys.path.insert(0, GEOM_DIR)

ap = argparse.ArgumentParser()
ap.add_argument("--design", default=str(HERE / "stage0_design.json"))
ap.add_argument("--envs", default="ORIGINAL,L020_S0,L150_S0")
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--offset-um", type=float, default=0.0)
ap.add_argument("--tilt-deg", type=float, default=0.0)
ap.add_argument("--device", default="cuda:0")
args, _ = ap.parse_known_args()

DESIGN = json.load(open(args.design, encoding="utf-8"))
RES = DESIGN["server"]["results_dir"]
REG = json.load(open(os.path.join(RES, "registry", "environments.json"), encoding="utf-8"))
BY_ID = {r["env_id"]: r for r in REG["environments"]}
def _ctrl(eid, path, friction=0.75):
    return {"env_id": eid, "usd_path": path, "friction": friction, "mount_tilt_deg": 0.0,
            "clearance_um": 0.0, "level_um": 0, "taper_um": 0.0, "chamfer_frac": 0.0,
            "chamfer_um": 0.0, "slot": 0, "split": "control", "usd_sha256": ""}


T214 = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets/factory"
CONTROLS = {
    # the untouched factory asset: its collider is a plain triangle mesh, which PhysX silently
    # converts to convexHull on an articulation -> the bore is CLOSED.  It is included precisely to
    # demonstrate that failure mode, not as a working baseline.
    "ORIGINAL": _ctrl("ORIGINAL", REG["original"]["path"]),
    # T2.1.4's sealed SDF assets: the known-good reference that DID resolve a 20 um bore
    "T214_TIGHT": _ctrl("T214_TIGHT", T214 + "/hole_factory_tight.usd"),
    "T214_NOMINAL": _ctrl("T214_NOMINAL", T214 + "/hole_factory_nominal.usd"),
    "T214_LOOSE": _ctrl("T214_LOOSE", T214 + "/hole_factory_loose.usd"),
}

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
from isaaclab.app import AppLauncher  # noqa: E402

launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402,F401
import isaaclab_tasks  # noqa: E402,F401
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.sim import PinholeCameraCfg  # noqa: E402,F401
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402
from isaaclab_tasks.contrib.factory import factory_utils  # noqa: E402
from isaaclab.utils.math import euler_xyz_from_quat  # noqa: E402,F401

QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)
PEG_BODY_PRIM = "/World/envs/env_.*/HeldAsset/" + DESIGN["peg"]["body_name"]
HOLE_COLLISION_PRIM = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"


def build(env_row):
    cfg = parse_env_cfg(DESIGN["task"], device=args.device, num_envs=1)
    cfg.task.fixed_asset_cfg.usd_path = env_row["usd_path"]
    cfg.task.fixed_asset.spawn.usd_path = env_row["usd_path"]
    cfg.task.fixed_asset_cfg.friction = float(env_row["friction"])
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path=PEG_BODY_PRIM, filter_prim_paths_expr=[HOLE_COLLISION_PRIM],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
        track_contact_points=False, force_threshold=1e-9)
    env = gym.make(DESIGN["task"], cfg=cfg)
    return env, env.unwrapped


def quat_rot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def axis_angle(axis, ang):
    ax = np.asarray(axis, float)
    ax /= (np.linalg.norm(ax) + 1e-12)
    s = math.sin(0.5 * ang)
    return (ax[0] * s, ax[1] * s, ax[2] * s, math.cos(0.5 * ang))


rows = []
for eid in [s.strip() for s in args.envs.split(",") if s.strip()]:
    row = CONTROLS[eid] if eid in CONTROLS else BY_ID[eid]
    print("=" * 100, flush=True)
    print("ENV", eid, "usd", os.path.basename(row["usd_path"]), "friction", row["friction"],
          flush=True)
    env, raw = build(row)
    step_dt = float(getattr(raw, "step_dt", raw.physics_dt * raw.cfg.decimation))
    tip_local_z = float(raw.cfg_task.fixed_asset_cfg.height) + float(
        raw.cfg_task.fixed_asset_cfg.base_height)
    succ_thr = float(raw.cfg_task.success_threshold)
    h_thr = float(raw.cfg_task.fixed_asset_cfg.height) * succ_thr
    print("success_threshold(frac of hole height)=%.4f -> height_threshold=%.4f m ; "
          "xy_thr=0.0025 m ; ee_success_yaw=%.4f rad"
          % (succ_thr, h_thr, float(raw.cfg_task.ee_success_yaw)), flush=True)
    wenv = RlGamesVecEnvWrapper(env, args.device, 100.0, 1.0)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
    env_configurations.register(
        "rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wenv})
    runner = Runner()
    runner.load(yaml.safe_load(open(DESIGN["server"]["ppo_cfg"], encoding="utf-8")))
    runner.reset()
    player = runner.create_player()
    player.env = wenv
    player.restore(DESIGN["server"]["ppo_ckpt"])
    player.is_deterministic = True

    env.reset()
    fixed = raw.scene["fixed_asset"]
    if args.offset_um > 0.0 or args.tilt_deg > 0.0:
        pb = fixed.data.root_pos_w[0].detach().clone()
        qb = fixed.data.root_quat_w[0].detach().clone()
        off = np.array([args.offset_um * 1e-6, 0.0, 0.0])
        dq = axis_angle([1.0, 0.0, 0.0], math.radians(args.tilt_deg))
        with torch.no_grad():
            newp = pb + torch.as_tensor(off, device=pb.device, dtype=pb.dtype)
            qn = math_utils.quat_mul(torch.as_tensor(dq, device=pb.device, dtype=pb.dtype
                                                     ).unsqueeze(0), qb.unsqueeze(0))
            qn = qn / torch.linalg.norm(qn, dim=-1, keepdim=True)
            fixed.write_root_pose_to_sim(torch.cat([newp, qn[0]], dim=0).unsqueeze(0))
            fixed.write_root_velocity_to_sim(torch.zeros((1, 6), device=pb.device, dtype=pb.dtype))
        raw.step_sim_no_action()
        tl = torch.zeros((1, 3), device=raw.device)
        tl[:, 2] = tip_local_z
        iq = torch.tensor([QUAT_IDENTITY], device=raw.device, dtype=raw.fixed_pos.dtype)
        tip, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tl, iq)
        raw.fixed_pos_obs_frame[:] = tip
        obs = raw._get_observations()
    else:
        obs = raw._get_observations()
    o = obs["policy"] if isinstance(obs, dict) else obs
    try:
        player.reset()
    except Exception:
        pass
    cs = raw.scene["held_contact"]
    hdr = "step | depth_root depth_tip lat_root lat_tip | |F| | task-space success components"
    print(hdr, flush=True)
    ever = False
    for t in range(args.steps):
        fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
        fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
        hp = raw.held_pos[0].detach().cpu().numpy().astype(float)
        tp = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
        tq = raw.fingertip_midpoint_quat[0].detach().cpu().numpy().astype(float)
        a_h = quat_rot(fq, [0, 0, 1.0])
        a_h /= np.linalg.norm(a_h)
        entrance = fp + tip_local_z * a_h
        dr = -float(np.dot(hp - entrance, a_h)) * 1000.0
        dt_ = -float(np.dot(tp - entrance, a_h)) * 1000.0
        lat_root = float(np.linalg.norm((hp - entrance) - np.dot(hp - entrance, a_h) * a_h)) * 1000
        lat_tip = float(np.linalg.norm((tp - entrance) - np.dot(tp - entrance, a_h) * a_h)) * 1000
        fm = cs.data.force_matrix_w
        F = 0.0
        if fm is not None:
            F = float(np.linalg.norm(fm.detach().cpu().numpy().reshape(-1, 3), axis=1).max())
        xy = float(np.linalg.norm((tp - fp)[:2])) * 1000.0
        z_disp = float(tp[2] - fp[2]) * 1000.0
        a_p = quat_rot(tq, [0, 0, 1.0])
        a_p /= np.linalg.norm(a_p)
        rot = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1, 1))))
        held_base_pos, held_base_quat = factory_utils.get_held_base_pose(
            raw.held_pos, raw.held_quat, raw.cfg_task.name, raw.cfg_task.fixed_asset_cfg,
            raw.num_envs, raw.device)
        tgt_pos, tgt_quat = factory_utils.get_target_held_base_pose(
            raw.fixed_pos, raw.fixed_quat, raw.cfg_task.name, raw.cfg_task.fixed_asset_cfg,
            raw.num_envs, raw.device)
        task_xy = float(torch.linalg.vector_norm(tgt_pos[:, 0:2] - held_base_pos[:, 0:2], dim=1)[0])
        task_z = float((held_base_pos[:, 2] - tgt_pos[:, 2])[0])
        yaw = float(factory_utils.wrap_yaw(
            euler_xyz_from_quat(raw.fingertip_midpoint_quat)[2])[0])
        cur = bool(raw._get_curr_successes(succ_thr, check_rot=True)[0].item())
        if t % 10 == 0 or t < 3:
            print("%4d | %8.2f %8.2f  %7.2f %7.2f | %5.2f | task_xy %7.2fmm task_z %8.3fmm "
                  "(thr %.3fmm) yaw %.3f (thr %.3f) cur_success %s"
                  % (t, dr, dt_, lat_root, lat_tip, F, task_xy * 1000.0, task_z * 1000.0,
                     h_thr * 1000.0, yaw, float(raw.cfg_task.ee_success_yaw), cur), flush=True)
        pol = player.get_action(o, is_deterministic=True)
        pol = torch.as_tensor(pol, dtype=torch.float32, device=args.device).reshape(1, 6)
        obs, rew, term, trunc, info = env.step(pol)
        o = obs["policy"] if isinstance(obs, dict) else obs
        s = False
        if isinstance(info, dict):
            for holder in (info, info.get("log") if isinstance(info.get("log"), dict) else {}):
                if "logs_rew_curr_success" in holder:
                    s = s or bool(float(torch.as_tensor(
                        holder["logs_rew_curr_success"]).reshape(-1)[0]) > 0)
        ever = ever or s
        if s:
            print("   *** success at step %d" % t, flush=True)
            break
    print("RESULT", eid, "success_any", ever, "step_dt", step_dt, flush=True)
    rows.append({"env": eid, "success_any": bool(ever)})
    env.close()

print("SUMMARY " + json.dumps(rows), flush=True)
app.close()
