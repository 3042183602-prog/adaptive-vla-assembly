#!/usr/bin/env python3
"""M3.11.0 - RGB-D task-outcome collection for Peg-in-Hole.

Why a new collector instead of reusing M3.10.2: the M3.10.2 episodes recorded no camera at
all (AppLauncher(enable_cameras=False)), so no frame there is time-synchronised with those 120
episodes.  This collector keeps the M3.10.2 *environment distribution* (12 equal tilt bands,
2 independent seed blocks, 5 episodes per (block, band) cell, 3 mm lateral offset, tilt-axis
azimuth random, hole pose perturbed at reset only) and records, at every control step:

  * two calibrated RGB-D cameras (rgb + distance_to_image_plane)
  * the 30-D deployable proprio, the 19-D policy observation, the 24-D privileged record
  * the action actually handed to the environment and the environment's smoothed action
  * the per-step success flag

Action protocol.  M3.10.2 used a scripted open-loop descent; its own privileged record shows
that the peg ends up >4 mm from the bore axis in 110/120 episodes (median 18 mm) and simply
rests on the table beside the hole, i.e. it never produces peg-in-hole physics.  A *task
outcome* dataset needs the peg to reach the bore, so this collector drives the frozen
RL-Games PPO expert (the same checkpoint as M3.1 / M3.2.3, no retraining) in closed loop on the
fresh observation at every step, and perturbs only the hole pose.

Nothing privileged is ever fed to a model as an input: the privileged record is written to
disk for supervision only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="pilot")
ap.add_argument("--episodes", type=int, default=12)
ap.add_argument("--bands", type=int, default=12)
ap.add_argument("--tilt-min", type=float, default=0.35)
ap.add_argument("--tilt-max", type=float, default=4.92)
ap.add_argument("--per-band-per-block", type=int, default=5)
ap.add_argument("--offset-mmm", type=float, default=3.0)
ap.add_argument("--max-steps", type=int, default=200)
ap.add_argument("--cam-res", type=int, default=384)
ap.add_argument("--cam-radius", type=float, default=0.26)
ap.add_argument("--cam-elev-deg", type=float, default=35.0)
ap.add_argument("--cam-azimuth-deg", type=float, nargs=2, default=(-55.0, 55.0))
ap.add_argument("--cam-fov-deg", type=float, default=45.2)
ap.add_argument("--focal-length", type=float, default=24.0)
ap.add_argument("--target-xyz", type=float, nargs=3, default=(0.6, 0.0, 0.075))
ap.add_argument("--jpeg-quality", type=int, default=92)
ap.add_argument("--depth-ul-per-m", type=float, default=10000.0)
ap.add_argument("--abort-step-mm", type=float, default=20.0)
ap.add_argument("--seed-base", type=int, default=20270501)
ap.add_argument("--out", default="data/m3_11_0/raw")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--task", default="IsaacContrib-Factory-PegInsert-Direct")
ap.add_argument("--cfg", default=None)
ap.add_argument("--ckpt", default=None)
args, _unknown = ap.parse_known_args()

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
from isaaclab.app import AppLauncher  # noqa: E402

launcher = AppLauncher({"headless": True, "enable_cameras": True})
app = launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402,F401
import isaaclab_tasks  # noqa: E402,F401
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim import PinholeCameraCfg  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402

QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)
HOME = Path.home()
DEFAULT_CFG = str(HOME / "IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/"
                  "rl_games_ppo_cfg.yaml")
DEFAULT_CKPT = str(HOME / "IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth")
CFG = args.cfg or DEFAULT_CFG
CKPT = args.ckpt or DEFAULT_CKPT
CAM_NAMES = ("cam_a", "cam_b")
OUT = ROOT / args.out


def log(*xs):
    print(*xs, flush=True)


def camera_poses():
    tgt = np.asarray(args.target_xyz, float)
    poses = []
    for az in args.cam_azimuth_deg:
        a, e, r = math.radians(float(az)), math.radians(args.cam_elev_deg), args.cam_radius
        d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
        pos = tgt + r * d
        poses.append((pos, G.lookat_opengl_xyzw(pos, tgt)))
    return poses


def build_env():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    poses = camera_poses()
    aperture = 2.0 * args.focal_length * math.tan(math.radians(args.cam_fov_deg) * 0.5)
    for name, (pos, rot) in zip(CAM_NAMES, poses):
        setattr(env_cfg.scene, name, CameraCfg(
            prim_path="/World/envs/env_.*/" + name,
            offset=CameraCfg.OffsetCfg(pos=tuple(float(v) for v in pos),
                                       rot=tuple(float(v) for v in rot), convention="opengl"),
            data_types=["rgb", "distance_to_image_plane"],
            width=int(args.cam_res), height=int(args.cam_res), update_period=0.0,
            depth_clipping_behavior="max",
            spawn=PinholeCameraCfg(focal_length=float(args.focal_length),
                                   focus_distance=400.0, horizontal_aperture=float(aperture),
                                   clipping_range=(0.02, 5.0)),
        ))
    env = gym.make(args.task, cfg=env_cfg)
    K = G.intrinsics(args.cam_res, args.cam_res, args.focal_length, aperture)
    K["metres_per_pixel_at_target"] = args.cam_radius / K["fx"]
    cams = [env.unwrapped.scene[n] for n in CAM_NAMES]
    return env, cams, K, poses


def read_camera(cam):
    rgb = cam.data.output.get("rgb")
    dep = cam.data.output.get("distance_to_image_plane")
    if rgb is None or dep is None:
        raise RuntimeError("camera missing rgb or depth output")
    rgb = rgb[0].detach().cpu().numpy()
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    d = dep[0].detach().cpu().numpy()
    if d.ndim == 3:
        d = d[..., 0]
    return np.ascontiguousarray(rgb), np.ascontiguousarray(d.astype(np.float32))


def policy_obs_tensor(o):
    if isinstance(o, dict):
        o = o["policy"]
    return o if torch.is_tensor(o) else torch.as_tensor(o)


env, cams, INTR, POSES = build_env()
raw = env.unwrapped
fixed_asset = raw.scene["fixed_asset"]
step_dt = float(getattr(raw, "step_dt", raw.physics_dt * raw.cfg.decimation))
TIP_LOCAL_Z = float(raw.cfg_task.fixed_asset_cfg.height) + float(
    raw.cfg_task.fixed_asset_cfg.base_height)


def proprio_of(o):
    jp = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
    jv = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
    x = policy_obs_tensor(o)[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((jp, jv, x[3:7], x[7:10], x[10:13], x[13:19]), 0).astype(np.float32)


def priv_of(o):
    def vec(v):
        return v[0].detach().cpu().numpy().astype(np.float32)
    x = policy_obs_tensor(o)[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((vec(raw.fixed_pos), vec(raw.fixed_quat), vec(raw.held_pos),
                           vec(raw.held_quat), vec(raw.fingertip_midpoint_pos),
                           vec(raw.fingertip_midpoint_quat), x[0:3]), 0).astype(np.float32)


def perturb(xy_mm, tilt_deg, rng):
    pb = fixed_asset.data.root_pos_w[0].detach().clone()
    qb = fixed_asset.data.root_quat_w[0].detach().clone()
    radius = float(xy_mm) / 1000.0
    if radius > 0:
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        off = np.array([radius * math.cos(ang), radius * math.sin(ang), 0.0])
    else:
        ang, off = 0.0, np.zeros(3)
    angle = math.radians(float(tilt_deg))
    if angle > 0:
        axis = rng.normal(size=3); axis[2] *= 0.2
        axis /= (np.linalg.norm(axis) + 1e-12)
        s = math.sin(0.5 * angle)
        dq = np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)])
    else:
        axis = np.array([0.0, 0.0, 1.0]); dq = np.array(QUAT_IDENTITY)
    dev, dtp = pb.device, pb.dtype
    with torch.no_grad():
        newp = pb + torch.as_tensor(off, device=dev, dtype=dtp)
        qn = math_utils.quat_mul(torch.as_tensor(dq, device=dev, dtype=dtp).unsqueeze(0),
                                 qb.unsqueeze(0))
        qn = qn / torch.linalg.norm(qn, dim=-1, keepdim=True)
        fixed_asset.write_root_pose_to_sim(torch.cat([newp, qn[0]], dim=0).unsqueeze(0))
        fixed_asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtp))
    raw.step_sim_no_action()
    tl = torch.zeros((1, 3), device=raw.device); tl[:, 2] = TIP_LOCAL_Z
    iq = torch.tensor([QUAT_IDENTITY], device=raw.device, dtype=raw.fixed_pos.dtype)
    tip, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tl, iq)
    raw.fixed_pos_obs_frame[:] = tip
    return raw._get_observations(), {"offset_vec_m": off.tolist(), "offset_direction_rad": ang,
                                     "tilt_axis": axis.tolist(), "tilt_deg_actual": float(tilt_deg)}


def save_frame(d, tag, t, rgb, depth):
    (d / "rgb" / tag).mkdir(parents=True, exist_ok=True)
    (d / "depth" / tag).mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(d / "rgb" / tag / ("f%04d.jpg" % t), quality=int(args.jpeg_quality),
                              subsampling=0)
    q = np.clip(np.rint(np.nan_to_num(depth, nan=0.0) * args.depth_ul_per_m), 0,
                65535).astype(np.uint16)
    Image.fromarray(q).save(d / "depth" / tag / ("f%04d.png" % t))


wenv = RlGamesVecEnvWrapper(env, args.device, 100.0, 1.0)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
env_configurations.register(
    "rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wenv})
agent_cfg = yaml.safe_load(open(CFG, encoding="utf-8"))
runner = Runner(); runner.load(agent_cfg); runner.reset()
player = runner.create_player()
player.env = wenv
player.restore(CKPT)
player.is_deterministic = True

raw.sim.render()
ISAAC_K = {}
for name, cam in zip(CAM_NAMES, cams):
    Km = cam.data.intrinsic_matrices[0].detach().cpu().numpy()
    ISAAC_K[name] = {"fx": float(Km[0, 0]), "fy": float(Km[1, 1]), "cx": float(Km[0, 2]),
                     "cy": float(Km[1, 2])}
    for k in ("fx", "fy", "cx", "cy"):
        if abs(ISAAC_K[name][k] - INTR[k]) > 1e-3:
            log("WARN intrinsics mismatch", name, k, ISAAC_K[name][k], INTR[k])
log("INTRINSICS", json.dumps(INTR))
log("ISAAC_INTRINSICS", json.dumps(ISAAC_K))
for name, (pos, rot) in zip(CAM_NAMES, POSES):
    log("CAM_POSE", name, "pos", np.round(pos, 4).tolist(), "rot_xyzw", np.round(rot[:], 5).tolist())


def plan_episodes(n):
    return [(i, i % args.bands,
             "A" if (i // (args.bands * args.per_band_per_block)) % 2 == 0 else "B")
            for i in range(n)]


def run_episode(ep_idx, band, block, seed):
    rng = np.random.default_rng(seed)
    w = (args.tilt_max - args.tilt_min) / args.bands
    lo = args.tilt_min + band * w
    tilt = float(rng.uniform(lo, lo + w))
    env.reset()
    obs, pert = perturb(args.offset_mmm, tilt, rng)
    op = policy_obs_tensor(obs)
    try:
        player.reset()
    except Exception:
        pass
    d = OUT / args.stage / ("ep_%03d" % ep_idx)
    d.mkdir(parents=True, exist_ok=True)
    rows = {k: [] for k in ("step", "phase", "action_policy", "action_ema", "proprio",
                            "obs_policy", "privileged", "reward", "success", "wall_ts",
                            "cam_read_s")}
    dstat = {n: {"valid_frac": [], "min": [], "max": []} for n in CAM_NAMES}
    abort_reason, success, t = None, False, 0
    prev_fp = priv_of(op)[14:17].copy()
    while t < args.max_steps:
        raw.sim.render()
        tc = time.perf_counter()
        for name, cam in zip(CAM_NAMES, cams):
            rgb, dep = read_camera(cam)
            save_frame(d, name, t, rgb, dep)
            ok = np.isfinite(dep) & (dep > 0.02) & (dep < 4.9)
            dstat[name]["valid_frac"].append(float(ok.mean()))
            dstat[name]["min"].append(float(dep[ok].min()) if ok.any() else -1.0)
            dstat[name]["max"].append(float(dep[ok].max()) if ok.any() else -1.0)
        cam_dt = time.perf_counter() - tc
        prop, priv = proprio_of(op), priv_of(op)
        act = player.get_action(op, is_deterministic=True)
        act = torch.as_tensor(act, dtype=torch.float32, device=args.device).reshape(1, 6)
        rows["step"].append(t); rows["phase"].append("ppo")
        rows["action_policy"].append(act[0].detach().cpu().numpy().astype(np.float32))
        rows["action_ema"].append(raw.actions[0].detach().cpu().numpy().astype(np.float32))
        rows["proprio"].append(prop)
        rows["obs_policy"].append(op[0].detach().cpu().numpy().astype(np.float32))
        rows["privileged"].append(priv)
        rows["wall_ts"].append(float(time.perf_counter()))
        rows["cam_read_s"].append(float(cam_dt))
        if not (np.isfinite(prop).all() and np.isfinite(priv).all()):
            abort_reason = "non_finite"; break
        obs, rew, term, trunc, info = env.step(act)
        op = policy_obs_tensor(obs)
        rows["reward"].append(float(torch.as_tensor(rew).reshape(-1)[0]))
        s = False
        for key in ("logs_rew_curr_success", "log", "episode"):
            cont = info.get(key) if isinstance(info, dict) else None
            if key == "logs_rew_curr_success" and cont is not None:
                s = s or bool(float(torch.as_tensor(cont).reshape(-1)[0]) > 0)
            elif isinstance(cont, dict) and "logs_rew_curr_success" in cont:
                s = s or bool(float(torch.as_tensor(cont["logs_rew_curr_success"]).reshape(-1)[0]) > 0)
        success = success or s
        rows["success"].append(float(s))
        finished = bool(torch.as_tensor(term).reshape(-1)[0].item()) or bool(
            torch.as_tensor(trunc).reshape(-1)[0].item())
        fp = priv_of(op)[14:17]
        step_disp = float(np.linalg.norm(fp - prev_fp)); prev_fp = fp.copy()
        if finished:
            # the environment resets inside step(), so the pose jump of a terminal step is not
            # a physical anomaly and must not be counted as a safety abort
            break
        if step_disp * 1000.0 > args.abort_step_mm:
            abort_reason = "single_step_displacement_gt_bound"; break
        t += 1
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    n = len(arrays["step"])
    for k in ("reward", "success"):
        if len(arrays[k]) < n:
            arrays[k] = np.concatenate([arrays[k], np.zeros(n - len(arrays[k]))])
    np.savez_compressed(d / "arrays.npz", **arrays)
    priv0 = arrays["privileged"][0] if n else np.zeros(24, np.float32)
    o0 = G.outcome_from_pose(priv0[0:3], priv0[3:7], priv0[7:10], priv0[10:14])
    meta = {"episode_index": int(ep_idx), "seed": int(seed), "band": int(band),
            "band_lo_deg": float(lo), "band_hi_deg": float(lo + w),
            "tilt_requested_deg": tilt,
            "tilt_measured_deg": float(o0["axis_error_tot_deg"]),
            "offset_mm_requested": args.offset_mmm, "perturbation": pert, "block": block,
            "steps": n, "step_dt": step_dt, "success": bool(success),
            "abort_reason": abort_reason, "action_protocol": "frozen_ppo_closed_loop",
            "policy_ckpt": CKPT, "policy_cfg": CFG, "cameras": list(CAM_NAMES),
            "intrinsics": INTR, "isaac_intrinsics": ISAAC_K,
            "projection_convention": "opengl: u=cx+fx*px/d, v=cy-fy*py/d, d=-pz",
            "camera_poses": [{"name": nm, "pos": [float(x) for x in p],
                              "rot_xyzw": [float(x) for x in r]}
                             for nm, (p, r) in zip(CAM_NAMES, POSES)],
            "depth_encoding": "uint16 png, metres * %g" % args.depth_ul_per_m,
            "privileged_used_as_input": False,
            "camera_summary": {k: {"valid_frac_mean": float(np.mean(v["valid_frac"])),
                                   "min_m": float(np.min(v["min"])),
                                   "max_m": float(np.max(v["max"]))} for k, v in dstat.items()},
            "cam_read_s_mean": float(np.mean(arrays["cam_read_s"])) if n else 0.0,
            "created_unix": time.time()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return arrays, meta


def main():
    plan = plan_episodes(args.episodes)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"stage": args.stage, "episodes_planned": args.episodes, "bands": args.bands,
                "protocol": "frozen_ppo_closed_loop",
                "config": {k: getattr(args, k) for k in
                           ("tilt_min", "tilt_max", "per_band_per_block", "offset_mmm",
                            "max_steps", "cam_res", "cam_radius", "cam_elev_deg",
                            "cam_azimuth_deg", "cam_fov_deg", "seed_base", "task",
                            "abort_step_mm")},
                "intrinsics": INTR, "isaac_intrinsics": ISAAC_K,
                "episodes": [], "aborts": []}
    t0 = time.time()
    for (ep, band, block) in plan:
        seed = args.seed_base + 1000 * ep + 7 * band
        arrays, meta = run_episode(ep, band, block, seed)
        manifest["episodes"].append({k: meta[k] for k in
                                     ("episode_index", "band", "block", "tilt_measured_deg",
                                      "steps", "success", "abort_reason")})
        if meta["abort_reason"]:
            manifest["aborts"].append({"ep": ep, "reason": meta["abort_reason"]})
        log("EP %03d band=%2d block=%s tilt=%.2f steps=%3d success=%s abort=%s"
            % (ep, band, block, meta["tilt_measured_deg"], meta["steps"], meta["success"],
               meta["abort_reason"]))
    manifest["wall_time_s"] = round(time.time() - t0, 1)
    manifest["n_episodes"] = len(manifest["episodes"])
    manifest["n_success"] = sum(1 for e in manifest["episodes"] if e["success"])
    manifest["abort_fraction"] = len(manifest["aborts"]) / max(1, manifest["n_episodes"])
    manifest["safety_gate_passed"] = bool(manifest["abort_fraction"] <= 0.20)
    (OUT / ("manifest_%s.json" % args.stage)).write_text(json.dumps(manifest, indent=1),
                                                         encoding="utf-8")
    log("DONE %d eps in %.1f s success=%d aborts=%d"
        % (manifest["n_episodes"], manifest["wall_time_s"], manifest["n_success"],
           len(manifest["aborts"])))
    env.close()
    app.close()


if __name__ == "__main__":
    main()
