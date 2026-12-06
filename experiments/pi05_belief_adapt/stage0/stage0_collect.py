#!/usr/bin/env python3
"""Stage 0 - multi-environment, multi-episode continuous-interaction collector.

What this produces
------------------
For every physical environment in the registry, K episodes are executed BACK TO BACK inside the
SAME Isaac environment instance, so the hole asset, the bore geometry, the friction and the
fixture tilt are identical across the K episodes of one environment and differ between
environments.  Only the per-episode initial pose perturbation (radial offset, azimuth, tilt)
changes.  This is what makes cross-episode history physically meaningful: episode k+1 really does
happen in the same physical world that episode k touched.

Recorded per control step
-------------------------
    ppo_action(6)      the frozen policy output, before EMA
    action_cmd(6)      what was handed to env.step (== ppo_action here, no probe residual)
    action_ema(6)      the post-EMA applied action read back from the sim
    proprio(24)        arm joints, joint velocities and the policy observation blocks
    obs_policy(N)      the raw policy observation
    privileged(17)     hole/peg poses and the fingertip pose  [SUPERVISION / OFFLINE ONLY]
    contact_force_w(3) peg-side ContactSensor filtered to the hole body
    net_force_w(3)     unfiltered peg net force
    depth_mm, lateral_mm, step_disp_mm, reward, success
    rgb + depth        cam_a / cam_b at 224x224 (the pi0.5 / A1 vision input size)

Physical ground truth (clearance, taper, chamfer, friction, mount tilt, and the realised initial
offset/tilt) is stored in the episode meta and is NEVER fed to a model as an input.

Usage
-----
    python stage0_collect.py --envs L020_S0,L035_S0 --episodes 2 --smoke
    python stage0_collect.py                       # full sweep, resumable
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEOM_DIR = os.environ.get("STAGE0_GEOM_DIR",
                          "/home/student4/adaptive_vla_assembly/scripts/m3_11_0")
if GEOM_DIR not in sys.path and os.path.isdir(GEOM_DIR):
    sys.path.insert(0, GEOM_DIR)

ap = argparse.ArgumentParser()
ap.add_argument("--design", default=str(HERE / "stage0_design.json"))
ap.add_argument("--registry", default=None,
                help="default: <results_dir>/registry/environments.json")
ap.add_argument("--out", default=None, help="default: <results_dir>/raw")
ap.add_argument("--envs", default="", help="comma separated env_id filter")
ap.add_argument("--episodes", type=int, default=0, help="override episodes per env (0 = design)")
ap.add_argument("--max-steps", type=int, default=0, help="override max steps per episode")
ap.add_argument("--smoke", action="store_true", help="2 episodes, no full sweep, print timings")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--no-images", action="store_true", help="skip rgb/depth (timing diagnosis)")
args, _unknown = ap.parse_known_args()

DESIGN = json.load(open(args.design, encoding="utf-8"))
RES = DESIGN["server"]["results_dir"]
REGISTRY = args.registry or os.path.join(RES, "registry", "environments.json")
OUT = Path(args.out or os.path.join(RES, "raw"))
LOGDIR = Path(RES) / "logs"
EPISODES = args.episodes or DESIGN["episode_protocol"]["episodes_per_env"]
MAX_STEPS = args.max_steps or DESIGN["episode_protocol"]["max_steps"]
CAM = DESIGN["recording"]["cameras"]
CAMS = tuple(CAM["names"])
CAM_RES = int(CAM["res"])
DEPTH_UL = 10000.0
MIN_FREE_GB = float(DESIGN["safety"]["min_free_disk_gb"])

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
from isaaclab.app import AppLauncher  # noqa: E402

# NOTE (measured, 2026-12-06): RTX camera rendering is BROKEN on this host - a trivial
# cube+camera scene dies with cudaErrorIllegalAddress inside carb.cudainterop / omni.rtx, in every
# render mode (default, RayTracedLighting, /rtx/enabled=false).  Physics-only Isaac Lab is fine.
# The renderer is therefore only enabled when images are actually requested, because enabling it
# poisons the CUDA context and takes the whole episode down.
launcher = AppLauncher({"headless": True, "enable_cameras": not args.no_images})
app = launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402,F401
import isaaclab_tasks  # noqa: E402,F401
from isaaclab.sensors import CameraCfg, ContactSensorCfg  # noqa: E402
from isaaclab.sim import PinholeCameraCfg  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402

QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)
HOLE_COLLISION_PRIM = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"
PEG_BODY_PRIM = "/World/envs/env_.*/HeldAsset/" + DESIGN["peg"]["body_name"]


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with open(LOGDIR / "collect.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def free_gb(path):
    st = os.statvfs(str(path))
    return st.f_bavail * st.f_frsize / 1e9


def camera_poses():
    """Two calibrated orbit cameras, using the SAME lookat convention as M3.12.1 (geometry.py)."""
    import geometry as G
    tgt = np.asarray([0.568482697, -0.018136233, 0.079850815], float)
    radius, elev = 0.26, math.radians(35.0)
    out = []
    for az in (-55.0, 55.0):
        a = math.radians(az)
        d = np.array([math.cos(a) * math.cos(elev), math.sin(a) * math.cos(elev), math.sin(elev)])
        pos = tgt + radius * d
        out.append((pos, G.lookat_opengl_xyzw(pos, tgt)))
    return out


def quat_mul_np(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def axis_angle_quat(axis, angle_rad):
    ax = np.asarray(axis, float)
    n = np.linalg.norm(ax)
    if n < 1e-12 or abs(angle_rad) < 1e-12:
        return QUAT_IDENTITY
    ax = ax / n
    s = math.sin(0.5 * angle_rad)
    return (ax[0] * s, ax[1] * s, ax[2] * s, math.cos(0.5 * angle_rad))


def build_env(env_row, registry):
    env_cfg = parse_env_cfg(DESIGN["task"], device=args.device, num_envs=1)
    # the task's OWN episode length is kept: an episode is one insertion attempt, exactly like the
    # episodes the frozen policy was trained and evaluated on (M3.12.1 measured 149 steps each)
    # asset injection: BOTH the cfg object and the spawn cfg must be set (the spawn cfg is copied
    # into the ArticulationCfg at construction time, so patching only one of them is silently lost)
    env_cfg.task.fixed_asset_cfg.usd_path = env_row["usd_path"]
    env_cfg.task.fixed_asset.spawn.usd_path = env_row["usd_path"]
    assert env_cfg.task.fixed_asset.spawn.usd_path == env_row["usd_path"]
    # per-environment friction is a PHYSICAL property, applied once at construction
    env_cfg.task.fixed_asset_cfg.friction = float(env_row["friction"])
    env_cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    env_cfg.task.held_asset.spawn.activate_contact_sensors = True
    aperture = 2.0 * 24.0 * math.tan(math.radians(45.2) * 0.5)
    for name, (pos, rot_xyzw) in zip(CAMS, ([] if args.no_images else camera_poses())):
        setattr(env_cfg.scene, name, CameraCfg(
            prim_path="/World/envs/env_.*/" + name,
            offset=CameraCfg.OffsetCfg(pos=tuple(float(v) for v in pos),
                                       rot=(rot_xyzw[3], rot_xyzw[0], rot_xyzw[1], rot_xyzw[2]),
                                       convention="opengl"),
            data_types=["rgb", "distance_to_image_plane"],
            width=CAM_RES, height=CAM_RES, update_period=0.0,
            # "none" avoids isaaclab's replace_inf_depth_wp warp kernel, which fails to load its
            # CUDA module on this host (stale warp JIT cache after the driver mismatch); inf depth
            # is written out as 0 by save_frame and read back as "invalid"
            depth_clipping_behavior="none",
            spawn=PinholeCameraCfg(focal_length=24.0, focus_distance=400.0,
                                   horizontal_aperture=aperture, clipping_range=(0.02, 5.0))))
    env_cfg.scene.held_contact = ContactSensorCfg(
        prim_path=PEG_BODY_PRIM, filter_prim_paths_expr=[HOLE_COLLISION_PRIM],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
        track_contact_points=False, max_contact_data_count_per_prim=1024,
        force_threshold=1e-9)
    env = gym.make(DESIGN["task"], cfg=env_cfg)
    raw = env.unwrapped
    cams = [] if args.no_images else [raw.scene[n] for n in CAMS]
    cs = raw.scene["held_contact"]
    return env, raw, cams, cs


def read_camera(cam):
    rgb = cam.data.output["rgb"][0].detach().cpu().numpy()
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    d = cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy()
    if d.ndim == 3:
        d = d[..., 0]
    return np.ascontiguousarray(rgb), np.ascontiguousarray(d.astype(np.float32))


def save_frame(d, cam_name, t, rgb, depth):
    (d / "rgb" / cam_name).mkdir(parents=True, exist_ok=True)
    (d / "depth" / cam_name).mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(d / "rgb" / cam_name / ("f%04d.jpg" % t), quality=92, subsampling=0)
    q = np.clip(np.rint(np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0) * DEPTH_UL),
                0, 65535).astype(np.uint16)
    Image.fromarray(q).save(d / "depth" / cam_name / ("f%04d.png" % t), compress_level=1)


class Runner0:
    """Everything that depends on one Isaac env instance."""

    def __init__(self, env_row, registry):
        self.row = env_row
        self.env, self.raw, self.cams, self.cs = build_env(env_row, registry)
        raw = self.raw
        self.step_dt = float(getattr(raw, "step_dt", raw.physics_dt * raw.cfg.decimation))
        self.tip_local_z = float(raw.cfg_task.fixed_asset_cfg.height) + float(
            raw.cfg_task.fixed_asset_cfg.base_height)
        try:
            import geometry as G
            if abs(self.tip_local_z - G.H_HOLE) > 1e-6:
                raise RuntimeError("tip plane %.6f differs from geometry.H_HOLE %.6f"
                                   % (self.tip_local_z, G.H_HOLE))
        except ImportError:
            pass
        self.wenv = RlGamesVecEnvWrapper(self.env, args.device, 100.0, 1.0)
        vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: self.wenv)
        env_configurations.register(
            "rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: self.wenv})
        runner = Runner()
        runner.load(yaml.safe_load(open(DESIGN["server"]["ppo_cfg"], encoding="utf-8")))
        runner.reset()
        self.player = runner.create_player()
        self.player.env = self.wenv
        self.player.restore(DESIGN["server"]["ppo_ckpt"])
        self.player.is_deterministic = True
        if not args.no_images:
            raw.sim.render()

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass

    def policy_obs(self, o):
        if isinstance(o, dict):
            o = o["policy"]
        return o if torch.is_tensor(o) else torch.as_tensor(o)

    def proprio(self, o):
        raw = self.raw
        jp = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
        jv = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
        x = self.policy_obs(o)[0].detach().cpu().numpy().astype(np.float32)
        return np.concatenate((jp, jv, x[3:7], x[7:10], x[10:13], x[13:19]), 0).astype(np.float32)

    def privileged(self, o):
        raw = self.raw
        def vec(v):
            return v[0].detach().cpu().numpy().astype(np.float32)
        x = self.policy_obs(o)[0].detach().cpu().numpy().astype(np.float32)
        return np.concatenate((vec(raw.fixed_pos), vec(raw.fixed_quat), vec(raw.held_pos),
                               vec(raw.held_quat), vec(raw.fingertip_midpoint_pos),
                               vec(raw.fingertip_midpoint_quat), x[0:3]), 0).astype(np.float32)

    def contact(self):
        fm = self.cs.data.force_matrix_w
        nf = self.cs.data.net_forces_w
        out = {"force": np.zeros(3, np.float32), "net": np.zeros(3, np.float32)}
        for key, t in (("force", fm), ("net", nf)):
            if t is None:
                continue
            a = t.detach().cpu().numpy().reshape(-1, 3)
            n = np.linalg.norm(a, axis=1)
            out[key] = a[int(np.argmax(n))].astype(np.float32) if len(n) else np.zeros(3, np.float32)
        return out

    def set_hole_pose(self, offset_vec, quat_delta):
        raw = self.raw
        fixed = raw.scene["fixed_asset"]
        pb = fixed.data.root_pos_w[0].detach().clone()
        qb = fixed.data.root_quat_w[0].detach().clone()
        dev, dtp = pb.device, pb.dtype
        with torch.no_grad():
            newp = pb + torch.as_tensor(offset_vec, device=dev, dtype=dtp)
            qn = math_utils.quat_mul(torch.as_tensor(quat_delta, device=dev, dtype=dtp).unsqueeze(0),
                                     qb.unsqueeze(0))
            qn = qn / torch.linalg.norm(qn, dim=-1, keepdim=True)
            fixed.write_root_pose_to_sim(torch.cat([newp, qn[0]], dim=0).unsqueeze(0))
            fixed.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtp))
        raw.step_sim_no_action()
        tl = torch.zeros((1, 3), device=raw.device)
        tl[:, 2] = self.tip_local_z
        iq = torch.tensor([QUAT_IDENTITY], device=raw.device, dtype=raw.fixed_pos.dtype)
        tip, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tl, iq)
        raw.fixed_pos_obs_frame[:] = tip
        return raw._get_observations()


def mount_quat(env_row):
    """Fixed fixture tilt of this environment (a physical property, applied every episode)."""
    deg = float(env_row["mount_tilt_deg"])
    if abs(deg) < 1e-9:
        return QUAT_IDENTITY
    return axis_angle_quat([1.0, 0.0, 0.0], math.radians(deg))


def episode_seed(env_row, ep):
    base = int(env_row["slot"]) * 100003 + int(env_row["level_um"]) * 7919 + 1300000
    return base + 17 * ep


def run_episode(r, env_row, ep, outdir):
    rng = np.random.default_rng(episode_seed(env_row, ep))
    clearance_um = float(env_row["clearance_um"])
    # Two-regime sampling.  Measured: the frozen policy's terminal lateral accuracy is ~0.5 mm and
    # its insertion succeeds only when the clearance exceeds that bias, so a purely uniform large
    # perturbation would collapse every tight environment into "jam".  A third of the episodes are
    # therefore sampled near-aligned, which keeps a real success/penetration gradient in the labels
    # while the rest deliberately probes off-axis and generates contact.
    if rng.random() < 0.35:
        offset_um = float(rng.uniform(0.0, 0.5 * clearance_um))
        tilt_deg = float(rng.uniform(0.0, 0.3))
    else:
        offset_um = float(rng.uniform(0.0, clearance_um + 120.0))
        tilt_deg = float(rng.uniform(0.0, 1.5))
    azimuth = float(rng.uniform(0.0, 2.0 * math.pi))
    off = np.array([offset_um * 1e-6 * math.cos(azimuth),
                    offset_um * 1e-6 * math.sin(azimuth), 0.0])
    axis = rng.normal(size=3)
    axis[2] *= 0.2
    axis /= (np.linalg.norm(axis) + 1e-12)
    q_pert = axis_angle_quat(axis, math.radians(tilt_deg))
    q_total = quat_mul_np(q_pert, mount_quat(env_row))

    r.env.reset()
    obs = r.set_hole_pose(off, q_total)
    op = r.policy_obs(obs)
    try:
        r.player.reset()
    except Exception:
        pass

    d = outdir / "episodes"
    rows = {k: [] for k in ("step", "wall_ts", "ppo_action", "action_cmd", "action_ema",
                            "proprio", "obs_policy", "privileged", "contact_force_w",
                            "contact_net_w", "contact_norm_n", "depth_mm", "lateral_mm",
                            "step_disp_mm", "reward", "success")}
    success = False
    abort = None
    t = 0
    prev_fp = r.privileged(op)[14:17].copy()
    t_start = time.perf_counter()
    cam_s = 0.0
    while t < MAX_STEPS:
        if not args.no_images:
            r.raw.sim.render()
            tc = time.perf_counter()
            for name, cam in zip(CAMS, r.cams):
                rgb, dep = read_camera(cam)
                save_frame(d, name, t, rgb, dep)
            cam_s += time.perf_counter() - tc
        prop, priv = r.proprio(op), r.privileged(op)
        fing = priv[14:17].astype(np.float64)
        con = r.contact()
        a_h = quat_rot(priv[3:7].astype(np.float64), np.array([0.0, 0.0, 1.0]))
        entrance = priv[0:3].astype(np.float64) + r.tip_local_z * a_h
        tip = priv[7:10].astype(np.float64)
        dv = tip - entrance
        depth_mm = float(-np.dot(dv, a_h) * 1000.0)
        lateral_mm = float(np.linalg.norm(dv - np.dot(dv, a_h) * a_h) * 1000.0)
        step_disp_mm = float(np.linalg.norm(fing - prev_fp) * 1000.0)
        prev_fp = fing.copy()
        a_ema = r.raw.actions[0].detach().cpu().numpy().astype(np.float32)

        pol = r.player.get_action(op, is_deterministic=True)
        pol = torch.as_tensor(pol, dtype=torch.float32, device=args.device).reshape(1, 6)
        a_ppo = pol[0].detach().cpu().numpy().astype(np.float32)

        rows["step"].append(t)
        rows["wall_ts"].append(float(time.perf_counter()))
        rows["ppo_action"].append(a_ppo)
        rows["action_cmd"].append(a_ppo)
        rows["action_ema"].append(a_ema)
        rows["proprio"].append(prop)
        rows["obs_policy"].append(op[0].detach().cpu().numpy().astype(np.float32))
        rows["privileged"].append(priv)
        rows["contact_force_w"].append(con["force"])
        rows["contact_net_w"].append(con["net"])
        rows["contact_norm_n"].append(float(np.linalg.norm(con["force"])))
        rows["depth_mm"].append(depth_mm)
        rows["lateral_mm"].append(lateral_mm)
        rows["step_disp_mm"].append(step_disp_mm)
        if not (np.isfinite(prop).all() and np.isfinite(priv).all()):
            abort = "non_finite"
            break
        try:
            obs, rew, term, trunc, info = r.env.step(
                torch.as_tensor(a_ppo, dtype=torch.float32, device=args.device).reshape(1, 6))
        except Exception as e:  # noqa: BLE001
            abort = "env_step_error:" + repr(e)
            break
        op = r.policy_obs(obs)
        rw = float(torch.as_tensor(rew).reshape(-1)[0])
        # the Factory task writes the success reward as extras["logs_rew_curr_success"] at the TOP
        # level (factory_env._log_factory_metrics); older wrappers nested it under "log".  Both are
        # checked - reading only one of them silently reports success=False for every episode.
        s = False
        if isinstance(info, dict):
            for holder in (info, info.get("log") if isinstance(info.get("log"), dict) else {}):
                if "logs_rew_curr_success" in holder:
                    s = s or bool(float(torch.as_tensor(
                        holder["logs_rew_curr_success"]).reshape(-1)[0]) > 0.0)
        rows["reward"].append(rw)
        rows["success"].append(float(s))
        success = success or s
        if bool(torch.as_tensor(term).reshape(-1)[0].item()) or bool(
                torch.as_tensor(trunc).reshape(-1)[0].item()):
            t += 1
            break
        if step_disp_mm > float(DESIGN["safety"]["max_step_disp_mm"]):
            abort = "single_step_displacement_gt_bound"
            t += 1
            break
        t += 1

    arrays = {}
    for k, v in rows.items():
        arrays[k] = np.asarray(v)
    n = len(arrays["step"])
    for k in ("reward", "success"):
        if len(arrays[k]) < n:
            arrays[k] = np.concatenate([arrays[k], np.zeros(n - len(arrays[k]), np.float32)])
    np.savez_compressed(d / ("%04d.npz" % ep), **arrays)
    with open(d / ("%04d.jsonl" % ep), "w", encoding="utf-8") as f:
        for i in range(n):
            rec = {"step": int(arrays["step"][i]),
                   "ppo_action": arrays["ppo_action"][i].tolist(),
                   "action_ema": arrays["action_ema"][i].tolist(),
                   "proprio": arrays["proprio"][i].tolist(),
                   "contact_force_w": arrays["contact_force_w"][i].tolist(),
                   "contact_norm_n": float(arrays["contact_norm_n"][i]),
                   "depth_mm": float(arrays["depth_mm"][i]),
                   "lateral_mm": float(arrays["lateral_mm"][i]),
                   "reward": float(arrays["reward"][i]) if i < len(arrays["reward"]) else None,
                   "success": float(arrays["success"][i]) if i < len(arrays["success"]) else None}
            f.write(json.dumps(rec) + "\n")
    fn = arrays["contact_norm_n"]
    first_contact = int(np.argmax(fn > 0.04)) if bool((fn > 0.04).any()) else -1
    meta = {
        "env_id": env_row["env_id"], "episode_index": int(ep),
        "episode_seed": int(episode_seed(env_row, ep)),
        "steps": int(n), "step_dt": r.step_dt,
        "wall_s": round(time.perf_counter() - t_start, 2), "camera_wall_s": round(cam_s, 2),
        "success": bool(success), "abort_reason": abort,
        "physical_ground_truth": {k: env_row[k] for k in
                                  ("level_um", "clearance_um", "taper_um", "chamfer_frac",
                                   "chamfer_um", "friction", "mount_tilt_deg", "split")},
        "initial_condition": {"radial_offset_um": offset_um, "azimuth_rad": azimuth,
                              "tilt_deg": tilt_deg, "tilt_axis": axis.tolist()},
        "contact_summary": {
            "first_contact_step": first_contact,
            "max_force_n": float(fn.max()) if n else 0.0,
            "mean_force_n": float(fn.mean()) if n else 0.0,
            "n_steps_with_contact": int((fn > 0.04).sum()),
            "max_contact_axis_offset_um": float(np.max(np.linalg.norm(
                arrays["contact_force_w"], axis=1)) / max(80.0, 1e-9) * 1e6) if n else 0.0},
        "max_depth_mm": float(arrays["depth_mm"].max()) if n else 0.0,
        "min_depth_mm": float(arrays["depth_mm"].min()) if n else 0.0,
        # outcome labels: the Factory task's own success flag plus two geometry-derived ones, so a
        # degenerate base policy does not leave the outcome head with a single class
        "outcome": {
            "task_success": bool(success),
            "bore_penetrated": bool(n and float(arrays["depth_mm"].max()) > 1.0),
            "fully_inserted": bool(n and float(arrays["depth_mm"].max()) > 20.0),
            "final_depth_mm": float(arrays["depth_mm"][-1]) if n else 0.0,
        },
        "asset": {"usd_path": env_row["usd_path"], "usd_sha256": env_row["usd_sha256"]},
        "policy": {"ckpt": DESIGN["server"]["ppo_ckpt"], "deterministic": True,
                   "kind": "frozen rl_games PPO; identical for every environment"},
        "cameras": ({"recorded": True, "names": list(CAMS), "res": CAM_RES,
                     "depth_encoding": "uint16 png, metres * %g" % DEPTH_UL}
                    if not args.no_images else
                    {"recorded": False,
                     "blocked_reason": "RTX camera rendering fails on this host with "
                                       "cudaErrorIllegalAddress (see docs/STAGE0_REPORT.md); "
                                       "physics and contact recording are unaffected"}),
        "deployable_inputs": DESIGN["recording"]["deployable_inputs"],
        "supervision_only": DESIGN["recording"]["supervision_only"],
        "privileged_used_as_input": False,
        "created_unix": time.time(),
    }
    (d / ("%04d.meta.json" % ep)).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def quat_rot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def read_index(envdir):
    p = envdir / "index.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {"env_id": None, "episodes": []}
    return {"env_id": None, "episodes": []}


def write_index(envdir, idx):
    tmp = envdir / "index.json.tmp"
    tmp.write_text(json.dumps(idx, indent=1), encoding="utf-8")
    os.replace(tmp, envdir / "index.json")


def main():
    registry = json.load(open(REGISTRY, encoding="utf-8"))
    rows = registry["environments"]
    if args.envs:
        want = {s.strip() for s in args.envs.split(",") if s.strip()}
        rows = [r for r in rows if r["env_id"] in want]
    if args.smoke:
        rows = rows[:1]
    OUT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    log("START envs=%d episodes=%d max_steps=%d images=%s free_gb=%.1f"
        % (len(rows), EPISODES, MAX_STEPS, not args.no_images, free_gb(OUT)))
    failures = []
    t_all = time.perf_counter()
    for k, env_row in enumerate(rows):
        envdir = OUT / env_row["env_id"]
        (envdir / "episodes").mkdir(parents=True, exist_ok=True)
        (envdir / "env.json").write_text(json.dumps(env_row, indent=1, default=float),
                                        encoding="utf-8")
        idx = read_index(envdir)
        idx["env_id"] = env_row["env_id"]
        done = {int(e["episode_index"]) for e in idx["episodes"]}
        todo = [e for e in range(EPISODES) if e not in done]
        if not todo:
            log("SKIP %s (all %d episodes present)" % (env_row["env_id"], EPISODES))
            continue
        if free_gb(OUT) < MIN_FREE_GB:
            log("STOP disk_guard free_gb=%.1f < %.1f" % (free_gb(OUT), MIN_FREE_GB))
            break
        log("ENV %d/%d %s level=%s clearance=%.1fum friction=%.2f tilt=%.1fdeg usd=%s"
            % (k + 1, len(rows), env_row["env_id"], env_row["level_um"],
               env_row["clearance_um"], env_row["friction"], env_row["mount_tilt_deg"],
               os.path.basename(env_row["usd_path"])))
        r = None
        try:
            t0 = time.perf_counter()
            r = Runner0(env_row, registry)
            log("  env built in %.1f s" % (time.perf_counter() - t0))
            for ep in todo:
                if free_gb(OUT) < MIN_FREE_GB:
                    log("  STOP disk_guard free_gb=%.1f" % free_gb(OUT))
                    break
                t1 = time.perf_counter()
                try:
                    meta = run_episode(r, env_row, ep, envdir)
                except Exception:
                    tb = traceback.format_exc()
                    log("  EP %d FAILED\n%s" % (ep, tb[-1500:]))
                    failures.append({"env_id": env_row["env_id"], "episode": ep, "traceback": tb})
                    with open(LOGDIR / "failures.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"env_id": env_row["env_id"], "episode": ep,
                                            "traceback": tb}) + "\n")
                    break
                dt = time.perf_counter() - t1
                idx["episodes"].append({"episode_index": int(ep),
                                        "steps": meta["steps"], "success": meta["success"],
                                        "abort_reason": meta["abort_reason"],
                                        "wall_s": round(dt, 2),
                                        "max_force_n": meta["contact_summary"]["max_force_n"],
                                        "first_contact_step":
                                            meta["contact_summary"]["first_contact_step"]})
                write_index(envdir, idx)
                log("  EP %02d steps=%3d success=%s maxF=%.3fN firstcontact=%d wall=%.1fs "
                    "(cam %.1fs)" % (ep, meta["steps"], meta["success"],
                                     meta["contact_summary"]["max_force_n"],
                                     meta["contact_summary"]["first_contact_step"], dt,
                                     meta["camera_wall_s"]))
        except Exception:
            tb = traceback.format_exc()
            log("ENV %s FAILED\n%s" % (env_row["env_id"], tb[-2000:]))
            failures.append({"env_id": env_row["env_id"], "traceback": tb})
            with open(LOGDIR / "failures.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"env_id": env_row["env_id"], "traceback": tb}) + "\n")
        finally:
            if r is not None:
                r.close()
    summary = {"wall_s": round(time.perf_counter() - t_all, 1), "n_failures": len(failures),
               "failures": failures, "free_gb_end": free_gb(OUT)}
    (OUT / ("collect_summary_%s.json" % time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))).write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    log("DONE wall=%.1fs failures=%d free_gb=%.1f"
        % (summary["wall_s"], summary["n_failures"], summary["free_gb_end"]))
    app.close()


if __name__ == "__main__":
    main()
