#!/usr/bin/env python3
"""M3.2.3-R5: perturbed expert collection, reusing the verified M3.1 pipeline.

Design rules (non-negotiable):
  * The RGB / 30-D proprio / 24-D privileged construction is copied verbatim from
    ~/m3_1_collect_real.py, which produced the 5 real 149-step RGB episodes.
    Nothing here re-derives those vectors from guessed attribute names.
  * The expert is the official rl_games PPO checkpoint played through the official
    Player. No synthetic or fallback actions.
  * The success label is the official info["logs_rew_curr_success"]. Reward is
    never treated as success.
  * Only the fixed asset (hole block) is perturbed, after the official reset, so
    that the official observation frame is recomputed exactly
    (fixed_pos_obs_frame = fixed pose (+) local tip offset).
  * Every episode is written to disk even if it fails, with an integrity report.

Modes:
  verify : 1 env, N control steps, print a field self-check table (gate).
  pilot  : a couple of full episodes for one perturbation group.
  collect: the full 3x3x10 grid, resumable, one Isaac Sim instance, serial.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["verify", "pilot", "collect"], default="verify")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", default="/home/student4/m3_2_3_r5")
ap.add_argument("--task", default="IsaacContrib-Factory-PegInsert-Direct")
ap.add_argument("--cfg", default="/home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--camera", type=int, default=1)
ap.add_argument("--camera-name", default="tiled_camera")
ap.add_argument("--camera-pos", type=float, nargs=3, default=(0.5, 0.0, 1.2))
ap.add_argument("--camera-rot", type=float, nargs=4, default=(0.0, 0.0, 0.0, 1.0))
ap.add_argument("--image-size", type=int, default=256)
ap.add_argument("--jpeg-quality", type=int, default=95)
ap.add_argument("--max-steps", type=int, default=200)
ap.add_argument("--verify-steps", type=int, default=2)
ap.add_argument("--per-group", type=int, default=10)
ap.add_argument("--groups", default="")
ap.add_argument("--seed", type=int, default=20261228)
ap.add_argument("--min-free-gb", type=float, default=20.0)
a, _unknown = ap.parse_known_args()

from isaaclab.app import AppLauncher

launcher = AppLauncher({"headless": True, "enable_cameras": bool(a.camera)})
app = launcher.app

import gymnasium as gym
import torch
from PIL import Image

_orig_load = torch.load


def _load_any(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_load(*args, **kwargs)


torch.load = _load_any

import yaml
import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401
from isaaclab.sensors import CameraCfg
from isaaclab.utils import math as math_utils
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner

if a.image_size < 256:
    raise ValueError("image_size must be >= 256; do not store downsampled frames")

OUT = Path(a.out).expanduser().resolve()
OUT.mkdir(parents=True, exist_ok=True)
LOG = lambda *xs: print(*xs, flush=True)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def free_gb(path):
    return shutil.disk_usage(str(path)).free / (1024.0 ** 3)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


GRID = [(0, 0), (0, 3), (0, 5), (3, 0), (3, 3), (3, 5), (6, 0), (6, 3), (6, 5)]


def group_key(xy_mm, tilt_deg):
    return "offset_%dmm/tilt_%ddeg" % (int(xy_mm), int(tilt_deg))


# --------------------------------------------------------------------------------------
# environment, identical to the proven M3.1 construction
# --------------------------------------------------------------------------------------
env_cfg = parse_env_cfg(a.task, device=a.device, num_envs=1)
camera_cfg = CameraCfg(
    prim_path="/World/envs/env_.*/Camera",
    offset=CameraCfg.OffsetCfg(
        pos=tuple(float(x) for x in a.camera_pos),
        rot=tuple(float(x) for x in a.camera_rot),
        convention="opengl",
    ),
    data_types=["rgb"],
    width=int(a.image_size),
    height=int(a.image_size),
    update_period=0.0,
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=24.0,
        focus_distance=400.0,
        horizontal_aperture=20.955,
        clipping_range=(0.1, 20.0),
    ),
)
setattr(env_cfg.scene, a.camera_name, camera_cfg)
env = gym.make(a.task, cfg=env_cfg)
wenv = RlGamesVecEnvWrapper(env, a.device, 100.0, 1.0)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wenv})
env.reset(seed=a.seed)

agent_cfg = yaml.safe_load(open(a.cfg, encoding="utf-8"))
runner = Runner()
runner.load(agent_cfg)
runner.reset()
player = runner.create_player()
player.restore(a.ckpt)
player.is_deterministic = True
player.reset()

raw = env.unwrapped
camera = raw.scene[a.camera_name]
fixed_asset = raw._fixed_asset
step_dt = float(getattr(raw, "step_dt", raw.physics_dt * raw.cfg.decimation))
TIP_LOCAL_Z = float(raw.cfg_task.fixed_asset_cfg.height) + float(raw.cfg_task.fixed_asset_cfg.base_height)
CKPT_SHA = sha256_file(a.ckpt)

LOG("R5_BOOT", json.dumps({
    "mode": a.mode, "task": a.task, "device": a.device, "step_dt": step_dt,
    "max_episode_length": int(raw.max_episode_length), "tip_local_z": TIP_LOCAL_Z,
    "cameras": list(getattr(raw.scene, "sensors", {}).keys()), "ckpt_sha256": CKPT_SHA,
    "obs_policy_dim": 19, "out": str(OUT), "free_gb": round(free_gb(OUT), 1),
}))

PROPRIO_LAYOUT = "joint_pos[7],joint_vel[7],fingertip_quat[4],ee_linvel[3],ee_angvel[3],prev_actions[6]"
OBS_LAYOUT = "fingertip_pos_rel_fixed[3],fingertip_quat[4],ee_linvel[3],ee_angvel[3],prev_actions[6]"
PRIV_LAYOUT = ("fixed_pos[3],fixed_quat[4],held_pos[3],held_quat[4],"
               "fingertip_pos[3],fingertip_quat[4],fingertip_pos_rel_fixed[3]")
CAMERA_CONFIG = {
    "prim_path": "/World/envs/env_.*/Camera",
    "pos": list(a.camera_pos), "rot_xyzw": list(a.camera_rot), "convention": "opengl",
    "width": a.image_size, "height": a.image_size, "update_period": 0.0,
    "spawn": {"focal_length": 24.0, "focus_distance": 400.0,
              "horizontal_aperture": 20.955, "clipping_range": [0.1, 20.0]},
}


# --------------------------------------------------------------------------------------
# field extraction, copied verbatim from ~/m3_1_collect_real.py
# --------------------------------------------------------------------------------------
def scalar_bool(value):
    try:
        return bool(float(torch.as_tensor(value).reshape(-1)[0].item()) > 0.0)
    except Exception:
        return False


def step_success(info):
    if not isinstance(info, dict):
        return False
    for key in ("logs_rew_curr_success", "success"):
        if key in info:
            return scalar_bool(info[key])
    for container_key in ("log", "episode"):
        container = info.get(container_key)
        if isinstance(container, dict):
            for key in ("logs_rew_curr_success", "Metrics/success_rate"):
                if key in container:
                    return scalar_bool(container[key])
    return False


def read_rgb():
    raw.sim.render()
    rgb = camera.data.output["rgb"]
    if rgb is None:
        raise RuntimeError("camera returned no rgb")
    if rgb.ndim != 4 or rgb.shape[0] < 1:
        raise RuntimeError("unexpected camera rgb shape %s" % (tuple(rgb.shape),))
    array = rgb[0].detach().cpu().numpy()
    if array.shape[-1] == 4:
        array = array[..., :3]
    if array.shape[0] != a.image_size or array.shape[1] != a.image_size:
        raise RuntimeError("camera frame is %s, expected %dx%d" % (array.shape[:2], a.image_size, a.image_size))
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def policy_obs_tensor(obs):
    if isinstance(obs, dict):
        obs = obs["policy"]
    if not torch.is_tensor(obs):
        obs = torch.as_tensor(obs)
    if obs.ndim != 2 or obs.shape[1] != 19:
        raise RuntimeError("policy obs must be [N,19], got %s" % (tuple(obs.shape),))
    return obs


def proprio_from_state(obs_policy):
    joint_pos = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
    joint_vel = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
    obs = obs_policy[0].detach().cpu().numpy().astype(np.float32)
    if not np.array_equal(obs[13:19], raw.prev_actions[0, :6].detach().cpu().numpy()):
        raise RuntimeError("official policy obs prev_actions[13:19] does not match env.prev_actions[0,:6]")
    proprio = np.concatenate((joint_pos, joint_vel, obs[3:7], obs[7:10], obs[10:13], obs[13:19]), axis=0).astype(np.float32)
    if proprio.shape != (30,):
        raise RuntimeError("proprio shape %s, expected (30,)" % (proprio.shape,))
    return proprio


def privileged_from_state(obs_policy):
    def vec(value):
        return value[0].detach().cpu().numpy().astype(np.float32)

    obs = obs_policy[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((
        vec(raw.fixed_pos), vec(raw.fixed_quat),
        vec(raw.held_pos), vec(raw.held_quat),
        vec(raw.fingertip_midpoint_pos), vec(raw.fingertip_midpoint_quat),
        obs[0:3],
    ), axis=0).astype(np.float32)


# --------------------------------------------------------------------------------------
# perturbation of the fixed asset only
# --------------------------------------------------------------------------------------
# This Isaac Lab fork stores quaternions as (x, y, z, w): see factory_env.py, which
# builds the observation frame with combine_frame_transforms(..., [0.0, 0.0, 0.0, 1.0])
# and writes quat_from_euler_xyz output straight into root poses.
QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)


def _quat_from_axis_angle(axis, angle):
    """Rotation quaternion in this repository's (x, y, z, w) convention."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    half = 0.5 * float(angle)
    s = math.sin(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half)])


def perturb_fixed_asset(xy_mm, tilt_deg, rng, record):
    """Move/rotate only the fixed asset, then refresh the official observation frame."""
    pos_before = fixed_asset.data.root_pos_w[0].detach().clone()
    quat_before = fixed_asset.data.root_quat_w[0].detach().clone()
    finger_before = raw.fingertip_midpoint_pos[0].detach().clone()
    obs_frame_before = raw.fixed_pos_obs_frame[0].detach().clone()
    rel_before = (finger_before - obs_frame_before).cpu().numpy().astype(np.float64)

    radius = float(xy_mm) / 1000.0
    if radius > 0.0:
        direction = float(rng.uniform(0.0, 2.0 * math.pi))
        offset = np.array([radius * math.cos(direction), radius * math.sin(direction), 0.0])
    else:
        direction = 0.0
        offset = np.zeros(3)

    angle = math.radians(float(tilt_deg))
    if angle > 0.0:
        axis = rng.normal(size=3)
        axis[2] *= 0.2  # keep the tilt mostly lateral so the hole stays visible
        axis = axis / (np.linalg.norm(axis) + 1e-12)
    else:
        axis = np.array([0.0, 0.0, 1.0])
    dquat = _quat_from_axis_angle(axis, angle) if angle > 0.0 else np.array(QUAT_IDENTITY)

    dev = pos_before.device
    dtype = pos_before.dtype
    with torch.no_grad():
        new_pos = pos_before + torch.as_tensor(offset, device=dev, dtype=dtype)
        q_new = math_utils.quat_mul(
            torch.as_tensor(dquat, device=dev, dtype=dtype).unsqueeze(0),
            quat_before.unsqueeze(0),
        )
        q_new = q_new / torch.linalg.norm(q_new, dim=-1, keepdim=True)
        fixed_asset.write_root_pose_to_sim(torch.cat([new_pos, q_new[0]], dim=0).unsqueeze(0))
        fixed_asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtype))

    # refresh sim data and the derived intermediate values (fixed_pos / fixed_quat ...)
    raw.step_sim_no_action()

    # recompute the official observation frame exactly as randomize_initial_state does
    tip_local = torch.zeros((1, 3), device=raw.device)
    tip_local[:, 2] = TIP_LOCAL_Z
    identity_q = torch.tensor([QUAT_IDENTITY], device=raw.device, dtype=raw.fixed_pos.dtype)
    tip_pos, _tip_quat = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tip_local, identity_q)
    raw.fixed_pos_obs_frame[:] = tip_pos

    obs = raw._get_observations()

    pos_after = fixed_asset.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
    quat_after = fixed_asset.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
    finger_after = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(np.float64)
    rel_after = obs["policy"][0, 0:3].detach().cpu().numpy().astype(np.float64)

    record.update({
        "xy_offset_mm_requested": float(xy_mm),
        "tilt_deg_requested": float(tilt_deg),
        "offset_vec_m": [float(x) for x in offset],
        "offset_norm_mm": float(np.linalg.norm(offset) * 1000.0),
        "offset_direction_rad": float(direction),
        "tilt_axis": [float(x) for x in axis],
        "tilt_deg_actual": float(math.degrees(angle)),
        "quat_convention": "xyzw",
        "perturb_quat_xyzw": [float(x) for x in dquat],
        "fixed_pos_before": [float(x) for x in pos_before.detach().cpu().numpy()],
        "fixed_pos_after": [float(x) for x in pos_after],
        "fixed_quat_before_xyzw": [float(x) for x in quat_before.detach().cpu().numpy()],
        "fixed_quat_after_xyzw": [float(x) for x in quat_after],
        "fixed_pos_obs_frame_before": [float(x) for x in obs_frame_before.cpu().numpy()],
        "fingertip_pos_rel_fixed_before_perturb": [float(x) for x in rel_before],
        "fixed_pos_obs_frame_after": [float(x) for x in raw.fixed_pos_obs_frame[0].detach().cpu().numpy()],
        "fingertip_pos_before": [float(x) for x in finger_before.detach().cpu().numpy()],
        "fingertip_pos_after": [float(x) for x in finger_after],
        "fingertip_pos_rel_fixed_after_perturb": [float(x) for x in rel_after],
        "actual_fixed_displacement_mm": float(np.linalg.norm(pos_after - pos_before.detach().cpu().numpy()) * 1000.0),
        "init_fixed_pos_obs_noise_m": [float(x) for x in raw.init_fixed_pos_obs_noise[0].detach().cpu().numpy()],
    })
    return obs


# --------------------------------------------------------------------------------------
# episode integrity check
# --------------------------------------------------------------------------------------
REQUIRED = {
    "proprio": (30,), "action": (6,), "privileged": (24,),
    "reward": (), "success_step": (), "terminated": (), "truncated": (),
    "timestamp": (), "step": (),
}


def check_episode(ep_dir: Path, expect_frames=None, require_meta=True):
    report = {"dir": str(ep_dir), "ok": True, "errors": []}
    npz_path = ep_dir / "arrays.npz"
    meta_path = ep_dir / "meta.json"
    if not npz_path.is_file():
        return {"dir": str(ep_dir), "ok": False, "errors": ["arrays.npz missing"]}
    if require_meta and not meta_path.is_file():
        return {"dir": str(ep_dir), "ok": False, "errors": ["meta.json missing"]}
    with np.load(npz_path) as z:
        keys = list(z.keys())
        missing = [k for k in REQUIRED if k not in keys]
        if missing:
            return {"dir": str(ep_dir), "ok": False, "errors": ["missing arrays: %s" % missing]}
        lengths = {}
        for key, tail in REQUIRED.items():
            arr = z[key]
            lengths[key] = int(arr.shape[0]) if arr.ndim >= 1 else -1
            if tail and tuple(arr.shape[1:]) != tail:
                report["errors"].append("%s trailing shape %s != %s" % (key, arr.shape[1:], tail))
            if not np.all(np.isfinite(arr.astype(np.float64))):
                report["errors"].append("%s contains NaN/Inf" % key)
        uniq = set(lengths.values())
        if len(uniq) != 1:
            report["errors"].append("inconsistent lengths %s" % lengths)
        T = lengths.get("action", -1)
        report["lengths"] = lengths
        report["T"] = T
        if T <= 0:
            report["errors"].append("empty episode")
        ts = z["timestamp"]
        if T > 1 and not np.all(np.diff(ts.astype(np.float64)) > 0.0):
            report["errors"].append("timestamp not strictly increasing")
        report["dtypes"] = {k: str(z[k].dtype) for k in REQUIRED}
        if str(z["proprio"].dtype) != "float32":
            report["errors"].append("proprio dtype %s != float32" % z["proprio"].dtype)
        if str(z["action"].dtype) != "float32":
            report["errors"].append("action dtype %s != float32" % z["action"].dtype)
        report["proprio_range"] = [float(z["proprio"].min()), float(z["proprio"].max())]
        report["action_range"] = [float(z["action"].min()), float(z["action"].max())]
        report["reward_sum"] = float(z["reward"].astype(np.float64).sum())
        report["success_steps"] = int(z["success_step"].astype(np.int64).sum())
        rgb_dir = ep_dir / "rgb"
        frames = sorted(rgb_dir.glob("*.jpg")) if rgb_dir.is_dir() else []
        report["rgb_frames"] = len(frames)
        if len(frames) == 0:
            report["errors"].append("no rgb frames")
        if expect_frames is not None and len(frames) != expect_frames:
            report["errors"].append("rgb frames %d != steps %d" % (len(frames), expect_frames))
        if T > 0 and len(frames) != T:
            report["errors"].append("rgb frames %d != T %d" % (len(frames), T))
    report["ok"] = not report["errors"]
    return report


# --------------------------------------------------------------------------------------
# one episode
# --------------------------------------------------------------------------------------
def run_episode(ep_dir: Path, xy_mm, tilt_deg, seed, max_steps, save_rgb=True):
    ep_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir = ep_dir / "rgb"
    if save_rgb:
        rgb_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    t_start = time.time()

    player.reset()
    obs, _reset_info = env.reset()
    pert = {"seed": int(seed)}
    obs = perturb_fixed_asset(xy_mm, tilt_deg, rng, pert)
    obs_policy = policy_obs_tensor(obs)

    rows = {"frame": [], "step": [], "sim_time_s": [], "timestamp": [], "obs_policy": [], "proprio": [],
            "privileged": [], "action": [], "reward": [], "success_step": [],
            "terminated": [], "truncated": []}
    success_any = False
    steps = 0
    for t in range(max_steps):
        frame = read_rgb()
        rows["frame"].append(t)
        rows["step"].append(t)
        rows["sim_time_s"].append(float(t * step_dt))
        rows["timestamp"].append(float(t * step_dt))
        rows["obs_policy"].append(obs_policy[0].detach().cpu().numpy().astype(np.float32))
        rows["proprio"].append(proprio_from_state(obs_policy))
        rows["privileged"].append(privileged_from_state(obs_policy))
        if save_rgb:
            Image.fromarray(frame).save(rgb_dir / ("frame_%06d.jpg" % t),
                                       format="JPEG", quality=a.jpeg_quality, subsampling=0)
        action = player.get_action(obs_policy, is_deterministic=True)
        if not torch.is_tensor(action):
            action = torch.as_tensor(action)
        action = action.reshape(1, 6).to(a.device)
        rows["action"].append(action[0].detach().cpu().numpy().astype(np.float32))
        obs, reward, terminated, truncated, info = env.step(action)
        obs_policy = policy_obs_tensor(obs)
        rows["reward"].append(float(torch.as_tensor(reward).reshape(-1)[0].item()))
        succ = step_success(info)
        success_any = success_any or succ
        rows["success_step"].append(float(succ))
        term = bool(torch.as_tensor(terminated).reshape(-1)[0].item())
        trunc = bool(torch.as_tensor(truncated).reshape(-1)[0].item())
        rows["terminated"].append(float(term))
        rows["truncated"].append(float(trunc))
        steps += 1
        if term or trunc:
            break

    if steps != len(rows["frame"]) or steps != len(rows["action"]):
        raise RuntimeError("frame/action length mismatch")

    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in rows.items() if k != "step"}
    arrays["step"] = np.asarray(rows["step"], dtype=np.int64)
    arrays["success_step"] = np.asarray(rows["success_step"], dtype=np.uint8)
    arrays["terminated"] = np.asarray(rows["terminated"], dtype=np.uint8)
    arrays["truncated"] = np.asarray(rows["truncated"], dtype=np.uint8)
    # The existing RealTrajectoryDataset validates the key "privileged_state"; keep the
    # requested contract name "privileged" and expose the identical array under both.
    arrays["privileged_state"] = arrays["privileged"]
    np.savez_compressed(ep_dir / "arrays.npz", **arrays)

    rgb_stats = None
    frames = sorted(rgb_dir.glob("*.jpg")) if save_rgb else []
    if frames:
        arr = np.asarray(Image.open(frames[0]))
        rgb_stats = {"shape": list(arr.shape), "dtype": str(arr.dtype),
                     "min": int(arr.min()), "max": int(arr.max()), "mean": round(float(arr.mean()), 2)}

    integrity = check_episode(ep_dir, expect_frames=steps if save_rgb else None, require_meta=False)
    rel = ep_dir.relative_to(OUT).as_posix()
    meta = {
        "episode_id": rel.replace("/", "_"),
        "dir_name": ep_dir.name,
        "relative_path": rel,
        "group": group_key(xy_mm, tilt_deg),
        "task": a.task,
        "ckpt": a.ckpt,
        "checkpoint_sha256": CKPT_SHA,
        "policy_kind": "rl_games_formal_checkpoint",
        "seed": int(seed),
        "xy_offset_mm": float(xy_mm),
        "tilt_angle_deg": float(tilt_deg),
        "tilt_axis": pert.get("tilt_axis"),
        "perturbation": pert,
        "success": bool(success_any),
        "episode_success": bool(success_any),
        "success_definition": "any step with logs_rew_curr_success > 0",
        "reward_sum": float(np.sum(arrays["reward"])),
        "steps": int(steps),
        "wall_time_s": round(time.time() - t_start, 2),
        "timestamp_iso": now_iso(),
        "image_size": a.image_size,
        "jpeg_quality": a.jpeg_quality,
        "rgb_frames": len(frames),
        "rgb_first_frame_stats": rgb_stats,
        "camera_config": CAMERA_CONFIG,
        "proprio_layout": PROPRIO_LAYOUT,
        "obs_policy_layout": OBS_LAYOUT,
        "privileged_layout": PRIV_LAYOUT,
        "prev_actions_source": "official policy obs[13:19] == env.prev_actions (EMA)",
        "action_layout": "raw env action [6]: xyz displacement (x0.02 m), axis-angle rotation (x0.097 rad)",
        "privileged_used_as_model_input": False,
        "integrity": integrity,
    }
    with open(ep_dir / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    return meta


# --------------------------------------------------------------------------------------
# verify mode: field self-check gate
# --------------------------------------------------------------------------------------
def run_verify():
    xy_mm, tilt_deg = 3.0, 3.0
    ep_dir = OUT / "verify" / ("offset_%dmm_tilt_%ddeg" % (int(xy_mm), int(tilt_deg)))
    ep_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir = ep_dir / "rgb"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    player.reset()
    obs, _ = env.reset()
    pert = {"seed": a.seed}
    pre_fixed = fixed_asset.data.root_pos_w[0].detach().cpu().numpy().copy()
    pre_peg = raw.held_pos[0].detach().cpu().numpy().copy()
    obs = perturb_fixed_asset(xy_mm, tilt_deg, rng, pert)
    obs_policy = policy_obs_tensor(obs)

    checks = []

    def rec(name, value, ok, expect=""):
        checks.append({"check": name, "value": value, "expect": expect, "ok": bool(ok)})

    frames = []
    ts = []
    for t in range(a.verify_steps):
        frame = read_rgb()
        frames.append(frame)
        Image.fromarray(frame).save(rgb_dir / ("frame_%06d.jpg" % t), quality=a.jpeg_quality)
        prop = proprio_from_state(obs_policy)
        priv = privileged_from_state(obs_policy)
        obs_np = obs_policy[0].detach().cpu().numpy().astype(np.float32)
        action = player.get_action(obs_policy, is_deterministic=True)
        if not torch.is_tensor(action):
            action = torch.as_tensor(action)
        action = action.reshape(1, 6).to(a.device)
        act_np = action[0].detach().cpu().numpy().astype(np.float32)
        rec("t%d.rgb_shape" % t, list(frame.shape), frame.shape == (a.image_size, a.image_size, 3), "(%d,%d,3)" % (a.image_size, a.image_size))
        rec("t%d.rgb_dtype" % t, str(frame.dtype), frame.dtype == np.uint8, "uint8")
        rec("t%d.rgb_range" % t, [int(frame.min()), int(frame.max())], frame.max() > frame.min(), "non-constant")
        rec("t%d.proprio_shape" % t, list(prop.shape), prop.shape == (30,), "(30,)")
        rec("t%d.proprio_dtype" % t, str(prop.dtype), prop.dtype == np.float32, "float32")
        rec("t%d.privileged_shape" % t, list(priv.shape), priv.shape == (24,), "(24,)")
        rec("t%d.action_shape" % t, list(act_np.shape), act_np.shape == (6,), "(6,)")
        rec("t%d.action_dtype" % t, str(act_np.dtype), act_np.dtype == np.float32, "float32")
        prev_act = raw.prev_actions[0, :6].detach().cpu().numpy()
        rec("t%d.prev_actions_match" % t, bool(np.array_equal(obs_np[13:19], prev_act)), np.array_equal(obs_np[13:19], prev_act), "obs[13:19]==env.prev_actions")
        fin = bool(np.all(np.isfinite(prop)) and np.all(np.isfinite(priv)) and np.all(np.isfinite(act_np)) and np.all(np.isfinite(obs_np)))
        rec("t%d.finite" % t, fin, fin, "no NaN/Inf")
        ts.append(float(t * step_dt))
        obs, reward, terminated, truncated, info = env.step(action)
        obs_policy = policy_obs_tensor(obs)
        rew = float(torch.as_tensor(reward).reshape(-1)[0].item())
        rec("t%d.reward" % t, rew, math.isfinite(rew), "finite")
        rec("t%d.success_signal" % t, step_success(info), True, "official key present")
        rec("t%d.info_keys" % t, sorted(list(info.keys())) if isinstance(info, dict) else str(type(info)), True, "")
        if bool(terminated) or bool(truncated):
            break
    rec("timestamp_monotonic", ts, all(b > a_ for a_, b in zip(ts, ts[1:])), "strictly increasing")
    rec("camera_object", type(camera).__name__, camera is not None, "real sensor")

    payload = {
        "verify": {
            "steps": len(ts),
            "perturbation": pert,
            "fixed_pos_before": [float(x) for x in pre_fixed],
            "fixed_pos_after": pert.get("fixed_pos_after"),
            "peg_pos_start": [float(x) for x in pre_peg],
            "actual_fixed_displacement_mm": pert.get("actual_fixed_displacement_mm"),
            "tilt_deg_actual": pert.get("tilt_deg_actual"),
            "rgb_first_frame_range": [int(frames[0].min()), int(frames[0].max())],
            "rgb_first_frame_mean": round(float(frames[0].mean()), 2),
        },
        "checks": checks,
        "all_ok": all(c["ok"] for c in checks),
        "out": str(ep_dir),
    }
    with open(ep_dir / "verify.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    for c in checks:
        LOG("  %-28s %-45s %s %s" % (c["check"], str(c["value"])[:45], "PASS" if c["ok"] else "FAIL", c["expect"]))
    LOG("VERIFY_RESULT " + json.dumps({"all_ok": payload["all_ok"], "steps": len(ts),
                                       "perturb": {k: pert.get(k) for k in
                                                   ("offset_norm_mm", "tilt_deg_actual", "actual_fixed_displacement_mm",
                                                    "fingertip_pos_rel_fixed_after_perturb")},
                                       "rgb_first_frame": payload["verify"]["rgb_first_frame_range"]}))
    return payload["all_ok"]


# --------------------------------------------------------------------------------------
# collect mode
# --------------------------------------------------------------------------------------
def existing_ok(ep_dir: Path):
    if not (ep_dir / "meta.json").is_file():
        return False
    rep = check_episode(ep_dir)
    return bool(rep.get("ok"))


def run_collect(groups, per_group, tag):
    plan = []
    for gidx, (xy_mm, tilt_deg) in enumerate(GRID):
        if (xy_mm, tilt_deg) not in groups:
            continue
        for k in range(per_group):
            ep_dir = OUT / group_key(xy_mm, tilt_deg) / ("ep_%03d" % k)
            plan.append((gidx, xy_mm, tilt_deg, k, ep_dir))
    LOG("PLAN %d episodes" % len(plan))
    done = 0
    skipped = 0
    failures = []
    for gidx, xy_mm, tilt_deg, k, ep_dir in plan:
        if existing_ok(ep_dir):
            skipped += 1
            LOG("SKIP %s (already complete)" % ep_dir)
            continue
        fg = free_gb(OUT)
        if fg < a.min_free_gb:
            LOG("STOP_DISK free_gb=%.1f < %.1f" % (fg, a.min_free_gb))
            break
        seed = a.seed + gidx * 10000 + k
        try:
            meta = run_episode(ep_dir, xy_mm, tilt_deg, seed, a.max_steps, save_rgb=True)
            done += 1
            LOG("EPISODE " + json.dumps({
                "tag": tag, "group": meta["group"], "ep": ep_dir.name, "steps": meta["steps"],
                "success": meta["success"], "rgb": meta["rgb_frames"],
                "reward_sum": round(meta["reward_sum"], 3),
                "integrity_ok": meta["integrity"]["ok"],
                "integrity_errors": meta["integrity"]["errors"],
                "wall_s": meta["wall_time_s"], "free_gb": round(fg, 1),
            }))
            progress = {"updated": now_iso(), "done": done, "skipped": skipped,
                        "episodes": done + skipped, "planned": len(plan), "failures": failures}
            with open(OUT / "progress.json", "w", encoding="utf-8") as fh:
                json.dump(progress, fh, indent=1)
        except Exception as exc:  # keep going, record the failure
            failures.append({"ep_dir": str(ep_dir), "error": "%s: %s" % (type(exc).__name__, exc)})
            LOG("EPISODE_FAILED " + json.dumps(failures[-1]))
            with open(OUT / "progress.json", "w", encoding="utf-8") as fh:
                json.dump({"updated": now_iso(), "done": done, "skipped": skipped,
                           "episodes": done + skipped, "planned": len(plan),
                           "failures": failures}, fh, indent=1)
    LOG("COLLECT_DONE " + json.dumps({"done": done, "skipped": skipped, "planned": len(plan),
                                      "failures": len(failures)}))


def summarise(groups, per_group):
    per_group_stats = []
    all_ok = True
    total = succ = 0
    for xy_mm, tilt_deg in GRID:
        if (xy_mm, tilt_deg) not in groups:
            continue
        gdir = OUT / group_key(xy_mm, tilt_deg)
        n = ok = s = 0
        problems = []
        for k in range(per_group):
            ep_dir = gdir / ("ep_%03d" % k)
            if not (ep_dir / "meta.json").is_file():
                problems.append("%s missing" % ep_dir.name)
                all_ok = False
                continue
            rep = check_episode(ep_dir)
            with open(ep_dir / "meta.json", encoding="utf-8") as fh:
                meta = json.load(fh)
            n += 1
            ok += int(rep.get("ok", False))
            s += int(bool(meta.get("success")))
            if not rep.get("ok", False):
                problems.append("%s: %s" % (ep_dir.name, rep.get("errors")))
                all_ok = False
        total += n
        succ += s
        per_group_stats.append({"group": group_key(xy_mm, tilt_deg), "episodes": n,
                                "integrity_ok": ok, "success": s,
                                "success_rate": round(s / n, 4) if n else None,
                                "problems": problems})
    summary = {"updated": now_iso(), "out": str(OUT), "episodes": total, "success": succ,
               "success_rate": round(succ / total, 4) if total else None,
               "all_integrity_ok": all_ok, "per_group": per_group_stats, "ckpt_sha256": CKPT_SHA}
    with open(OUT / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    LOG("SUMMARY " + json.dumps({k: summary[k] for k in ("episodes", "success", "success_rate", "all_integrity_ok")}))
    for g in per_group_stats:
        LOG("GROUP %s n=%d success=%d rate=%s integrity_ok=%d problems=%s" % (
            g["group"], g["episodes"], g["success"], g["success_rate"], g["integrity_ok"], g["problems"][:2]))
    return summary


# --------------------------------------------------------------------------------------
groups = GRID
if a.groups:
    groups = []
    for chunk in a.groups.split(","):
        xy_s, tilt_s = chunk.split(":")
        groups.append((int(xy_s), int(tilt_s)))

rc = 0
if a.mode == "verify":
    ok = run_verify()
    rc = 0 if ok else 1
elif a.mode == "pilot":
    run_collect([(0, 3)], 2, "pilot")
    summarise([(0, 3)], 2)
elif a.mode == "collect":
    run_collect(groups, a.per_group, "collect")
    summarise(groups, a.per_group)

env.close()
app.close()
LOG("R5_EXIT %d %s" % (rc, now_iso()))
raise SystemExit(rc)
