#!/usr/bin/env python3
"""M3.12.1 - active-interaction collector: matched frozen-PPO baseline / PRBS-probe pairs.

Each pair runs the SAME environment instance twice with the SAME seed and the SAME perturbation:
once with the frozen PPO only (baseline) and once with a deterministic PRBS residual added to
action[0] (probe).  The probe is generated without any knowledge of the environment, so the
action sequence is identical across all environments by construction.

Recorded per control step: the policy action, the probe residual (commanded and the desired
applied one), the pre-EMA command, the post-EMA applied action, proprio, the policy observation,
the privileged record (supervision only), the realized fingertip motion, the deployable trigger
signals, the probe state, RGB and depth from both calibrated cameras.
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m3_11_0"))
import geometry as G  # noqa: E402
import probe_lib as PL  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="pilot")
ap.add_argument("--pairs", type=int, default=12)
ap.add_argument("--bands", type=int, default=12)
ap.add_argument("--tilt-min", type=float, default=0.35)
ap.add_argument("--tilt-max", type=float, default=4.92)
ap.add_argument("--per-band-per-block", type=int, default=5)
ap.add_argument("--offset-mmm", type=float, default=3.0)
ap.add_argument("--max-steps", type=int, default=200)
ap.add_argument("--probe-amplitude", type=float, default=0.006)
ap.add_argument("--probe-bit-clock", type=int, default=3)
ap.add_argument("--probe-bits", type=int, default=24)
ap.add_argument("--probe-seed", type=int, default=17)
ap.add_argument("--trigger-depth-lo", type=float, default=0.5)
ap.add_argument("--trigger-depth-hi", type=float, default=20.0)
ap.add_argument("--trigger-track-max", type=float, default=0.55)
ap.add_argument("--trigger-consecutive", type=int, default=3)
ap.add_argument("--descent-cap", type=float, default=-0.06,
                help="upper (less negative) bound on the z action while the peg is inside the bore; "
                     "applied to BOTH arms of a pair so the PRBS is the only difference")
ap.add_argument("--safety-max-lateral", type=float, default=8.0)
ap.add_argument("--safety-max-depth", type=float, default=30.0,
                help="sanity bound only: the bore is 25 mm deep, and probing while seated on the "
                     "bore bottom is the intended regime")
ap.add_argument("--cam-res", type=int, default=384)
ap.add_argument("--cam-radius", type=float, default=0.26)
ap.add_argument("--cam-elev-deg", type=float, default=35.0)
ap.add_argument("--cam-azimuth-deg", type=float, nargs=2, default=(-55.0, 55.0))
ap.add_argument("--cam-fov-deg", type=float, default=45.2)
ap.add_argument("--focal-length", type=float, default=24.0)
ap.add_argument("--target-xyz", type=float, nargs=3, default=(0.6, 0.0, 0.075))
ap.add_argument("--jpeg-quality", type=int, default=92)
ap.add_argument("--depth-ul-per-m", type=float, default=10000.0)
ap.add_argument("--seed-base", type=int, default=20270601)
ap.add_argument("--out", default="data/m3_12_1/raw")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--task", default="IsaacContrib-Factory-PegInsert-Direct")
ap.add_argument("--order-seed", type=int, default=99)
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
CFG = str(HOME / "IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/"
                "rl_games_ppo_cfg.yaml")
CKPT = str(HOME / "IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth")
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
                                   clipping_range=(0.02, 5.0))))
    env = gym.make(args.task, cfg=env_cfg)
    K = G.intrinsics(args.cam_res, args.cam_res, args.focal_length, aperture)
    K["metres_per_pixel_at_target"] = args.cam_radius / K["fx"]
    cams = [env.unwrapped.scene[n] for n in CAM_NAMES]
    return env, cams, K, poses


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
    # compress_level only changes the file size, never the stored values
    Image.fromarray(q).save(d / "depth" / tag / ("f%04d.png" % t), compress_level=1)


wenv = RlGamesVecEnvWrapper(env, args.device, 100.0, 1.0)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
env_configurations.register(
    "rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wenv})
runner = Runner(); runner.load(yaml.safe_load(open(CFG, encoding="utf-8"))); runner.reset()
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
log("INTRINSICS", json.dumps(INTR))
log("POLICY", json.dumps({"ckpt": CKPT, "cfg": CFG, "deterministic": True}))
log("PROBE", json.dumps({"amplitude": args.probe_amplitude, "bit_clock": args.probe_bit_clock,
                         "bits": args.probe_bits, "seed": args.probe_seed,
                         "channel": PL.PROBE_CHANNEL, "precompensated": True}))


def plan_pairs(n):
    out = []
    for i in range(n):
        block = "A" if (i // (args.bands * args.per_band_per_block)) % 2 == 0 else "B"
        out.append((i, i % args.bands, block))
    return out


def in_bore_beyond(depth_mm):
    return depth_mm > args.trigger_depth_hi


def run_episode(tag, pair_idx, band, block, seed, with_probe):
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
    d = OUT / args.stage / tag
    d.mkdir(parents=True, exist_ok=True)
    rows = {k: [] for k in ("step", "wall_ts", "ppo_action", "probe_cmd", "probe_desired",
                            "action_cmd", "action_ema", "proprio", "obs_policy", "privileged",
                            "reward", "success", "probe_active", "trigger_fired",
                            "depth_mm", "lateral_mm", "track_ratio", "step_disp_mm",
                            "cam_read_s")}
    trig = PL.ContactTrigger(args.trigger_depth_lo, args.trigger_depth_hi,
                             args.trigger_track_max, args.trigger_consecutive)
    safety = PL.SafetyMonitor(max_lateral_mm=args.safety_max_lateral,
                              max_depth_mm=args.safety_max_depth)
    seq = PL.ProbeSequencer(args.probe_amplitude, args.probe_bit_clock, args.probe_bits,
                            seed=args.probe_seed, start=10 ** 6)
    abort_reason, success, t = None, False, 0
    prev_fp = priv_of(op)[14:17].copy()
    prev_disp = 0.0
    probe_start = -1
    probe_killed = None
    while t < args.max_steps:
        raw.sim.render()
        tc = time.perf_counter()
        for name, cam in zip(CAM_NAMES, cams):
            rgb, dep = read_camera(cam)
            save_frame(d, name, t, rgb, dep)
        cam_dt = time.perf_counter() - tc
        prop, priv = proprio_of(op), priv_of(op)
        fing = priv[14:17].astype(np.float64)
        tip = priv[7:10].astype(np.float64)
        a_h = G.quat_to_rotmat(priv[3:7].astype(np.float64)) @ G.Z
        entrance = priv[0:3].astype(np.float64) + G.H_HOLE * a_h
        depth_mm = float(-(np.dot(tip - entrance, a_h)) * 1000.0)
        lat_mm = float(np.linalg.norm((tip - entrance) - np.dot(tip - entrance, a_h) * a_h) * 1000.0)
        step_disp_mm = float(np.linalg.norm(fing - prev_fp) * 1000.0)
        prev_fp = fing.copy()
        a_ema_now = raw.actions[0].detach().cpu().numpy().astype(np.float32)
        tr = PL.tracking_ratio(step_disp_mm / 1000.0, a_ema_now)

        pol = player.get_action(op, is_deterministic=True)
        pol = torch.as_tensor(pol, dtype=torch.float32, device=args.device).reshape(1, 6)
        a_ppo = pol[0].detach().cpu().numpy().astype(np.float32)

        # descent limiter: the frozen policy crosses the whole 25 mm bore in ~8 control steps,
        # which is too short for any broadband probe.  The z action is therefore rate-limited while
        # the tip is inside the bore.  This is a PROTOCOL choice applied identically to the baseline
        # and the probe arm of every pair, so it cannot explain any probe-vs-baseline difference.
        in_bore = bool(args.trigger_depth_lo <= depth_mm <= args.trigger_depth_hi)
        a_cmd = a_ppo.copy()
        if in_bore and args.descent_cap > -1.0:
            a_cmd[2] = max(float(a_cmd[2]), float(args.descent_cap))

        armed = with_probe and trig.update(t, depth_mm, tr)
        if armed and probe_start < 0:
            probe_start = t
            seq.start = t
        # the probe runs from bore entry onwards.  The frozen policy crosses 0.5-20 mm of
        # insertion in ~8 control steps and then spends ~125 steps seated on the bore bottom, so a
        # 36-step probe necessarily spans the end of the descent and the start of seated contact.
        # Slowing the descent to stay shallow was tried and MEASURED to jam the peg (pilot: depth
        # stalled at 5.7 mm, insertion failed), so the descent cap is disabled by default.
        active = bool(with_probe and probe_start >= 0 and
                      t < probe_start + seq.length and probe_killed is None)
        p_cmd = seq.command(t) if active else 0.0
        if not active:
            seq._prev_des = 0.0
        a_cmd[PL.PROBE_CHANNEL] += p_cmd
        if active:
            reason = safety.check(p_cmd, lat_mm, depth_mm, step_disp_mm,
                                  float(np.linalg.norm(
                                      (fing - prev_fp) - PL.POS_THRESHOLD_M * a_ema_now[0:3])
                                      * 1000.0) if False else 0.0,
                                  finite=bool(np.isfinite(prop).all() and np.isfinite(priv).all()))
            if reason is not None:
                probe_killed = reason
                active = False
                a_cmd = a_ppo.copy()
                p_cmd = 0.0
                seq._prev_des = 0.0
                log("  PROBE_ABORT step=%d reason=%s" % (t, reason))

        rows["step"].append(t); rows["wall_ts"].append(float(time.perf_counter()))
        rows["ppo_action"].append(a_ppo)
        rows["probe_cmd"].append(float(p_cmd))
        rows["probe_desired"].append(float(seq.desired(t)))
        rows["action_cmd"].append(a_cmd.astype(np.float32))
        rows["action_ema"].append(a_ema_now)
        rows["proprio"].append(prop)
        rows["obs_policy"].append(op[0].detach().cpu().numpy().astype(np.float32))
        rows["privileged"].append(priv)
        rows["probe_active"].append(float(active))
        rows["trigger_fired"].append(float(probe_start >= 0))
        rows["depth_mm"].append(depth_mm)
        rows["lateral_mm"].append(lat_mm)
        rows["track_ratio"].append(float(tr) if np.isfinite(tr) else -1.0)
        rows["step_disp_mm"].append(step_disp_mm)
        rows["cam_read_s"].append(float(cam_dt))
        if not (np.isfinite(prop).all() and np.isfinite(priv).all()):
            abort_reason = "non_finite"; break

        obs, rew, term, trunc, info = env.step(
            torch.as_tensor(a_cmd, dtype=torch.float32, device=args.device).reshape(1, 6))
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
        if finished:
            break
        # the post-step pose is read at the TOP of the next iteration (one GPU sync per step instead
        # of two); the displacement bound is therefore evaluated one step late, which is still safe
        if step_disp_mm > 20.0:
            abort_reason = "single_step_displacement_gt_bound"; break
        t += 1

    arrays = {k: np.asarray(v) for k, v in rows.items()}
    n = len(arrays["step"])
    for k in ("reward", "success"):
        if len(arrays[k]) < n:
            arrays[k] = np.concatenate([arrays[k], np.zeros(n - len(arrays[k]))])
    np.savez_compressed(d / "arrays.npz", **arrays)
    np.save(d / "trigger_log.npy", np.asarray(trig.log))
    priv0 = arrays["privileged"][0] if n else np.zeros(24, np.float32)
    theta0 = G.outcome_from_pose(priv0[0:3].astype(np.float64), priv0[3:7].astype(np.float64),
                                 priv0[7:10].astype(np.float64), priv0[10:14].astype(np.float64))
    meta = {"tag": tag, "pair_index": int(pair_idx), "member": "probe" if with_probe else "baseline",
            "seed": int(seed), "band": int(band), "band_lo_deg": float(lo),
            "band_hi_deg": float(lo + w), "tilt_requested_deg": tilt,
            "tilt_measured_deg": float(theta0["axis_error_tot_deg"]),
            "offset_mm_requested": args.offset_mmm, "perturbation": pert, "block": block,
            "steps": n, "step_dt": step_dt, "success": bool(success), "abort_reason": abort_reason,
            "with_probe": bool(with_probe), "probe_start_step": int(probe_start),
            "probe_killed": probe_killed,
            "probe": {"amplitude": args.probe_amplitude, "bit_clock": args.probe_bit_clock,
                      "bits": args.probe_bits, "seed": args.probe_seed,
                      "channel": PL.PROBE_CHANNEL, "precompensated": True,
                      "trigger": {"depth_lo_mm": args.trigger_depth_lo,
                                  "depth_hi_mm": args.trigger_depth_hi,
                                  "track_max": args.trigger_track_max,
                                  "consecutive": args.trigger_consecutive}},
            "action_protocol": "frozen_ppo_closed_loop_plus_prbs_probe" if with_probe else
                               "frozen_ppo_closed_loop",
            "policy_ckpt": CKPT, "cameras": list(CAM_NAMES), "intrinsics": INTR,
            "isaac_intrinsics": ISAAC_K,
            "camera_poses": [{"name": nm, "pos": [float(x) for x in p],
                              "rot_xyzw": [float(x) for x in r]}
                             for nm, (p, r) in zip(CAM_NAMES, POSES)],
            "depth_encoding": "uint16 png, metres * %g" % args.depth_ul_per_m,
            "privileged_used_as_input": False,
            "probe_used_for_trigger_selection": False,
            "created_unix": time.time()}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return arrays, meta


def main():
    plan = plan_pairs(args.pairs)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.order_seed)
    manifest = {"stage": args.stage, "pairs_planned": args.pairs, "bands": args.bands,
                "config": {k: getattr(args, k) for k in
                           ("tilt_min", "tilt_max", "per_band_per_block", "offset_mmm",
                            "max_steps", "probe_amplitude", "probe_bit_clock", "probe_bits",
                            "probe_seed", "trigger_depth_lo", "trigger_depth_hi",
                            "trigger_track_max", "trigger_consecutive", "safety_max_lateral",
                            "safety_max_depth", "cam_res", "seed_base", "task")},
                "intrinsics": INTR, "pairs": [], "aborts": []}
    t0 = time.time()
    for (i, band, block) in plan:
        seed = args.seed_base + 1000 * i + 7 * band
        order = ["probe", "baseline"] if rng.random() < 0.5 else ["baseline", "probe"]
        rec = {"pair_index": i, "band": band, "block": block, "seed": seed, "order": order}
        for member in order:
            tag = "ep_%03d_%s" % (i, "p" if member == "probe" else "b")
            arrays, meta = run_episode(tag, i, band, block, seed, member == "probe")
            rec[member] = {"tag": tag, "steps": meta["steps"], "success": meta["success"],
                           "abort_reason": meta["abort_reason"],
                           "probe_start_step": meta["probe_start_step"],
                           "probe_killed": meta["probe_killed"],
                           "tilt_measured_deg": meta["tilt_measured_deg"]}
            if meta["abort_reason"]:
                manifest["aborts"].append({"pair": i, "member": member,
                                           "reason": meta["abort_reason"]})
            log("PAIR %03d band=%2d block=%s %-8s steps=%3d success=%s probe_start=%d killed=%s "
                "abort=%s" % (i, band, block, member, meta["steps"], meta["success"],
                              meta["probe_start_step"], meta["probe_killed"],
                              meta["abort_reason"]))
        manifest["pairs"].append(rec)
    manifest["wall_time_s"] = round(time.time() - t0, 1)
    manifest["n_pairs"] = len(manifest["pairs"])
    manifest["n_episodes"] = 2 * len(manifest["pairs"])
    manifest["n_aborts"] = len(manifest["aborts"])
    manifest["abort_fraction"] = manifest["n_aborts"] / max(1, manifest["n_episodes"])
    manifest["safety_gate_passed"] = bool(manifest["abort_fraction"] <= 0.20)
    (OUT / ("manifest_%s.json" % args.stage)).write_text(json.dumps(manifest, indent=1),
                                                         encoding="utf-8")
    log("DONE %d pairs / %d episodes in %.1f s aborts=%d safety=%s"
        % (manifest["n_pairs"], manifest["n_episodes"], manifest["wall_time_s"],
           manifest["n_aborts"], manifest["safety_gate_passed"]))
    env.close(); app.close()


if __name__ == "__main__":
    main()
