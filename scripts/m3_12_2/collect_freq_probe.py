#!/usr/bin/env python3
"""M3.12.2 - frequency-resolved active-interaction collector.

Matched pairs: the SAME environment instance (same seed, same bore perturbation) is run twice, once
with the frozen PPO only (baseline) and once with a deterministic stepped-sine residual added to
action[0] (probe).  The residual is a function of the control-step index alone, so the input is
bit-identical across all environments by construction, and before the probe starts the two arms are
identical (verified offline by comparing the first PROBE_START fingertip positions).

Recorded per control step: the policy action, the probe command and the desired applied residual,
the post-EMA applied action (the input that actually reaches the controller), proprioception, the
policy observation, the privileged record (labels only, never a model input), the controller PD
wrench, the applied joint torque, the peg-base insertion depth and lateral offset, the tip speed,
the sim contact force on the hole (diagnostic only), RGB and depth from both calibrated cameras for
the frames that precede the probe (the visual prior must be causally available).

Cameras are read only for steps < PRIOR_FRAMES: the M3.11.0 observer only uses the frames before the
probe starts, and reading them on every step cost 0.48 s/step in M3.12.1.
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
import env_lib as EL  # noqa: E402
import freq_lib as FL  # noqa: E402
import geometry as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="pilot")
ap.add_argument("--pairs", type=int, default=12)
ap.add_argument("--bands", type=int, default=12)
ap.add_argument("--tilt-min", type=float, default=0.35)
ap.add_argument("--tilt-max", type=float, default=4.92)
ap.add_argument("--offset-mmm", type=float, default=3.0)
ap.add_argument("--max-steps", type=int, default=200)
ap.add_argument("--probe-amplitude", type=float, default=FL.AMPLITUDE)
ap.add_argument("--probe-start", type=int, default=FL.PROBE_START)
ap.add_argument("--probe-channel", type=int, default=FL.PROBE_CHANNEL)
ap.add_argument("--probe-segments", default=None,
                help="optional override 'f:steps,f:steps,...' for the pilot sweeps")
ap.add_argument("--arm", default="pair", choices=("pair", "probe_only_yaw", "null"),
                help="pair = the pre-registered baseline/probe pair; probe_only_yaw = pilot-only "
                     "third arm that probes action[5] to evaluate the yaw channel")
ap.add_argument("--safety-max-lateral", type=float, default=30.0,
                help="sanity bound only: measured lateral offset at the probe start reaches ~15 mm "
                     "in the episodes where the frozen policy does not insert at all (the pilot "
                     "aborted one such episode at 8 mm), so 8 mm is a false-positive bound")
ap.add_argument("--safety-max-depth", type=float, default=1e9)
ap.add_argument("--safety-max-contact-n", type=float, default=1e9,
                help="measured in the pilot before a finite bound is set")
ap.add_argument("--prior-frames", type=int, default=12)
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
ap.add_argument("--out", default="data/m3_12_2/raw")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--order-seed", type=int, default=1234)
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
SEGMENTS = FL.SEGMENTS
if args.probe_segments:
    SEGMENTS = tuple((float(p.split(":")[0]), int(p.split(":")[1]))
                     for p in args.probe_segments.split(","))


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
    env_cfg = parse_env_cfg(EL.TASK,
                            device=args.device, num_envs=1)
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
    env = gym.make(EL.TASK, cfg=env_cfg)
    K = G.intrinsics(args.cam_res, args.cam_res, args.focal_length, aperture)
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
    while isinstance(o, dict):
        o = o["policy"] if "policy" in o else next(iter(o.values()))
    return o if torch.is_tensor(o) else torch.as_tensor(o)


env, cams, INTR, POSES = build_env()
raw = env.unwrapped
fixed_asset = raw.scene["fixed_asset"]
TIP_LOCAL_Z = float(raw.cfg_task.fixed_asset_cfg.height) + float(
    raw.cfg_task.fixed_asset_cfg.base_height)

wenv = RlGamesVecEnvWrapper(env, args.device, 100.0, 1.0)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
env_configurations.register(
    "rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wenv})
runner = Runner()
runner.load(yaml.safe_load(open(CFG, encoding="utf-8")))
runner.reset()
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
log("PROBE_DESIGN", json.dumps({"segments": [list(s) for s in SEGMENTS],
                                "amplitude": args.probe_amplitude,
                                "start": args.probe_start, "channel": args.probe_channel,
                                "length": int(sum(n for _f, n in SEGMENTS))}))


def perturb(xy_mm, tilt_deg, rng):
    return EL.perturb_bore(raw, xy_mm, tilt_deg, rng)


def save_frame(d, tag, t, rgb, depth):
    (d / "rgb" / tag).mkdir(parents=True, exist_ok=True)
    (d / "depth" / tag).mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(d / "rgb" / tag / ("f%04d.jpg" % t), quality=int(args.jpeg_quality),
                              subsampling=0)
    q = np.clip(np.rint(np.nan_to_num(depth, nan=0.0) * args.depth_ul_per_m), 0,
                65535).astype(np.uint16)
    Image.fromarray(q).save(d / "depth" / tag / ("f%04d.png" % t), compress_level=1)


def contact_force_w():
    try:
        return fixed_asset.data.net_forces_w[0].detach().cpu().numpy().astype(np.float64)
    except Exception:
        return np.full(3, np.nan)


def run_episode(tag, pair_idx, band, block, seed, with_probe, save_frames=False, channel=None,
                probe_start=None):
    rng = np.random.default_rng(seed)
    w = (args.tilt_max - args.tilt_min) / args.bands
    lo = args.tilt_min + band * w
    tilt = float(rng.uniform(lo, lo + w))
    # factory_env.py::_reset_idx draws every reset quantity with torch.rand, so seeding the torch RNG
    # makes the reset - and therefore the whole scene - a deterministic function of the pair seed.
    # Without this the two arms of a "matched pair" start in DIFFERENT scenes: the first M3.12.2
    # smoke run measured a 61.6 mm pre-probe difference in the fingertip position.
    torch.manual_seed(int(seed) & 0x7FFFFFFF)
    env.reset()
    obs, pert = perturb(args.offset_mmm, tilt, rng)
    op = policy_obs_tensor(obs)
    try:
        player.reset()
    except Exception:
        pass
    d = OUT / args.stage / tag
    d.mkdir(parents=True, exist_ok=True)
    keys = ("step", "wall_ts", "ppo_action", "probe_cmd", "probe_desired", "action_cmd",
            "action_ema", "proprio", "obs_policy", "privileged", "reward", "success",
            "probe_active", "segment", "depth_mm", "lateral_mm", "tip_speed_mm",
            "wrench", "joint_torque", "contact_force", "frame_clip", "cam_read_s")
    rows = {k: [] for k in keys}
    ch = int(args.probe_channel if channel is None else channel)
    st = int(args.probe_start if probe_start is None else probe_start)
    seq = FL.SteppedSine(args.probe_amplitude, st, ch, SEGMENTS)
    abort_reason, success, t = None, False, 0
    prev_fp = EL.priv_of(raw, op)[14:17].astype(np.float64).copy()
    probe_killed = None
    while t < args.max_steps:
        cam_dt = 0.0
        if save_frames and t < args.prior_frames:
            raw.sim.render()
            tc = time.perf_counter()
            for name, cam in zip(CAM_NAMES, cams):
                rgb, dep = read_camera(cam)
                save_frame(d, name, t, rgb, dep)
            cam_dt = time.perf_counter() - tc
        prop = EL.proprio_of(raw, op)
        priv = EL.priv_of(raw, op)
        fing = priv[14:17].astype(np.float64)
        a_ema_now = raw.actions[0].detach().cpu().numpy().astype(np.float32)
        wr = EL.wrench_of(raw)
        tq = EL.joint_torque_of(raw)
        pe, fc = EL.pos_error_of(raw, fing)
        a_h = G.quat_to_rotmat(priv[3:7].astype(np.float64)) @ G.Z
        entrance = priv[0:3].astype(np.float64) + G.H_HOLE * a_h
        peg = priv[7:10].astype(np.float64)
        v = peg - entrance
        depth_mm = float(-np.dot(v, a_h)) * 1000.0
        lat_mm = float(np.linalg.norm(v - np.dot(v, a_h) * a_h)) * 1000.0
        tip_speed = float(np.linalg.norm(fing - prev_fp)) * 1000.0
        prev_fp = fing.copy()
        pol = player.get_action(op, is_deterministic=True)
        pol = torch.as_tensor(pol, dtype=torch.float32, device=args.device).reshape(1, 6)
        a_ppo = pol[0].detach().cpu().numpy().astype(np.float32)
        a_cmd = a_ppo.copy()
        active = bool(with_probe and t >= seq.start and t < seq.start + seq.length
                      and probe_killed is None)
        p_cmd = seq.command(t) if active else 0.0
        if not active:
            seq.reset()
        if active:
            a_cmd[ch] = float(a_cmd[ch]) + p_cmd
        seg = seq.segment_of(t)
        cf = contact_force_w()
        if active:
            reason = None
            if not (np.isfinite(prop).all() and np.isfinite(priv).all()):
                reason = "non_finite"
            elif abs(p_cmd) > 0.25:
                reason = "probe_command_bound"
            elif lat_mm > args.safety_max_lateral:
                reason = "lateral_deviation_bound"
            elif np.isfinite(cf).all() and np.linalg.norm(cf) > args.safety_max_contact_n:
                reason = "contact_force_bound"
            elif tip_speed > 20.0 and t > seq.start:
                reason = "single_step_displacement_bound"
            if reason is not None:
                probe_killed = reason
                active = False
                a_cmd = a_ppo.copy()
                p_cmd = 0.0
                seq.reset()
                log("  PROBE_ABORT step=%d reason=%s" % (t, reason))
        rows["step"].append(t)
        rows["wall_ts"].append(float(time.perf_counter()))
        rows["ppo_action"].append(a_ppo)
        rows["probe_cmd"].append(float(p_cmd))
        rows["probe_desired"].append(float(seq.desired(t)) if active else 0.0)
        rows["action_cmd"].append(a_cmd.astype(np.float32))
        rows["action_ema"].append(a_ema_now)
        rows["proprio"].append(prop)
        rows["obs_policy"].append(op[0].detach().cpu().numpy().astype(np.float32))
        rows["privileged"].append(priv)
        rows["probe_active"].append(float(active))
        rows["segment"].append(int(seg[0]) if seg is not None else -1)
        rows["depth_mm"].append(depth_mm)
        rows["lateral_mm"].append(lat_mm)
        rows["tip_speed_mm"].append(tip_speed)
        rows["wrench"].append(wr.astype(np.float32))
        rows["joint_torque"].append(tq.astype(np.float32))
        rows["contact_force"].append(cf.astype(np.float32))
        rows["frame_clip"].append(fc.astype(float))
        rows["cam_read_s"].append(float(cam_dt))
        if not (np.isfinite(prop).all() and np.isfinite(priv).all()):
            abort_reason = "non_finite"
            break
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
                s = s or bool(float(torch.as_tensor(cont["logs_rew_curr_success"]
                                                   ).reshape(-1)[0]) > 0)
        success = success or s
        rows["success"].append(float(s))
        if bool(torch.as_tensor(term).reshape(-1)[0]) or bool(
                torch.as_tensor(trunc).reshape(-1)[0]):
            break
        t += 1
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    n = len(arrays["step"])
    for k in ("reward", "success"):
        if len(arrays[k]) < n:
            arrays[k] = np.concatenate([arrays[k], np.zeros(n - len(arrays[k]))])
    np.savez_compressed(d / "arrays.npz", **arrays)
    meta = {"tag": tag, "pair_index": int(pair_idx), "band": int(band), "block": block,
            "seed": int(seed), "probe_arm": bool(with_probe), "probe_channel": ch,
            "probe_start_step": st, "frames_saved": bool(save_frames),
            "probe_amplitude": float(args.probe_amplitude),
            "segments": [list(s) for s in SEGMENTS],
            "steps": int(n), "success": bool(success), "abort": abort_reason,
            "probe_killed": probe_killed,
            "env": pert, "tilt_requested_deg": tilt,
            "tilt_measured_deg": float(np.degrees(np.arccos(np.clip(a_h[2], -1, 1)))),
            "contact_force_max_n": float(np.nanmax(np.linalg.norm(
                arrays["contact_force"].astype(np.float64), axis=1)))
            if np.isfinite(arrays["contact_force"]).any() else None,
            "depth_max_mm": float(np.nanmax(arrays["depth_mm"])),
            "intrinsics": INTR, "isaac_intrinsics": ISAAC_K,
            "camera_poses": [{"name": nme, "pos": list(map(float, p)),
                              "rot_xyzw": list(map(float, r))}
                             for nme, (p, r) in zip(CAM_NAMES, POSES)]}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def plan_pairs(n):
    """Pre-registered design: 12 tilt bands; the first half of the pairs is block A, the rest block B.
    The probe always probes the same channel at the same steps, so no episode can leak a label."""
    out = []
    half = n // 2
    for i in range(n):
        blk = "A" if i < half else "B"
        out.append((i, i % args.bands, blk))
    return out


def main():
    (OUT / args.stage).mkdir(parents=True, exist_ok=True)
    if args.arm == "null":
        # NULL PAIRS: the same scene twice with NO probe in either arm.  The differential between the
        # two arms is then pure scene/state mismatch, which is the noise floor of the paired
        # differential estimator itself.
        log("NULL PAIR ARM (both arms baseline)")
        man = {"stage": args.stage, "task": EL.TASK, "pairs": [], "n_pairs": int(args.pairs),
               "segments": [list(s) for s in SEGMENTS], "probe_amplitude": 0.0,
               "probe_start": args.probe_start, "probe_channel": args.probe_channel,
               "kind": "null_pair", "started": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                              time.gmtime())}
        t0 = time.perf_counter()
        for (i, band, block) in plan_pairs(args.pairs):
            seed = args.seed_base + 1000 * i + 7 * band
            tags = {"baseline": "n%03d_a" % i, "probe": "n%03d_b" % i}
            rec = {"pair_index": i, "band": band, "block": block, "seed": seed}
            for member, tag in tags.items():
                meta = run_episode(tag, i, band, block, seed, False,
                                   save_frames=(member == "baseline"))
                rec[member] = {"tag": tag, "steps": meta["steps"], "success": meta["success"],
                               "probe_killed": meta["probe_killed"],
                               "depth_max_mm": meta["depth_max_mm"]}
                log("NULL %03d %-8s steps=%3d succ=%s (%.0fs)"
                    % (i, member, meta["steps"], meta["success"], time.perf_counter() - t0))
            man["pairs"].append(rec)
            (OUT / ("manifest_%s.json" % args.stage)).write_text(json.dumps(man, indent=1),
                                                                 encoding="utf-8")
        man["elapsed_s"] = time.perf_counter() - t0
        (OUT / ("manifest_%s.json" % args.stage)).write_text(json.dumps(man, indent=1),
                                                             encoding="utf-8")
        log("DONE null pairs=%d elapsed=%.0fs" % (len(man["pairs"]), man["elapsed_s"]))
        return
    if args.arm == "probe_only_yaw":
        log("YAW PROBE ARM (pilot only)")
        for i in range(args.pairs):
            seed = args.seed_base + 1000 * i + 7 * (i % args.bands) + 555
            tag = "yaw_p%03d" % i
            meta = run_episode(tag, i, i % args.bands, "A" if i < args.pairs // 2 else "B",
                               seed, True, channel=5, probe_start=args.probe_start)
            log("YAW %03d steps=%d success=%s killed=%s clip=%.3f" %
                (i, meta["steps"], meta["success"], meta["probe_killed"],
                 float(np.mean(np.abs(np.asarray(rows_abs(tag))) > 1.0))))
        return
    man = {"stage": args.stage, "task": EL.TASK, "pairs": [], "n_pairs": int(args.pairs),
           "bands": int(args.bands), "tilt_range_deg": [args.tilt_min, args.tilt_max],
           "offset_mmm": args.offset_mmm, "segments": [list(s) for s in SEGMENTS],
           "probe_amplitude": args.probe_amplitude, "probe_start": args.probe_start,
           "probe_channel": args.probe_channel,
           "block_rule": "pairs 0..n/2-1 = block A, the rest = block B (pre-registered)",
           "pairing": "same seed, same environment perturbation, arm order randomised",
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    orng = np.random.default_rng(args.order_seed)
    plan = plan_pairs(args.pairs)
    t0 = time.perf_counter()
    for (i, band, block) in plan:
        seed = args.seed_base + 1000 * i + 7 * band
        order = ["baseline", "probe"]
        if orng.random() < 0.5:
            order = ["probe", "baseline"]
        tags = {"baseline": "p%03d_baseline" % i, "probe": "p%03d_probe" % i}
        rec = {"pair_index": i, "band": band, "block": block, "seed": seed, "order": order}
        for member in order:
            # frames only for the baseline arm: the one episode that is not perturbed by the probe,
            # and the two arms are identical up to the probe start anyway
            meta = run_episode(tags[member], i, band, block, seed, member == "probe",
                               save_frames=(member == "baseline"))
            rec[member] = {"tag": tags[member], "steps": meta["steps"],
                           "success": meta["success"], "probe_killed": meta["probe_killed"],
                           "depth_max_mm": meta["depth_max_mm"],
                           "contact_force_max_n": meta["contact_force_max_n"]}
            A = np.load(OUT / args.stage / tags[member] / "arrays.npz")
            clip = float(np.mean(np.abs(A["action_cmd"].astype(np.float64)) > 1.0))
            log("PAIR %03d band=%2d block=%s %-8s steps=%3d succ=%s depth_max=%.2f "
                "kill=%s clip=%.4f cf_max=%s (%.0fs)"
                % (i, band, block, member, meta["steps"], meta["success"],
                   meta["depth_max_mm"], meta["probe_killed"], clip,
                   meta["contact_force_max_n"], time.perf_counter() - t0))
        man["pairs"].append(rec)
        (OUT / ("manifest_%s.json" % args.stage)).write_text(json.dumps(man, indent=1),
                                                             encoding="utf-8")
    man["elapsed_s"] = time.perf_counter() - t0
    (OUT / ("manifest_%s.json" % args.stage)).write_text(json.dumps(man, indent=1),
                                                         encoding="utf-8")
    log("DONE n_pairs=%d elapsed=%.0fs" % (len(man["pairs"]), man["elapsed_s"]))


def rows_abs(tag):
    A = np.load(OUT / args.stage / tag / "arrays.npz")
    return A["action_cmd"].astype(np.float64).reshape(-1)


if __name__ == "__main__":
    main()
