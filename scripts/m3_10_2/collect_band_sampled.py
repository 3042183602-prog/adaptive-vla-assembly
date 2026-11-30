#!/usr/bin/env python3
"""M3.10.2 - band-sampled confirmatory collection (12 tilt bands x 2 blocks x 5 episodes).

Protocol identical to M3.9.0 / M3.10.1 (settle -> deployable-stall descent -> 24-step sustained
contact with a constant axial preload). Sampling is stratified over 12 equal tilt bands so every
band is represented in BOTH blocks; the tilt inside a band is drawn uniformly. The micro-motion
order cycles with the episode index and is therefore independent of the tilt.

Episode assignment:
  block A : episodes 0-59   (bands 0..11 x 5)
  block B : episodes 60-119 (bands 0..11 x 5)
So "train on A, test on B" and "train on B, test on A" are both balanced in the tilt distribution.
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
ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="pilot")
ap.add_argument("--episodes", type=int, default=12)
ap.add_argument("--bands", type=int, default=12)
ap.add_argument("--tilt-min", type=float, default=0.35)
ap.add_argument("--tilt-max", type=float, default=4.92)
ap.add_argument("--per-band-per-block", type=int, default=5)
ap.add_argument("--offset-mmm", type=float, default=3.0)
ap.add_argument("--settle-steps", type=int, default=3)
ap.add_argument("--descend-action", type=float, default=-0.5)
ap.add_argument("--descend-min-steps", type=int, default=4)
ap.add_argument("--descend-max-steps", type=int, default=40)
ap.add_argument("--contact-steps", type=int, default=24)
ap.add_argument("--preload", type=float, default=-0.2)
ap.add_argument("--lateral-amplitude", type=float, default=0.3)
ap.add_argument("--rotation-amplitude", type=float, default=0.2)
ap.add_argument("--trigger-rate-frac", type=float, default=0.4)
ap.add_argument("--abort-step-mm", type=float, default=8.0)
ap.add_argument("--abort-contact-total-mm", type=float, default=40.0)
ap.add_argument("--max-total-steps", type=int, default=80)
ap.add_argument("--seed-base", type=int, default=20270301)
ap.add_argument("--out", default="data/m3_10_2/raw")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--task", default="IsaacContrib-Factory-PegInsert-Direct")
args = ap.parse_args()

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaaclab.app import AppLauncher  # noqa: E402

launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402,F401
import isaaclab_tasks  # noqa: E402,F401
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)
env = gym.make(args.task, cfg=parse_env_cfg(args.task, device=args.device, num_envs=1))
raw = env.unwrapped
fixed_asset = raw.scene["fixed_asset"]
step_dt = float(getattr(raw, "step_dt", raw.physics_dt * raw.cfg.decimation))
TIP_LOCAL_Z = float(raw.cfg_task.fixed_asset_cfg.height) + float(
    raw.cfg_task.fixed_asset_cfg.base_height)
BASE_ORDER = [("x+", 0, +1), ("x-", 0, -1), ("y+", 1, +1), ("y-", 1, -1),
              ("rx+", 3, +1), ("rx-", 3, -1), ("ry+", 4, +1), ("ry-", 4, -1)]
PROBE_ORDERS = [BASE_ORDER,
                [BASE_ORDER[i] for i in (6, 7, 0, 1, 4, 5, 2, 3)],
                [BASE_ORDER[i] for i in (2, 3, 4, 5, 6, 7, 0, 1)]]


def log(*xs):
    print(*xs, flush=True)


def policy_obs_tensor(o):
    if isinstance(o, dict):
        o = o["policy"]
    return o if torch.is_tensor(o) else torch.as_tensor(o)


def proprio_of(o):
    jp = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
    jv = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
    x = o[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((jp, jv, x[3:7], x[7:10], x[10:13], x[13:19]), 0).astype(np.float32)


def priv_of(o):
    def vec(v):
        return v[0].detach().cpu().numpy().astype(np.float32)
    x = o[0].detach().cpu().numpy().astype(np.float32)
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


def hole_tilt_deg(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.degrees(np.stack([np.arcsin(np.clip(2 * (x * z + w * y), -1, 1)),
                                np.arcsin(np.clip(2 * (y * z - w * x), -1, 1))], axis=-1))


def contact_pattern(n_steps, order):
    lat, rot = args.lateral_amplitude, args.rotation_amplitude
    seq = []
    while len(seq) < n_steps:
        for name, axis, sgn in order:
            a = np.zeros(6, np.float32); a[2] = args.preload
            a[axis] = sgn * (rot if axis >= 3 else lat)
            seq.append((a, "contact_" + name))
            if len(seq) >= n_steps:
                break
    return seq


def band_of(tilt):
    w = (args.tilt_max - args.tilt_min) / args.bands
    return int(min(args.bands - 1, max(0, (tilt - args.tilt_min) // w)))


def run_episode(ep_idx, band, block, seed):
    rng = np.random.default_rng(seed)
    w = (args.tilt_max - args.tilt_min) / args.bands
    lo = args.tilt_min + band * w
    tilt = float(rng.uniform(lo, lo + w))          # uniform inside the assigned band
    order_idx = ep_idx % len(PROBE_ORDERS)
    obs = env.reset()[0]
    obs, pert = perturb(args.offset_mmm, tilt, rng)
    op = policy_obs_tensor(obs)
    rows = {k: [] for k in ("step", "phase", "action", "proprio", "obs_policy", "privileged",
                            "wall_ts", "abort")}
    abort_reason, contact_started, contact_start_idx = None, False, None
    contact_disp, dz_hist, n_descend, t = 0.0, [], 0, 0
    down = np.zeros(6, np.float32); down[2] = args.descend_action
    pat = contact_pattern(args.contact_steps, PROBE_ORDERS[order_idx])
    while t < args.max_total_steps:
        if t < args.settle_steps:
            a, label = np.zeros(6, np.float32), "settle"
        elif not contact_started:
            ref = float(np.median(dz_hist[:5])) if len(dz_hist) >= 5 else None
            recent = float(np.mean(dz_hist[-2:])) if len(dz_hist) >= 2 else None
            if ((n_descend >= args.descend_min_steps and ref is not None and recent is not None
                 and ref > 1e-6 and recent < args.trigger_rate_frac * ref)
                    or n_descend >= args.descend_max_steps):
                contact_started, contact_start_idx = True, t
                continue
            a, label = down.copy(), "descend"
        else:
            k = t - contact_start_idx
            if k >= len(pat):
                break
            a, label = pat[k]
        act = torch.as_tensor(a, dtype=torch.float32, device=args.device).reshape(1, 6)
        prop = proprio_of(op); priv = priv_of(op)
        rows["step"].append(t); rows["phase"].append(label)
        rows["action"].append(a.astype(np.float32)); rows["proprio"].append(prop)
        rows["obs_policy"].append(op[0].detach().cpu().numpy().astype(np.float32))
        rows["privileged"].append(priv); rows["wall_ts"].append(float(time.perf_counter()))
        rows["abort"].append(0.0)
        if not (np.isfinite(prop).all() and np.isfinite(priv).all()):
            abort_reason = "non_finite_observation"; break
        obs, rew, term, trunc, info = env.step(act)
        op = policy_obs_tensor(obs)
        fp = priv_of(op)[14:17]
        step_disp = float(np.linalg.norm(fp - priv[14:17]))
        if label == "descend":
            dz_hist.append(abs(step_disp)); n_descend += 1
        if label.startswith("contact"):
            contact_disp += step_disp
        if step_disp * 1000.0 > args.abort_step_mm:
            abort_reason = "single_step_displacement_gt_bound"
        elif contact_disp * 1000.0 > args.abort_contact_total_mm:
            abort_reason = "contact_displacement_gt_bound"
        if abort_reason:
            rows["abort"][-1] = 1.0; break
        if bool(torch.as_tensor(term).reshape(-1)[0].item()) or bool(
                torch.as_tensor(trunc).reshape(-1)[0].item()):
            break
        t += 1
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    theta = hole_tilt_deg(arrays["privileged"][0, 3:7]) if len(arrays["step"]) else np.zeros(2)
    meta = {"episode_index": int(ep_idx), "seed": int(seed), "band": int(band),
            "band_lo_deg": float(lo), "band_hi_deg": float(lo + w),
            "tilt_requested_deg": tilt, "tilt_measured_deg": float(np.linalg.norm(theta)),
            "theta_alpha_deg": [float(x) for x in theta],
            "offset_mm_requested": args.offset_mmm, "perturbation": pert,
            "probe_order_index": int(order_idx), "block": block,
            "steps": int(len(arrays["step"])), "step_dt": step_dt,
            "descend_steps": int(n_descend), "contact_started": bool(contact_started),
            "contact_displacement_mm": float(contact_disp * 1000.0),
            "abort_reason": abort_reason, "privileged_used_as_input": False,
            "created_unix": time.time()}
    return arrays, meta


def plan_episodes(n):
    """(episode_index, band, block) for the requested number of episodes; bands round-robin."""
    out = []
    for i in range(n):
        block = "A" if (i // (args.bands * args.per_band_per_block)) % 2 == 0 else "B"
        band = i % args.bands
        out.append((i, band, block))
    return out


def main():
    out_root = ROOT / args.out
    plan = plan_episodes(args.episodes)
    manifest = {"stage": args.stage, "episodes_planned": args.episodes, "bands": args.bands,
                "config": {k: getattr(args, k) for k in
                           ("tilt_min", "tilt_max", "per_band_per_block", "offset_mmm",
                            "settle_steps", "descend_action", "contact_steps", "preload",
                            "lateral_amplitude", "rotation_amplitude", "trigger_rate_frac",
                            "abort_step_mm", "abort_contact_total_mm", "max_total_steps",
                            "seed_base", "task")},
                "episodes": [], "aborts": []}
    t0 = time.time()
    for (ep, band, block) in plan:
        seed = args.seed_base + 1000 * ep + 7 * band
        d = out_root / args.stage / ("ep_%03d" % ep)
        d.mkdir(parents=True, exist_ok=True)
        arrays, meta = run_episode(ep, band, block, seed)
        np.savez_compressed(d / "arrays.npz", **arrays)
        (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        manifest["episodes"].append({k: meta[k] for k in
                                     ("episode_index", "band", "block", "tilt_measured_deg",
                                      "probe_order_index", "steps", "abort_reason")})
        if meta["abort_reason"]:
            manifest["aborts"].append({"ep": ep, "reason": meta["abort_reason"]})
        log("EP %03d band=%2d block=%s tilt=%.2f order=%d steps=%3d abort=%s"
            % (ep, band, block, meta["tilt_measured_deg"], meta["probe_order_index"],
               meta["steps"], meta["abort_reason"]))
    manifest["wall_time_s"] = round(time.time() - t0, 1)
    manifest["n_episodes"] = len(manifest["episodes"])
    manifest["abort_fraction"] = len(manifest["aborts"]) / max(1, manifest["n_episodes"])
    manifest["safety_gate_passed"] = bool(manifest["abort_fraction"] <= 0.20)
    counts = {}
    for e in manifest["episodes"]:
        counts["%s_b%02d" % (e["block"], e["band"])] = counts.get("%s_b%02d" % (e["block"],
                                                                              e["band"]), 0) + 1
    manifest["band_block_counts"] = counts
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / ("manifest_%s.json" % args.stage)).write_text(json.dumps(manifest, indent=1),
                                                             encoding="utf-8")
    log("DONE %d eps in %.1f s aborts=%d safety=%s" % (manifest["n_episodes"],
                                                       manifest["wall_time_s"],
                                                       len(manifest["aborts"]),
                                                       manifest["safety_gate_passed"]))
    env.close()
    app.close()


if __name__ == "__main__":
    main()
