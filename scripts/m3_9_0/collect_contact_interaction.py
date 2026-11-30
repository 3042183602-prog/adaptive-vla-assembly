#!/usr/bin/env python3
"""M3.9.0 - collector for SUSTAINED CONTACT interaction episodes (Isaac Lab, one instance, serial).

Protocol (pre-registered in configs/m3_9_0/preregistration.yaml, committed before collection):

  settle            3 zero-action steps
  descent           a = (0, 0, -0.5, 0, 0, 0) until the DESCENT STALLS (deployable criterion:
                    last-2-step descent rate < 40% of the early rate), hard cap 40 steps
  sustained_contact 24 steps with a CONSTANT axial preload a_z = -0.2 and a fixed lateral /
                    rotation micro-motion pattern, one axis at a time:
                    x+0.3, x-0.3, y+0.3, y-0.3, rx+0.2, rx-0.2, ry+0.2, ry-0.2  (x3)

The sustained-contact action sequence is a pure function of constants: no RNG, no observation, no
prediction error, and it is IDENTICAL in every environment cell. The axial preload never increases.

Recorded per step: 30-D proprio, 6-D executed action, 19-D official policy observation, 24-D
simulator ground truth (OFFLINE ONLY: hole/peg/fingertip poses), phase label, safety flags.

Usage
  python scripts/m3_9_0/collect_contact_interaction.py --stage pilot --cells tilt0_off3 --episodes-per-cell 2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="pilot")
ap.add_argument("--cells", default="tilt0_off3,tilt3_off3,tilt5_off3")
ap.add_argument("--episodes-per-cell", type=int, default=20)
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
ap.add_argument("--seed-base", type=int, default=20261210)
ap.add_argument("--out", default="data/m3_9_0/raw")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--task", default="IsaacContrib-Factory-PegInsert-Direct")
ap.add_argument("--max-abort-fraction", type=float, default=0.20)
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
env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
env = gym.make(args.task, cfg=env_cfg)
raw = env.unwrapped
fixed_asset = raw.scene["fixed_asset"]
step_dt = float(getattr(raw, "step_dt", raw.physics_dt * raw.cfg.decimation))
TIP_LOCAL_Z = float(raw.cfg_task.fixed_asset_cfg.height) + float(raw.cfg_task.fixed_asset_cfg.base_height)
CELLS = {"tilt%d_off%d" % (t, o): (float(t), float(o)) for t in (0, 3, 5) for o in (0, 3)}


def log(*xs):
    print(*xs, flush=True)


def policy_obs_tensor(obs):
    if isinstance(obs, dict):
        obs = obs["policy"]
    if not torch.is_tensor(obs):
        obs = torch.as_tensor(obs)
    return obs


def proprio_from_state(o):
    jp = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
    jv = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
    x = o[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((jp, jv, x[3:7], x[7:10], x[10:13], x[13:19]), 0).astype(np.float32)


def privileged_from_state(o):
    def vec(v):
        return v[0].detach().cpu().numpy().astype(np.float32)
    x = o[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((vec(raw.fixed_pos), vec(raw.fixed_quat), vec(raw.held_pos),
                           vec(raw.held_quat), vec(raw.fingertip_midpoint_pos),
                           vec(raw.fingertip_midpoint_quat), x[0:3]), 0).astype(np.float32)


def perturb_fixed_asset(xy_mm, tilt_deg, rng):
    pos_before = fixed_asset.data.root_pos_w[0].detach().clone()
    quat_before = fixed_asset.data.root_quat_w[0].detach().clone()
    radius = float(xy_mm) / 1000.0
    if radius > 0:
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        offset = np.array([radius * math.cos(ang), radius * math.sin(ang), 0.0])
    else:
        ang, offset = 0.0, np.zeros(3)
    angle = math.radians(float(tilt_deg))
    if angle > 0:
        axis = rng.normal(size=3)
        axis[2] *= 0.2
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        s = math.sin(0.5 * angle)
        dquat = np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)])
    else:
        axis = np.array([0.0, 0.0, 1.0])
        dquat = np.array(QUAT_IDENTITY)
    dev, dtype = pos_before.device, pos_before.dtype
    with torch.no_grad():
        new_pos = pos_before + torch.as_tensor(offset, device=dev, dtype=dtype)
        q_new = math_utils.quat_mul(torch.as_tensor(dquat, device=dev, dtype=dtype).unsqueeze(0),
                                    quat_before.unsqueeze(0))
        q_new = q_new / torch.linalg.norm(q_new, dim=-1, keepdim=True)
        fixed_asset.write_root_pose_to_sim(torch.cat([new_pos, q_new[0]], dim=0).unsqueeze(0))
        fixed_asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtype))
    raw.step_sim_no_action()
    tip_local = torch.zeros((1, 3), device=raw.device)
    tip_local[:, 2] = TIP_LOCAL_Z
    identity_q = torch.tensor([QUAT_IDENTITY], device=raw.device, dtype=raw.fixed_pos.dtype)
    tip_pos, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tip_local,
                                                    identity_q)
    raw.fixed_pos_obs_frame[:] = tip_pos
    return raw._get_observations(), {
        "offset_vec_m": offset.tolist(), "offset_direction_rad": ang,
        "offset_norm_mm": float(np.linalg.norm(offset) * 1000),
        "tilt_axis": axis.tolist(), "tilt_deg_actual": float(tilt_deg)}


def hole_tilt_deg(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.degrees(np.stack([np.arcsin(np.clip(2 * (x * z + w * y), -1, 1)),
                                np.arcsin(np.clip(2 * (y * z - w * x), -1, 1))], axis=-1))


def contact_pattern(n_steps):
    """fixed, symmetric, tilt-independent micro-motion with a constant axial preload."""
    lat, rot = args.lateral_amplitude, args.rotation_amplitude
    base = [
        ("x+", {0: +lat}), ("x-", {0: -lat}),
        ("y+", {1: +lat}), ("y-", {1: -lat}),
        ("rx+", {3: +rot}), ("rx-", {3: -rot}),
        ("ry+", {4: +rot}), ("ry-", {4: -rot}),
    ]
    seq = []
    while len(seq) < n_steps:
        for name, comps in base:
            a = np.zeros(6, np.float32)
            a[2] = args.preload
            for k, v in comps.items():
                a[k] = v
            seq.append((a, "contact_" + name))
            if len(seq) >= n_steps:
                break
    return seq


def run_episode(cell, ep_idx, seed):
    tilt_deg, off_mm = CELLS[cell]
    rng = np.random.default_rng(seed)
    obs = env.reset()[0]
    obs, pert = perturb_fixed_asset(off_mm, tilt_deg, rng)
    obs_policy = policy_obs_tensor(obs)
    rows = {k: [] for k in ("step", "phase", "action", "proprio", "obs_policy", "privileged",
                            "wall_ts", "abort")}
    abort_reason = None
    contact_started = False
    contact_start_idx = None
    contact_disp = 0.0
    dz_hist, n_descend, t = [], 0, 0
    down = np.zeros(6, np.float32); down[2] = args.descend_action
    pat = contact_pattern(args.contact_steps)
    while t < args.max_total_steps:
        if t < args.settle_steps:
            a, label = np.zeros(6, np.float32), "settle"
        elif not contact_started:
            ref = float(np.median(dz_hist[:5])) if len(dz_hist) >= 5 else None
            recent = float(np.mean(dz_hist[-2:])) if len(dz_hist) >= 2 else None
            stalled = (n_descend >= args.descend_min_steps and ref is not None
                       and recent is not None and ref > 1e-6
                       and recent < args.trigger_rate_frac * ref)
            forced = n_descend >= args.descend_max_steps
            if stalled or forced:
                contact_started = True
                contact_start_idx = t
                continue
            a, label = down.copy(), "descend"
        else:
            k = t - contact_start_idx
            if k >= len(pat):
                break
            a, label = pat[k]
        act = torch.as_tensor(a, dtype=torch.float32, device=args.device).reshape(1, 6)
        prop = proprio_from_state(obs_policy)
        priv = privileged_from_state(obs_policy)
        rows["step"].append(t); rows["phase"].append(label)
        rows["action"].append(a.astype(np.float32)); rows["proprio"].append(prop)
        rows["obs_policy"].append(obs_policy[0].detach().cpu().numpy().astype(np.float32))
        rows["privileged"].append(priv); rows["wall_ts"].append(float(time.perf_counter()))
        rows["abort"].append(0.0)
        if not (np.isfinite(prop).all() and np.isfinite(priv).all()):
            abort_reason = "non_finite_observation"; break
        obs, rew, term, trunc, info = env.step(act)
        obs_policy = policy_obs_tensor(obs)
        fp = privileged_from_state(obs_policy)[14:17]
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
            rows["abort"][-1] = 1.0
            break
        if bool(torch.as_tensor(term).reshape(-1)[0].item()) or bool(
                torch.as_tensor(trunc).reshape(-1)[0].item()):
            break
        t += 1
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    priv_all = arrays["privileged"]
    theta = hole_tilt_deg(priv_all[0, 3:7]) if len(priv_all) else np.zeros(2)
    meta = {"cell": cell, "tilt_deg_requested": tilt_deg, "offset_mm_requested": off_mm,
            "episode_index": int(ep_idx), "seed": int(seed), "perturbation": pert,
            "steps": int(len(arrays["step"])), "step_dt": step_dt,
            "descend_steps": int(n_descend), "contact_steps": int(args.contact_steps),
            "preload": float(args.preload), "lateral_amplitude": float(args.lateral_amplitude),
            "rotation_amplitude": float(args.rotation_amplitude),
            "contact_started": bool(contact_started),
            "contact_start_step": (int(contact_start_idx) if contact_start_idx is not None else None),
            "contact_displacement_mm": float(contact_disp * 1000.0),
            "abort_reason": abort_reason,
            "theta_true_alpha_deg": [float(x) for x in theta],
            "theta_true_magnitude_deg": float(np.linalg.norm(theta)),
            "privileged_used_as_input": False,
            "created_unix": time.time()}
    return arrays, meta


def main():
    out_root = ROOT / args.out
    cells = [c for c in args.cells.split(",") if c]
    manifest = {"stage": args.stage, "cells": cells,
                "episodes_per_cell": args.episodes_per_cell,
                "config": {k: getattr(args, k) for k in
                           ("settle_steps", "descend_action", "descend_min_steps",
                            "descend_max_steps", "contact_steps", "preload",
                            "lateral_amplitude", "rotation_amplitude", "trigger_rate_frac",
                            "abort_step_mm", "abort_contact_total_mm", "max_total_steps",
                            "seed_base", "task")},
                "episodes": [], "aborts": []}
    t0 = time.time()
    for cell in cells:
        for ep in range(args.episodes_per_cell):
            seed = args.seed_base + 1000 * ep + 17 * (zlib.crc32(cell.encode()) % 97)
            d = out_root / args.stage / cell / ("ep_%03d" % ep)
            d.mkdir(parents=True, exist_ok=True)
            arrays, meta = run_episode(cell, ep, seed)
            np.savez_compressed(d / "arrays.npz", **arrays)
            (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            manifest["episodes"].append({"cell": cell, "ep": ep, "seed": seed,
                                         "steps": meta["steps"],
                                         "contact_started": meta["contact_started"],
                                         "contact_displacement_mm": meta["contact_displacement_mm"],
                                         "abort_reason": meta["abort_reason"],
                                         "theta_magnitude_deg": meta["theta_true_magnitude_deg"]})
            if meta["abort_reason"]:
                manifest["aborts"].append({"cell": cell, "ep": ep,
                                           "reason": meta["abort_reason"]})
            log("EP %-12s ep%03d steps=%3d descend=%2d contact=%s disp=%.1fmm abort=%s"
                % (cell, ep, meta["steps"], meta["descend_steps"], meta["contact_started"],
                   meta["contact_displacement_mm"], meta["abort_reason"]))
    manifest["wall_time_s"] = round(time.time() - t0, 2)
    manifest["n_episodes"] = len(manifest["episodes"])
    manifest["abort_fraction"] = len(manifest["aborts"]) / max(1, manifest["n_episodes"])
    manifest["safety_gate_passed"] = bool(manifest["abort_fraction"] <= args.max_abort_fraction)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / ("manifest_%s.json" % args.stage)).write_text(json.dumps(manifest, indent=1),
                                                             encoding="utf-8")
    log("DONE %d episodes in %.1f s aborts=%d safety_gate=%s"
        % (manifest["n_episodes"], manifest["wall_time_s"], len(manifest["aborts"]),
           manifest["safety_gate_passed"]))
    env.close()
    app.close()


if __name__ == "__main__":
    main()
