#!/usr/bin/env python3
"""M3.8.0 active probe - collector (Isaac Lab, single instance, serial).

Runs the pre-registered active-probe protocol:

  settle  : 3 zero-action steps
  free    : the 18-step six-axis probe, then a fixed scripted descent
  shallow : a fixed scripted descent, then the 9-step translation-only probe, then the descent
  passive : the fixed scripted descent only (no probe)

DEVIATION FROM THE PRE-REGISTRATION (documented, design element not changed elsewhere)
  the passive reference uses the same fixed scripted descent instead of the PPO policy, because
  (a) the PPO policy's own actions depend on the privileged hole pose - exactly the action-leakage
  channel Task 3.2 measured (action-only tilt R^2 = 0.157) - and (b) with a scripted descent every
  arm issues IDENTICAL actions in every environment cell, so any cross-cell difference in the
  observed response is attributable to the environment. Cells, sample sizes, amplitudes, probe
  length, safety bounds and statistical thresholds are unchanged.

Every step records the deployable observation (proprio 30-D, executed action 6-D) and, separately,
simulator ground truth for offline evaluation only (hole/peg/fingertip poses, tilt label).

Usage
  python scripts/m3_8_0/active_probe/collect_active_probe.py --stage pilot --cells tilt0_off0,tilt5_off0 \
      --phases free,shallow,passive --episodes-per-cell 2 --descend-steps 10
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

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_generator as pg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="pilot")
ap.add_argument("--cells", default="tilt0_off0,tilt3_off0,tilt5_off0,tilt0_off3,tilt3_off3,tilt5_off3")
ap.add_argument("--phases", default="free,shallow,passive")
ap.add_argument("--episodes-per-cell", type=int, default=20)
ap.add_argument("--settle-steps", type=int, default=3)
ap.add_argument("--descend-steps", type=int, default=6,
                help="minimum descent steps before the stall trigger is allowed to fire")
ap.add_argument("--free-tail-descent", type=int, default=12,
                help="steps of descent after the free-flight probe (context only)")
ap.add_argument("--descend-action", type=float, default=-0.5)
ap.add_argument("--max-total-steps", type=int, default=70)
ap.add_argument("--max-descend-steps", type=int, default=40,
                help="hard cap on the adaptive descent before the contact probe is forced")
ap.add_argument("--trigger-rate-frac", type=float, default=0.4,
                help="contact probe starts when the last-2-step descent rate falls below this "
                     "fraction of the early descent rate (deployable FK signal only)")
ap.add_argument("--trigger-rel-z-mm", type=float, default=2.0,
                help="recorded only: the rel_z threshold the pre-registration worded but which is "
                     "unreachable for a scripted descent (the tool contacts at ~33 mm)")
ap.add_argument("--abort-step-mm", type=float, default=8.0)
ap.add_argument("--abort-probe-total-mm", type=float, default=40.0)
ap.add_argument("--seed-base", type=int, default=20261201)
ap.add_argument("--out", default="data/m3_8_0/active_probe/raw")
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
PHASES = ("free", "shallow", "passive")


def log(*xs):
    print(*xs, flush=True)


def policy_obs_tensor(obs):
    if isinstance(obs, dict):
        obs = obs["policy"]
    if not torch.is_tensor(obs):
        obs = torch.as_tensor(obs)
    return obs


def proprio_from_state(obs_policy):
    jp = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
    jv = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
    o = obs_policy[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((jp, jv, o[3:7], o[7:10], o[10:13], o[13:19]), 0).astype(np.float32)


def privileged_from_state(obs_policy):
    def vec(v):
        return v[0].detach().cpu().numpy().astype(np.float32)
    o = obs_policy[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((vec(raw.fixed_pos), vec(raw.fixed_quat), vec(raw.held_pos),
                           vec(raw.held_quat), vec(raw.fingertip_midpoint_pos),
                           vec(raw.fingertip_midpoint_quat), o[0:3]), 0).astype(np.float32)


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
    obs = raw._get_observations()
    return obs, {"offset_vec_m": offset.tolist(), "offset_norm_mm": float(np.linalg.norm(offset) * 1000),
                 "offset_direction_rad": ang, "tilt_axis": axis.tolist(),
                 "tilt_deg_actual": float(tilt_deg)}


def rotvec(q0, q1):
    q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    x0, y0, z0, w0 = q0[..., 0], q0[..., 1], q0[..., 2], q0[..., 3]
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    dq = np.stack([w1 * (-x0) + x1 * w0 + y1 * (-z0) - z1 * (-y0),
                   w1 * (-y0) - x1 * (-z0) + y1 * w0 + z1 * (-x0),
                   w1 * (-z0) + x1 * (-y0) - y1 * (-x0) + z1 * w0,
                   w1 * w0 - x1 * (-x0) - y1 * (-y0) - z1 * (-z0)], axis=-1)
    dq = dq / np.linalg.norm(dq, axis=-1, keepdims=True)
    dq = np.where(dq[..., 3:4] < 0, -dq, dq)
    n = np.linalg.norm(dq[..., :3], axis=-1)
    ang = 2.0 * np.arctan2(n, np.clip(dq[..., 3], -1.0, 1.0))
    s = np.where(n > 1e-9, ang / np.maximum(n, 1e-12), 0.0)
    return dq[..., :3] * s[..., None]


def hole_tilt_deg(hole_quat):
    q = hole_quat / np.linalg.norm(hole_quat, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.degrees(np.stack([np.arcsin(np.clip(2 * (x * z + w * y), -1, 1)),
                                np.arcsin(np.clip(2 * (y * z - w * x), -1, 1))], axis=-1))


def descent_script(n):
    down = np.zeros(6, np.float32)
    down[2] = args.descend_action
    return [(down.copy(), "descend") for _ in range(n)]


def make_head(phase):
    """the deterministic part of the script, before any adaptive (deployable) trigger.

    Adaptive descent rationale: the reset randomises the hand start pose by +-20 mm
    (factory_env_cfg hand_init_pos_noise = [0.02, 0.02, 0.01]), so a fixed step count cannot place
    the peg at the same height above the hole in every episode. The descent therefore runs until
    the DESCENT ITSELF stops producing motion - a deployable criterion (fingertip z progress from
    FK, no hole geometry, no tilt) - and only then does the contact probe start.
    """
    zero = np.zeros(6, np.float32)
    plan = [(zero.copy(), "settle") for _ in range(args.settle_steps)]
    if phase == "free":
        for a in pg.free_flight_probe():
            plan.append((a.copy(), "probe_free"))
        plan += descent_script(args.free_tail_descent)
    # shallow / passive: the descent steps are appended one at a time while waiting for the
    # deployable trigger, so the descent length adapts to the randomised start pose
    return plan


def run_episode(cell, phase, ep_idx, seed):
    tilt_deg, off_mm = CELLS[cell]
    rng = np.random.default_rng(seed)
    raw.sim.reset()
    obs = env.reset()[0]
    obs, pert = perturb_fixed_asset(off_mm, tilt_deg, rng)
    obs_policy = policy_obs_tensor(obs)
    plan = make_head(phase)
    rows = {k: [] for k in ("step", "phase", "action", "proprio", "obs_policy", "privileged",
                            "wall_ts", "abort")}
    abort_reason, n_done = None, 0
    p0 = None
    total_disp = 0.0          # whole-episode displacement (reporting only)
    probe_disp = 0.0          # displacement accumulated INSIDE the probe (the pre-registered bound)
    dz_hist = []             # |dz| of the fingertip per executed descend step
    n_descend = 0
    probe_inserted = False
    probe_start_idx = None
    contact_probe = list(pg.shallow_contact_probe())
    t = 0
    while t < args.max_total_steps:
        if phase in ("shallow", "passive") and not probe_inserted and t >= len(plan):
            plan += descent_script(1)
        if phase in ("shallow", "passive") and not probe_inserted:
            # TRIGGER, exactly as the pre-registration words it: "a deliberate slow descent to
            # 1-2 mm above the hole tip frame". The hole tip frame is simulator ground truth, so
            # this trigger is a COLLECTION-TIME fixture, never a deployable signal, never a model
            # input. Consequence (reported): the trigger timing is tilt-dependent by construction
            # because the tip frame itself moves when the hole is tilted.
            # The peg tip reaches the hole surface when the fingertip is about 33 mm above the hole
            # tip frame (measured in the pilot), so "1-2 mm above the tip frame" as worded in the
            # pre-registration is not reachable with a scripted descent: the tool physically
            # contacts the hole and the descent stalls there. The probe therefore starts at that
            # stall, detected from deployable signals only: the last-2-step descent rate falls
            # below a fraction of the early descent rate.
            ref = float(np.median(dz_hist[:5])) if len(dz_hist) >= 5 else None
            recent = float(np.mean(dz_hist[-2:])) if len(dz_hist) >= 2 else None
            slowed = (n_descend >= args.descend_steps and ref is not None and recent is not None
                      and ref > 1e-6 and recent < args.trigger_rate_frac * ref)
            forced = n_descend >= args.max_descend_steps
            if True:
                if slowed or forced:
                    probe_inserted = True
                    probe_start_idx = len(rows["privileged"])
                    n_fill = len(contact_probe)
                    if phase == "shallow":
                        plan += [(a.copy(), "probe_contact") for a in contact_probe]
                    else:
                        plan += descent_script(n_fill)
        if t >= len(plan):
            break
        a, label = plan[t]
        act = torch.as_tensor(a, dtype=torch.float32, device=args.device).reshape(1, 6)
        prop = proprio_from_state(obs_policy)
        priv = privileged_from_state(obs_policy)
        rows["step"].append(t)
        rows["phase"].append(label)
        rows["action"].append(a.astype(np.float32))
        rows["proprio"].append(prop)
        rows["obs_policy"].append(obs_policy[0].detach().cpu().numpy().astype(np.float32))
        rows["privileged"].append(priv)
        rows["wall_ts"].append(float(time.perf_counter()))
        rows["abort"].append(0.0)
        if not (np.isfinite(prop).all() and np.isfinite(priv).all()):
            abort_reason = "non_finite_observation"
            break
        obs, rew, term, trunc, info = env.step(act)
        obs_policy = policy_obs_tensor(obs)
        n_done += 1
        fp = privileged_from_state(obs_policy)[14:17]
        if p0 is None:
            p0 = priv[14:17].copy()
        step_disp = float(np.linalg.norm(fp - priv[14:17]))
        total_disp += step_disp
        if label.startswith("probe"):
            probe_disp += step_disp
        if label == "descend":
            dz_hist.append(abs(step_disp))
            n_descend += 1
        if step_disp * 1000.0 > args.abort_step_mm:
            abort_reason = "single_step_displacement_gt_bound"
        elif probe_disp * 1000.0 > args.abort_probe_total_mm:
            abort_reason = "probe_displacement_gt_bound"
        if abort_reason:
            rows["abort"][-1] = 1.0
            break
        if bool(torch.as_tensor(term).reshape(-1)[0].item()) or bool(
                torch.as_tensor(trunc).reshape(-1)[0].item()):
            break
        t += 1
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    priv = arrays["privileged"]
    meta = {
        "cell": cell, "tilt_deg_requested": tilt_deg, "offset_mm_requested": off_mm,
        "phase": phase, "episode_index": int(ep_idx), "seed": int(seed),
        "perturbation": pert, "steps": int(len(arrays["step"])),
        "step_dt": step_dt, "descend_steps": args.descend_steps,
        "descend_action": args.descend_action, "max_total_steps": args.max_total_steps,
        "descend_steps_before_probe": int(n_descend),
        "rel_z_at_probe_start_mm": (float(np.asarray(rows["privileged"])[probe_start_idx][21:24][2])
                                    * 1000.0 if probe_start_idx is not None else None),
        "settle_steps": args.settle_steps,
        "abort_reason": abort_reason,
        "probe_displacement_mm": probe_disp * 1000.0,
        "total_displacement_mm": total_disp * 1000.0,
        "probe_started_after_stall": bool(probe_inserted),
        "theta_true_alpha_deg": [float(x) for x in hole_tilt_deg(priv[0, 3:7])],
        "theta_true_magnitude_deg": float(np.linalg.norm(hole_tilt_deg(priv[0, 3:7]))),
        "privileged_used_as_input": False,
        "probe_axes": ("all_six" if phase == "free" else
                       ("translation_only" if phase == "shallow" else "none")),
        "created_unix": time.time(),
    }
    return arrays, meta


def main():
    out_root = ROOT / args.out
    cells = [c for c in args.cells.split(",") if c]
    phases = [p for p in args.phases.split(",") if p]
    manifest = {"stage": args.stage, "cells": cells, "phases": phases,
                "episodes_per_cell": args.episodes_per_cell, "config": {
                    "settle_steps": args.settle_steps, "descend_steps": args.descend_steps,
                    "descend_action": args.descend_action,
                    "max_total_steps": args.max_total_steps,
                    "max_descend_steps": args.max_descend_steps,
                    "trigger_rel_z_mm": args.trigger_rel_z_mm,
                    "free_tail_descent": args.free_tail_descent,
                    "abort_step_mm": args.abort_step_mm,
                    "abort_probe_total_mm": args.abort_probe_total_mm,
                    "seed_base": args.seed_base, "task": args.task},
                "episodes": [], "aborts": []}
    t_start = time.time()
    for cell in cells:
        for phase in phases:
            for ep in range(args.episodes_per_cell):
                # deterministic per-(cell, phase, ep) seed: never use python hash(), it is salted
                seed = (args.seed_base + 1000 * ep + 17 * (zlib.crc32(cell.encode()) % 97)
                        + 3 * phases.index(phase))
                d = out_root / args.stage / phase / cell / ("ep_%03d" % ep)
                d.mkdir(parents=True, exist_ok=True)
                arrays, meta = run_episode(cell, phase, ep, seed)
                np.savez_compressed(d / "arrays.npz", **arrays)
                (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
                manifest["episodes"].append({"cell": cell, "phase": phase, "ep": ep,
                                             "seed": seed, "steps": meta["steps"],
                                             "abort_reason": meta["abort_reason"],
                                             "theta_magnitude_deg": meta["theta_true_magnitude_deg"]})
                if meta["abort_reason"]:
                    manifest["aborts"].append({"cell": cell, "phase": phase, "ep": ep,
                                               "reason": meta["abort_reason"]})
                log("EP %-12s %-8s ep%03d steps=%3d abort=%s tilt=%.2f"
                    % (cell, phase, ep, meta["steps"], meta["abort_reason"],
                       meta["theta_true_magnitude_deg"]))
    manifest["wall_time_s"] = round(time.time() - t_start, 2)
    manifest["n_episodes"] = len(manifest["episodes"])
    manifest["abort_fraction"] = (len(manifest["aborts"]) / max(1, manifest["n_episodes"]))
    manifest["safety_gate_passed"] = bool(manifest["abort_fraction"] <= args.max_abort_fraction)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / ("manifest_%s.json" % args.stage)).write_text(
        json.dumps(manifest, indent=1), encoding="utf-8")
    log("DONE %d episodes in %.1f s, aborts=%d, safety_gate=%s"
        % (manifest["n_episodes"], manifest["wall_time_s"], len(manifest["aborts"]),
           manifest["safety_gate_passed"]))
    (out_root / ("DONE_%s" % args.stage)).write_text("ok\n")
    env.close()
    app.close()


if __name__ == "__main__":
    main()
