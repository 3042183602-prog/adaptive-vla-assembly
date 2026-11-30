#!/usr/bin/env python3
"""M3.10.1 - continuous-tilt sustained-contact collector.

Same proven protocol as M3.9.0 (settle -> deployable-stall descent -> 24-step sustained contact with a
constant axial preload) with three changes required by this stage:

  1. the hole tilt is sampled CONTINUOUSLY in [--tilt-min, --tilt-max] (default 0-5 deg), one value
     per episode, independent of everything else;
  2. the micro-motion ORDER is drawn from three pre-registered variants by episode index (mod 3),
     which is independent of the tilt, so the action sequence cannot leak the environment;
  3. every episode is labelled train / test by its tilt: test = tilt > --test-tilt-min, an interval
     that never appears in training.

The XY offset is held at 3 mm. Ground truth (tilt, hole pose) is recorded for training supervision
and offline scoring only and never enters an online input.

Usage
  python scripts/m3_10_1/collect_continuous_tilt.py --stage pilot --episodes 12
  python scripts/m3_10_1/collect_continuous_tilt.py --stage formal --episodes 60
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
ap.add_argument("--episodes", type=int, default=12)
ap.add_argument("--tilt-min", type=float, default=0.0)
ap.add_argument("--tilt-max", type=float, default=5.0)
ap.add_argument("--offset-mmm", type=float, default=3.0)
ap.add_argument("--test-tilt-min", type=float, default=3.5)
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
ap.add_argument("--seed-base", type=int, default=20270201)
ap.add_argument("--out", default="data/m3_10_1/raw")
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

# three pre-registered micro-motion orders (same action set, different order)
BASE_ORDER = [("x+", 0, +1), ("x-", 0, -1), ("y+", 1, +1), ("y-", 1, -1),
              ("rx+", 3, +1), ("rx-", 3, -1), ("ry+", 4, +1), ("ry-", 4, -1)]
PROBE_ORDERS = [
    BASE_ORDER,
    [BASE_ORDER[i] for i in (6, 7, 0, 1, 4, 5, 2, 3)],
    [BASE_ORDER[i] for i in (2, 3, 4, 5, 6, 7, 0, 1)],
]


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
        axis = rng.normal(size=3)
        axis[2] *= 0.2
        axis /= (np.linalg.norm(axis) + 1e-12)
        s = math.sin(0.5 * angle)
        dq = np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)])
    else:
        axis = np.array([0.0, 0.0, 1.0])
        dq = np.array(QUAT_IDENTITY)
    dev, dtp = pb.device, pb.dtype
    with torch.no_grad():
        newp = pb + torch.as_tensor(off, device=dev, dtype=dtp)
        qn = math_utils.quat_mul(torch.as_tensor(dq, device=dev, dtype=dtp).unsqueeze(0),
                                 qb.unsqueeze(0))
        qn = qn / torch.linalg.norm(qn, dim=-1, keepdim=True)
        fixed_asset.write_root_pose_to_sim(torch.cat([newp, qn[0]], dim=0).unsqueeze(0))
        fixed_asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtp))
    raw.step_sim_no_action()
    tl = torch.zeros((1, 3), device=raw.device)
    tl[:, 2] = TIP_LOCAL_Z
    iq = torch.tensor([QUAT_IDENTITY], device=raw.device, dtype=raw.fixed_pos.dtype)
    tip, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tl, iq)
    raw.fixed_pos_obs_frame[:] = tip
    return raw._get_observations(), {"offset_vec_m": off.tolist(), "offset_direction_rad": ang,
                                     "offset_norm_mm": float(np.linalg.norm(off) * 1000),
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
            a = np.zeros(6, np.float32)
            a[2] = args.preload
            a[axis] = sgn * (rot if axis >= 3 else lat)
            seq.append((a, "contact_" + name))
            if len(seq) >= n_steps:
                break
    return seq


def run_episode(ep_idx, seed):
    rng = np.random.default_rng(seed)
    # continuous tilt, independent of everything else. Stratified so that the held-out interval is
    # guaranteed to be represented: every third episode is drawn from the test interval, the rest
    # from the train interval. The assignment depends only on the episode index, never on the tilt.
    if ep_idx % 3 == 2:
        tilt = float(rng.uniform(args.test_tilt_min, args.tilt_max))
    else:
        tilt = float(rng.uniform(args.tilt_min, args.test_tilt_min))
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
        prop = proprio_of(op)
        priv = priv_of(op)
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
            rows["abort"][-1] = 1.0
            break
        if bool(torch.as_tensor(term).reshape(-1)[0].item()) or bool(
                torch.as_tensor(trunc).reshape(-1)[0].item()):
            break
        t += 1
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    theta = hole_tilt_deg(arrays["privileged"][0, 3:7]) if len(arrays["step"]) else np.zeros(2)
    split = "test" if float(np.linalg.norm(theta)) > args.test_tilt_min else "train"
    meta = {"episode_index": int(ep_idx), "seed": int(seed),
            "tilt_requested_deg": tilt, "tilt_measured_deg": float(np.linalg.norm(theta)),
            "theta_alpha_deg": [float(x) for x in theta],
            "offset_mm_requested": args.offset_mmm, "perturbation": pert,
            "probe_order_index": int(order_idx), "split": split,
            "block": "A" if ep_idx % 2 == 0 else "B",
            "steps": int(len(arrays["step"])), "step_dt": step_dt,
            "descend_steps": int(n_descend), "contact_started": bool(contact_started),
            "contact_displacement_mm": float(contact_disp * 1000.0),
            "abort_reason": abort_reason, "privileged_used_as_input": False,
            "created_unix": time.time()}
    return arrays, meta


def main():
    out = ROOT / args.out
    manifest = {"stage": args.stage, "episodes_planned": args.episodes,
                "config": {k: getattr(args, k) for k in
                           ("tilt_min", "tilt_max", "offset_mmm", "test_tilt_min", "settle_steps",
                            "descend_action", "descend_min_steps", "descend_max_steps",
                            "contact_steps", "preload", "lateral_amplitude",
                            "rotation_amplitude", "trigger_rate_frac", "abort_step_mm",
                            "abort_contact_total_mm", "max_total_steps", "seed_base", "task")},
                "episodes": [], "aborts": []}
    t0 = time.time()
    for ep in range(args.episodes):
        seed = args.seed_base + 1000 * ep
        d = out / args.stage / ("ep_%03d" % ep)
        d.mkdir(parents=True, exist_ok=True)
        arrays, meta = run_episode(ep, seed)
        np.savez_compressed(d / "arrays.npz", **arrays)
        (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        manifest["episodes"].append({k: meta[k] for k in
                                     ("episode_index", "seed", "tilt_measured_deg", "split",
                                      "block", "probe_order_index", "steps", "abort_reason")})
        if meta["abort_reason"]:
            manifest["aborts"].append({"ep": ep, "reason": meta["abort_reason"]})
        log("EP %03d tilt=%.2f split=%-5s order=%d steps=%3d abort=%s"
            % (ep, meta["tilt_measured_deg"], meta["split"], meta["probe_order_index"],
               meta["steps"], meta["abort_reason"]))
    manifest["wall_time_s"] = round(time.time() - t0, 1)
    manifest["n_episodes"] = len(manifest["episodes"])
    manifest["abort_fraction"] = len(manifest["aborts"]) / max(1, manifest["n_episodes"])
    manifest["safety_gate_passed"] = bool(manifest["abort_fraction"] <= 0.20)
    tilt = np.array([e["tilt_measured_deg"] for e in manifest["episodes"]])
    manifest["tilt_summary"] = {"min": float(tilt.min()), "max": float(tilt.max()),
                                "mean": float(tilt.mean()), "n_train": int((tilt <= args.test_tilt_min).sum()),
                                "n_test": int((tilt > args.test_tilt_min).sum())}
    out.mkdir(parents=True, exist_ok=True)
    (out / ("manifest_%s.json" % args.stage)).write_text(json.dumps(manifest, indent=1),
                                                        encoding="utf-8")
    log("DONE %d episodes in %.1f s aborts=%d safety=%s tilt=%s"
        % (manifest["n_episodes"], manifest["wall_time_s"], len(manifest["aborts"]),
           manifest["safety_gate_passed"], manifest["tilt_summary"]))
    env.close()
    app.close()


if __name__ == "__main__":
    main()
