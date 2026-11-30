#!/usr/bin/env python3
"""M3.9.0 - Task 5: continuous ONLINE prediction test in Isaac Lab (one instance, serial).

The world model is trained BEFORE the run (on the formal sustained-contact data, CPU only) and then
frozen. During the run the robot executes the same fixed sustained-contact protocol and, at every
contact step, the frozen model predicts the future response under three candidate environment
hypotheses (tilt 0 / 3 / 5 degrees). The realised response is measured from the arm's forward
kinematics and the prediction error is recorded for every candidate.

Nothing is updated online in this stage: no policy change, no teacher takeover, no belief update.
The purpose is to verify that the prediction distribution is continuous, causal and informative
enough to be handed to a future belief updater.

Usage
  python scripts/m3_9_0/online_prediction_test.py --episodes-per-cell 3 --horizon 4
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
sys.path.insert(0, str(ROOT / "models" / "m3_8_0" / "world_model"))
DATA = ROOT / "data" / "m3_9_0"

ap = argparse.ArgumentParser()
ap.add_argument("--episodes-per-cell", type=int, default=3)
ap.add_argument("--cells", default="tilt0_off3,tilt3_off3,tilt5_off3")
ap.add_argument("--horizon", type=int, default=4)
ap.add_argument("--stage", default="online")
ap.add_argument("--seed-base", type=int, default=20270115)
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
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--task", default="IsaacContrib-Factory-PegInsert-Direct")
ap.add_argument("--out", default="data/m3_9_0/online")
args = ap.parse_args()

CANDIDATE_TILT_DEG = (0.0, 3.0, 5.0)
STATE, ACTION, THETA = slice(0, 30), slice(30, 36), slice(36, 38)

# ------------------------------------------------------------------ train the frozen model first
from ensemble import TrainConfig, train_ensemble  # noqa: E402


def train_frozen_model():
    p = DATA / ("dataset_H%d.npz" % args.horizon)
    z = np.load(p)
    X, Y, ep = z["X"], z["Y"], z["ep"]
    ym, ys = Y.mean(0), Y.std(0) + 1e-8
    xm, xs = X.mean(0), X.std(0) + 1e-8
    ens = train_ensemble((X - xm) / xs, (Y - ym) / ys, ep, (X - xm) / xs, (Y - ym) / ys,
                         TrainConfig(epochs=200, n_members=5, seed=0), log=lambda *a: None)
    return ens, xm, xs, ym, ys


ENS = XM = XS = YM = YS = None


def predict_candidates(prop, act, theta_true):
    """predict the H-step response under every candidate hypothesis; returns mu, var per candidate."""
    out = []
    for cand in CANDIDATE_TILT_DEG:
        x = np.concatenate([prop, act, [cand, 0.0]])[None, :]
        p = ENS.predict((x - XM) / XS)
        out.append((p["mu"][0] * YS + YM, p["var_total"][0] * (YS ** 2)))
    return out


def main():
    global ENS, XM, XS, YM, YS
    t0 = time.time()
    ENS, XM, XS, YM, YS = train_frozen_model()
    print("MODEL frozen in %.1f s (horizon H=%d)" % (time.time() - t0, args.horizon), flush=True)

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": True, "enable_cameras": False})
    app = launcher.app
    import gymnasium as gym
    import torch
    import isaaclab.sim as sim_utils  # noqa: F401
    import isaaclab_tasks  # noqa: F401
    from isaaclab.utils import math as math_utils
    from isaaclab_tasks.utils import parse_env_cfg

    QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)
    env = gym.make(args.task, cfg=parse_env_cfg(args.task, device=args.device, num_envs=1))
    raw = env.unwrapped
    fixed_asset = raw.scene["fixed_asset"]
    TIP_LOCAL_Z = float(raw.cfg_task.fixed_asset_cfg.height) + float(
        raw.cfg_task.fixed_asset_cfg.base_height)
    CELLS = {"tilt%d_off%d" % (t, o): (float(t), float(o)) for t in (0, 3, 5) for o in (0, 3)}

    def obs_t(o):
        return o["policy"] if isinstance(o, dict) else (o if torch.is_tensor(o) else torch.as_tensor(o))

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
        return raw._get_observations(), {"offset_vec_m": off.tolist(), "tilt_deg": float(tilt_deg)}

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
        return dq[..., :3] * np.where(n > 1e-9, ang / np.maximum(n, 1e-12), 0.0)[..., None]

    def pattern(n_steps):
        lat, rot = args.lateral_amplitude, args.rotation_amplitude
        base = [("x+", {0: +lat}), ("x-", {0: -lat}), ("y+", {1: +lat}), ("y-", {1: -lat}),
                ("rx+", {3: +rot}), ("rx-", {3: -rot}), ("ry+", {4: +rot}), ("ry-", {4: -rot})]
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

    out_root = ROOT / args.out
    summary = {"stage": args.stage, "horizon": args.horizon,
               "candidates_tilt_deg": list(CANDIDATE_TILT_DEG),
               "model_trained_on": "data/m3_9_0/dataset_H%d.npz (all formal episodes)" % args.horizon,
               "episodes": [], "note": "no online update of any kind: model frozen, policy frozen"}
    t_start = time.time()
    for cell in [c for c in args.cells.split(",") if c]:
        tilt_deg, off_mm = CELLS[cell]
        for ep in range(args.episodes_per_cell):
            seed = args.seed_base + 1000 * ep + 17 * (zlib.crc32(cell.encode()) % 97)
            rng = np.random.default_rng(seed)
            obs = env.reset()[0]
            obs, pert = perturb(off_mm, tilt_deg, rng)
            op = obs_t(obs)
            rec = {k: [] for k in ("t", "phase", "action", "prop", "mu_per_candidate",
                                   "var_per_candidate", "theta_true", "ftp", "ftq")}
            dz_hist, n_descend, t = [], 0, 0
            down = np.zeros(6, np.float32); down[2] = args.descend_action
            pat = pattern(args.contact_steps)
            contact_started, contact_start_idx = False, None
            # history of (prop, act) inside the contact phase, needed for the H-step prediction
            hist = []
            while t < args.max_total_steps:
                if t < args.settle_steps:
                    a, label = np.zeros(6, np.float32), "settle"
                elif not contact_started:
                    ref = float(np.median(dz_hist[:5])) if len(dz_hist) >= 5 else None
                    rec2 = float(np.mean(dz_hist[-2:])) if len(dz_hist) >= 2 else None
                    if ((n_descend >= args.descend_min_steps and ref and rec2 is not None
                         and ref > 1e-6 and rec2 < args.trigger_rate_frac * ref)
                            or n_descend >= args.descend_max_steps):
                        contact_started = True
                        contact_start_idx = t
                        continue
                    a, label = down.copy(), "descend"
                else:
                    k = t - contact_start_idx
                    if k >= len(pat):
                        break
                    a, label = pat[k]
                prop = proprio_of(op)
                priv = priv_of(op)
                # ---- ONLINE prediction: for every contact step, predict the H-step response
                if label.startswith("contact") and len(hist) >= 0:
                    preds = predict_candidates(prop, a, None)
                    rec["t"].append(t)
                    rec["phase"].append(label)
                    rec["action"].append(a.astype(np.float32))
                    rec["prop"].append(prop)
                    rec["theta_true"].append(np.asarray(
                        [math.degrees(math.asin(np.clip(2 * (priv[3] * priv[5] + priv[6] * priv[4]),
                                                      -1, 1))),
                         math.degrees(math.asin(np.clip(2 * (priv[4] * priv[5] - priv[6] * priv[3]),
                                                      -1, 1)))], np.float32))
                    rec["mu_per_candidate"].append(np.stack([p[0] for p in preds]))
                    rec["var_per_candidate"].append(np.stack([p[1] for p in preds]))
                    rec["ftp"].append(priv[14:17].astype(np.float32))
                    rec["ftq"].append(priv[17:21].astype(np.float32))
                    hist.append((t, prop))
                act = torch.as_tensor(a, dtype=torch.float32, device=args.device).reshape(1, 6)
                obs, rew, term, trunc, info = env.step(act)
                op = obs_t(obs)
                fp = priv_of(op)[14:17]
                step_disp = float(np.linalg.norm(fp - priv[14:17]))
                if label == "descend":
                    dz_hist.append(abs(step_disp)); n_descend += 1
                if bool(torch.as_tensor(term).reshape(-1)[0].item()) or bool(
                        torch.as_tensor(trunc).reshape(-1)[0].item()):
                    break
                t += 1
            # ---- after the episode: attach the realised H-step responses and the per-candidate errors
            n_c = len(rec["t"])
            H = args.horizon
            real, err_norm, nll_c = [], [], []
            if n_c > H:
                ftp = np.asarray(rec["ftp"], float)
                ftq = np.asarray(rec["ftq"], float)
                for i in range(n_c - H):
                    dp = (ftp[i + H] - ftp[i]) * 1000.0
                    dr = rotvec(ftq[i:i + 1], ftq[i + H:i + H + 1])[0] * 1000.0
                    y = np.concatenate([dp, dr])
                    real.append(y)
                    mu = np.asarray(rec["mu_per_candidate"][i])
                    var = np.asarray(rec["var_per_candidate"][i])
                    err_norm.append(np.linalg.norm(mu - y[None, :], axis=1))
                    nll_c.append(0.5 * (np.log(2 * math.pi * var)
                                        + (y[None, :] - mu) ** 2 / np.maximum(var, 1e-12)))
                rec["actual_response"] = real
                rec["err_norm_per_candidate"] = err_norm
                # keep the per-candidate structure: (n_predictions, 3)
                rec["nll_per_candidate"] = [n.mean(axis=1) for n in nll_c]
                rec["pred_step_index"] = list(range(len(real)))
            d = out_root / args.stage / cell / ("ep_%03d" % ep)
            d.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(d / "online.npz", **{k: np.asarray(v) for k, v in rec.items()})
            (d / "meta.json").write_text(json.dumps(
                {"cell": cell, "tilt_deg_requested": tilt_deg, "offset_mm_requested": off_mm,
                 "episode_index": ep, "seed": seed, "perturbation": pert,
                 "contact_steps_recorded": n_c, "horizon": args.horizon}, indent=1),
                encoding="utf-8")
            # per-episode online summary: does the true hypothesis get the best likelihood?
            theta_true = np.asarray(rec["theta_true"][0]) if n_c else np.zeros(2)
            mag_true = float(np.linalg.norm(theta_true))
            truth = int(np.argmin(np.abs(np.array(CANDIDATE_TILT_DEG) - mag_true)))
            ep_summary = {"cell": cell, "ep": ep, "seed": seed, "contact_steps": n_c,
                          "n_predictions": int(len(nll_c)), "tilt_true_magnitude_deg": mag_true,
                          "true_candidate_index": truth}
            if nll_c:
                mean_nll = np.asarray(rec["nll_per_candidate"], float).mean(0)
                ep_summary["mean_nll_per_candidate"] = mean_nll.tolist()
                ep_summary["rank_of_true_candidate"] = int(
                    np.where(np.argsort(mean_nll) == truth)[0][0]) + 1
                ep_summary["mean_err_norm_per_candidate"] = np.asarray(err_norm).mean(0).tolist()
            summary["episodes"].append(ep_summary)
            print("ONLINE %-12s ep%03d contact_steps=%d" % (cell, ep, n_c), flush=True)
    summary["wall_time_s"] = round(time.time() - t_start, 1)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("DONE", len(summary["episodes"]), "episodes in", summary["wall_time_s"], "s")
    env.close()
    app.close()


if __name__ == "__main__":
    main()
