#!/usr/bin/env python3
"""M3.2.4 evaluate one checkpoint: one-step + multi-step, per episode, with CIs.

Statistical unit
    One *episode* is one independent sample. All per-episode metrics are computed by
    aggregating that episode's transitions, then we report mean / std / 95% CI over
    the episodes of the split (never over raw correlated frames).

Usage
    python3 scripts/evaluate_innovation.py --ckpt models/innovation/m3_2_4/armC_seed0/ckpt.pt \
        --split test --horizons 1,2,3,5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from innovation_predictor import PredictorConfig, build_predictor, zero_delta_predictor  # noqa: E402
from transition_dataset import PHYS_DIM, TransitionDataset  # noqa: E402

BLOCKS = {"d_joint_pos": slice(0, 7), "d_joint_vel": slice(7, 14),
          "d_rotvec": slice(14, 17), "d_ee_linvel": slice(17, 20), "d_ee_angvel": slice(20, 23)}
EE = slice(14, 23)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--split", default="test", choices=["train", "val", "test"])
ap.add_argument("--horizons", default="1,2,3,5")
ap.add_argument("--horizon-stride", type=int, default=10)
ap.add_argument("--data-root", default=str(ROOT / "data" / "m3_2_3_perturb"))
ap.add_argument("--feat-root", default=str(ROOT / "data" / "m3_2_4" / "feat"))
ap.add_argument("--freeze-dir", default=str(ROOT / "data" / "m3_2_4"))
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", default="")
a = ap.parse_args()

HORIZONS = [int(x) for x in a.horizons.split(",") if x.strip()]


def t_quat_mul(q1, q2):
    x1, y1, z1, w1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    x2, y2, z2, w2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return torch.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], dim=-1)


def t_rotvec_to_quat(rv):
    angle = torch.linalg.norm(rv, dim=-1, keepdim=True).clamp_min(1e-12)
    half = 0.5 * angle
    scale = torch.sin(half) / angle
    return torch.cat([rv * scale, torch.cos(half)], dim=-1)


def mean_ci(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=np.float64)
    n = v.shape[0]
    mean = float(v.mean()) if n else float("nan")
    std = float(v.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        t = 2.262 if n == 10 else 1.96 + 2.4 / n  # conservative small-n t approximation
        half = t * std / math.sqrt(n)
    else:
        half = float("nan")
    return {"n": int(n), "mean": mean, "std": std,
            "ci95_low": mean - half, "ci95_high": mean + half}


def load_model(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt["arm"] in ("A", "M"):
        model = zero_delta_predictor(PHYS_DIM)
    else:
        model = build_predictor(PredictorConfig(**ckpt["config"]))
        model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    return model, ckpt


def main() -> int:
    ckpt_path = Path(a.ckpt)
    model, ckpt = load_model(ckpt_path, a.device)
    arm = ckpt["arm"]
    norm = ckpt["norm"]
    use_vision = bool(ckpt["config"].get("use_vision", False)) if arm != "A" else False
    splits = json.loads((Path(a.freeze_dir) / "splits.json").read_text(encoding="utf-8"))
    episode_ids = splits[a.split]

    P_MEAN = torch.tensor(norm["proprio_mean"], dtype=torch.float32, device=a.device)
    P_STD = torch.tensor(norm["proprio_std"], dtype=torch.float32, device=a.device)
    A_MEAN = torch.tensor(norm["action_mean"], dtype=torch.float32, device=a.device)
    A_STD = torch.tensor(norm["action_std"], dtype=torch.float32, device=a.device)
    T_MEAN = torch.tensor(norm["target_mean"], dtype=torch.float32, device=a.device)
    T_STD = torch.tensor(norm["target_std"], dtype=torch.float32, device=a.device)
    V_MEAN = torch.tensor(norm["visual_mean"], dtype=torch.float32, device=a.device) if use_vision else None
    V_STD = torch.tensor(norm["visual_std"], dtype=torch.float32, device=a.device) if use_vision else None

    # arm E must be evaluated with the same scramble it was trained with,
    # otherwise the comparison would be a train/test distribution mismatch
    scramble = ckpt.get("visual_scramble") or None
    ds = TransitionDataset(a.data_root, episode_ids,
                           feat_root=(a.feat_root if use_vision else None),
                           load_visual=use_vision, visual_scramble=scramble)
    per_episode = []
    sqerr_all = []      # (N,23) squared errors, one-step, teacher forced
    for ep_i, ep in enumerate(ds.episodes):
        T = ep["states"]
        proprio = torch.tensor(ep["proprio"], dtype=torch.float32, device=a.device)
        action = torch.tensor(ep["action"], dtype=torch.float32, device=a.device)
        target = torch.tensor(ep["targets"], dtype=torch.float32, device=a.device)
        visual = None
        if use_vision:
            visual = ep["visual"].to(torch.float32).to(a.device)
        with torch.no_grad():
            # ---------------- one-step, teacher forcing
            inp = proprio[:-1]
            act = action[:-1]
            pred = model((inp - P_MEAN) / P_STD,
                         ((act - A_MEAN) / A_STD) if arm in ("C", "D", "E") else None,
                         (((visual[:-1] - V_MEAN) / V_STD) if use_vision else None))["delta"]
            pred_raw = pred * T_STD + T_MEAN
            if arm == "A":   # requested zero-delta baseline: predict exactly no change
                pred_raw = torch.zeros_like(pred_raw)
            err = (pred_raw - target) ** 2
            sqerr_all.append(err.cpu().numpy())
            phys_rmse = float(torch.sqrt(err.mean()).item())
            ee_rmse = float(torch.sqrt(err[:, EE].mean()).item())
            blocks = {name: float(torch.sqrt(err[:, sl].mean()).item()) for name, sl in BLOCKS.items()}
            # zero-change baseline for the same episode (arm A definition)
            zero_err = target ** 2
            zero_phys = float(torch.sqrt(zero_err.mean()).item())
            zero_ee = float(torch.sqrt(zero_err[:, EE].mean()).item())
            # ---------------- multi-step rollout with predicted states fed back
            horizon_stats = {}
            for H in HORIZONS:
                starts = list(range(0, max(0, (T - 1) - H + 1), a.horizon_stride))
                if not starts:
                    continue
                cur = proprio[:, :24].clone()[starts]                 # jp,jv,quat,linvel,angvel
                h_sq = torch.zeros(len(starts), PHYS_DIM, device=a.device)
                h_abs = torch.zeros(len(starts), 3, device=a.device)  # jp err, rot err, linvel err
                for k in range(H):
                    step = torch.tensor([s + k for s in starts], device=a.device)
                    prev_act = proprio[step, 24:30]
                    state30 = torch.cat([cur, prev_act], dim=-1)
                    act_k = action[step]
                    vis_k = visual[step] if use_vision else None
                    p = model((state30 - P_MEAN) / P_STD,
                              ((act_k - A_MEAN) / A_STD) if arm in ("C", "D", "E") else None,
                              (((vis_k - V_MEAN) / V_STD) if use_vision else None))["delta"]
                    p_raw = p * T_STD + T_MEAN
                    if arm == "A":
                        p_raw = torch.zeros_like(p_raw)
                    h_sq += (p_raw - target[step]) ** 2
                    # advance the predicted physical state
                    jp = cur[:, 0:7] + p_raw[:, 0:7]
                    jv = cur[:, 7:14] + p_raw[:, 7:14]
                    quat = t_quat_mul(t_rotvec_to_quat(p_raw[:, 14:17]), cur[:, 14:18])
                    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                    lin = cur[:, 18:21] + p_raw[:, 17:20]
                    ang = cur[:, 21:24] + p_raw[:, 20:23]
                    cur = torch.cat([jp, jv, quat, lin, ang], dim=-1)
                    # absolute error against the true state at t+k+1
                    true30 = proprio[step + 1]
                    h_abs[:, 0] += (jp - true30[:, 0:7]).pow(2).mean(dim=1)
                    dq = t_quat_mul(true30[:, 14:18], torch.cat([-quat[:, :3], quat[:, 3:4]], dim=-1))
                    angle = 2.0 * torch.acos(torch.clamp(dq[:, 3].abs(), -1.0, 1.0))
                    h_abs[:, 1] += angle ** 2
                    h_abs[:, 2] += (lin - true30[:, 18:21]).pow(2).mean(dim=1)
                h_sq = h_sq / H
                horizon_stats[str(H)] = {
                    "phys_rmse": float(torch.sqrt(h_sq.mean()).item()),
                    "ee_rmse": float(torch.sqrt(h_sq[:, EE].mean()).item()),
                    "abs_joint_rmse_rad": float(torch.sqrt(h_abs[:, 0].mean() / H).item()),
                    "abs_orientation_rmse_rad": float(torch.sqrt(h_abs[:, 1].mean() / H).item()),
                    "abs_linvel_rmse": float(torch.sqrt(h_abs[:, 2].mean() / H).item()),
                    "starts": len(starts),
                }
        per_episode.append({
            "episode_id": ep["episode_id"],
            "group": ep["group"],
            "success": bool(ep["success"]),
            "transitions": int(T - 1),
            "phys_rmse": phys_rmse,
            "ee_rmse": ee_rmse,
            "blocks": blocks,
            "zero_baseline_phys_rmse": zero_phys,
            "zero_baseline_ee_rmse": zero_ee,
            "multistep": horizon_stats,
        })

    sq = np.concatenate(sqerr_all, axis=0)
    summary = {
        "arm": arm,
        "seed": ckpt["seed"],
        "split": a.split,
        "ckpt": str(ckpt_path),
        "episodes": len(per_episode),
        "transitions": int(sq.shape[0]),
        "episode_level": {
            "phys_rmse": mean_ci([e["phys_rmse"] for e in per_episode]),
            "ee_rmse": mean_ci([e["ee_rmse"] for e in per_episode]),
            "zero_baseline_phys_rmse": mean_ci([e["zero_baseline_phys_rmse"] for e in per_episode]),
            "zero_baseline_ee_rmse": mean_ci([e["zero_baseline_ee_rmse"] for e in per_episode]),
        },
        "per_component_rmse": {name: float(np.sqrt(sq[:, sl].mean())) for name, sl in BLOCKS.items()},
        "multistep_episode_level": {},
        "per_episode": per_episode,
    }
    for H in HORIZONS:
        key = str(H)
        vals = [e["multistep"][key] for e in per_episode if key in e["multistep"]]
        if not vals:
            continue
        summary["multistep_episode_level"][key] = {
            "phys_rmse": mean_ci([v["phys_rmse"] for v in vals]),
            "ee_rmse": mean_ci([v["ee_rmse"] for v in vals]),
            "abs_joint_rmse_rad": mean_ci([v["abs_joint_rmse_rad"] for v in vals]),
            "abs_orientation_rmse_rad": mean_ci([v["abs_orientation_rmse_rad"] for v in vals]),
            "abs_linvel_rmse": mean_ci([v["abs_linvel_rmse"] for v in vals]),
        }

    out = Path(a.out) if a.out else ckpt_path.parent / ("eval_%s.json" % a.split)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    el = summary["episode_level"]
    print("EVAL arm=%s seed=%d split=%s episodes=%d transitions=%d" % (
        arm, ckpt["seed"], a.split, summary["episodes"], summary["transitions"]))
    print("  one-step phys_rmse = %.5f  CI[%.5f, %.5f]   (zero baseline %.5f)" % (
        el["phys_rmse"]["mean"], el["phys_rmse"]["ci95_low"], el["phys_rmse"]["ci95_high"],
        el["zero_baseline_phys_rmse"]["mean"]))
    print("  one-step ee_rmse   = %.5f  CI[%.5f, %.5f]   (zero baseline %.5f)" % (
        el["ee_rmse"]["mean"], el["ee_rmse"]["ci95_low"], el["ee_rmse"]["ci95_high"],
        el["zero_baseline_ee_rmse"]["mean"]))
    for H in HORIZONS:
        key = str(H)
        if key in summary["multistep_episode_level"]:
            m = summary["multistep_episode_level"][key]["ee_rmse"]
            print("  horizon %d ee_rmse = %.5f CI[%.5f, %.5f]" % (H, m["mean"], m["ci95_low"], m["ci95_high"]))
    print("WROTE", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
