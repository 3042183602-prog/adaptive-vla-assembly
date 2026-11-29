#!/usr/bin/env python3
"""M3.2.4 train one innovation-predictor arm (B / C / D / E, or A = zero baseline).

Fairness rules enforced here
  * identical episode split for every arm (data/m3_2_4/splits.json)
  * identical optimiser, batch order (same seed), epoch budget and schedule
  * normalisation statistics computed from the TRAIN split only
  * epoch selection by validation loss, never by test
  * the real recorded action is always fed to arms C / D / E (never zeros)

Usage
  python3 scripts/train_innovation.py --arm C --seed 0 --epochs 60
  python3 scripts/train_innovation.py --arm A --seed 0            # zero-delta, no training
  python3 scripts/train_innovation.py --arm D --seed 0 --feat-root data/m3_2_4/feat
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from innovation_predictor import (  # noqa: E402
    PredictorConfig, build_predictor, zero_delta_predictor,
)
from transition_dataset import (  # noqa: E402
    PHYS_DIM, TransitionDataset, compute_norm_stats,
)

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="C", choices=list("ABCDEM"))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--weight-decay", type=float, default=1e-4)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--data-root", default=str(ROOT / "data" / "m3_2_3_perturb"))
ap.add_argument("--feat-root", default=str(ROOT / "data" / "m3_2_4" / "feat"))
ap.add_argument("--freeze-dir", default=str(ROOT / "data" / "m3_2_4"))
ap.add_argument("--out", default=str(ROOT / "models" / "innovation" / "m3_2_4"))
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--visual-scramble", type=int, default=0,
                help="arm E: roll visual tokens by this many steps inside each episode")
ap.add_argument("--limit-train", type=int, default=0, help="smoke test only")
a = ap.parse_args()

ARM = a.arm.upper()
if ARM == "E" and a.visual_scramble == 0:
    a.visual_scramble = 50
USE_VISION = ARM in ("D", "E")

OUT = Path(a.out) / ("arm%s_seed%d" % (ARM, a.seed))
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed)
np.random.seed(a.seed)


def log(msg: str):
    print(msg, flush=True)


splits = json.loads((Path(a.freeze_dir) / "splits.json").read_text(encoding="utf-8"))
feat_root = a.feat_root if USE_VISION else None
train_ds = TransitionDataset(a.data_root, splits["train"], feat_root=feat_root,
                             load_visual=USE_VISION, visual_scramble=a.visual_scramble or None)
val_ds = TransitionDataset(a.data_root, splits["val"], feat_root=feat_root, load_visual=USE_VISION)
log("DATA train_episodes=%d train_transitions=%d val_episodes=%d val_transitions=%d visual=%s" % (
    len(train_ds.episodes), len(train_ds), len(val_ds.episodes), len(val_ds), USE_VISION))

norm = compute_norm_stats(train_ds)
(OUT / "norm_stats.json").write_text(json.dumps(norm), encoding="utf-8")


def pack(dataset, with_visual: bool, limit: int = 0):
    proprio = torch.tensor(np.concatenate([e["proprio"][:-1] for e in dataset.episodes], 0), dtype=torch.float32)
    action = torch.tensor(np.concatenate([e["action"][:-1] for e in dataset.episodes], 0), dtype=torch.float32)
    target = torch.tensor(np.concatenate([e["targets"] for e in dataset.episodes], 0), dtype=torch.float32)
    ep_idx = torch.tensor(np.concatenate([[i] * (e["states"] - 1) for i, e in enumerate(dataset.episodes)]), dtype=torch.long)
    step_idx = torch.tensor(np.concatenate([np.arange(e["states"] - 1) for e in dataset.episodes]), dtype=torch.long)
    visual = None
    if with_visual:
        chunks = [e["visual"][:-1] for e in dataset.episodes]
        visual = torch.cat(chunks, 0)
    if limit:
        proprio, action, target = proprio[:limit], action[:limit], target[:limit]
        ep_idx, step_idx = ep_idx[:limit], step_idx[:limit]
        visual = visual[:limit] if visual is not None else None
    return {"proprio": proprio, "action": action, "target": target,
            "episode": ep_idx, "step": step_idx, "visual": visual}


train = pack(train_ds, USE_VISION, a.limit_train)
val = pack(val_ds, USE_VISION)

P_MEAN = torch.tensor(norm["proprio_mean"], dtype=torch.float32)
P_STD = torch.tensor(norm["proprio_std"], dtype=torch.float32)
A_MEAN = torch.tensor(norm["action_mean"], dtype=torch.float32)
A_STD = torch.tensor(norm["action_std"], dtype=torch.float32)
T_MEAN = torch.tensor(norm["target_mean"], dtype=torch.float32)
T_STD = torch.tensor(norm["target_std"], dtype=torch.float32)
V_MEAN = torch.tensor(norm["visual_mean"], dtype=torch.float32) if USE_VISION else None
V_STD = torch.tensor(norm["visual_std"], dtype=torch.float32) if USE_VISION else None

if USE_VISION and train["visual"] is not None:
    vis = train["visual"]
    log("VISUAL tensor %s dtype=%s (%.2f GB)" % (
        tuple(vis.shape), vis.dtype, vis.numel() * vis.element_size() / 1e9))


def standardise(split, with_visual):
    out = {
        "proprio": (split["proprio"] - P_MEAN) / P_STD,
        "action": (split["action"] - A_MEAN) / A_STD,
        "target": (split["target"] - T_MEAN) / T_STD,
    }
    if with_visual and split.get("visual") is not None:
        # normalise exactly like the inputs (train-split statistics), keep fp16 for RAM
        out["visual"] = ((split["visual"].float() - V_MEAN) / V_STD).to(torch.float16)
    return out


train_s = standardise(train, USE_VISION)
val_s = standardise(val, USE_VISION)
log("NORM train=%s val=%s" % (sorted(train_s.keys()), sorted(val_s.keys())))


def to_device(batch, use_visual: bool):
    proprio = batch["proprio"].to(a.device, non_blocking=True)
    action = batch["action"].to(a.device, non_blocking=True) if ARM in ("C", "D", "E") else None
    visual = None
    if use_visual and batch.get("visual") is not None:
        visual = batch["visual"].to(a.device, non_blocking=True).float()
    target = batch["target"].to(a.device, non_blocking=True)
    return proprio, action, visual, target


if ARM in ("A", "M"):
    # A = true zero-delta (predict 0 in raw units, enforced in the evaluator)
    # M = mean-delta reference: a zero network output, which the evaluator maps back
    #     to the train-split mean delta. M is strictly stronger than A and is reported
    #     so that we never claim a gain that only beats "predict no change".
    model = zero_delta_predictor(PHYS_DIM).to(a.device)
    history = {"arm": ARM, "seed": a.seed,
               "note": "no training; A predicts exactly 0, M predicts the train-split mean delta"}
    param_stats = {"total": 0}
else:
    cfg = PredictorConfig.for_arm(ARM, vis_dim=int(train["visual"].shape[-1]) if USE_VISION else 2560)
    model = build_predictor(cfg).to(a.device)
    param_stats = model.param_count()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = max(1, (len(train_s["target"]) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * steps_per_epoch,
                                                      eta_min=a.lr * 0.01)
    n = len(train_s["target"])
    history = {"arm": ARM, "seed": a.seed, "epochs": [], "steps_per_epoch": steps_per_epoch}
    best_val = float("inf")
    best_epoch = -1
    best_state = None
    gen = torch.Generator().manual_seed(a.seed)
    t_start = time.time()
    for epoch in range(a.epochs):
        model.train()
        order = torch.randperm(n, generator=gen)
        tot = 0.0
        nb = 0
        for i in range(0, n, a.batch):
            idx = order[i:i + a.batch]
            batch = {k: (v[idx] if torch.is_tensor(v) else None) for k, v in train_s.items()}
            proprio, action, visual, target = to_device(batch, USE_VISION)
            out = model(proprio, action, visual)
            loss = torch.mean((out["delta"] - target) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
            opt.step()
            sched.step()
            tot += float(loss.item())
            nb += 1
        # validation (teacher forcing, raw units for comparability)
        model.eval()
        with torch.no_grad():
            proprio, action, visual, target = to_device(val_s, USE_VISION)
            pred_std = model(proprio, action, visual)["delta"]
            val_loss = float(torch.mean((pred_std - target) ** 2).item())
            pred_raw = pred_std.cpu() * T_STD + T_MEAN
            true_raw = val["target"]
            phys_rmse = float(torch.sqrt(torch.mean((pred_raw - true_raw) ** 2)).item())
            ee_rmse = float(torch.sqrt(torch.mean((pred_raw[:, 14:23] - true_raw[:, 14:23]) ** 2)).item())
        history["epochs"].append({"epoch": epoch, "train_loss": tot / max(1, nb),
                                  "val_loss": val_loss, "val_phys_rmse": phys_rmse,
                                  "val_ee_rmse": ee_rmse, "lr": sched.get_last_lr()[0]})
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == a.epochs - 1:
            log("epoch %3d train=%.5f val=%.5f val_phys_rmse=%.5f val_ee_rmse=%.5f best@%d" % (
                epoch, tot / max(1, nb), val_loss, phys_rmse, ee_rmse, best_epoch))
    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_val
    history["train_seconds"] = round(time.time() - t_start, 1)

ckpt = {
    "arm": ARM,
    "seed": a.seed,
    "config": (model.cfg.to_dict() if hasattr(model, "cfg") else {"arm": "A"}),
    "state_dict": (model.state_dict() if ARM != "A" else {}),
    "norm": norm,
    "param_stats": param_stats,
    "history": history,
    "visual_scramble": a.visual_scramble if ARM == "E" else 0,
    "args": vars(a),
    "target_layout": "d_joint_pos[7],d_joint_vel[7],fingertip_rotvec[3],d_ee_linvel[3],d_ee_angvel[3]",
}
torch.save(ckpt, OUT / "ckpt.pt")
(OUT / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
log("SAVED %s params=%s" % (OUT / "ckpt.pt", param_stats))
