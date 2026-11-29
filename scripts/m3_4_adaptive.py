#!/usr/bin/env python3
"""M3.4: innovation-driven action-residual adapter (supervised), with ablations.

Mechanism under test:

    a_final = gain * a_base  +  gate(.; innovation) * delta_a(.; innovation)

* a_base  : the FROZEN M3.3.2 VLA-BC (33-D input). Never trained here.
* delta_a : 6-D action residual, bounded by tanh * max_delta.
* gate    : per-dimension sigmoid, sparsity-regularised, zero-initialised output so
            that at initialisation a_final == the frozen baseline exactly.
* innovation: 23-D, causal (s_{t-1}, a_{t-1}, s_t), standardised with TRAIN statistics.

Supervision target at a recorded state:  delta_a_target = a_PPO - a_BC  (same state, same
action space). Gate target: 1 wherever the per-dimension residual is large, else 0, so the
gate learns *where* to correct rather than always correcting everything.

Ablations
  base : frozen VLA-BC, no adapter            (no training)
  B    : adapter with the innovation input zeroed
  C    : adapter with the real innovation  + sparse gate
  D    : adapter with the innovation rolled inside the episode (shuffled control)

Usage
  python scripts/m3_4_adaptive.py --arms B,C,D --epochs 60 --out models/m3_4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
from innovation_predictor import PredictorConfig, build_predictor  # noqa: E402
from m3_3_policy import PolicyConfig, build_policy  # noqa: E402
from transition_dataset import (  # noqa: E402
    PHYS_DIM, build_delta_targets, quat_conj_np, quat_mul_np, quat_to_rotvec_np,
    normalize_quat_np,
)

ap = argparse.ArgumentParser()
ap.add_argument("--base-ckpt", default=str(ROOT / "models" / "m3_3_2" / "final_policy" / "ckpt.pt"))
ap.add_argument("--predictor", default=str(ROOT / "models" / "innovation" / "m3_2_4" / "armC_seed2" / "ckpt.pt"))
ap.add_argument("--freeze-dir", default=str(ROOT / "data" / "m3_2_4"))
ap.add_argument("--data-root", default=str(ROOT / "data" / "m3_2_3_perturb"))
ap.add_argument("--feat-root", default=str(ROOT / "data" / "m3_2_4" / "feat"))
ap.add_argument("--arms", default="B,C,D")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--max-delta-frac", type=float, default=0.5, help="bound = frac * train action std")
ap.add_argument("--lambda-gate", type=float, default=1e-2)
ap.add_argument("--lambda-mag", type=float, default=1e-3)
ap.add_argument("--gate-threshold", type=float, default=0.25)
ap.add_argument("--out", default=str(ROOT / "models" / "m3_4"))
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()

OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)


def log(*xs):
    print(*xs, flush=True)


# ------------------------------------------------------------------ frozen assets
splits = json.loads((Path(a.freeze_dir) / "splits.json").read_text())
man = json.loads((Path(a.freeze_dir) / "frozen_manifest.json").read_text())
succ = {e["episode_id"]: bool(e["success"]) for e in man["episode_list"]}
path_of = {e["episode_id"]: e["relative_path"] for e in man["episode_list"]}
train_ids = [e for e in splits["train"] if succ[e]]
val_ids = list(splits["val"])

base_sha = hashlib.sha256(Path(a.base_ckpt).read_bytes()).hexdigest()
base_ck = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
base = build_policy(PolicyConfig(**base_ck["config"]))
base.load_state_dict(base_ck["state_dict"])
base.eval().to(a.device)
for p in base.parameters():
    p.requires_grad_(False)
log("BASE", a.base_ckpt, base_sha[:16], "proprio_ext", base_ck.get("proprio_ext"))

pred_ck = torch.load(a.predictor, map_location="cpu", weights_only=False)
predictor = build_predictor(PredictorConfig(**pred_ck["config"]))
predictor.load_state_dict(pred_ck["state_dict"])
predictor.eval().to(a.device)
for p in predictor.parameters():
    p.requires_grad_(False)
PN = pred_ck["norm"]
PM = torch.tensor(PN["proprio_mean"], dtype=torch.float32, device=a.device)
PS = torch.tensor(PN["proprio_std"], dtype=torch.float32, device=a.device)
AM = torch.tensor(PN["action_mean"], dtype=torch.float32, device=a.device)
AS = torch.tensor(PN["action_std"], dtype=torch.float32, device=a.device)
TM = torch.tensor(PN["target_mean"], dtype=torch.float32, device=a.device)
TS = torch.tensor(PN["target_std"], dtype=torch.float32, device=a.device)


def load_ep(eid: str):
    d = Path(a.data_root) / path_of[eid]
    with np.load(d / "arrays.npz") as z:
        proprio30 = np.asarray(z["proprio"], dtype=np.float32)
        action = np.asarray(z["action"], dtype=np.float32)
        obs_policy = np.asarray(z["obs_policy"], dtype=np.float32)
    with np.load(Path(a.feat_root) / (eid + ".npz")) as f:
        vis = np.asarray(f["visual"], dtype=np.float16)
    proprio33 = np.concatenate([proprio30, obs_policy[:, 0:3]], axis=1).astype(np.float32)
    return {"id": eid, "proprio30": proprio30, "proprio33": proprio33,
            "action": action, "vis": vis}


@torch.no_grad()
def base_actions(ep):
    """Frozen BC teacher-forced actions at the recorded (expert) states."""
    v = torch.tensor(ep["vis"][None].astype(np.float32), device=a.device)
    p = torch.tensor(ep["proprio33"][None], device=a.device)
    return base.denormalize_action(base.forward_sequence(v, p, None)["action"])[0]


@torch.no_grad()
def innovations(ep):
    """Causal (T,23) innovation, zeros at t=0 (same definition as deployment)."""
    proprio = torch.tensor(ep["proprio30"], dtype=torch.float32, device=a.device)
    action = torch.tensor(ep["action"], dtype=torch.float32, device=a.device)
    targets = torch.tensor(build_delta_targets(ep["proprio30"]), dtype=torch.float32, device=a.device)
    pred = predictor((proprio[:-1] - PM) / PS, (action[:-1] - AM) / AS, None)["delta"]
    pred_raw = pred * TS + TM
    innov = torch.zeros(proprio.shape[0], PHYS_DIM, device=a.device)
    innov[1:] = targets - pred_raw          # actual delta minus predicted delta
    return innov


def pack(ids):
    props, abases, targets, innovs, ep_idx = [], [], [], [], []
    for i, eid in enumerate(ids):
        ep = load_ep(eid)
        ab = base_actions(ep).cpu().numpy()
        aa = ep["action"]
        innovs.append(innovations(ep).cpu().numpy())
        props.append(ep["proprio33"])
        abases.append(ab)
        targets.append(aa - ab)
        ep_idx.append(np.full(len(ab), i, dtype=np.int64))
    return {
        "proprio": torch.tensor(np.concatenate(props), dtype=torch.float32),
        "a_base": torch.tensor(np.concatenate(abases), dtype=torch.float32),
        "target": torch.tensor(np.concatenate(targets), dtype=torch.float32),
        "innov": torch.tensor(np.concatenate(innovs), dtype=torch.float32),
        "episode": torch.tensor(np.concatenate(ep_idx), dtype=torch.int64),
    }


TR = pack(train_ids)
VA = pack(val_ids)
log("DATA train=%d val=%d" % (len(train_ids), len(val_ids)))
log("TARGET |delta| mean=%.4f  per-dim=%s" % (
    float(TR["target"].abs().mean()), np.round(TR["target"].abs().mean(0).numpy(), 3).tolist()))

innov_mean = TR["innov"].mean(0)
innov_std = TR["innov"].std(0) + 1e-6
proprio_mean = TR["proprio"].mean(0)
proprio_std = TR["proprio"].std(0) + 1e-6
action_std = TR["a_base"].std(0) + 1e-6
max_delta = a.max_delta_frac * action_std
log("MAX_DELTA per dim = %s" % np.round(max_delta.numpy(), 3).tolist())


class ResidualAdapter(nn.Module):
    def __init__(self, innov_dim: int, proprio_dim: int, act_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(innov_dim + act_dim + proprio_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU())
        self.gate_head = nn.Linear(hidden, act_dim)
        self.delta_head = nn.Linear(hidden, act_dim)
        nn.init.zeros_(self.delta_head.weight)   # start at "no correction"
        nn.init.zeros_(self.delta_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -2.0)   # start sparse
        self.register_buffer("innov_mean", torch.zeros(innov_dim))
        self.register_buffer("innov_std", torch.ones(innov_dim))
        self.register_buffer("proprio_mean", torch.zeros(proprio_dim))
        self.register_buffer("proprio_std", torch.ones(proprio_dim))
        self.register_buffer("max_delta", torch.ones(act_dim))

    def forward(self, innov, a_base, proprio):
        z = (innov - self.innov_mean) / self.innov_std
        p = (proprio - self.proprio_mean) / self.proprio_std
        h = self.net(torch.cat([z, a_base, p], dim=-1))
        gate = torch.sigmoid(self.gate_head(h))
        delta = self.max_delta * torch.tanh(self.delta_head(h))
        return gate, delta


def train_arm(arm: str):
    torch.manual_seed(0)
    np.random.seed(0)
    model = ResidualAdapter(23, TR["proprio"].shape[1], 6, a.hidden).to(a.device)
    with torch.no_grad():
        model.innov_mean.copy_(innov_mean.to(a.device))
        model.innov_std.copy_(innov_std.to(a.device))
        model.proprio_mean.copy_(proprio_mean.to(a.device))
        model.proprio_std.copy_(proprio_std.to(a.device))
        model.max_delta.copy_(max_delta.to(a.device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    n = TR["target"].shape[0]
    bs = 512
    gen = torch.Generator().manual_seed(0)
    hist = []
    for epoch in range(a.epochs):
        model.train()
        order = torch.randperm(n, generator=gen)
        tot = 0.0
        nb = 0
        for i in range(0, n, bs):
            idx = order[i:i + bs]
            proprio = TR["proprio"][idx].to(a.device)
            a_base = TR["a_base"][idx].to(a.device)
            target = TR["target"][idx].to(a.device)
            innov = TR["innov"][idx].to(a.device)
            if arm == "B":
                innov = torch.zeros_like(innov)
            elif arm == "D":   # shuffled: rotate the innovation stream by one step
                innov = torch.roll(innov, shifts=1, dims=0)
            gate, delta = model(innov, a_base, proprio)
            a_final = a_base + gate * delta
            a_target = a_base + target
            loss_act = torch.mean((a_final - a_target) ** 2)
            # gate supervision: 1 where a correction is needed, 0 elsewhere
            need = (target.abs() > a.gate_threshold * action_std.to(a.device)).float()
            loss_gate = torch.nn.functional.binary_cross_entropy(gate.clamp(1e-4, 1 - 1e-4), need)
            loss = loss_act + a.lambda_gate * loss_gate + a.lambda_mag * torch.mean(delta ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
            nb += 1
        hist.append(tot / max(1, nb))
    model.eval()
    return model, {"arm": arm, "loss_curve": hist}


@torch.no_grad()
def offline_eval(model, data, tag: str, arm: str):
    model.eval()
    proprio = data["proprio"].to(a.device)
    a_base = data["a_base"].to(a.device)
    target = data["target"].to(a.device)
    innov = data["innov"].to(a.device)
    if arm == "B":
        innov = torch.zeros_like(innov)
    elif arm == "D":
        innov = torch.roll(innov, shifts=1, dims=0)
    gate, delta = model(innov, a_base, proprio)
    a_final = a_base + gate * delta
    a_expert = a_base + target
    mae_base = float((a_base - a_expert).abs().mean())
    mae_final = float((a_final - a_expert).abs().mean())
    per_dim_base = (a_base - a_expert).abs().mean(0)
    per_dim_final = (a_final - a_expert).abs().mean(0)
    return {
        "arm": arm, "split": tag,
        "mae_base": mae_base, "mae_final": mae_final,
        "relative_improvement": (mae_base - mae_final) / mae_base if mae_base > 0 else 0.0,
        "per_dim_mae_base": per_dim_base.tolist(), "per_dim_mae_final": per_dim_final.tolist(),
        "gate_mean": float(gate.mean()), "gate_active_frac": float((gate > 0.5).float().mean()),
        "gate_std_over_time": float(gate.std(0).mean()),
        "delta_abs_mean": float(delta.abs().mean()),
        "corr_delta_target": float(np.corrcoef(delta.flatten().cpu().numpy(),
                                               target.flatten().cpu().numpy())[0, 1]),
    }


results = {"base": {}, "arms": {}}
with torch.no_grad():
    for tag, data in (("val_unseen", VA), ("train_seen", TR)):
        a_base = data["a_base"].to(a.device)
        target = data["target"].to(a.device)
        a_expert = a_base + target
        results["base"][tag] = {"mae_base": float((a_base - a_expert).abs().mean())}
log("BASE frozen: val MAE=%.4f train MAE=%.4f" % (
    results["base"]["val_unseen"]["mae_base"], results["base"]["train_seen"]["mae_base"]))

for arm in [x.strip().upper() for x in a.arms.split(",") if x.strip()]:
    model, meta = train_arm(arm)
    ev_val = offline_eval(model, VA, "val_unseen", arm)
    ev_tr = offline_eval(model, TR, "train_seen", arm)
    ckpt_path = OUT / ("adapter_%s.pt" % arm)
    torch.save({"arm": arm, "state_dict": model.state_dict(), "hidden": a.hidden,
                "base_ckpt": a.base_ckpt, "base_sha256": base_sha,
                "predictor": a.predictor, "max_delta": max_delta.tolist(),
                "innov_mean": innov_mean.tolist(), "innov_std": innov_std.tolist(),
                "proprio_mean": proprio_mean.tolist(), "proprio_std": proprio_std.tolist(),
                "offline": {"val": ev_val, "train": ev_tr}, "history": meta["loss_curve"]}, ckpt_path)
    results["arms"][arm] = {"val": ev_val, "train": ev_tr,
                            "ckpt": str(ckpt_path),
                            "sha256_16": hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:16]}
    log("ARM %s | val MAE base=%.4f final=%.4f (%+.1f%%) | gate_mean=%.3f active=%.3f corr(delta,target)=%.3f | sha=%s"
        % (arm, ev_val["mae_base"], ev_val["mae_final"], 100 * ev_val["relative_improvement"],
           ev_val["gate_mean"], ev_val["gate_active_frac"], ev_val["corr_delta_target"],
           results["arms"][arm]["sha256_16"]))
    log("     per-dim final MAE (val) = %s" % np.round(ev_val["per_dim_mae_final"], 3).tolist())

(ROOT / "data" / "m3_4").mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "m3_4" / "results" / "offline_ablation.json").parent.mkdir(parents=True, exist_ok=True)
(ROOT / "data" / "m3_4" / "results" / "offline_ablation.json").write_text(
    json.dumps(results, indent=1), encoding="utf-8")
log("OFFLINE_ABLATION_DONE")
