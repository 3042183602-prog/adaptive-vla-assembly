#!/usr/bin/env python3
"""Shared model / data / metric helpers for T2.2.2 (history encoder + dynamics head + MLP baseline).

All models are CPU-only.  The three model objects are exactly the three deliverables:
  * HistoryDynamicsModel : GRU(42->64) over the 32-step context + masked mean+last pooling -> z(64)
                           + dynamics head [z(64), action_applied_t(6)] -> 128 -> 128 -> next_proprio(30)
  * MLPBaseline          : the IDENTICAL dynamics head, with the history input replaced by zeros(64)
No extra model families are defined.
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
import torch.nn as nn

CONTEXT_LEN = 32
CONTEXT_DIM = 42       # proprio(30) + action_policy(6) + action_applied(6)
DECISION_DIM = 36      # proprio_t(30) + action_applied_t(6)
TARGET_DIM = 30
HIDDEN = 64
ACTION_DIM = 6
HEAD_HIDDEN = 128


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)  # CPU GRU is deterministic for fixed input/shape


class HistoryEncoder(nn.Module):
    """GRU over 42-D context rows + masked mean/last pooling -> 64-D z."""

    def __init__(self, context_dim: int = CONTEXT_DIM, hidden: int = HIDDEN):
        super().__init__()
        self.context_dim = int(context_dim)
        self.hidden = int(hidden)
        self.gru = nn.GRU(self.context_dim, self.hidden, batch_first=True)
        self.pool = nn.Sequential(nn.Linear(2 * self.hidden, self.hidden), nn.Tanh())

    def forward(self, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # context: (B, T, 42), right-padded with exact zeros; mask: (B, T) 1.0 valid / 0.0 padding
        h, _ = self.gru(context)
        m = mask.unsqueeze(-1)
        lengths = mask.sum(dim=1)
        denom = lengths.clamp(min=1.0).unsqueeze(-1)
        mean = (h * m).sum(dim=1) / denom
        idx = (lengths.long() - 1).clamp(min=0)
        batch = torch.arange(h.size(0), device=h.device)
        last = h[batch, idx]
        last = torch.where(lengths.unsqueeze(-1) > 0, last, torch.zeros_like(last))
        return self.pool(torch.cat([mean, last], dim=-1))


class DynamicsHead(nn.Module):
    """MLP over [z(64), action_applied_t(6)] -> normalised next_proprio(30)."""

    def __init__(self, z_dim: int = HIDDEN, action_dim: int = ACTION_DIM,
                 hidden: int = HEAD_HIDDEN, out_dim: int = TARGET_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim + action_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, action], dim=-1))


class HistoryDynamicsModel(nn.Module):
    """Deliverable model: history encoder + action-conditioned dynamics head."""

    def __init__(self, context_dim: int = CONTEXT_DIM, hidden: int = HIDDEN):
        super().__init__()
        self.encoder = HistoryEncoder(context_dim, hidden)
        self.head = DynamicsHead(hidden, ACTION_DIM)

    def forward(self, context: torch.Tensor, mask: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z = self.encoder(context, mask)
        return self.head(z, action)


class MLPBaseline(nn.Module):
    """Control: identical dynamics head with the history latent replaced by zeros.

    This is not a different architecture family; it is the same head fed a constant no-history code.
    """

    def __init__(self, history_dim: int = HIDDEN, action_dim: int = ACTION_DIM):
        super().__init__()
        self.history_dim = int(history_dim)
        self.head = DynamicsHead(history_dim, action_dim)

    def forward(self, context: torch.Tensor, mask: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z = torch.zeros(action.size(0), self.history_dim, dtype=action.dtype, device=action.device)
        return self.head(z, action)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean squared error over valid transitions and all 30 dims, in normalised space."""
    w = valid.to(pred.dtype).unsqueeze(-1)
    denom = (w.sum() * pred.size(-1)).clamp(min=1.0)
    return ((pred - target) ** 2 * w).sum() / denom


def fold_from_npz(z, fold: str) -> dict:
    """Materialise one fold only.  train.py calls this for 'train' and 'val' and never touches 'test'."""
    return {
        "context": torch.from_numpy(z[fold + "_context"]),
        "mask": torch.from_numpy(z[fold + "_mask"]),
        "boundary": torch.from_numpy(z[fold + "_boundary"]),
        "decision": torch.from_numpy(z[fold + "_decision"]),
        "target": torch.from_numpy(z[fold + "_target"]),
        "valid": torch.from_numpy(z[fold + "_valid"]),
        "episode_index": torch.from_numpy(z[fold + "_episode_index"]),
        "transition_index": torch.from_numpy(z[fold + "_transition_index"]),
        "episode_end": torch.from_numpy(z[fold + "_episode_end"]),
    }


def stats_from_npz(z) -> dict:
    return {
        "target_mean": torch.from_numpy(z["target_mean"]),
        "target_std": torch.from_numpy(z["target_std"]),
        "proprio_mean": torch.from_numpy(z["proprio_mean"]),
        "proprio_std": torch.from_numpy(z["proprio_std"]),
        "action_applied_mean": torch.from_numpy(z["action_applied_mean"]),
        "action_applied_std": torch.from_numpy(z["action_applied_std"]),
    }


def load_dataset(path: str) -> dict:
    z = np.load(path)
    out = {fold: fold_from_npz(z, fold) for fold in ("train", "val", "test")}
    out["stats"] = stats_from_npz(z)
    return out


@torch.no_grad()
def predict(model: nn.Module, fold: dict, batch_size: int = 512, device: str = "cpu") -> torch.Tensor:
    model.eval()
    n = fold["context"].size(0)
    outs = []
    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        action = fold["decision"][sl, 30:].to(device)   # decision = [proprio_t(30), action_applied_t(6)]
        pred = model(fold["context"][sl].to(device), fold["mask"][sl].to(device), action)
        outs.append(pred.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def eval_loss(model: nn.Module, fold: dict, batch_size: int = 512, device: str = "cpu") -> float:
    model.eval()
    n = fold["context"].size(0)
    sse = 0.0
    n_terms = 0
    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        action = fold["decision"][sl, 30:].to(device)
        pred = model(fold["context"][sl].to(device), fold["mask"][sl].to(device), action)
        tgt = fold["target"][sl].to(device)
        val = fold["valid"][sl].to(device)
        w = val.to(pred.dtype).unsqueeze(-1)
        sse += float(((pred - tgt) ** 2 * w).sum().item())
        n_terms += int(w.sum().item()) * pred.size(-1)
    return sse / max(n_terms, 1)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                    target_mean: torch.Tensor, target_std: torch.Tensor) -> dict:
    v = valid.bool()
    p = pred[v].double()
    t = target[v].double()
    mu = target_mean.double()
    sd = target_std.double()
    p_raw = p * sd + mu
    t_raw = t * sd + mu
    mse_n = float(((p - t) ** 2).mean().item())
    mae_n = float((p - t).abs().mean().item())
    mse_raw = float(((p_raw - t_raw) ** 2).mean().item())
    mae_raw = float((p_raw - t_raw).abs().mean().item())
    ss_res = float(((p_raw - t_raw) ** 2).sum().item())
    tbar = t_raw.mean(dim=0, keepdim=True)
    ss_tot = float(((t_raw - tbar) ** 2).sum().item())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    per_dim_mse_raw = ((p_raw - t_raw) ** 2).mean(dim=0)
    per_dim_mae_raw = (p_raw - t_raw).abs().mean(dim=0)
    per_dim_r2 = 1.0 - ((p_raw - t_raw) ** 2).sum(dim=0) / ((t_raw - tbar) ** 2).sum(dim=0)
    per_sample_mse_n = ((p - t) ** 2).mean(dim=1)
    return {
        "n_transitions": int(p.shape[0]),
        "n_scored_values": int(p.numel()),
        "mse_normalized": mse_n,
        "rmse_normalized": float(np.sqrt(mse_n)),
        "mae_normalized": mae_n,
        "mse_raw": mse_raw,
        "rmse_raw": float(np.sqrt(mse_raw)),
        "mae_raw": mae_raw,
        "r2_raw_overall": r2,
        "per_dim_mse_raw": per_dim_mse_raw.tolist(),
        "per_dim_mae_raw": per_dim_mae_raw.tolist(),
        "per_dim_r2_raw": per_dim_r2.tolist(),
        "per_sample_mse_normalized": per_sample_mse_n,
    }


def jsonable_metrics(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "per_sample_mse_normalized"}


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)
