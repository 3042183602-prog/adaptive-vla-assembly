#!/usr/bin/env python3
"""Shared definitions for T2.2.3: state-matched vs history-conditioned dynamics.

The experiment asks one question: once BOTH models receive current proprio_t and
current action_applied_t, does a causal history encoder add anything to next-state
prediction?

Models (all CPU, all share the SAME prediction head):
  proprio_only : [proprio_t(30)]                         -> state MLP -> shared head
  state_mlp    : [proprio_t(30), action_applied_t(6)]    -> state MLP -> shared head
                 (Model A; this is also ablation b)
  history_gru  : GRU over strict history j < t -> z(32)
                 concat [z(32), proprio_t(30), action_applied_t(6)] -> shared head
                 (Model B; this is also ablation c)

Parameter matching: the state MLP contains 36->68->68 = 7,208 parameters, while
the history GRU (42->32) contains 7,296 parameters.  Both therefore reach the
same 68-D input to the identical 68->128->128->30 head:
    state_mlp   = 36,422 parameters
    history_gru = 36,510 parameters  (0.24% apart)
    proprio_only= 36,014 parameters  (1.36% below history_gru)
This is a deliberately conservative control: the no-history model is not
handicapped by a smaller head or fewer parameters.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

CONTEXT_LEN = 32
PROPRIO_DIM = 30
ACTION_DIM = 6
CONTEXT_DIM = 42          # [proprio_j(30), action_policy_j(6), action_applied_j(6)]
DECISION_DIM = 36         # [proprio_t(30), action_applied_t(6)]
TARGET_DIM = 30
STATE_HIDDEN = 68
HEAD_HIDDEN = 128
HISTORY_HIDDEN = 32

MODEL_NAMES = ("proprio_only", "state_mlp", "history_gru")
MODEL_LABELS = {
    "proprio_only": "ablation (a): proprio only",
    "state_mlp": "Model A / ablation (b): proprio + action",
    "history_gru": "Model B / ablation (c): history + proprio + action",
}


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.use_deterministic_algorithms(False)


class SharedHead(nn.Module):
    """Identical prediction head used by every model in this experiment."""

    def __init__(self, in_dim: int = STATE_HIDDEN, hidden: int = HEAD_HIDDEN,
                 out_dim: int = TARGET_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StateEncoder(nn.Module):
    """Small MLP that lifts the current-state input to the shared 68-D width."""

    def __init__(self, in_dim: int, hidden: int = STATE_HIDDEN, out_dim: int = STATE_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim), nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StateDynamicsModel(nn.Module):
    """No-history model.  It sees current proprio_t and optionally action_applied_t."""

    def __init__(self, in_dim: int, use_action: bool):
        super().__init__()
        self.in_dim = int(in_dim)
        self.use_action = bool(use_action)
        self.encoder = StateEncoder(self.in_dim)
        self.head = SharedHead(STATE_HIDDEN)

    def forward(self, proprio: torch.Tensor, action: torch.Tensor | None = None) -> torch.Tensor:
        if self.use_action:
            if action is None:
                raise ValueError("state_mlp requires action_applied_t")
            x = torch.cat([proprio, action], dim=-1)
        else:
            if action is not None:
                raise ValueError("proprio_only must not receive action")
            x = proprio
        return self.head(self.encoder(x))


class HistoryEncoder(nn.Module):
    """Causal GRU over strictly prior transitions, returning the last real hidden state."""

    def __init__(self, context_dim: int = CONTEXT_DIM, hidden: int = HISTORY_HIDDEN):
        super().__init__()
        self.context_dim = int(context_dim)
        self.hidden = int(hidden)
        self.gru = nn.GRU(self.context_dim, self.hidden, batch_first=True)

    def forward(self, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # context rows are left-aligned and right-padded with exact zeros.
        lengths = mask.sum(dim=1).long()
        safe_lengths = lengths.clamp(min=1)
        packed = pack_padded_sequence(
            context, safe_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=context.size(1))
        idx = (safe_lengths - 1).clamp(min=0)
        batch = torch.arange(context.size(0), device=context.device)
        z = out[batch, idx]
        # An empty history (t=0) gets an exact zero code.  The fake length-1 step
        # above is discarded, so padding never reaches the shared head.
        z = z * (lengths > 0).unsqueeze(-1).to(z.dtype)
        return z


class HistoryDynamicsModel(nn.Module):
    """History-conditioned model: z from j < t, then current proprio_t and action_t."""

    def __init__(self, context_dim: int = CONTEXT_DIM, hidden: int = HISTORY_HIDDEN):
        super().__init__()
        self.encoder = HistoryEncoder(context_dim, hidden)
        self.head = SharedHead(hidden + PROPRIO_DIM + ACTION_DIM)

    def forward(self, context: torch.Tensor, mask: torch.Tensor,
                proprio: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        z = self.encoder(context, mask)
        return self.head(torch.cat([z, proprio, action], dim=-1))


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def build_model(name: str, seed: int) -> nn.Module:
    """Build a model with an identical shared-head initialisation for every model.

    The head is created first under the run seed and copied into every model.
    This removes head initialisation as a confound between A and B.
    """
    if name not in MODEL_NAMES:
        raise ValueError("unknown model %r (expected one of %s)" % (name, MODEL_NAMES))
    set_seed(seed)
    head_template = SharedHead(STATE_HIDDEN if name != "history_gru" else HISTORY_HIDDEN + PROPRIO_DIM + ACTION_DIM)
    head_state = copy.deepcopy(head_template.state_dict())
    set_seed(seed)
    if name == "history_gru":
        model: nn.Module = HistoryDynamicsModel()
    elif name == "state_mlp":
        model = StateDynamicsModel(PROPRIO_DIM + ACTION_DIM, use_action=True)
    elif name == "proprio_only":
        model = StateDynamicsModel(PROPRIO_DIM, use_action=False)
    else:
        raise AssertionError(name)
    model.head.load_state_dict(head_state)
    return model


def masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    w = valid.to(pred.dtype).unsqueeze(-1)
    denom = (w.sum() * pred.size(-1)).clamp(min=1.0)
    return ((pred - target) ** 2 * w).sum() / denom


def forward_batch(model: nn.Module, name: str, fold: dict, idx: torch.Tensor) -> torch.Tensor:
    decision = fold["decision"][idx]
    proprio = decision[:, 0:PROPRIO_DIM]
    action = decision[:, PROPRIO_DIM:]
    if name == "history_gru":
        return model(fold["context"][idx], fold["mask"][idx], proprio, action)
    if name == "state_mlp":
        return model(proprio, action)
    if name == "proprio_only":
        return model(proprio)
    raise ValueError(name)


def fold_from_npz(z, fold: str) -> dict:
    return {
        "context": torch.from_numpy(z[fold + "_context"]),
        "mask": torch.from_numpy(z[fold + "_mask"]),
        "decision": torch.from_numpy(z[fold + "_decision"]),
        "target": torch.from_numpy(z[fold + "_target"]),
        "valid": torch.from_numpy(z[fold + "_valid"]),
        "episode_index": torch.from_numpy(z[fold + "_episode_index"]),
        "transition_index": torch.from_numpy(z[fold + "_transition_index"]),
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


@torch.no_grad()
def predict(model: nn.Module, name: str, fold: dict, batch_size: int = 512,
            device: str = "cpu") -> torch.Tensor:
    model.eval().to(device)
    fold = {k: v.to(device) for k, v in fold.items()}
    n = fold["decision"].size(0)
    outs = []
    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        idx = torch.arange(sl.start, sl.stop, device=device)
        pred = forward_batch(model, name, fold, idx)
        outs.append(pred.cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def eval_loss(model: nn.Module, name: str, fold: dict, batch_size: int = 512,
              device: str = "cpu") -> float:
    model.eval().to(device)
    fold = {k: v.to(device) for k, v in fold.items()}
    n = fold["decision"].size(0)
    sse = 0.0
    n_terms = 0
    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        idx = torch.arange(sl.start, sl.stop, device=device)
        pred = forward_batch(model, name, fold, idx)
        tgt = fold["target"][sl]
        val = fold["valid"][sl]
        w = val.to(pred.dtype).unsqueeze(-1)
        sse += float(((pred - tgt) ** 2 * w).sum().item())
        n_terms += int(w.sum().item()) * pred.size(-1)
    return sse / max(n_terms, 1)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                    target_mean: torch.Tensor, target_std: torch.Tensor) -> dict:
    """Transition-aggregate metrics.  Inference is deliberately NOT done here."""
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
    per_dim_ss_tot = ((t_raw - tbar) ** 2).sum(dim=0)
    per_dim_r2 = 1.0 - ((p_raw - t_raw) ** 2).sum(dim=0) / per_dim_ss_tot.clamp(min=1e-30)
    per_sample_mse_n = ((p - t) ** 2).mean(dim=1)
    return {
        "n_transitions": int(p.shape[0]),
        "n_scored_values": int(p.numel()),
        "mse_normalized": mse_n,
        "rmse_normalized": float(math.sqrt(mse_n)),
        "mae_normalized": mae_n,
        "mse_raw": mse_raw,
        "rmse_raw": float(math.sqrt(mse_raw)),
        "mae_raw": mae_raw,
        "r2_raw_overall": r2,
        "per_dim_mse_raw": per_dim_mse_raw.tolist(),
        "per_dim_mae_raw": per_dim_mae_raw.tolist(),
        "per_dim_r2_raw": per_dim_r2.tolist(),
        "per_sample_mse_normalized": per_sample_mse_n,
    }


def jsonable_metrics(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "per_sample_mse_normalized"}


def environment_metrics(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                        episode_index: torch.Tensor, episode_ids: list[str],
                        target_mean: torch.Tensor, target_std: torch.Tensor) -> list[dict]:
    """One row per environment, using only that environment's transitions."""
    out = []
    p_all = pred.double()
    t_all = target.double()
    mu = target_mean.double()
    sd = target_std.double()
    v_all = valid.bool()
    epi = episode_index.long()
    for e, eid in enumerate(episode_ids):
        sel = v_all & (epi == e)
        if not bool(sel.any()):
            raise RuntimeError("test environment %s has no valid transitions" % eid)
        p = p_all[sel]
        t = t_all[sel]
        p_raw = p * sd + mu
        t_raw = t * sd + mu
        mse_n = float(((p - t) ** 2).mean().item())
        mse_raw = float(((p_raw - t_raw) ** 2).mean().item())
        tbar = t_raw.mean(dim=0, keepdim=True)
        ss_res = float(((p_raw - t_raw) ** 2).sum().item())
        ss_tot = float(((t_raw - tbar) ** 2).sum().item())
        out.append({
            "episode_id": eid,
            "n_transitions": int(p.shape[0]),
            "mse_normalized": mse_n,
            "rmse_normalized": float(math.sqrt(mse_n)),
            "mse_raw": mse_raw,
            "rmse_raw": float(math.sqrt(mse_raw)),
            "mae_raw": float((p_raw - t_raw).abs().mean().item()),
            "r2_raw": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        })
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, episode_ids: list[str],
                     n_boot: int = 10000, seed: int = 20260701,
                     boot_indices: np.ndarray | None = None) -> dict:
    """Environment-level paired bootstrap.

    a: per-environment MSE for Model A (state-matched, no history)
    b: per-environment MSE for Model B (history-conditioned)
    d = a - b; positive means B has lower error (B is better).

    Only the 24 environments are resampled.  The thousands of transitions are
    never treated as independent observations.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired arrays must be 1-D and equal length")
    n = int(a.size)
    if n != len(episode_ids):
        raise ValueError("episode_ids length does not match arrays")
    if boot_indices is None:
        rng = np.random.RandomState(int(seed))
        boot_indices = rng.randint(0, n, size=(int(n_boot), n))
    d = a - b
    boot_d = d[boot_indices].mean(axis=1)
    boot_a = a[boot_indices].mean(axis=1)
    boot_b = b[boot_indices].mean(axis=1)
    boot_rel = (boot_a - boot_b) / np.where(np.abs(boot_a) > 1e-30, boot_a, np.nan)
    ratio = (a - b) / np.where(np.abs(a) > 1e-30, a, np.nan)
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    mean_d = float(d.mean())
    ci_d = np.percentile(boot_d, [2.5, 97.5]).tolist()
    ci_rel = np.nanpercentile(boot_rel * 100.0, [2.5, 97.5]).tolist()
    p_one = float((1.0 + float((boot_d <= 0.0).sum())) / (float(n_boot) + 1.0))
    p_two = float(min(1.0, 2.0 * min(p_one, 1.0 - p_one)))
    return {
        "n_environments": n,
        "n_bootstrap_resamples": int(n_boot),
        "bootstrap_seed": int(seed),
        "resampling_unit": "environment (24 test environments), paired A/B",
        "mean_mse_a": mean_a,
        "mean_mse_b": mean_b,
        "mean_improvement_a_minus_b": mean_d,
        "mean_improvement_pct_of_a": float(100.0 * mean_d / mean_a) if mean_a > 0 else float("nan"),
        "ci95_mean_improvement": ci_d,
        "ci95_relative_improvement_pct": ci_rel,
        "bootstrap_p_one_sided_b_not_better": p_one,
        "bootstrap_p_two_sided": p_two,
        "n_environments_b_better": int((d > 0).sum()),
        "fraction_environments_b_better": float((d > 0).mean()),
        "mean_per_environment_improvement_ratio": float(np.nanmean(ratio)),
        "median_per_environment_improvement_ratio": float(np.nanmedian(ratio)),
        "min_per_environment_improvement_ratio": float(np.nanmin(ratio)),
        "max_per_environment_improvement_ratio": float(np.nanmax(ratio)),
        "fraction_environments_positive_ratio": float(np.nanmean((ratio > 0).astype(np.float64))),
        "per_environment": [
            {
                "episode_id": eid,
                "mse_a": float(av),
                "mse_b": float(bv),
                "improvement_a_minus_b": float(av - bv),
                "improvement_ratio": float((av - bv) / av) if av > 0 else None,
                "b_better": bool(bv < av),
            }
            for eid, av, bv in zip(episode_ids, a.tolist(), b.tolist())
        ],
    }


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=True)


def describe_model(name: str) -> str:
    if name == "proprio_only":
        return "MLP 30->68->68, then shared head 68->128->128->30; no action, no history"
    if name == "state_mlp":
        return "MLP 36->68->68, then shared head 68->128->128->30; current proprio_t + action_applied_t, no history"
    if name == "history_gru":
        return ("GRU 42->32 over strict history j<t, then concat[z(32), proprio_t(30), action_applied_t(6)] "
                "-> shared head 68->128->128->30")
    raise ValueError(name)
