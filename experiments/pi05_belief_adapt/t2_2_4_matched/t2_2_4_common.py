#!/usr/bin/env python3
"""Shared definitions for T2.2.4: strictly architecture-matched history ablation.

Single question
---------------
T2.2.3 measured a 7.46% test-MSE gain for a history GRU over a state-MLP control,
but the two models had different paths for the current inputs.  T2.2.4 removes
that confound and uses the tightened sequence construction:

    x_t = concat(E_proprio(proprio_t), E_action(action_applied_t))   # 96-D
    Model A: [x_t, x_t, ..., x_t]                                  # L copies
    Model B: left-pad if needed, then [x_{t-L+1}, ..., x_{t-1}, x_t]

The last element is ALWAYS x_t in both models, at index L-1.  B is never given a
history-only sequence.  The readout is the hidden state at index L-1 for both.
For B, masked leading steps do not update the hidden state; x_t at index L-1 is
processed with the same GRU/head as A's repeated current token.  A has L valid
steps, B has m = min(t, L-1) + 1 valid steps; that difference is the treatment.

Both models use the SAME modules and, per seed, literally the SAME initial
weights:
    E_proprio: Linear(30 -> 64) + ReLU
    E_action : Linear(6  -> 32) + ReLU
    GRU(input=96, hidden=64)
    head: Linear(64 -> 128) + ReLU + Linear(128 -> 30)   -> next_proprio

This is an action-conditioned DYNAMICS-PREDICTION experiment.  action_applied_t
is the executed action that produces next_proprio_t (contract:
action_applied[t] == action_ema[t+1]); it is not claimed to be observable before
a decision.  It is not a decision-time Belief experiment and says nothing about
closed-loop deployment performance.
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

PROPRIO_DIM = 30
ACTION_DIM = 6
TOKEN_DIM = 96
SEQ_LEN = 33                 # 32 prior transitions + current token
HISTORY_WINDOW = SEQ_LEN - 1
GRU_HIDDEN = 64
PROPRIO_HIDDEN = 64
ACTION_HIDDEN = 32
HEAD_HIDDEN = 128
TARGET_DIM = 30

MODEL_A = "A_no_history"
MODEL_B = "B_history"
MODEL_NAMES = (MODEL_A, MODEL_B)
MODEL_LABELS = {
    MODEL_A: "Model A: L copies of the current token, no history content",
    MODEL_B: "Model B: left-padded causal history j<t, with current token at index L-1",
}


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.use_deterministic_algorithms(False)


class MatchedDynamicsModel(nn.Module):
    """One architecture; 'use_history' changes only the sequence content."""

    def __init__(self, use_history: bool, seq_len: int = SEQ_LEN):
        super().__init__()
        self.use_history = bool(use_history)
        self.seq_len = int(seq_len)
        if self.seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        self.history_window = self.seq_len - 1
        self.readout_index = self.seq_len - 1
        self.proprio_encoder = nn.Sequential(
            nn.Linear(PROPRIO_DIM, PROPRIO_HIDDEN), nn.ReLU()
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(ACTION_DIM, ACTION_HIDDEN), nn.ReLU()
        )
        self.gru = nn.GRU(TOKEN_DIM, GRU_HIDDEN, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(GRU_HIDDEN, HEAD_HIDDEN), nn.ReLU(),
            nn.Linear(HEAD_HIDDEN, TARGET_DIM),
        )

    def encode_tokens(self, proprio: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Map (..., 30) and (..., 6) to (..., 96) with the shared encoders."""
        return torch.cat(
            [self.proprio_encoder(proprio), self.action_encoder(action)], dim=-1
        )

    def build_sequence(self, history_proprio: torch.Tensor, history_action: torch.Tensor,
                       history_mask: torch.Tensor, proprio_t: torch.Tensor,
                       action_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the required length-L sequence and mask.

        Returns (tokens [B,L,96], mask [B,L] bool, valid_lengths [B]).

        Inputs history_proprio/action are left-aligned chronological rows
        j = max(0,t-H) ... t-1, with history_mask True only on the real prefix.
        For B the real rows are shifted right by L-1-m, so that the current
        token is at index L-1.  For A every index is the current token and every
        index is valid.
        """
        if history_proprio.ndim != 3 or history_proprio.size(1) != self.history_window:
            raise ValueError("history_proprio must be (B, %d, 30)" % self.history_window)
        batch = history_proprio.size(0)
        if history_action.shape != (batch, self.history_window, ACTION_DIM):
            raise ValueError("history_action shape mismatch")
        if history_mask.shape != (batch, self.history_window):
            raise ValueError("history_mask shape mismatch")
        if proprio_t.shape != (batch, PROPRIO_DIM):
            raise ValueError("proprio_t shape mismatch")
        if action_t.shape != (batch, ACTION_DIM):
            raise ValueError("action_t shape mismatch")

        hist_mask_bool = history_mask.bool()
        lengths = hist_mask_bool.sum(dim=1).long()
        expected_prefix = (
            torch.arange(self.history_window, device=history_mask.device).unsqueeze(0)
            < lengths.unsqueeze(1)
        )
        if not torch.equal(hist_mask_bool, expected_prefix):
            raise ValueError("history rows must be left-aligned with no holes")

        current = self.encode_tokens(proprio_t, action_t).unsqueeze(1)  # B,1,96
        tokens = current.new_zeros(batch, self.seq_len, TOKEN_DIM)
        mask = torch.zeros(batch, self.seq_len, dtype=torch.bool, device=history_mask.device)

        if self.use_history:
            hist_tokens = self.encode_tokens(history_proprio, history_action)
            pad = self.history_window - lengths
            positions = torch.arange(self.history_window, device=history_proprio.device).unsqueeze(0)
            src = positions - pad.unsqueeze(1)
            valid = (src >= 0) & (src < lengths.unsqueeze(1))
            src_clamped = src.clamp(min=0, max=self.history_window - 1)
            gathered = torch.gather(
                hist_tokens, 1,
                src_clamped.unsqueeze(-1).expand(-1, -1, TOKEN_DIM),
            )
            tokens[:, :self.history_window, :] = gathered * valid.unsqueeze(-1).to(tokens.dtype)
            mask[:, :self.history_window] = valid
            tokens[:, self.readout_index, :] = current[:, 0, :]
            mask[:, self.readout_index] = True
            valid_lengths = lengths + 1
        else:
            tokens[:] = current.expand(batch, self.seq_len, TOKEN_DIM)
            mask[:] = True
            valid_lengths = torch.full((batch,), self.seq_len, dtype=torch.long,
                                       device=history_mask.device)
        return tokens, mask, valid_lengths

    def encode_sequence(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mask-aware GRU; readout is the hidden state at index L-1.

        Leading masked positions (B's left padding) are skipped: the hidden
        state is not updated there.  The final position L-1 is always valid and
        contains x_t in both A and B, so a single readout rule serves both.
        """
        if tokens.ndim != 3 or tokens.size(1) != self.seq_len:
            raise ValueError("tokens must be (B, %d, 96)" % self.seq_len)
        if mask.shape != (tokens.size(0), self.seq_len):
            raise ValueError("mask shape mismatch")
        batch = tokens.size(0)
        h = tokens.new_zeros(batch, GRU_HIDDEN)
        for i in range(self.seq_len):
            _, h_n = self.gru(tokens[:, i:i + 1, :], h.unsqueeze(0))
            h_new = h_n[0]
            keep = mask[:, i].bool().unsqueeze(-1)
            h = torch.where(keep, h_new, h)
        return h

    def forward(self, history_proprio: torch.Tensor, history_action: torch.Tensor,
                history_mask: torch.Tensor, proprio_t: torch.Tensor,
                action_t: torch.Tensor) -> torch.Tensor:
        tokens, mask, _ = self.build_sequence(
            history_proprio, history_action, history_mask, proprio_t, action_t
        )
        return self.head(self.encode_sequence(tokens, mask))


def make_model(name: str, seq_len: int = SEQ_LEN) -> MatchedDynamicsModel:
    if name == MODEL_A:
        return MatchedDynamicsModel(use_history=False, seq_len=seq_len)
    if name == MODEL_B:
        return MatchedDynamicsModel(use_history=True, seq_len=seq_len)
    raise ValueError("unknown model %r (expected one of %s)" % (name, MODEL_NAMES))


def build_pair(seed: int, seq_len: int = SEQ_LEN) -> tuple[MatchedDynamicsModel, MatchedDynamicsModel]:
    """Return A and B with identical modules and literally identical initial weights."""
    set_seed(seed)
    a = MatchedDynamicsModel(use_history=False, seq_len=seq_len)
    b = copy.deepcopy(a)
    b.use_history = True
    return a, b


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def describe_model(name: str) -> str:
    common = ("E_proprio 30->64+ReLU; E_action 6->32+ReLU; token 96; "
              "GRU(96->64); head 64->128+ReLU->30; sequence length 33; readout index 32")
    if name == MODEL_A:
        return common + "; all 33 positions are current_token"
    if name == MODEL_B:
        return common + "; left-padded history j<t then current_token at index 32"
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


def forward_batch(model: MatchedDynamicsModel, fold: dict, idx: torch.Tensor) -> torch.Tensor:
    context = fold["context"][idx]
    decision = fold["decision"][idx]
    if context.size(1) != model.history_window:
        raise ValueError("dataset context width does not match model history_window")
    return model(
        context[:, :, 0:PROPRIO_DIM],
        context[:, :, PROPRIO_DIM + 6:PROPRIO_DIM + 6 + ACTION_DIM],
        fold["mask"][idx],
        decision[:, 0:PROPRIO_DIM],
        decision[:, PROPRIO_DIM:PROPRIO_DIM + ACTION_DIM],
    )


def masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    w = valid.to(pred.dtype).unsqueeze(-1)
    denom = (w.sum() * pred.size(-1)).clamp(min=1.0)
    return ((pred - target) ** 2 * w).sum() / denom


@torch.no_grad()
def predict(model: nn.Module, fold: dict, batch_size: int = 512,
            device: str = "cpu") -> torch.Tensor:
    model.eval().to(device)
    fold = {k: v.to(device) for k, v in fold.items()}
    n = fold["decision"].size(0)
    outs = []
    for i in range(0, n, batch_size):
        idx = torch.arange(i, min(i + batch_size, n), device=device)
        outs.append(forward_batch(model, fold, idx).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def eval_loss(model: nn.Module, fold: dict, batch_size: int = 512,
              device: str = "cpu") -> float:
    model.eval().to(device)
    fold = {k: v.to(device) for k, v in fold.items()}
    n = fold["decision"].size(0)
    sse = 0.0
    terms = 0
    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        idx = torch.arange(sl.start, sl.stop, device=device)
        pred = forward_batch(model, fold, idx)
        tgt = fold["target"][sl]
        val = fold["valid"][sl]
        w = val.to(pred.dtype).unsqueeze(-1)
        sse += float((((pred - tgt) ** 2) * w).sum().item())
        terms += int(w.sum().item()) * pred.size(-1)
    return sse / max(terms, 1)


def compute_metrics(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                    target_mean: torch.Tensor, target_std: torch.Tensor) -> dict:
    """Transition-aggregate metrics; raw scales are reconstructed with train stats."""
    v = valid.bool()
    p = pred[v].double()
    t = target[v].double()
    mu = target_mean.double()
    sd = target_std.double()
    p_raw = p * sd + mu
    t_raw = t * sd + mu
    mse_n = float(((p - t) ** 2).mean().item())
    mse_raw = float(((p_raw - t_raw) ** 2).mean().item())
    ss_res = float(((p_raw - t_raw) ** 2).sum().item())
    tbar = t_raw.mean(dim=0, keepdim=True)
    ss_tot = float(((t_raw - tbar) ** 2).sum().item())
    per_dim_mse_n = ((p - t) ** 2).mean(dim=0)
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
        "mae_normalized": float((p - t).abs().mean().item()),
        "mse_raw": mse_raw,
        "rmse_raw": float(math.sqrt(mse_raw)),
        "mae_raw": float((p_raw - t_raw).abs().mean().item()),
        "r2_raw_overall": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "per_dim_mse_normalized": per_dim_mse_n.tolist(),
        "per_dim_mse_raw": per_dim_mse_raw.tolist(),
        "per_dim_mae_raw": per_dim_mae_raw.tolist(),
        "per_dim_r2_raw": per_dim_r2.tolist(),
        "per_sample_mse_normalized": per_sample_mse_n,
    }


def jsonable_metrics(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "per_sample_mse_normalized"}


def _raw_targets(pred: torch.Tensor, target: torch.Tensor,
                 target_mean: torch.Tensor, target_std: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (pred.double() * target_std.double() + target_mean.double(),
            target.double() * target_std.double() + target_mean.double())


def environment_metrics(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor,
                        episode_index: torch.Tensor, episode_ids: list[str],
                        target_mean: torch.Tensor, target_std: torch.Tensor) -> list[dict]:
    out = []
    v_all = valid.bool()
    epi = episode_index.long()
    p_raw_all, t_raw_all = _raw_targets(pred, target, target_mean, target_std)
    for e, eid in enumerate(episode_ids):
        sel = v_all & (epi == e)
        if not bool(sel.any()):
            raise RuntimeError("test environment %s has no valid transitions" % eid)
        p = pred.double()[sel]
        t = target.double()[sel]
        p_raw = p_raw_all[sel]
        t_raw = t_raw_all[sel]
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


def environment_dimension_metrics(pred: torch.Tensor, target: torch.Tensor,
                                  valid: torch.Tensor, episode_index: torch.Tensor,
                                  episode_ids: list[str], target_mean: torch.Tensor,
                                  target_std: torch.Tensor) -> list[dict]:
    out = []
    v_all = valid.bool()
    epi = episode_index.long()
    p_raw_all, t_raw_all = _raw_targets(pred, target, target_mean, target_std)
    for e, eid in enumerate(episode_ids):
        sel = v_all & (epi == e)
        p_raw = p_raw_all[sel]
        t_raw = t_raw_all[sel]
        mse = ((p_raw - t_raw) ** 2).mean(dim=0)
        mae = (p_raw - t_raw).abs().mean(dim=0)
        tbar = t_raw.mean(dim=0, keepdim=True)
        r2 = 1.0 - ((p_raw - t_raw) ** 2).sum(dim=0) / \
            ((t_raw - tbar) ** 2).sum(dim=0).clamp(min=1e-30)
        for dim in range(TARGET_DIM):
            out.append({
                "episode_id": eid, "dim": dim,
                "mse_raw": float(mse[dim].item()),
                "mae_raw": float(mae[dim].item()),
                "r2_raw": float(r2[dim].item()),
            })
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, episode_ids: list[str],
                     n_boot: int = 10000, seed: int = 20260702,
                     boot_indices: np.ndarray | None = None) -> dict:
    """Environment-level paired bootstrap of d = MSE_A - MSE_B (positive = B better)."""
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
    ratio = d / np.where(np.abs(a) > 1e-30, a, np.nan)
    mean_a = float(a.mean())
    mean_b = float(b.mean())
    mean_d = float(d.mean())
    ci_d = np.percentile(boot_d, [2.5, 97.5]).tolist()
    ci_rel = np.nanpercentile(boot_rel * 100.0, [2.5, 97.5]).tolist()
    p_one = float((1.0 + float((boot_d <= 0.0).sum())) / (float(n_boot) + 1.0))
    p_two = float(min(1.0, 2.0 * min(p_one, 1.0 - p_one)))
    order = np.argsort(-d)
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
        "n_environments_a_better": int((d < 0).sum()),
        "fraction_environments_b_better": float((d > 0).mean()),
        "mean_per_environment_improvement_ratio": float(np.nanmean(ratio)),
        "median_per_environment_improvement_ratio": float(np.nanmedian(ratio)),
        "min_per_environment_improvement_ratio": float(np.nanmin(ratio)),
        "max_per_environment_improvement_ratio": float(np.nanmax(ratio)),
        "fraction_environments_positive_ratio": float(np.nanmean((ratio > 0).astype(np.float64))),
        "negative_gain_environments": [
            {
                "episode_id": episode_ids[i],
                "mse_a": float(a[i]), "mse_b": float(b[i]),
                "improvement_a_minus_b": float(d[i]),
                "improvement_ratio": float(ratio[i]),
            }
            for i in range(n) if d[i] <= 0.0
        ],
        "per_environment": [
            {
                "episode_id": eid,
                "mse_a": float(av), "mse_b": float(bv),
                "improvement_a_minus_b": float(av - bv),
                "improvement_ratio": float((av - bv) / av) if av > 0 else None,
                "b_better": bool(bv < av),
            }
            for eid, av, bv in zip(episode_ids, a.tolist(), b.tolist())
        ],
        "largest_gain_episode_ids": [episode_ids[i] for i in order[:5]],
        "smallest_gain_episode_ids": [episode_ids[i] for i in order[-5:]],
    }


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    den = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else float("nan")


def rankdata(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    ranks[order] = np.arange(1, x.size + 1, dtype=np.float64)
    sx = x[order]
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and sx[j] == sx[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = ranks[order[i:j]].mean()
        i = j
    return ranks


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(rankdata(x), rankdata(y))


def json_dump(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=True)
