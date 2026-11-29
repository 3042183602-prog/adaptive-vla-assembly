#!/usr/bin/env python3
"""M3.3 policies: VLA-BC and Adaptive VLA with a shared trunk.

Both policies consume exactly the same inputs (the frozen Qwen3-VL 64-token
visual features of the current frame, and the 30-D proprio of the current step)
and share identical trunk capacity. The ONLY architectural difference is whether
a real prediction-innovation vector rewrites the GRU hidden state before the
actor:

    t = 0 :  h_0 = GRU(x_0),            a_0 = actor([h_0, x_0])
    t > 0 :  innov_t = delta_{t-1->t} - predictor(s_{t-1}, a_{t-1})
             h_t   = GRU(x_t, h_{t-1})
             h'_t  = h_t + gate(innov_t) * W(innov_t)      # Adaptive only
             a_t   = actor([h'_t, x_t])

Causality: innov_t only uses the state at t-1, the action issued at t-1 and the
state at t. No future observation, no privileged_state, no reward, no success.

Modes (identical parameter count for "adaptive" and "control"):
    bc        : no innovation modules at all
    adaptive  : innovation modules receive the real innovation vector
    control   : innovation modules receive zeros (capacity control, not a policy
                the report claims anything about)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn

PROPRIO_DIM = 30
ACTION_DIM = 6
INNOV_DIM = 23
VIS_TOKENS = 64
VIS_DIM = 2560
MODES = ("bc", "adaptive", "control")


@dataclass
class PolicyConfig:
    mode: str = "bc"
    proprio_dim: int = PROPRIO_DIM
    action_dim: int = ACTION_DIM
    vis_tokens: int = VIS_TOKENS
    vis_dim: int = VIS_DIM
    vis_d: int = 128
    vis_layers: int = 1
    vis_heads: int = 4
    proprio_hidden: int = 256
    gru_hidden: int = 256
    actor_hidden: int = 256
    innov_dim: int = INNOV_DIM
    innov_hidden: int = 256
    dropout: float = 0.0

    @staticmethod
    def for_mode(mode: str, **overrides) -> "PolicyConfig":
        if mode not in MODES:
            raise ValueError("mode must be one of %s" % (MODES,))
        base = dict(mode=mode)
        base.update(overrides)
        return PolicyConfig(**base)

    def to_dict(self) -> dict:
        return asdict(self)


class VisualTokenEncoder(nn.Module):
    """64 spatial VLM tokens -> one vector (learned attention readout, no mean pooling)."""

    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        side = int(round(cfg.vis_tokens ** 0.5))
        if side * side != cfg.vis_tokens:
            raise ValueError("vis_tokens must be a perfect square")
        self.proj = nn.Linear(cfg.vis_dim, cfg.vis_d)
        self.pos = nn.Parameter(torch.zeros(1, cfg.vis_tokens, cfg.vis_d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.vis_d, nhead=cfg.vis_heads, dim_feedforward=2 * cfg.vis_d,
            dropout=cfg.dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.vis_layers)
        self.norm = nn.LayerNorm(cfg.vis_d)
        self.query = nn.Parameter(torch.zeros(1, 1, cfg.vis_d))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.out = nn.Linear(cfg.vis_d, cfg.vis_d)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.proj(tokens) + self.pos
        h = self.norm(self.encoder(h))
        q = self.query.expand(h.shape[0], -1, -1)
        attn = torch.softmax((q @ h.transpose(1, 2)) / (h.shape[-1] ** 0.5), dim=-1)
        return self.out((attn @ h).squeeze(1))


class InnovationGate(nn.Module):
    """Maps a 23-D real innovation into a context rewrite (gate * W(innov))."""

    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(cfg.innov_dim, cfg.innov_hidden), nn.GELU(),
            nn.Linear(cfg.innov_hidden, cfg.innov_hidden), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(cfg.innov_hidden, cfg.gru_hidden), nn.Sigmoid())
        self.state = nn.Linear(cfg.innov_hidden, cfg.gru_hidden)

    def forward(self, innov: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.embed(innov)
        return self.gate(e), self.state(e)


class VLAPolicy(nn.Module):
    def __init__(self, cfg: PolicyConfig):
        super().__init__()
        self.cfg = cfg
        self.visual_enc = VisualTokenEncoder(cfg)
        self.proprio_enc = nn.Sequential(
            nn.Linear(cfg.proprio_dim, cfg.proprio_hidden), nn.GELU(),
            nn.Linear(cfg.proprio_hidden, cfg.proprio_hidden), nn.GELU())
        fused_dim = cfg.vis_d + cfg.proprio_hidden
        self.gru = nn.GRUCell(fused_dim, cfg.gru_hidden)
        self.actor = nn.Sequential(
            nn.Linear(cfg.gru_hidden + fused_dim, cfg.actor_hidden), nn.GELU(),
            nn.Linear(cfg.actor_hidden, cfg.action_dim))
        self.use_innovation = cfg.mode in ("adaptive", "control")
        if self.use_innovation:
            self.innovation_gate = InnovationGate(cfg)
        # persistent normalisation buffers (train-split only, copied at save time)
        self.register_buffer("proprio_mean", torch.zeros(cfg.proprio_dim), persistent=True)
        self.register_buffer("proprio_std", torch.ones(cfg.proprio_dim), persistent=True)
        self.register_buffer("vis_mean", torch.zeros(cfg.vis_dim), persistent=True)
        self.register_buffer("vis_std", torch.ones(cfg.vis_dim), persistent=True)
        self.register_buffer("action_mean", torch.zeros(cfg.action_dim), persistent=True)
        self.register_buffer("action_std", torch.ones(cfg.action_dim), persistent=True)
        self.register_buffer("innov_mean", torch.zeros(cfg.innov_dim), persistent=True)
        self.register_buffer("innov_std", torch.ones(cfg.innov_dim), persistent=True)

    # ------------------------------------------------------------------ helpers
    def set_stats(self, **stats) -> None:
        with torch.no_grad():
            for name in ("proprio_mean", "proprio_std", "vis_mean", "vis_std",
                         "action_mean", "action_std", "innov_mean", "innov_std"):
                if name in stats and stats[name] is not None:
                    getattr(self, name).copy_(torch.as_tensor(stats[name], dtype=torch.float32))

    def encode_step(self, visual_tokens: torch.Tensor, proprio: torch.Tensor):
        v = self.visual_enc((visual_tokens - self.vis_mean) / self.vis_std)
        p = self.proprio_enc((proprio - self.proprio_mean) / self.proprio_std)
        return torch.cat([v, p], dim=-1)

    def normalise_innov(self, innov: torch.Tensor) -> torch.Tensor:
        return (innov - self.innov_mean) / self.innov_std

    def denormalize_action(self, a_norm: torch.Tensor) -> torch.Tensor:
        return a_norm * self.action_std + self.action_mean

    # ------------------------------------------------------------------- rollout
    def forward_sequence(self, visual: torch.Tensor, proprio: torch.Tensor,
                         innov: torch.Tensor | None = None) -> dict:
        """Teacher-forced rollout over one episode batch.

        visual  : (B, T, 64, D)
        proprio : (B, T, 30)
        innov   : (B, T, 23)  real innovation per step (zeros at t=0)
        returns normalised actions (B, T, 6) and diagnostics.
        """
        B, T = proprio.shape[0], proprio.shape[1]
        h = torch.zeros(B, self.cfg.gru_hidden, device=proprio.device, dtype=proprio.dtype)
        acts, ctx_delta, gates = [], [], []
        for t in range(T):
            x = self.encode_step(visual[:, t], proprio[:, t])
            h = self.gru(x, h)
            h_ctx = h
            if self.use_innovation:
                if self.cfg.mode == "control" or innov is None:
                    z = torch.zeros(B, self.cfg.innov_dim, device=proprio.device, dtype=proprio.dtype)
                else:
                    z = self.normalise_innov(innov[:, t])
                g, d = self.innovation_gate(z)
                h_ctx = h + g * d
                gates.append(g.mean(dim=-1))
                ctx_delta.append((h_ctx - h).norm(dim=-1))
            acts.append(self.actor(torch.cat([h_ctx, x], dim=-1)))
            if self.use_innovation:
                h = h_ctx  # the rewritten context is carried forward (deployment-consistent)
        out = {"action": torch.stack(acts, dim=1),
               "context_change": (torch.stack(ctx_delta, dim=1) if ctx_delta else None),
               "gate_mean": (torch.stack(gates, dim=1) if gates else None)}
        return out

    @torch.no_grad()
    def act_step(self, visual_tokens: torch.Tensor, proprio: torch.Tensor,
                 h: torch.Tensor, innov: torch.Tensor | None = None) -> dict:
        """Single deployment step. visual (1, 64, D), proprio (1, 30), h (1, H)."""
        x = self.encode_step(visual_tokens, proprio)
        h_new = self.gru(x, h)
        h_ctx = h_new
        gate = None
        if self.use_innovation:
            if self.cfg.mode == "control" or innov is None:
                z = torch.zeros(1, self.cfg.innov_dim, device=proprio.device, dtype=proprio.dtype)
            else:
                z = self.normalise_innov(innov)
            gate_raw, d = self.innovation_gate(z)
            h_ctx = h_new + gate_raw * d
            gate = gate_raw.mean(dim=-1)
        a_norm = self.actor(torch.cat([h_ctx, x], dim=-1))
        return {"action": self.denormalize_action(a_norm),
                "action_normalised": a_norm,
                "hidden": h_ctx,
                "context_change": (h_ctx - h_new).norm(dim=-1),
                "gate": gate}

    def param_count(self) -> dict:
        parts = {"total": int(sum(p.numel() for p in self.parameters()))}
        for name in ("visual_enc", "proprio_enc", "gru", "actor", "innovation_gate"):
            mod = getattr(self, name, None)
            if mod is not None:
                parts[name] = int(sum(p.numel() for p in mod.parameters()))
        return parts


def build_policy(cfg: PolicyConfig) -> VLAPolicy:
    return VLAPolicy(cfg)
