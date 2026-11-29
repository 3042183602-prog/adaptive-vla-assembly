#!/usr/bin/env python3
"""Action- and vision-conditioned innovation predictor (M3.2.4 rewrite).

What changed against the audited M3.2.2 version
-----------------------------------------------
1.  Actions are the *real* recorded 6-D env actions. The old training script fed
    zeros into the action input, which silently removed the conditioning signal.
2.  Visual features keep their 64 spatial tokens (8x8 grid). They are projected,
    given a learned 2-D position embedding, mixed by two transformer layers and
    read out by a *learned attention query*. There is no global mean pooling.
3.  The rotational part of the state is a *relative rotation* (rotation vector of
    q_{t+1} * q_t^-1), not a component-wise quaternion difference.
4.  Normalisation statistics are supplied by the caller and are computed from the
    train split only (see scripts/train_innovation.py).
5.  The 6-D prev_actions block is an EMA of the issued action (alpha = 0.2,
    verified to 7e-8 in data/m3_2_4/transition_audit.json). It is therefore an
    input only, never a target, and there is no head for it.
6.  No contact / jam / progress heads: this dataset has no verifiable labels for
    them, so those outputs are deliberately not trained or reported.

Arms (identical trunk and budget, different input sets)
    A  zero-delta            (no parameters, implemented in the evaluator)
    B  proprio only
    C  proprio + action
    D  proprio + action + 64 spatial visual tokens
    E  D with the visual tokens rolled inside the episode (scrambled control)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn

TARGET_LAYOUT = ("d_joint_pos[7],d_joint_vel[7],fingertip_rotvec[3],"
                 "d_ee_linvel[3],d_ee_angvel[3]")


@dataclass
class PredictorConfig:
    arm: str = "C"
    proprio_dim: int = 30
    action_dim: int = 6
    target_dim: int = 23
    hidden: int = 256
    trunk_depth: int = 2
    use_action: bool = True
    use_vision: bool = False
    vis_tokens: int = 64
    vis_dim: int = 2560
    vis_d: int = 128
    vis_heads: int = 4
    vis_layers: int = 2
    vis_dropout: float = 0.0
    dropout: float = 0.0

    @staticmethod
    def for_arm(arm: str, **overrides) -> "PredictorConfig":
        arm = arm.upper()
        base = dict(arm=arm, use_action=arm in ("C", "D", "E"),
                    use_vision=arm in ("D", "E"))
        base.update(overrides)
        return PredictorConfig(**base)

    def to_dict(self) -> dict:
        return asdict(self)


class SpatialVisualEncoder(nn.Module):
    """Keep all 64 visual tokens; mix them with attention, read out with a query."""

    def __init__(self, cfg: PredictorConfig):
        super().__init__()
        side = int(round(cfg.vis_tokens ** 0.5))
        if side * side != cfg.vis_tokens:
            raise ValueError("vis_tokens must be a perfect square, got %d" % cfg.vis_tokens)
        self.side = side
        self.proj = nn.Linear(cfg.vis_dim, cfg.vis_d)
        self.pos = nn.Parameter(torch.zeros(1, cfg.vis_tokens, cfg.vis_d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.vis_d, nhead=cfg.vis_heads, dim_feedforward=2 * cfg.vis_d,
            dropout=cfg.vis_dropout, batch_first=True, norm_first=True,
            activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.vis_layers)
        self.norm = nn.LayerNorm(cfg.vis_d)
        self.query = nn.Parameter(torch.zeros(1, 1, cfg.vis_d))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.out = nn.Linear(cfg.vis_d, cfg.vis_d)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, 64, vis_dim) -> (B, vis_d)"""
        h = self.proj(tokens) + self.pos
        h = self.encoder(h)
        h = self.norm(h)
        q = self.query.expand(h.shape[0], -1, -1)
        attn = torch.softmax((q @ h.transpose(1, 2)) / (h.shape[-1] ** 0.5), dim=-1)
        pooled = (attn @ h).squeeze(1)
        return self.out(pooled)


class InnovationPredictor(nn.Module):
    """Predicts the 23-D physical state delta of one control step."""

    def __init__(self, cfg: PredictorConfig):
        super().__init__()
        self.cfg = cfg
        self.proprio_enc = nn.Sequential(
            nn.Linear(cfg.proprio_dim, cfg.hidden), nn.ReLU(),
            nn.Linear(cfg.hidden, cfg.hidden), nn.ReLU(),
        )
        feat_dim = cfg.hidden
        if cfg.use_action:
            self.action_enc = nn.Sequential(
                nn.Linear(cfg.action_dim, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
            )
            feat_dim += 64
        if cfg.use_vision:
            self.visual_enc = SpatialVisualEncoder(cfg)
            feat_dim += cfg.vis_d
        layers = []
        for _ in range(max(1, cfg.trunk_depth)):
            layers += [nn.Linear(feat_dim, cfg.hidden), nn.ReLU()]
            if cfg.dropout > 0:
                layers.append(nn.Dropout(cfg.dropout))
            feat_dim = cfg.hidden
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(feat_dim, cfg.target_dim)

    def forward(self, proprio: torch.Tensor, action=None, visual=None) -> dict:
        feats = [self.proprio_enc(proprio)]
        if self.cfg.use_action:
            if action is None:
                raise ValueError("this arm requires the action input")
            feats.append(self.action_enc(action))
        if self.cfg.use_vision:
            if visual is None:
                raise ValueError("this arm requires the visual input")
            feats.append(self.visual_enc(visual))
        z = self.trunk(torch.cat(feats, dim=-1))
        return {"delta": self.head(z)}

    def param_count(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        parts = {"total": int(total)}
        for name in ("proprio_enc", "action_enc", "visual_enc", "trunk", "head"):
            mod = getattr(self, name, None)
            if mod is not None:
                parts[name] = int(sum(p.numel() for p in mod.parameters()))
        return parts


def build_predictor(cfg: PredictorConfig) -> InnovationPredictor:
    return InnovationPredictor(cfg)


def zero_delta_predictor(target_dim: int = 23) -> torch.nn.Module:
    """Arm A: always predicts no state change. Kept as a module for uniform code."""

    class _Zero(nn.Module):
        def __init__(self):
            super().__init__()
            self.target_dim = target_dim
            self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, proprio=None, action=None, visual=None) -> dict:
            ref = proprio if proprio is not None else self.dummy
            return {"delta": torch.zeros(ref.shape[0], self.target_dim, device=ref.device)}

        def param_count(self) -> dict:
            return {"total": 0}

    return _Zero()
