#!/usr/bin/env python3
"""Adaptive VLA: frozen Qwen3-VL backbone + proprio + GRU + innovation-gated action head."""
from __future__ import annotations

import torch
import torch.nn as nn

from innovation_predictor import InnovationPredictor
from qwen3vl_backbone import Qwen3VLBackbone
from temporal_context import TemporalContext


class AdaptiveVLA(nn.Module):
    def __init__(self, vlm_path: str, use_backbone: bool = True, device: str = "cuda:1",
                 dtype=torch.bfloat16, grid: int = 8, proprio_dim: int = 30,
                 act_dim: int = 6, hidden: int = 512, frozen_features: bool = False):
        super().__init__()
        self.act_dim = act_dim
        self.proprio_dim = proprio_dim
        self.backbone = None
        if use_backbone:
            self.backbone = Qwen3VLBackbone(vlm_path, dtype=dtype, grid=grid, device=device)
            vis_dim = int(self.backbone.hidden or self.backbone.model.config.text_config.hidden_size)
        else:                      # offline cached-feature mode
            vis_dim = 2048
        self.vis_dim = vis_dim
        self.frozen_features = frozen_features
        self.vis_proj = nn.Sequential(nn.Linear(vis_dim, hidden), nn.GELU())
        self.lang_proj = nn.Sequential(nn.Linear(vis_dim, hidden), nn.GELU())
        self.spatial_pool = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())
        self.proprio_enc = nn.Sequential(nn.Linear(proprio_dim, 256), nn.ReLU(),
                                         nn.Linear(256, hidden), nn.GELU())
        self.temporal = TemporalContext(in_dim=hidden, hidden=hidden, layers=1)
        self.innov = InnovationPredictor(hidden, act_dim, hidden, proprio_dim)
        self.innov_proj = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())
        self.actor = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                   nn.Linear(hidden, act_dim))
        self.critic = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(),
                                    nn.Linear(hidden, 1))
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    # ---------- feature path ----------
    def encode(self, visual_tokens, language):
        # backbone runs in bf16; the trainable heads are fp32 -> cast once here
        visual_tokens = visual_tokens.float()
        language = language.float()
        vt = self.vis_proj(visual_tokens)            # (B, P*P, H)
        spatial = self.spatial_pool(vt.mean(dim=1))  # (B, H) keep-then-pool over grid
        lang = self.lang_proj(language)              # (B, H)
        return spatial, lang, vt

    def forward(self, proprio_seq, visual_tokens, language, action_prev):
        """proprio_seq: (B,T,30); visual_tokens: (B,P*P,D); language: (B,D); action_prev: (B,6)

        Returns dict with action (mean), value, predicted effects and the
        innovation-gated context used for the action.
        """
        B, T, _ = proprio_seq.shape
        spatial, lang, vt = self.encode(visual_tokens, language)
        p = self.proprio_enc(proprio_seq)                       # (B,T,H)
        fused_seq = p + (spatial + lang).unsqueeze(1)           # broadcast multimodal into each step
        ctx, h = self.temporal(fused_seq)
        obs_feat = ctx + spatial + lang
        pred = self.innov(obs_feat, action_prev)
        # innovation signal at inference: model's own predicted uncertainty + effect magnitude
        innov_embed = torch.cat([pred["d_ee"], pred["d_proprio"][:, :5],
                                 pred["contact_logit"].unsqueeze(-1),
                                 pred["progress"].unsqueeze(-1),
                                 pred["jam_logit"].unsqueeze(-1)], dim=-1)
        innov_embed = self.innov_proj(torch.nn.functional.pad(innov_embed, (0, self.temporal.hidden - innov_embed.shape[-1])))
        ctx_adapted = self.temporal.apply_innovation(ctx, innov_embed)
        joint = torch.cat([ctx_adapted, obs_feat], dim=-1)
        action = self.actor(joint)
        value = self.critic(joint).squeeze(-1)
        return {"action": action, "value": value, "log_std": self.log_std,
                "pred": pred, "context": ctx_adapted, "context_raw": ctx,
                "innovation_embed": innov_embed}

    def n_params(self):
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"trainable": tot,
                "backbone_total": (self.backbone.param_stats() if self.backbone is not None else None)}