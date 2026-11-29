#!/usr/bin/env python3
"""Action-conditioned innovation predictor.

Given (fused observation, action) predict the next-step effects; the *innovation*
is the residual between prediction and the real next state, which is used as
supervision during training and as an adaptation signal at deployment.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class InnovationPredictor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int = 6, hidden: int = 256,
                 proprio_dim: int = 30):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.d_proprio = nn.Linear(hidden, proprio_dim)     # delta proprio (30)
        self.d_ee = nn.Linear(hidden, 3)                    # delta fingertip position
        self.contact = nn.Linear(hidden, 1)                 # contact state logit
        self.progress = nn.Linear(hidden, 1)                # insertion progress
        self.jam = nn.Linear(hidden, 1)                     # jam risk logit
        self.uncertainty = nn.Linear(hidden, 1)             # predicted |innovation| proxy

    def forward(self, obs_feat: torch.Tensor, action: torch.Tensor):
        z = self.trunk(torch.cat([obs_feat, action], dim=-1))
        return {"d_proprio": self.d_proprio(z), "d_ee": self.d_ee(z),
                "contact_logit": self.contact(z).squeeze(-1),
                "progress": self.progress(z).squeeze(-1),
                "jam_logit": self.jam(z).squeeze(-1),
                "uncertainty": torch.nn.functional.softplus(self.uncertainty(z)).squeeze(-1)}

    @staticmethod
    def innovation(pred: dict, actual: dict):
        """Residuals used both as loss target and as the adaptation signal."""
        return {"d_proprio": actual["d_proprio"] - pred["d_proprio"],
                "d_ee": actual["d_ee"] - pred["d_ee"],
                "contact": actual["contact_logit"] - pred["contact_logit"],
                "progress": actual["progress"] - pred["progress"]}
