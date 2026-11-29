#!/usr/bin/env python3
"""M3.4 adapter module: rebuild the trained innovation residual adapter for deployment."""
from __future__ import annotations

import torch
import torch.nn as nn


class ResidualAdapter(nn.Module):
    def __init__(self, innov_dim: int, proprio_dim: int, act_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(innov_dim + act_dim + proprio_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU())
        self.gate_head = nn.Linear(hidden, act_dim)
        self.delta_head = nn.Linear(hidden, act_dim)
        self.register_buffer("innov_mean", torch.zeros(innov_dim))
        self.register_buffer("innov_std", torch.ones(innov_dim))
        self.register_buffer("proprio_mean", torch.zeros(proprio_dim))
        self.register_buffer("proprio_std", torch.ones(proprio_dim))
        self.register_buffer("max_delta", torch.ones(act_dim))

    def forward(self, innov, a_base, proprio):
        z = (innov - self.innov_mean) / self.innov_std
        p = (proprio - self.proprio_mean) / self.proprio_std
        h = self.net(torch.cat([z, a_base, p], dim=-1))
        return torch.sigmoid(self.gate_head(h)), self.max_delta * torch.tanh(self.delta_head(h))


def load_adapter(path: str, device: str) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    proprio_dim = len(ck["proprio_mean"])
    model = ResidualAdapter(23, proprio_dim, 6, int(ck["hidden"]))
    model.load_state_dict(ck["state_dict"])
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return {"model": model, "arm": ck["arm"], "ckpt": ck,
            "offline": ck.get("offline", {}), "max_delta": ck.get("max_delta")}
