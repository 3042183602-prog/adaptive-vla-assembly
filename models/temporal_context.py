#!/usr/bin/env python3
"""GRU history context with innovation-driven state update."""
from __future__ import annotations

import torch
import torch.nn as nn


class TemporalContext(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, layers: int = 1):
        super().__init__()
        self.hidden = hidden
        self.gru = nn.GRU(in_dim, hidden, num_layers=layers, batch_first=True)
        self.innov_to_gate = nn.Sequential(nn.Linear(hidden, hidden), nn.Sigmoid())
        self.innov_to_state = nn.Linear(hidden, hidden)

    def forward(self, fused_seq: torch.Tensor, h0=None):
        """fused_seq: (B, T, in_dim) -> (context (B,H), h_n)"""
        out, h_n = self.gru(fused_seq, h0)
        return h_n[-1], h_n

    def apply_innovation(self, context: torch.Tensor, innovation_embed: torch.Tensor):
        """Innovation modifies the GRU context (not a plain concat).

        context <- context + gate(innovation) * W(innovation)
        The gate decides *how much* the mismatch between prediction and reality
        rewrites the internal context, which is what later feeds the action head.
        """
        gate = self.innov_to_gate(innovation_embed)
        delta = self.innov_to_state(innovation_embed)
        return context + gate * delta
