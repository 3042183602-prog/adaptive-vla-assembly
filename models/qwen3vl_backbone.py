#!/usr/bin/env python3
"""Frozen Qwen3-VL-4B backbone with *spatial* visual features + language features.

Design notes
- The VLM is loaded once in bf16 and fully frozen (requires_grad=False). Only the
  heads in adaptive_vla.py are trained.
- We do NOT collapse the image into a single pooled vector: the visual tokens are
  reshaped to their (h, w) grid from image_grid_thw and adaptive-average-pooled to
  a P x P grid, so the downstream policy keeps coarse spatial information.
- Language features are the mean of the *text* token hidden states (image tokens
  excluded), which is a sentence-level embedding conditioned on the same forward.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class VLMFeatures:
    visual_tokens: torch.Tensor   # (B, P*P, D) spatial visual tokens
    language: torch.Tensor        # (B, D)    sentence embedding
    grid: torch.Size


class Qwen3VLBackbone(nn.Module):
    def __init__(self, path: str, dtype: torch.dtype = torch.bfloat16, grid: int = 8,
                 trust_remote_code: bool = True, device: str = "cuda:1"):
        super().__init__()
        from transformers import AutoModelForVision2Seq, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=trust_remote_code)
        self.model = AutoModelForVision2Seq.from_pretrained(
            path, dtype=dtype, trust_remote_code=trust_remote_code, device_map=None,
            low_cpu_mem_usage=True)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device
        self.model.to(device)
        self.grid = int(grid)
        self.image_token_id = self._image_token_id()
        cfg = self.model.config
        self.hidden = int(getattr(cfg.text_config, "hidden_size", 0)) or int(getattr(cfg, "hidden_size", 0))

    def _image_token_id(self):
        for name in ("image_token_id", "image_token_index"):
            v = getattr(self.model.config, name, None)
            if isinstance(v, int):
                return v
        v = getattr(self.model.config, "image_token_id", None)
        return v

    @torch.no_grad()
    def forward(self, images: list, instruction: str) -> VLMFeatures:
        # Manual prompt (no chat template): Qwen3-VL expects the vision placeholders
        # in the text; this also avoids jinja template incompatibilities.
        texts = [
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            + instruction + "<|im_end|>\n<|im_start|>assistant\n"
            for _ in images]
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to(self.device)
        out = self.model(**inputs, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states[-1]                      # (B, T, D)
        D = hs.shape[-1]
        ids = inputs["input_ids"]
        if self.image_token_id is None:
            img_mask = torch.zeros_like(ids, dtype=torch.bool)
        else:
            img_mask = ids == int(self.image_token_id)
        grids = inputs.get("image_grid_thw", None)
        visual_batches, lang_rows = [], []
        for b in range(hs.shape[0]):
            v = hs[b][img_mask[b]]
            if v.shape[0] == 0:
                v = hs[b].mean(dim=0, keepdim=True)
            hw = None
            if grids is not None and len(grids) > 0:
                g = grids[min(b, len(grids) - 1)].tolist()
                t, gh, gw = int(g[0]), int(g[1]), int(g[2])
                m = int(getattr(self.model.config.vision_config, "spatial_merge_size", 2) or 2)
                hw = (max(1, gh // m), max(1, gw // m))
            P = self.grid
            if hw is not None and hw[0] * hw[1] <= v.shape[0]:
                vv = v[: hw[0] * hw[1]].reshape(1, hw[0], hw[1], D).permute(0, 3, 1, 2)
                vv = torch.nn.functional.adaptive_avg_pool2d(vv.float(), (P, P))
                vv = vv.permute(0, 2, 3, 1).reshape(P * P, D).to(hs.dtype)
            else:
                n = v.shape[0]
                vv = v[: (n // P) * P].reshape(P, n // P, D).mean(dim=1) if (n // P) > 0 else v.mean(0, keepdim=True).repeat(P, 1, 1).reshape(-1, D)
            visual_batches.append(vv)
            txt = hs[b][~img_mask[b]]
            lang_rows.append((txt.mean(dim=0) if txt.shape[0] else v.mean(dim=0)))
        return VLMFeatures(visual_tokens=torch.stack(visual_batches), language=torch.stack(lang_rows),
                           grid=torch.Size([P, P, D]))

    def param_stats(self):
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "dtype": str(next(self.model.parameters()).dtype)}