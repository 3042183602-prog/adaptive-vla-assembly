#!/usr/bin/env python3
"""Smoke: load frozen Qwen3-VL-4B, forward a real 256x256 frame, fuse 30-D proprio,
run GRU + innovation predictor + 6-D action head, print real numbers."""
import sys, os, json, glob, time
sys.path.insert(0, "/home/student4/adaptive_vla_assembly/models")
import torch, numpy as np
from PIL import Image

from adaptive_vla import AdaptiveVLA

VL = "/home/student4/models/Qwen3-VL-4B-Instruct"
DATA = "/home/student4/adaptive_vla_assembly/data/real_rgb_5ep"
OUT = "/home/student4/m3_2_1"
os.makedirs(OUT, exist_ok=True)
dev = "cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")
free = torch.cuda.mem_get_info(torch.device(dev))[0] / 1e9 if dev != "cpu" else 0
print("DEVICE", dev, "free_GB", round(free, 2))

t0 = time.time()
m = AdaptiveVLA(VL, use_backbone=True, device=dev, dtype=torch.bfloat16, grid=8).to(dev)
print("LOAD_S", round(time.time() - t0, 1))
print("PARAMS", json.dumps(m.n_params()["backbone_total"]), "trainable_head", m.n_params()["trainable"])

eps = sorted([d for d in os.listdir(DATA) if d.startswith("ep_")])
frames = sorted(glob.glob(os.path.join(DATA, eps[0], "rgb", "*.jpg")))[:4]
imgs = [Image.open(f).convert("RGB") for f in frames]
instruction = "Insert the peg into the hole."

t1 = time.time()
feat = m.backbone(imgs, instruction)
print("VIS_TOKENS", tuple(feat.visual_tokens.shape), "LANG", tuple(feat.language.shape), "FWD_S", round(time.time() - t1, 2))

T = 4
proprio_seq = torch.zeros(len(imgs), T, 30, device=dev)
action_prev = torch.zeros(len(imgs), 6, device=dev)
out = m(proprio_seq, feat.visual_tokens.to(dev), feat.language.to(dev), action_prev)
print("ACTION", tuple(out["action"].shape), "value", tuple(out["value"].shape))
print("ACTION_SAMPLE", [round(float(x), 4) for x in out["action"][0].detach().float().cpu()])
print("ACTOR_DIFF_ACROSS_INPUTS", float((out["action"][0] - out["action"][1]).abs().max()))
print("CTX_NORM", round(float(out["context"][0].float().norm()), 4), "RAW", round(float(out["context_raw"][0].float().norm()), 4))
print("INNOV_DIFF", round(float((out["context"][0] - out["context_raw"][0]).float().abs().max()), 6))
print("PRED", {k: tuple(v.shape) for k, v in out["pred"].items()})
print("PEAK_GPU_GB", round(torch.cuda.max_memory_allocated(torch.device(dev)) / 1e9, 2) if dev != "cpu" else 0)

# save one cached feature tensor as evidence
torch.save({"visual_tokens": feat.visual_tokens.to("cpu"), "language": feat.language.to("cpu"),
            "frames": frames, "instruction": instruction}, os.path.join(OUT, "feat_smoke.pt"))
json.dump({"device": dev, "free_gb": round(free, 2), "vis_shape": list(feat.visual_tokens.shape),
           "lang_shape": list(feat.language.shape), "action": out["action"][0].detach().float().cpu().tolist(),
           "params": m.n_params(), "peak_gpu_gb": round(torch.cuda.max_memory_allocated(torch.device(dev)) / 1e9, 2) if dev != "cpu" else 0},
          open(os.path.join(OUT, "smoke.json"), "w"), indent=1)
print("SMOKE_OK")
