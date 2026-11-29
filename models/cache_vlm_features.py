#!/usr/bin/env python3
"""Task1: cache Qwen3-VL features for every real RGB frame (resumable).

Per episode -> <out>/ep_XXX.npz with:
  visual (T,64,2560) float16   spatial 8x8 visual tokens
  language (2560,)  float16    sentence embedding (same instruction for all steps)
  frame (T,) int64             source RGB index (time correspondence)
  proprio (T,30), action (T,6), privileged (T,24), reward, success_step, step
Existing npz with the right shapes is skipped (resume).
"""
from __future__ import annotations
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from PIL import Image
from qwen3vl_backbone import Qwen3VLBackbone

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/home/student4/adaptive_vla_assembly/data/real_rgb_5ep")
ap.add_argument("--out", default="/home/student4/m3_2_2/feat_cache")
ap.add_argument("--vlm", default="/home/student4/models/Qwen3-VL-4B-Instruct")
ap.add_argument("--device", default="cuda:1")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
eps = sorted(d for d in os.listdir(a.data) if d.startswith("ep_"))
bb = Qwen3VLBackbone(a.vlm, dtype=torch.bfloat16, grid=8, device=a.device)
report = {"episodes": [], "device": a.device}
for ep in eps:
    src = np.load(os.path.join(a.data, ep, "arrays.npz"), allow_pickle=True)
    frames = sorted(os.listdir(os.path.join(a.data, ep, "rgb")))
    T = len(frames)
    meta = json.load(open(os.path.join(a.data, ep, "meta.json")))
    dst = os.path.join(a.out, ep + ".npz")
    if os.path.exists(dst):
        try:
            old = np.load(dst)
            if old["visual"].shape[0] == T:
                report["episodes"].append({"episode": ep, "status": "cached", "T": T})
                print("SKIP", ep, T); continue
        except Exception:
            pass
    instr = meta.get("instruction", "Insert the peg into the hole.")
    vis, lang = [], None
    t0 = time.time()
    for i in range(0, T, a.batch):
        chunk = frames[i:i + a.batch]
        imgs = [Image.open(os.path.join(a.data, ep, "rgb", f)).convert("RGB") for f in chunk]
        f = bb(imgs, instr)
        vis.append(f.visual_tokens.detach().to(torch.float16).cpu().numpy())
        if lang is None:
            lang = f.language[0].detach().to(torch.float16).cpu().numpy()
        if a.limit and i >= a.limit:
            break
    visual = np.concatenate(vis, 0)[:T]
    np.savez_compressed(dst, visual=visual, language=lang,
                        frame=np.arange(T, dtype=np.int64),
                        proprio=src["proprio"], action=src["action"],
                        privileged=src["privileged_state"], reward=src["reward"],
                        success_step=src["success_step"], step=src["step"],
                        terminated=src["terminated"], truncated=src["truncated"])
    sz = os.path.getsize(dst)
    report["episodes"].append({"episode": ep, "status": "computed", "T": int(visual.shape[0]),
                               "bytes": sz, "seconds": round(time.time() - t0, 1)})
    print("CACHED", ep, visual.shape, sz, round(time.time() - t0, 1), "s")
json.dump(report, open(os.path.join(a.out, "cache_report.json"), "w"), indent=1)
print("CACHE_DONE", json.dumps(report)[:400])
