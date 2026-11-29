#!/usr/bin/env python3
"""M3.2.4: cache Qwen3-VL-4B spatial visual tokens for every frozen episode.

Writes <out>/<episode_id>.npz with
    visual   (T, 64, 2560) float16   spatial 8x8 pooled tokens, NOT mean pooled
    language (2560,) float16         sentence embedding (single instruction)
    frame    (T,) int64              RGB frame index actually used

Resumable: an existing npz with the right T is skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default=str(ROOT / "data" / "m3_2_4" / "frozen_manifest.json"))
ap.add_argument("--data-root", default=str(ROOT / "data" / "m3_2_3_perturb"))
ap.add_argument("--out", default=str(ROOT / "data" / "m3_2_4" / "feat"))
ap.add_argument("--vlm", default="/home/student4/models/Qwen3-VL-4B-Instruct")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--grid", type=int, default=8)
ap.add_argument("--limit", type=int, default=0, help="only the first N episodes")
ap.add_argument("--episodes", default="", help="comma separated episode ids")
a = ap.parse_args()

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from qwen3vl_backbone import Qwen3VLBackbone  # noqa: E402

OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
entries = manifest["episode_list"]
if a.episodes:
    wanted = set(a.episodes.split(","))
    entries = [e for e in entries if e["episode_id"] in wanted]
if a.limit:
    entries = entries[: a.limit]

backbone = Qwen3VLBackbone(a.vlm, dtype=torch.bfloat16, grid=a.grid, device=a.device)
print("BACKBONE_LOADED", backbone.param_stats(), flush=True)

report = []
for entry in entries:
    ep_id = entry["episode_id"]
    ep_dir = Path(a.data_root) / entry["relative_path"]
    dst = OUT / (ep_id + ".npz")
    frames = sorted((ep_dir / "rgb").glob("*.jpg"))
    T = len(frames)
    if dst.is_file():
        try:
            with np.load(dst) as old:
                if old["visual"].shape[0] == T:
                    print("SKIP", ep_id, T, flush=True)
                    report.append({"episode_id": ep_id, "status": "cached", "T": T})
                    continue
        except Exception:
            pass
    meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
    instruction = meta.get("instruction", "Insert the peg into the hole.")
    t0 = time.time()
    chunks = []
    language = None
    for i in range(0, T, a.batch):
        imgs = [Image.open(p).convert("RGB") for p in frames[i:i + a.batch]]
        feats = backbone(imgs, instruction)
        chunks.append(feats.visual_tokens.detach().to(torch.float16).cpu().numpy())
        if language is None:
            language = feats.language[0].detach().to(torch.float16).cpu().numpy()
    visual = np.concatenate(chunks, 0)[:T]
    np.savez_compressed(dst, visual=visual, language=language, frame=np.arange(T, dtype=np.int64))
    secs = round(time.time() - t0, 1)
    size = os.path.getsize(dst)
    print("CACHED %s visual=%s bytes=%d seconds=%.1f" % (ep_id, visual.shape, size, secs), flush=True)
    report.append({"episode_id": ep_id, "status": "computed", "T": int(visual.shape[0]),
                   "shape": list(visual.shape), "bytes": size, "seconds": secs})

(OUT / "extract_report.json").write_text(json.dumps({
    "vlm": a.vlm, "grid": a.grid, "device": a.device, "episodes": report,
    "computed": sum(1 for r in report if r["status"] == "computed"),
    "cached": sum(1 for r in report if r["status"] == "cached"),
}, indent=1), encoding="utf-8")
print("EXTRACT_DONE computed=%d cached=%d" % (
    sum(1 for r in report if r["status"] == "computed"),
    sum(1 for r in report if r["status"] == "cached")))
