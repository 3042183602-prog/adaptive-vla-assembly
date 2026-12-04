#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-0 / Task 4 - convert M3.11.0 ZERITH episodes to a LeRobot dataset.

Read-only with respect to the source: nothing under data/m3_11_0 is touched.  The ZERITH contract is
written by configs/pi05_zerith.py and documented in feature_contract.json / action_contract.json.

Per frame we store, with the EXACT semantics established by scripts/audit_m3_11.py:
  observation.images.cam_a / cam_b  uint8 (384,384,3), the two exterior RGB views (JPEG decoded)
  observation.state                  float32 (30,)  the deployable 30-D proprio
  action                             float32 (6,)   the EXPERT POLICY action at this step
                                                     (action_policy, i.e. the pre-EMA PPO output)
  task                               the language instruction

Why action_policy and not action_ema: the policy's output is the quantity a cloned policy must
produce; the EMA is an environment-side filter (alpha=0.2, one update per control step) that is
applied at deployment by the same environment.  Storing action_ema would silently bake the filter
into the learned policy.  The audit measured action_ema[t] = 0.2*a_pol[t-1] + 0.8*a_ema[t-1] to 7e-8,
so the two are related exactly and the choice is documented, not guessed.

Depth is deliberately NOT converted: the first stage uses RGB, and the raw depth stays untouched in
the source tree (documented in camera_mapping.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

SRC = Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw"
OUT = Path.home() / "experiments/pi05_zerith_adapter"
PROMPT_DEFAULT = "insert the peg into the hole"


def load_rgb(p: Path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pick_from_splits(splits_path: str):
    """All successful episodes named by the split file, in a stable order with their split label."""
    s = json.loads(Path(splits_path).read_text())
    out = []
    for name in ("train", "val", "test_heldout"):
        for ep in s[name]:
            out.append((ep, {"train": "train", "val": "val", "test_heldout": "test"}[name]))
    return out


def pick_episodes(stage: str, which: list[str] | None, n: int, success_only: bool):
    """Default: n successful episodes spread over the tilt bands, alternating blocks."""
    eps = sorted([p for p in (SRC / stage).glob("ep_*") if p.is_dir()])
    if which:
        return [SRC / stage / w for w in which]
    chosen = []
    if success_only:
        by_band = {}
        for ep in eps:
            m = json.loads((ep / "meta.json").read_text())
            if m.get("success"):
                by_band.setdefault(m.get("band"), []).append(ep)
        bands = sorted(by_band)
        for i in range(n):
            b = bands[(i * len(bands)) // n]
            chosen.append(by_band[b][i % len(by_band[b])])
    else:
        idx = np.linspace(0, len(eps) - 1, n).round().astype(int)
        chosen = [eps[i] for i in idx]
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--episodes", nargs="*", default=None, help="explicit ep_XXX names")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--success-only", action="store_true", default=True)
    ap.add_argument("--repo-id", default="zerith/m3_11_0_peg_in_hole_smoke")
    ap.add_argument("--root", default=str(OUT / "datasets"))
    ap.add_argument("--prompt", default=PROMPT_DEFAULT)
    ap.add_argument("--use-videos", action="store_true",
                    help="store images as mp4 (default: PNG, lossless)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--from-splits", default=None,
                    help="convert exactly the successful episodes named by splits.json (train+val+test)")
    ap.add_argument("--assets-root", default=None,
                    help="unused placeholder; norm stats are written by compute_norm_stats.py")
    a = ap.parse_args()

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = Path(a.root) / a.repo_id
    if root.exists():
        if not a.overwrite:
            sys.exit(f"{root} exists; pass --overwrite to rebuild")
        import shutil
        shutil.rmtree(root)

    if a.from_splits:
        plan = pick_from_splits(a.from_splits)
        eps = [SRC / a.stage / name for name, _split in plan]
        split_of = {name: split for name, split in plan}
        a.n = len(eps)
        print("converting %d successful episodes from %s" % (len(eps), a.from_splits))
    else:
        eps = pick_episodes(a.stage, a.episodes, a.n, a.success_only)
        split_of = {}
    if not eps:
        sys.exit("no episodes selected")
    missing = [e.name for e in eps if not e.is_dir()]
    if missing:
        sys.exit("source episodes missing: %s" % missing[:5])
    first = np.load(eps[0] / "arrays.npz")
    H, W, C = load_rgb(eps[0] / "rgb/cam_a/f0000.jpg").shape
    s_dim = int(first["proprio"].shape[1])
    a_dim = int(first["action_policy"].shape[1])

    ds = LeRobotDataset.create(
        repo_id=a.repo_id,
        fps=15,
        root=root,
        robot_type="franka_zerith_h1_pro",
        features={
            "observation.images.cam_a": {"dtype": "image", "shape": (H, W, C),
                                         "names": ["height", "width", "channel"]},
            "observation.images.cam_b": {"dtype": "image", "shape": (H, W, C),
                                         "names": ["height", "width", "channel"]},
            "observation.state": {"dtype": "float32", "shape": (s_dim,),
                                  "names": ["state"]},
            "action": {"dtype": "float32", "shape": (a_dim,), "names": ["action"]},
        },
        use_videos=a.use_videos,
        image_writer_threads=4 if not a.use_videos else 0,
        image_writer_processes=0,
    )

    index = {"repo_id": a.repo_id, "root": str(root), "stage": a.stage, "fps": 15,
             "prompt": a.prompt, "use_videos": bool(a.use_videos),
             "state_dim": s_dim, "action_dim": a_dim, "image_shape": [H, W, C],
             "episodes": []}
    for ep in eps:
        A = np.load(ep / "arrays.npz")
        meta = json.loads((ep / "meta.json").read_text())
        T = int(A["proprio"].shape[0])
        st = A["proprio"].astype(np.float32)
        ac = A["action_policy"].astype(np.float32)
        for t in range(T):
            frame = {
                "observation.images.cam_a": load_rgb(ep / "rgb/cam_a" / ("f%04d.jpg" % t)),
                "observation.images.cam_b": load_rgb(ep / "rgb/cam_b" / ("f%04d.jpg" % t)),
                "observation.state": st[t],
                "action": ac[t],
                "task": a.prompt,
            }
            ds.add_frame(frame)
        ds.save_episode()
        index["episodes"].append({
            "lerobot_episode_index": len(index["episodes"]),
            "source_episode": ep.name, "split": split_of.get(ep.name),
            "steps": T, "success": bool(meta.get("success")),
            "block": meta.get("block"), "band": meta.get("band"),
            "tilt_measured_deg": meta.get("tilt_measured_deg"),
            "offset_mm": meta.get("offset_mm_requested"),
            "seed": meta.get("seed"),
            "arrays_sha256": sha256_file(ep / "arrays.npz"),
            "rgb_sha256_first_cam_a": sha256_file(ep / "rgb/cam_a/f0000.jpg"),
        })
        print("converted %s -> episode %d (%d steps, success=%s, block=%s, band=%s)"
              % (ep.name, len(index["episodes"]) - 1, T, meta.get("success"), meta.get("block"),
                 meta.get("band")), flush=True)
    index["n_episodes"] = len(index["episodes"])
    index["n_frames"] = int(sum(e["steps"] for e in index["episodes"]))
    index["episodes_per_split"] = {}
    for e in index["episodes"]:
        k = e.get("split") or "unassigned"
        index["episodes_per_split"][k] = index["episodes_per_split"].get(k, 0) + 1
    meta_path = root.parent / (root.name + "_source_index.json")
    meta_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    print("WROTE", meta_path)
    print("dataset root:", root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
