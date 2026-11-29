#!/usr/bin/env python3
"""M3.2.3 acceptance: read the collected perturbed episodes through the real
Dataset/DataLoader and report integrity + success statistics.

Nothing here fabricates data: it only reads what the collector wrote, builds a
symlink view so the existing flat RealTrajectoryDataset can address the nested
offset_*mm/tilt_*deg layout, and writes machine-readable reports.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

ROOT_DEFAULT = "/home/student4/m3_2_3_r5"
VIEW_DEFAULT = "/home/student4/m3_2_3_r5_view"
PROJECT_MODELS = "/home/student4/adaptive_vla_assembly/models"

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=ROOT_DEFAULT)
ap.add_argument("--view", default=VIEW_DEFAULT)
ap.add_argument("--batch-size", type=int, default=4)
ap.add_argument("--image-size", type=int, default=256)
ap.add_argument("--val-group", default="offset_0mm/tilt_5deg")
ap.add_argument("--test-group", default="offset_3mm/tilt_5deg")
a = ap.parse_args()

import sys

sys.path.insert(0, PROJECT_MODELS)
from real_dataset import RealTrajectoryDataset, validate_episode  # noqa: E402

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

root = Path(a.root).expanduser().resolve()
view = Path(a.view).expanduser().resolve()


def episode_dirs():
    out = []
    for offset_dir in sorted(root.glob("offset_*mm")):
        for tilt_dir in sorted(offset_dir.glob("tilt_*deg")):
            for ep in sorted(tilt_dir.glob("ep_*")):
                if (ep / "meta.json").is_file() and (ep / "arrays.npz").is_file():
                    out.append((offset_dir.name, tilt_dir.name, ep))
    return out


def rebuild_view(entries):
    if view.exists():
        shutil.rmtree(view)
    view.mkdir(parents=True)
    mapping = {}
    for _off, _tilt, ep in entries:
        meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
        ep_id = meta.get("episode_id") or ("%s_%s_%s" % (_off, _tilt, ep.name))
        link = view / ep_id
        if link.exists() or link.is_symlink():
            raise SystemExit("duplicate episode id %s" % ep_id)
        link.symlink_to(ep.resolve(), target_is_directory=True)
        mapping[ep_id] = {"group": "%s/%s" % (_off, _tilt), "dir": str(ep)}
    return mapping


entries = episode_dirs()
print("FOUND_EPISODES", len(entries), flush=True)
mapping = rebuild_view(entries)

# group-aware, disjoint manifest: hold out two whole perturbation combinations
all_ids = sorted(mapping)
test_ids = [i for i in all_ids if mapping[i]["group"] == a.test_group]
val_ids = [i for i in all_ids if mapping[i]["group"] == a.val_group]
train_ids = [i for i in all_ids if i not in set(test_ids) | set(val_ids)]
manifest = {"format_version": 1, "train": train_ids, "val": val_ids, "test": test_ids}
(view / "splits.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print("SPLITS train=%d val=%d test=%d" % (len(train_ids), len(val_ids), len(test_ids)), flush=True)

# ---------------------------------------------------------------- per-episode validation
ep_reports = []
group_stats = {}
for off, tilt, ep in entries:
    group = "%s/%s" % (off, tilt)
    rep = validate_episode(ep)
    meta = json.loads((ep / "meta.json").read_text(encoding="utf-8"))
    ok = bool(rep.get("valid", rep.get("ok", False)))
    with np.load(ep / "arrays.npz") as z:
        T = int(z["action"].shape[0])
        frames = len(list((ep / "rgb").glob("*.jpg")))
        arr_shapes = {k: list(z[k].shape) for k in ("image" if "image" in z else "proprio",) if k in z}
        dtypes = {k: str(z[k].dtype) for k in ("proprio", "action", "privileged", "reward", "success_step") if k in z}
        has_priv_state = "privileged_state" in z
        rew_sum = float(z["reward"].astype(np.float64).sum())
        succ_steps = int(z["success_step"].astype(np.int64).sum())
        ts = z["timestamp"].astype(np.float64)
        ts_mono = bool(np.all(np.diff(ts) > 0)) if len(ts) > 1 else True
        finite = bool(all(np.all(np.isfinite(z[k].astype(np.float64)))
                          for k in ("proprio", "action", "privileged", "reward", "timestamp")))
    entry = {
        "episode_id": meta.get("episode_id", ep.name),
        "group": group,
        "success": bool(meta["success"]),
        "steps": T,
        "rgb_frames": frames,
        "frames_match_steps": frames == T,
        "reward_sum": round(rew_sum, 3),
        "success_steps": succ_steps,
        "timestamp_monotonic": ts_mono,
        "finite": finite,
        "has_privileged_state_alias": has_priv_state,
        "dtypes": dtypes,
        "arrays": arr_shapes,
        "validator_ok": ok,
        "validator_errors": rep.get("errors", []),
        "meta_integrity_ok": bool(meta.get("integrity", {}).get("ok", False)),
        "perturb_offset_mm": round(float(meta["perturbation"]["offset_norm_mm"]), 4),
        "perturb_tilt_deg": round(float(meta["perturbation"]["tilt_deg_actual"]), 4),
        "wall_time_s": meta.get("wall_time_s"),
    }
    ep_reports.append(entry)
    g = group_stats.setdefault(group, {"group": group, "episodes": 0, "success": 0, "validator_ok": 0,
                                       "steps": 0, "reward_sum": 0.0, "problems": []})
    g["episodes"] += 1
    g["success"] += int(entry["success"])
    g["validator_ok"] += int(ok)
    g["steps"] += T
    g["reward_sum"] += rew_sum
    if not ok:
        g["problems"].append("%s: %s" % (entry["episode_id"], entry["validator_errors"]))
    if not entry["frames_match_steps"]:
        g["problems"].append("%s: rgb frames %d != steps %d" % (entry["episode_id"], frames, T))

groups = []
for group in sorted(group_stats):
    g = dict(group_stats[group])
    g["success_rate"] = round(g["success"] / g["episodes"], 4) if g["episodes"] else None
    g["mean_steps"] = round(g["steps"] / g["episodes"], 1) if g["episodes"] else None
    g["mean_reward"] = round(g["reward_sum"] / g["episodes"], 3) if g["episodes"] else None
    groups.append(g)

total = len(ep_reports)
total_success = sum(int(e["success"]) for e in ep_reports)
print("OVERALL episodes=%d success=%d rate=%.4f validator_ok=%d" % (
    total, total_success, (total_success / total if total else 0.0),
    sum(int(e["validator_ok"]) for e in ep_reports)), flush=True)
for g in groups:
    print("GROUP %-24s n=%2d success=%2d rate=%s mean_steps=%s mean_reward=%s problems=%d" % (
        g["group"], g["episodes"], g["success"], g["success_rate"], g["mean_steps"], g["mean_reward"],
        len(g["problems"])), flush=True)

# ---------------------------------------------------------------- real Dataset / DataLoader
ds = RealTrajectoryDataset(str(view), "train", image_size=a.image_size, require_images=True)
print("DATASET len=%d episodes=%d proprio_dim=%d action_dim=%d" % (
    len(ds), ds.num_episodes, ds.proprio_dim, ds.action_dim), flush=True)
loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=0)
batch = next(iter(loader))
item_keys = sorted(ds[0].keys())
print("ITEM_KEYS", item_keys, flush=True)
for key, value in sorted(batch.items()):
    if torch.is_tensor(value):
        print("BATCH %-16s shape=%s dtype=%s" % (key, tuple(value.shape), value.dtype), flush=True)
    else:
        print("BATCH %-16s type=%s value=%s" % (key, type(value).__name__, value), flush=True)
priv_leak = [k for k in item_keys if "priv" in k.lower()]
print("PRIV_LEAK_KEYS", priv_leak, flush=True)
img = batch["image"]
print("BATCH image_range", int(img.min()), int(img.max()), "unique_channels", int(img.shape[1]), flush=True)

val_ds = RealTrajectoryDataset(str(view), "val", image_size=a.image_size, require_images=True)
test_ds = RealTrajectoryDataset(str(view), "test", image_size=a.image_size, require_images=True)
print("SPLIT_SIZES train=%d val=%d test=%d" % (len(ds), len(val_ds), len(test_ds)), flush=True)
print("SPLIT_SUCCESS train=%d/%d val=%d/%d test=%d/%d" % (
    sum(ds.episode_successes), ds.num_episodes,
    sum(val_ds.episode_successes), val_ds.num_episodes,
    sum(test_ds.episode_successes), test_ds.num_episodes), flush=True)

payload = {
    "root": str(root), "view": str(view),
    "episodes": total, "success": total_success,
    "success_rate": round(total_success / total, 4) if total else None,
    "groups": groups,
    "episodes_detail": ep_reports,
    "splits": {"train": train_ids, "val": val_ids, "test": test_ids,
               "val_group": a.val_group, "test_group": a.test_group},
    "dataset": {"len": len(ds), "num_episodes": ds.num_episodes, "proprio_dim": ds.proprio_dim,
                "action_dim": ds.action_dim, "item_keys": item_keys, "privileged_leak_keys": priv_leak,
                "batch_shapes": {k: (list(v.shape) if torch.is_tensor(v) else None) for k, v in batch.items()}},
}
(root / "acceptance.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
(root / "summary.json").write_text(json.dumps({
    "updated_utc": __import__("datetime").datetime.utcnow().isoformat(timespec="seconds") + "Z",
    "out": str(root), "episodes": total, "success": total_success,
    "success_rate": payload["success_rate"], "groups": groups,
}, indent=1), encoding="utf-8")
print("ACCEPTANCE_WRITTEN", str(root / "acceptance.json"), flush=True)
