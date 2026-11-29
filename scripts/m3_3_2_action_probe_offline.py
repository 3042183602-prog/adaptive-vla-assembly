#!/usr/bin/env python3
"""M3.3.2 Task A (offline variant): which action block blocks the last millimetres?

The rl_games player cannot be queried outside the Isaac process (it returns NaN with
hand-built observations, verified), so instead of reconstructing expert actions at
BC-visited states we condition the ALREADY RECORDED expert trajectories on the
precision phase (XY distance < 5 mm) and measure the BC error per action block.
That answers the same question without any state mismatch: the state is the expert's
own state and the label is the expert's own action.

Usage: python scripts/m3_3_2_action_probe_offline.py --out data/m3_3_2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
from m3_3_policy import PolicyConfig, build_policy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=str(ROOT / "models" / "m3_3_1" / "bc" / "ckpt.pt"))
ap.add_argument("--freeze-dir", default=str(ROOT / "data" / "m3_2_4"))
ap.add_argument("--data-root", default=str(ROOT / "data" / "m3_2_3_perturb"))
ap.add_argument("--feat-root", default=str(ROOT / "data" / "m3_2_4" / "feat"))
ap.add_argument("--out", default=str(ROOT / "data" / "m3_3_2"))
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()

OUT = Path(a.out)
(OUT / "results").mkdir(parents=True, exist_ok=True)
BLOCKS = {"xy": slice(0, 2), "z": slice(2, 3), "rot": slice(3, 6)}
BANDS = [(0.0, 0.002), (0.002, 0.005), (0.005, 0.01)]

splits = json.loads((Path(a.freeze_dir) / "splits.json").read_text())
man = json.loads((Path(a.freeze_dir) / "frozen_manifest.json").read_text())
succ = {e["episode_id"]: bool(e["success"]) for e in man["episode_list"]}
path_of = {e["episode_id"]: e["relative_path"] for e in man["episode_list"]}
group_of = {e["episode_id"]: e["group"] for e in man["episode_list"]}

ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
model = build_policy(PolicyConfig(**ck["config"]))
model.load_state_dict(ck["state_dict"])
model.eval().to(a.device)
ext = ck.get("proprio_ext", "none")
print("ckpt", a.ckpt, "proprio_ext", ext, "dim", ck["config"]["proprio_dim"])


def predict(eid):
    d = Path(a.data_root) / path_of[eid]
    with np.load(d / "arrays.npz") as z:
        proprio = np.asarray(z["proprio"], dtype=np.float32)
        action = np.asarray(z["action"], dtype=np.float32)
        obs_policy = np.asarray(z["obs_policy"], dtype=np.float32)
    with np.load(Path(a.feat_root) / (eid + ".npz")) as f:
        vis = np.asarray(f["visual"], dtype=np.float16)
    prop = proprio
    if ext == "rel_pos":
        prop = np.concatenate([proprio, obs_policy[:, 0:3]], axis=1)
    v = torch.tensor(vis[None].astype(np.float32), device=a.device)
    p = torch.tensor(prop[None], device=a.device)
    with torch.no_grad():
        pred = model.denormalize_action(model.forward_sequence(v, p, None)["action"])[0].cpu().numpy()
    return pred, action, np.linalg.norm(obs_policy[:, 0:2], axis=1), group_of[eid]


rows = []
for split_name, ids in (("train_seen", [e for e in splits["train"] if succ[e]]),
                        ("test_unseen", list(splits["test"]))):
    for eid in ids:
        pred, true, xy, group = predict(eid)
        T = min(len(pred), len(true))
        pred, true, xy = pred[:T], true[:T], xy[:T]
        for lo, hi in BANDS:
            m = (xy >= lo) & (xy < hi)
            if m.sum() < 3:
                continue
            e, b = true[m], pred[m]
            row = {"split": split_name, "episode_id": eid, "group": group,
                   "band_mm": [lo * 1000, hi * 1000], "steps": int(m.sum())}
            for name, sl in BLOCKS.items():
                row["mae_" + name] = float(np.abs(b[:, sl] - e[:, sl]).mean())
                row["cos_" + name] = float(np.mean((e[:, sl] * b[:, sl]).sum(1) /
                                                   (np.linalg.norm(e[:, sl], axis=1) *
                                                    np.linalg.norm(b[:, sl], axis=1) + 1e-9)))
                row["magratio_" + name] = float(np.linalg.norm(b[:, sl], axis=1).mean() /
                                                (np.linalg.norm(e[:, sl], axis=1).mean() + 1e-9))
            rows.append(row)

summary = {}
for split_name in ("train_seen", "test_unseen"):
    for lo, hi in BANDS:
        key = "%s/xy_%0.0f-%0.0fmm" % (split_name, lo * 1000, hi * 1000)
        sub = [r for r in rows if r["split"] == split_name and r["band_mm"] == [lo * 1000, hi * 1000]]
        if not sub:
            continue
        summary[key] = {"bands": len(sub), "steps": int(sum(s["steps"] for s in sub))}
        for name in BLOCKS:
            summary[key]["mae_" + name] = float(np.mean([s["mae_" + name] for s in sub]))
            summary[key]["cos_" + name] = float(np.mean([s["cos_" + name] for s in sub]))
            summary[key]["magratio_" + name] = float(np.mean([s["magratio_" + name] for s in sub]))
        print("%-28s steps=%5d | mae xy=%.3f z=%.3f rot=%.3f | cos xy=%.3f z=%.3f rot=%.3f | |a|ratio xy=%.3f z=%.3f rot=%.3f" % (
            key, summary[key]["steps"], summary[key]["mae_xy"], summary[key]["mae_z"], summary[key]["mae_rot"],
            summary[key]["cos_xy"], summary[key]["cos_z"], summary[key]["cos_rot"],
            summary[key]["magratio_xy"], summary[key]["magratio_z"], summary[key]["magratio_rot"]))

title = OUT / "results" / "action_probe_offline.json"
title.write_text(json.dumps({"rows": rows, "summary": summary,
                             "note": "errors measured on the expert's own states, conditioned on XY distance"},
                            indent=1), encoding="utf-8")
print("PROBE_OFFLINE_DONE", title)
