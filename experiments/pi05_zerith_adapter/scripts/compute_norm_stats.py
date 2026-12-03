#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-0 - compute the ZERITH normalization statistics from the TRAINING split only.

Uses the official implementation (openpi.shared.normalize.RunningStats + normalize.save), so the
JSON layout, the quantile computation and the normalization itself are exactly what OpenPI expects.
The statistics are written to assets/<config_name>/<asset_id>/norm_stats.json, which is where the
official data loader looks for them.

Two hard rules, both asserted here:
  * only episodes listed in splits.json under "train" may contribute;
  * the DROID normalization statistics that ship with pi05_droid are NEVER reused: they describe a
    different robot, a different action space (8-D joint velocity + gripper) and different units.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

W = Path.home() / "experiments/pi05_zerith_adapter"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", default=str(W / "datasets/zerith/m3_11_0_peg_in_hole_smoke"))
    ap.add_argument("--source-index", default=str(W / "datasets/zerith/m3_11_0_peg_in_hole_smoke_source_index.json"))
    ap.add_argument("--splits", default=str(W / "results/splits.json"))
    ap.add_argument("--config-name", default="pi05_zerith")
    ap.add_argument("--asset-id", default="zerith_m3_11_0")
    ap.add_argument("--assets-root", default=str(W / "assets"))
    ap.add_argument("--out-report", default=str(W / "results/norm_stats_report.json"))
    a = ap.parse_args()

    from openpi.shared import normalize as _normalize
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    splits = json.loads(Path(a.splits).read_text())
    train_eps = set(splits["train"])
    idx = json.loads(Path(a.source_index).read_text())
    used, skipped = [], []
    for e in idx["episodes"]:
        (used if e["source_episode"] in train_eps else skipped).append(e["source_episode"])
    if not used:
        sys.exit("no converted episode belongs to the training split - refusing to compute stats")
    print("train episodes available in this dataset:", used)
    if skipped:
        print("WARNING: these converted episodes are NOT in the train split and are excluded:", skipped)

    ds = LeRobotDataset(int(idx["repo_id"].split("_")[-1]) if False else idx["repo_id"],
                        root=a.dataset_root)
    # lerobot stores episode_index per frame; map our converted episodes to their lerobot index
    keep = {e["lerobot_episode_index"] for e in idx["episodes"] if e["source_episode"] in train_eps}
    st = _normalize.RunningStats()
    ac = _normalize.RunningStats()
    n_state = n_act = 0
    for i in range(len(ds)):
        item = ds[i]
        ep = int(np.asarray(item["episode_index"]).reshape(-1)[0])
        if ep not in keep:
            continue
        st.update(np.asarray(item["observation.state"], dtype=np.float64).reshape(1, -1))
        ac.update(np.asarray(item["action"], dtype=np.float64).reshape(1, -1))
        n_state += 1
    stats = {"state": st.get_statistics(), "actions": ac.get_statistics()}
    out_dir = Path(a.assets_root) / a.config_name / a.asset_id
    _normalize.save(out_dir, stats)
    rep = {"config_name": a.config_name, "asset_id": a.asset_id,
           "dataset": a.dataset_root, "train_episodes": used,
           "excluded_episodes_converted_but_not_train": skipped,
           "n_frames": n_state,
           "state": {"mean": [float(v) for v in stats["state"].mean],
                     "std": [float(v) for v in stats["state"].std],
                     "q01": [float(v) for v in stats["state"].q01],
                     "q99": [float(v) for v in stats["state"].q99]},
           "actions": {"mean": [float(v) for v in stats["actions"].mean],
                       "std": [float(v) for v in stats["actions"].std],
                       "q01": [float(v) for v in stats["actions"].q01],
                       "q99": [float(v) for v in stats["actions"].q99]},
           "written_to": str(out_dir / "norm_stats.json"),
           "note": "computed with the official RunningStats from the training split only; the "
                   "DROID norm stats are not reused anywhere"}
    Path(a.out_report).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("frames used:", n_state)
    print("action q01:", [round(v, 3) for v in stats["actions"].q01])
    print("action q99:", [round(v, 3) for v in stats["actions"].q99])
    print("WROTE", out_dir / "norm_stats.json")
    print("WROTE", a.out_report)


if __name__ == "__main__":
    main()
