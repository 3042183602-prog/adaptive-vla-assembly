#!/usr/bin/env python3
"""M3.8.0 Task 3.2 - build the multi-horizon transient dataset with phase labels.

Targets (exact, deployable): delta fingertip position [mm] and delta fingertip rotation vector
[mrad] between t and t+H, from FK; H in {1, 2, 4, 8, 15}.

Each transition also carries a deployable phase label from detect_interaction_phase.py:
    pre          t <  deviation_step
    interaction  deviation_step <= t <= bottoming_step
    post         t >  bottoming_step

Writes data/m3_8_0/results/task3_2/multihorizon_H{H}.npz and phase_labels.json.

Usage
  python scripts/m3_8_0/task3_2/build_multihorizon_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from detect_interaction_phase import descent_rate, optimal_split, deviation_step, EARLY  # noqa: E402


def phase_of(t, dev, bot):
    if dev < 0:
        return "interaction" if t <= bot else "post"
    if t < dev:
        return "pre"
    return "interaction" if t <= bot else "post"


def main():
    eps = common.load_episodes()
    labels = {}
    for ep_id, e in eps.items():
        rate = descent_rate(e)
        bot = optimal_split(rate)
        dev = deviation_step(rate, *EARLY)
        labels[ep_id] = {"deviation_step": int(dev), "bottoming_step": int(bot),
                         "theta": [float(x) for x in e["theta"]],
                         "theta_mag": float(e["theta_mag"]), "offset_mm": e["offset_mm"],
                         "split": e["split"], "success": bool(e["success"])}
    common.RES.mkdir(parents=True, exist_ok=True)
    (common.RES / "phase_labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")

    summary = {}
    for H in common.HORIZONS:
        blob = {}
        for split in ("train", "val", "test"):
            d = common.build(eps, H, split)
            ph = []
            steps = []
            epids = []
            for ep_id, e in eps.items():
                if e["split"] != split or e["steps"] <= H:
                    continue
                lab = labels[ep_id]
                for t in range(e["steps"] - H):
                    ph.append(phase_of(t, lab["deviation_step"], lab["bottoming_step"]))
                    steps.append(t)
                    epids.append(ep_id)
            blob[f"X_{split}"] = d["X"]
            blob[f"Y_{split}"] = d["Y"]
            blob[f"ep_{split}"] = np.asarray(d["ep"])
            blob[f"phase_{split}"] = np.asarray(ph)
            blob[f"step_{split}"] = np.asarray(steps, np.int32)
            blob[f"tilt_{split}"] = d["tilt_mag"]
            summary["H%d_%s" % (H, split)] = {
                "rows": int(len(d["X"])), "episodes": d["n_episodes"],
                "phase_counts": {p: int(np.sum(np.asarray(ph) == p))
                                 for p in ("pre", "interaction", "post")},
                "Y_std": d["Y"].std(0).tolist()}
        np.savez_compressed(common.RES / ("multihorizon_H%d.npz" % H), **blob)
        print("H=%2d %s" % (H, {k: v for k, v in summary["H%d_test" % H].items()
                                if k != "Y_std"}))
    (common.RES / "multihorizon_summary.json").write_text(json.dumps(summary, indent=1),
                                                          encoding="utf-8")
    print("WROTE", common.RES)


if __name__ == "__main__":
    main()
