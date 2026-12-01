#!/usr/bin/env python3
"""M3.12.0-F Task 2 - build the frequency-analysis dataset and its manifest."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F

OUT = F.OUT


def main():
    eps = F.load_episodes()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spectral_features").mkdir(exist_ok=True)
    manifest = {"schema": "m3_12_0.frequency_manifest.v1",
                "sampling_rate_hz": F.FS, "nperseg": F.NPERSEG, "noverlap": F.NOVERLAP,
                "bands_hz": [list(b) for b in F.BANDS],
                "input_channels": list(F.INPUT_CHANNELS),
                "output_channels": list(F.OUTPUT_CHANNELS),
                "provenance": {
                    "action_exec": "data/m3_11_0 wm_dataset action = env.actions after the 0.2 "
                                   "EMA; a POSITION TARGET displacement in normalised units "
                                   "(0.02 m/unit, 0.097 rad/unit). Not a force.",
                    "observer_outcome": "data/m3_11_0 wm_dataset Yhat = geometric observer outcome "
                                        "composed with the FK peg pose (deployable)",
                    "ee_motion": "data/m3_11_0 wm_dataset fk = FK fingertip pose (deployable)",
                    "theta_gt": "privileged bore axis, OFFLINE LABEL ONLY",
                    "y_gt": "*_gt series are privileged outcomes, REFERENCE ONLY, never an input",
                },
                "episodes": []}
    store = {}
    for e in eps:
        sid = int(e["episode_id"])
        manifest["episodes"].append({
            "episode_id": sid, "block": e["block"], "band": e["band"],
            "n_samples": int(e["T"]), "duration_s": float(e["T"] / F.FS),
            "theta_gt_deg": [float(x) for x in e["theta_gt"]],
            "theta_obs_deg": [float(x) for x in e["theta_obs"]],
            "phase_counts": {p: int(np.sum(e["phase"] == p))
                             for p in ("approach", "align", "insert")},
            "invalid_samples": int((~e["outcome_valid"]).sum()),
            "sensor_source": e["sensor_source"],
        })
        store["%d|theta_gt" % sid] = np.asarray(e["theta_gt"], np.float32)
        store["%d|theta_obs" % sid] = np.asarray(e["theta_obs"], np.float32)
        store["%d|band" % sid] = np.int32(e["band"])
        store["%d|block" % sid] = np.str_(e["block"])
        store["%d|action" % sid] = e["action_exec"].astype(np.float32)
        store["%d|phase" % sid] = e["phase"].astype("U8")
        store["%d|valid" % sid] = e["outcome_valid"]
        for ch in F.OUTPUT_CHANNELS:
            store["%d|%s" % (sid, ch)] = np.asarray(e[ch], np.float32)
            g = e.get(ch + "_gt")
            if g is not None:
                store["%d|%s_gt" % (sid, ch)] = np.asarray(g, np.float32)
    np.savez_compressed(OUT / "frequency_dataset.npz", **store)
    (OUT / "frequency_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    pc = np.array([[m["phase_counts"][p] for p in ("approach", "align", "insert")]
                   for m in manifest["episodes"]])
    print("episodes %d  samples/episode %d  rate %.1f Hz"
          % (len(manifest["episodes"]), manifest["episodes"][0]["n_samples"], F.FS))
    print("phase counts per episode: approach mean %.1f max %d | align mean %.1f max %d | "
          "insert mean %.1f min %d" % (pc[:, 0].mean(), pc[:, 0].max(), pc[:, 1].mean(),
                                       pc[:, 1].max(), pc[:, 2].mean(), pc[:, 2].min()))
    print("invalid samples per episode: mean %.1f max %d"
          % (np.mean([m["invalid_samples"] for m in manifest["episodes"]]),
             max(m["invalid_samples"] for m in manifest["episodes"])))
    print("WROTE", OUT / "frequency_manifest.json")


if __name__ == "__main__":
    main()
