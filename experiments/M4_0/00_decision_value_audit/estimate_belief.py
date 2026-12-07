#!/usr/bin/env python3
"""Frozen Stage-0 ensemble estimate for each registry environment (diagnostic only).

The existing estimator is the 5-member Stage-0 C ensemble.  At deployment it consumes 77
online features; for this offline audit we replay the real Stage-0 probe rows of each environment
through the frozen online feature constructor and take the median prediction.  This is a
*persistent* estimate from prior interaction, not a live estimate inside the pi0.5 loop.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
HOME = os.path.expanduser("~")
DATA_ROOT = os.path.join(HOME, "results") if os.path.isdir(os.path.join(HOME, "results", "stage0")) else os.path.join(REPO, "results")
os.environ["STAGE0_RESULTS"] = os.path.join(DATA_ROOT, "stage0")


def load_obf():
    path = os.path.join(HOME, "experiments", "pi05_belief_adapt", "m3_14",
                        "online_belief_features.py")
    if not os.path.exists(path):
        path = os.path.join(REPO, "experiments", "pi05_belief_adapt", "m3_14",
                            "online_belief_features.py")
    spec = importlib.util.spec_from_file_location("m4_obf_est", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-ids", default="L020_S0,L040_S3,L260_S0,L700_S0")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "M4_0",
                                                  "decision_value_audit",
                                                  "belief_estimates.json"))
    args = ap.parse_args()
    reg = json.load(open(os.path.join(DATA_ROOT, "stage0", "registry", "environments.json"),
                         encoding="utf-8"))
    by = {e["env_id"]: e for e in reg["environments"]}
    obf = load_obf()
    pred = obf.BeliefPredictor(os.path.join(DATA_ROOT, "stage0", "belief",
                                            "ensemble_C_plus_history_and_last_H.pkl"),
                               dataset_path=os.path.join(DATA_ROOT, "stage0", "belief",
                                                         "dataset.npz"))
    out = {"schema": "m4_0.review4.belief_estimates.v1",
           "source": "frozen Stage-0 C ensemble, replay of real Stage-0 probe rows",
           "warning": "persistent offline estimate, not a live online estimate; diagnostic only",
           "envs": {}}
    for eid in [s.strip() for s in args.env_ids.split(",") if s.strip()]:
        row = by[eid]
        root = os.path.join(DATA_ROOT, "stage0", "probe", eid)
        idx = json.load(open(os.path.join(root, "index.json"), encoding="utf-8"))
        eps = sorted(int(e["episode_index"]) for e in idx["episodes"])
        hist = obf.Stage0OnlineHistory(eid)
        mus, sigs, tilts, conts = [], [], [], []
        for ep in eps:
            E = json.load(open(os.path.join(root, "ep_%03d.json" % ep), encoding="utf-8"))
            for h in E["holds"]:
                rec = hist.add_executed_step(h)
                p = pred.predict(rec["x77"])
                mus.append(p["mu_um"]); sigs.append(p["sigma_um"])
                tilts.append(p["tilt_deg"]); conts.append(p["contact_level"])
            hist.end_episode()
        out["envs"][eid] = {
            "env_id": eid, "split": row["split"],
            "truth": {k: row[k] for k in ("clearance_um", "taper_um", "chamfer_um",
                                          "friction", "mount_tilt_deg")},
            "n_rows": len(mus),
            "mu_um_median": float(np.median(mus)), "mu_um_mean": float(np.mean(mus)),
            "sigma_um_median": float(np.median(sigs)),
            "tilt_deg_median": float(np.median(tilts)),
            "contact_level_median": float(np.median(conts)),
            "mu_um_p10": float(np.percentile(mus, 10)),
            "mu_um_p90": float(np.percentile(mus, 90)),
        }
        print(eid, out["envs"][eid], flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()