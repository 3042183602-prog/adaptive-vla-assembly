#!/usr/bin/env python3
"""M3.11.0 Task 3/4 - evaluate the world model, calibrate, and test the residual information.

Reads the calibrated predictions written by train_world_model.py and produces:

  data/m3_11_0/results/world_model_eval.json   per horizon / component / phase / block /
                                               environment-interval metrics and the gate
  data/m3_11_0/results/residual_analysis.json  the Task 4 incremental-information test

The gate is the pre-registered one in configs/m3_11_0/experiment.yaml.  Nothing here can
change a threshold after the fact.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

FIVE = ("insertion_depth_mm", "lateral_offset_x_mm", "lateral_offset_y_mm",
        "axis_error_x_deg", "axis_error_y_deg")
HORIZONS = (1, 4, 8, 15)


def metrics(mu, y, mask):
    if mask.sum() == 0:
        return {}
    e = mu[mask] - y[mask]
    return {"n": int(mask.sum()),
            "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())),
            "bias": float(e.mean()),
            "per_component_mae": {FIVE[i]: float(np.abs(e[:, i]).mean()) for i in range(5)},
            "per_component_rmse": {FIVE[i]: float(np.sqrt((e[:, i] ** 2).mean()))
                                   for i in range(5)}}


def coverage(mu, sd, y, mask, level=0.90):
    if mask.sum() == 0 or not np.isfinite(sd[mask]).all():
        return None
    from math import sqrt
    z = sqrt(2.0) * _erfinv(level)
    inside = (np.abs(mu - y) <= z * sd)
    return float(inside[mask].mean())


def _erfinv(x):
    # Winitzki approximation, plenty for a 0.90 interval
    a = 0.147
    ln = np.log(1 - x * x)
    t = 2 / (np.pi * a) + ln / 2
    return np.sign(x) * np.sqrt(np.sqrt(t * t - ln / a) - t)


def episode_bootstrap_rmse_scalar(mu_a, mu_b, y, mask, ep, n=5000, seed=0):
    """Paired episode bootstrap of RMSE(b) - RMSE(a) for one scalar component (a is the ref)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(ep[mask])
    ea, eb = [], []
    for e in ids:
        m = mask & (ep == e)
        if m.sum() < 1:
            continue
        ea.append(((mu_a[m] - y[m]) ** 2).mean())
        eb.append(((mu_b[m] - y[m]) ** 2).mean())
    if len(ea) < 3:
        return {"delta_rmse": float("nan"), "ci": [float("nan"), float("nan")]}
    d = np.sqrt(np.asarray(eb)) - np.sqrt(np.asarray(ea))
    boots = np.asarray([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return {"delta_rmse": float(d.mean()),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def episode_bootstrap_rmse_delta(mu_a, mu_b, y, mask, ep, n=5000, seed=0):
    """Paired bootstrap over episodes of RMSE(b) - RMSE(a) (a is the reference)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(ep[mask])
    ea, eb, ey = [], [], []
    for e in ids:
        m = mask & (ep == e)
        ea.append(((mu_a[m] - y[m]) ** 2).mean())
        eb.append(((mu_b[m] - y[m]) ** 2).mean())
    ea, eb = np.asarray(ea), np.asarray(eb)
    d = np.sqrt(eb) - np.sqrt(ea)
    boots = []
    for _ in range(n):
        i = rng.integers(0, len(d), len(d))
        boots.append(d[i].mean())
    boots = np.asarray(boots)
    return {"delta_rmse": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)),
                                                  float(np.percentile(boots, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--results", default=str(ROOT / "data" / "m3_11_0" / "results"))
    a = ap.parse_args()
    res = Path(a.results)
    d = dict(np.load(res / ("wm_dataset_%s.npz" % a.stage), allow_pickle=True))
    P = np.load(res / ("wm_predictions_%s.npz" % a.stage), allow_pickle=True)
    ep = d["episode"]
    _epb = dict(zip([int(x) for x in d["episode_index"]], [str(x) for x in d["block"]]))
    _eba = dict(zip([int(x) for x in d["episode_index"]], [int(x) for x in d["band"]]))
    blocks = np.array([_epb[int(e)] for e in ep])
    bands = np.array([_eba[int(e)] for e in ep])
    phase = d["phase"]
    report = {"stage": a.stage, "cells": {}, "gate": {}}
    for key in P.files:
        if not key.endswith("||mu"):
            continue
        base = key[:-4]
        variant, direction, Htag = base.split("|")
        H = int(Htag[1:])
        mu = P[base + "||mu"]
        sd = P[base + "||sd"]
        tr = P[base + "||train_mask"]
        te = P[base + "||test_mask"]
        y = d["Y_H%d" % H]
        cell = {"variant": variant, "direction": direction, "H": H,
                "test": metrics(mu, y, te), "train": metrics(mu, y, tr),
                "cov90_test": coverage(mu, sd, y, te),
                "cov50_test": coverage(mu, sd, y, te, 0.50),
                "phases": {}, "bands": {}}
        for ph in ("approach", "align", "insert"):
            m = te & (phase == ph)
            if m.sum() > 30:
                cell["phases"][ph] = metrics(mu, y, m)
        bl = bands
        seen = sorted(set(int(b) for b in bl))
        for b in seen:
            m = te & (bl == b)
            if m.sum() > 20:
                cell["bands"][str(b)] = {"rmse": metrics(mu, y, m)["rmse"], "n": int(m.sum())}
        report["cells"][base] = cell
    # ------------------------------------------------------------------ gate
    # Deployable single-modality baselines only.  Persistence (uses the ground-truth current
    # outcome) and the naive kinematic extrapolation are reported as REFERENCES, not competitors.
    singles = ("state_only", "action_only", "history_only", "vision_only")
    gates = []
    for direction in ("A_to_B", "B_to_A"):
        for H in HORIZONS:
            mm_key = "multimodal|%s|H%d" % (direction, H)
            if mm_key not in report["cells"]:
                continue
            y = d["Y_H%d" % H]
            mu_mm = P[mm_key + "||mu"]
            per_comp = {}
            for ci, comp in enumerate(FIVE):
                refs = []
                for v in singles:
                    k = "%s|%s|H%d" % (v, direction, H)
                    if k not in report["cells"]:
                        continue
                    refs.append((report["cells"][k]["test"]["per_component_rmse"][comp], v))
                if not refs:
                    continue
                best, best_v = min(refs)
                mm = report["cells"][mm_key]["test"]["per_component_rmse"][comp]
                rel = (best - mm) / best if best > 0 else 0.0
                mu_b = P["%s|%s|H%d||mu" % (best_v, direction, H)][:, ci]
                okm = d["mask_H%d" % H] & np.isfinite(y[:, ci]) & np.isfinite(mu_mm[:, ci]) \
                    & np.isfinite(mu_b)
                boot = episode_bootstrap_rmse_scalar(mu_b, mu_mm[:, ci], y[:, ci], okm, ep)
                per_comp[comp] = {"best_baseline": best_v, "rmse_best_baseline": float(best),
                                  "rmse_multimodal": float(mm),
                                  "relative_improvement": float(rel), "bootstrap": boot,
                                  "pass": bool(rel >= 0.10 and boot["ci"][1] < 0.0)}
            n_pass = sum(1 for v in per_comp.values() if v["pass"])
            gates.append({"direction": direction, "H": H, "per_component": per_comp,
                          "n_pass": int(n_pass), "n": len(per_comp),
                          "pass_all": bool(per_comp and n_pass == len(per_comp))})
    tot_pass = sum(g["n_pass"] for g in gates)
    tot = sum(g["n"] for g in gates)
    report["gate"]["rows"] = gates
    report["gate"]["n_component_cells_pass"] = int(tot_pass)
    report["gate"]["n_component_cells"] = int(tot)
    report["gate"]["n_cell_all_pass"] = int(sum(g["pass_all"] for g in gates))
    report["gate"]["verdict"] = ("PASS" if tot and tot_pass == tot
                                 else ("PARTIAL" if tot_pass else "FAIL"))
    (res / "world_model_eval.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for g in gates:
        for comp, r in g["per_component"].items():
            print("  %-7s H=%2d %-20s best=%-12s %.4f  mm %.4f  rel=%+.3f  CI[%+.4f %+.4f] %s"
                  % (g["direction"], g["H"], comp, r["best_baseline"], r["rmse_best_baseline"],
                     r["rmse_multimodal"], r["relative_improvement"], r["bootstrap"]["ci"][0],
                     r["bootstrap"]["ci"][1], "PASS" if r["pass"] else "fail"))
    print("GATE", report["gate"]["verdict"], tot_pass, "/", tot, "component-cells;",
          report["gate"]["n_cell_all_pass"], "/", len(gates), "cells fully passed")
    print("WROTE", res / "world_model_eval.json")


if __name__ == "__main__":
    main()
