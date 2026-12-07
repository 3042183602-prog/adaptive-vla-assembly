#!/usr/bin/env python3
"""M3.14-R2 statistics: environment-level paired bootstrap for the A/B/C probing experiment.

The independent unit is the PHYSICAL ENVIRONMENT, never the episode: a 10-episode environment
contributes one number per metric per group, and the bootstrap resamples ENVIRONMENTS.

    python stats_abc.py --root results/m3_14_microstage/active_probing --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import glob

import numpy as np

METRICS = [("steps", "探测步数"), ("cmd_total_um", "总命令位移 µm"),
           ("actual_total_um", "总实际位移 µm"), ("peak_F_norm", "峰值接触力 N"),
           ("overshoot_n", "过冲 N（峰值−0.5）"), ("force_integral_ns", "接触力积分 N·s"),
           ("contact_onset_um", "接触起点 µm"), ("reached_target", "达标 0/1")]
STAGES = [1, 2, 3, 5, 8, 10]


def load_group(d):
    """Read every episode record found under a group directory."""
    recs = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            obj = json.load(open(f, encoding="utf-8"))
        except Exception:
            continue
        if isinstance(obj, list):
            recs.extend([r for r in obj if isinstance(r, dict) and "steps" in r])
        elif isinstance(obj, dict) and "steps" in obj:
            recs.append(obj)
    return recs


def collect(root):
    """{env_id: {group: [records]}}"""
    out = {}
    for env_dir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(env_dir):
            continue
        eid = os.path.basename(env_dir)
        for cand in (env_dir, os.path.join(env_dir, "multiep", eid),
                     os.path.join(env_dir, "multiep")):
            if not os.path.isdir(cand):
                continue
            for g in ("A", "B", "C"):
                for pat in ("group_%s.json" % g, "group_%s" % g, "group_%s/*.json" % g):
                    recs = load_group(os.path.dirname(os.path.join(cand, pat))) \
                        if pat.endswith("/*.json") else load_group_path(os.path.join(cand, pat))
                    if recs:
                        out.setdefault(eid, {}).setdefault(g, []).extend(recs)
    return out


def load_group_path(path):
    if not os.path.exists(path):
        return []
    try:
        obj = json.load(open(path, encoding="utf-8"))
    except Exception:
        return []
    if isinstance(obj, list):
        return [r for r in obj if isinstance(r, dict) and "steps" in r]
    return [obj] if isinstance(obj, dict) and "steps" in obj else []


def env_metric(recs, key, stage=None):
    vals = []
    for i, r in enumerate(sorted(recs, key=lambda x: x.get("episode", 0))):
        ep = r.get("episode", i)
        if stage is not None and ep + 1 != stage:
            continue
        if key == "reached_target":
            vals.append(1.0 if r.get("reached_target") else 0.0)
        elif key == "overshoot_n":
            vals.append(max(0.0, float(r.get("peak_F_norm", 0.0)) - 0.5))
        elif key == "force_integral_ns":
            vals.append(float(r.get("force_integral_ns", 0.0)))
        else:
            v = r.get(key)
            vals.append(float(v) if v is not None else np.nan)
    return float(np.nanmean(vals)) if vals else np.nan


def paired_bootstrap(a, b, n=10000, seed=20241207):
    """a, b: per-environment values. Returns mean(b-a) and 95% CI, resampling environments."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    if len(a) < 3:
        return {"n_env": int(len(a)), "mean_diff": None, "ci95": None, "note": "too few envs"}
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(axis=1)
    return {"n_env": int(len(a)), "mean_diff": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "frac_positive": float((means > 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/m3_14_microstage/active_probing")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data = collect(args.root)
    out_dir = args.out or os.path.join(args.root, "stats")
    os.makedirs(out_dir, exist_ok=True)
    envs = sorted(data)
    rep = {"kind": "env_level_paired_bootstrap", "unit": "physical environment",
           "n_environments": len(envs),
           "groups_present": {g: sum(1 for e in envs if g in data[e]) for g in ("A", "B", "C")},
           "metrics": {}}
    for key, label in METRICS:
        row = {"label": label}
        for pair in (("B", "C"), ("A", "B")):
            g1, g2 = pair
            xs, ys = [], []
            for e in envs:
                if g1 in data[e] and g2 in data[e]:
                    xs.append(env_metric(data[e][g1], key))
                    ys.append(env_metric(data[e][g2], key))
            row["%s_vs_%s" % (g2, g1)] = paired_bootstrap(xs, ys)
        rep["metrics"][key] = row
    # episode-stage curves (mean over environments, per stage)
    curve = {}
    for key, label in METRICS:
        curve[key] = {}
        for g in ("A", "B", "C"):
            vals = []
            for st in STAGES:
                per_env = [env_metric(data[e][g], key, stage=st) for e in envs if g in data[e]]
                per_env = [v for v in per_env if not np.isnan(v)]
                vals.append(float(np.mean(per_env)) if per_env else None)
            curve[key][g] = vals
    rep["episode_stage_curves"] = {"stages": STAGES, "curves": curve,
                                   "note": "mean over environments at episode 1,2,3,5,8,10"}
    json.dump(rep, open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8"),
              indent=1, default=float)
    print(json.dumps({"n_environments": len(envs), "groups": rep["groups_present"],
                      "metrics": {k: {p: v.get("mean_diff") for p, v in
                                      rep["metrics"][k].items() if isinstance(v, dict)}
                                  for k in ("steps", "peak_F_norm", "reached_target")}},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
