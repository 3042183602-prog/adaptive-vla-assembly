#!/usr/bin/env python3
"""M3.2.4 Task 4/5: run the strict A/B/C/D(+E) ablation and aggregate the results.

Every arm uses the same episode split, the same epoch budget, the same optimiser
settings and the same seeds. Aggregation is done per *episode* (the independent
unit), then per seed, and only then averaged over seeds.

Arms
    A zero-delta baseline (no training)
    B proprio only
    C proprio + action                          <- does action conditioning help?
    D proprio + action + 64 spatial VLM tokens  <- does vision help on top of C?
    E = D with the visual tokens rolled inside the episode (scrambled control)

Usage
    python3 scripts/run_ablation.py --arms A,B,C,D,E --seeds 0,1,2 --epochs 60
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FREEZE = ROOT / "data" / "m3_2_4"
RESULTS = FREEZE / "results"
MODELS = ROOT / "models" / "innovation" / "m3_2_4"
PY = sys.executable
BLOCKS = ["d_joint_pos", "d_joint_vel", "d_rotvec", "d_ee_linvel", "d_ee_angvel"]

ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="A,M,B,C,D,E")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--horizons", default="1,2,3,5")
ap.add_argument("--eval-splits", default="val,test")
ap.add_argument("--force", action="store_true", help="retrain even if a checkpoint exists")
ap.add_argument("--device", default="")
a = ap.parse_args()

ARMS = [x.strip().upper() for x in a.arms.split(",") if x.strip()]
SEEDS = [int(x) for x in a.seeds.split(",") if x.strip()]
SPLITS = [x.strip() for x in a.eval_splits.split(",") if x.strip()]
RESULTS.mkdir(parents=True, exist_ok=True)


def run(cmd: list[str]):
    print("RUN", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-4000:], flush=True)
        print(proc.stderr[-4000:], flush=True)
        raise SystemExit("command failed: %s" % " ".join(cmd))
    tail = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-3:]
    for ln in tail:
        print("   " + ln, flush=True)
    return proc.stdout


# Two-sided 95% Student-t quantiles. Small samples need these: with 3 seeds the
# normal approximation would understate the interval by more than a factor of two.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
       15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
       22: 2.074, 23: 2.068, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
       29: 2.045, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def t95(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in T95:
        return T95[df]
    for k in sorted(T95):
        if df < k:
            return T95[k]
    return 1.960


def mean_ci(values):
    v = np.asarray(values, dtype=np.float64)
    n = v.shape[0]
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"),
                "ci95_low": float("nan"), "ci95_high": float("nan"), "t": float("nan")}
    mean = float(v.mean())
    std = float(v.std(ddof=1)) if n > 1 else 0.0
    t = t95(n - 1)
    half = t * std / math.sqrt(n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "std": std, "t": float(t),
            "ci95_low": mean - half, "ci95_high": mean + half}


def main() -> int:
    device_args = ["--device", a.device] if a.device else []
    for arm in ARMS:
        for seed in SEEDS:
            ckpt = MODELS / ("arm%s_seed%d" % (arm, seed)) / "ckpt.pt"
            if a.force or not ckpt.is_file():
                cmd = [PY, "scripts/train_innovation.py", "--arm", arm, "--seed", str(seed),
                       "--epochs", str(a.epochs), "--batch", str(a.batch), "--lr", str(a.lr)] + device_args
                run(cmd)
            for split in SPLITS:
                out = MODELS / ("arm%s_seed%d" % (arm, seed)) / ("eval_%s.json" % split)
                if a.force or not out.is_file():
                    cmd = [PY, "scripts/evaluate_innovation.py", "--ckpt", str(ckpt),
                           "--split", split, "--horizons", a.horizons] + device_args
                    run(cmd)
                else:
                    print("SKIP eval", arm, seed, split, flush=True)

    # ---------------------------------------------------------------- aggregate
    evals = {}
    for arm in ARMS:
        for seed in SEEDS:
            for split in SPLITS:
                path = MODELS / ("arm%s_seed%d" % (arm, seed)) / ("eval_%s.json" % split)
                if path.is_file():
                    evals[(arm, seed, split)] = json.loads(path.read_text(encoding="utf-8"))

    summary = {"config": {"arms": ARMS, "seeds": SEEDS, "epochs": a.epochs, "batch": a.batch,
                          "lr": a.lr, "eval_splits": SPLITS, "horizons": a.horizons},
               "splits": {}, "paired": {}}
    for split in SPLITS:
        block = {}
        for arm in ARMS:
            runs = [evals[(arm, s, split)] for s in SEEDS if (arm, s, split) in evals]
            if not runs:
                continue
            per_seed_phys = [r["episode_level"]["phys_rmse"]["mean"] for r in runs]
            per_seed_ee = [r["episode_level"]["ee_rmse"]["mean"] for r in runs]
            seed_block = {
                "seeds": [r["seed"] for r in runs],
                "phys_rmse_per_seed": per_seed_phys,
                "ee_rmse_per_seed": per_seed_ee,
                "phys_rmse_across_seeds": mean_ci(per_seed_phys),
                "ee_rmse_across_seeds": mean_ci(per_seed_ee),
                "episode_level_phys_rmse": runs[0]["episode_level"]["phys_rmse"],
                "episode_level_ee_rmse": runs[0]["episode_level"]["ee_rmse"],
                "episodes": runs[0]["episodes"],
                "transitions": runs[0]["transitions"],
                "per_component_rmse": {k: float(np.mean([r["per_component_rmse"][k] for r in runs]))
                                       for k in BLOCKS},
                "multistep": {},
            }
            for H in [h.strip() for h in a.horizons.split(",") if h.strip()]:
                vals = [r["multistep_episode_level"][H]["ee_rmse"]["mean"] for r in runs
                        if H in r["multistep_episode_level"]]
                if vals:
                    seed_block["multistep"][H] = mean_ci(vals)
                    seed_block["multistep_phys_" + H] = mean_ci(
                        [r["multistep_episode_level"][H]["phys_rmse"]["mean"] for r in runs
                         if H in r["multistep_episode_level"]])
            block[arm] = seed_block
        summary["splits"][split] = block

        # paired per-episode comparisons inside each seed, matched by episode id
        pairs = []
        for hi, lo in (("B", "M"), ("C", "B"), ("D", "C"), ("D", "B"), ("D", "E"),
                       ("B", "A"), ("C", "M"), ("D", "M")):
            seeds = [s for s in SEEDS if (hi, s, split) in evals and (lo, s, split) in evals]
            if not seeds:
                continue
            per_seed_diff = []
            per_seed_winrate = []
            pooled = []
            for s in seeds:
                a_hi = {e["episode_id"]: e for e in evals[(hi, s, split)]["per_episode"]}
                a_lo = {e["episode_id"]: e for e in evals[(lo, s, split)]["per_episode"]}
                ids = sorted(set(a_hi) & set(a_lo))
                diffs = np.array([a_hi[i]["phys_rmse"] - a_lo[i]["phys_rmse"] for i in ids])
                per_seed_diff.append(float(diffs.mean()))
                per_seed_winrate.append(float((diffs < 0).mean()))
                pooled.extend(float(x) for x in diffs)
            pairs.append({
                "comparison": "%s_vs_%s" % (hi, lo),
                "meaning": "negative = %s better than %s" % (hi, lo),
                "metric": "one-step d_proprio RMSE (episode level)",
                "seeds": seeds,
                "per_seed_mean_diff": per_seed_diff,
                "diff_across_seeds": mean_ci(per_seed_diff),
                "win_rate_per_seed": per_seed_winrate,
                "win_rate_mean": float(np.mean(per_seed_winrate)),
                # pooled over all (seed, episode) pairs; episodes repeat across seeds,
                # so this interval is optimistic and is reported only as a sanity check
                "pooled_over_seed_episode_pairs": mean_ci(pooled),
                "pooled_pairs": len(pooled),
            })
        summary["paired"][split] = pairs

    (RESULTS / "ablation_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # metrics.csv
    with open(RESULTS / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "arm", "seed", "episodes", "transitions",
                    "phys_rmse_episode_mean", "phys_rmse_ci_low", "phys_rmse_ci_high",
                    "ee_rmse_episode_mean", "ee_rmse_ci_low", "ee_rmse_ci_high",
                    "zero_phys_rmse", "zero_ee_rmse"] + ["rmse_" + b for b in BLOCKS])
        for split in SPLITS:
            for arm in ARMS:
                for seed in SEEDS:
                    r = evals.get((arm, seed, split))
                    if not r:
                        continue
                    el = r["episode_level"]
                    w.writerow([split, arm, seed, r["episodes"], r["transitions"],
                                round(el["phys_rmse"]["mean"], 8), round(el["phys_rmse"]["ci95_low"], 8),
                                round(el["phys_rmse"]["ci95_high"], 8),
                                round(el["ee_rmse"]["mean"], 8), round(el["ee_rmse"]["ci95_low"], 8),
                                round(el["ee_rmse"]["ci95_high"], 8),
                                round(el["zero_baseline_phys_rmse"]["mean"], 8),
                                round(el["zero_baseline_ee_rmse"]["mean"], 8)] +
                               [round(r["per_component_rmse"][b], 8) for b in BLOCKS])

    # long-format per-episode metrics
    with open(RESULTS / "episode_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "arm", "seed", "episode_id", "group", "success",
                    "phys_rmse", "ee_rmse"] + ["rmse_" + b for b in BLOCKS])
        for split in SPLITS:
            for arm in ARMS:
                for seed in SEEDS:
                    r = evals.get((arm, seed, split))
                    if not r:
                        continue
                    for e in r["per_episode"]:
                        w.writerow([split, arm, seed, e["episode_id"], e["group"], int(e["success"]),
                                    round(e["phys_rmse"], 8), round(e["ee_rmse"], 8)] +
                                   [round(e["blocks"][b], 8) for b in BLOCKS])

    # paired comparisons csv
    with open(RESULTS / "paired_comparisons.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "comparison", "diff_mean", "diff_ci_low", "diff_ci_high",
                    "win_rate_mean", "per_seed_diffs"])
        for split in SPLITS:
            for p in summary["paired"].get(split, []):
                d = p["diff_across_seeds"]
                w.writerow([split, p["comparison"], round(d["mean"], 8),
                            round(d["ci95_low"], 8), round(d["ci95_high"], 8),
                            round(p["win_rate_mean"], 4),
                            json.dumps([round(x, 8) for x in p["per_seed_mean_diff"]])])

    # print table
    for split in SPLITS:
        print("\n== split %s (episode-level, mean over seeds) ==" % split)
        print("%-4s %10s %10s %10s %10s" % ("arm", "phys_rmse", "ee_rmse", "multistep3", "multistep5"))
        for arm in ARMS:
            blk = summary["splits"][split].get(arm)
            if not blk:
                continue
            ms3 = blk["multistep"].get("3", {}).get("mean", float("nan"))
            ms5 = blk["multistep"].get("5", {}).get("mean", float("nan"))
            print("%-4s %10.5f %10.5f %10.5f %10.5f" % (
                arm, blk["phys_rmse_across_seeds"]["mean"], blk["ee_rmse_across_seeds"]["mean"], ms3, ms5))
        for p in summary["paired"][split]:
            d = p["diff_across_seeds"]
            print("  %-8s diff=%+.5f CI[%+.5f,%+.5f] win=%.2f" % (
                p["comparison"], d["mean"], d["ci95_low"], d["ci95_high"], p["win_rate_mean"]))
    print("\nWROTE", RESULTS / "ablation_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
