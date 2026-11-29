#!/usr/bin/env python3
"""M3.2.4: comparison charts for the A/B/C/D(+E) ablation (matplotlib, no display).

Run on the server (headless) after scripts/run_ablation.py:
    python3 scripts/m3_2_4_plots.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "m3_2_4" / "results"
PLOTS = ROOT / "data" / "m3_2_4" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)
BLOCKS = ["d_joint_pos", "d_joint_vel", "d_rotvec", "d_ee_linvel", "d_ee_angvel"]


def load():
    summary = json.loads((RESULTS / "ablation_summary.json").read_text(encoding="utf-8"))
    return summary


def bar_with_ci(ax, arms, means, lows, highs, color, label, per_seed=None):
    x = np.arange(len(arms))
    ax.bar(x, means, color=color, alpha=0.85, label=label)
    ax.errorbar(x, means, yerr=[np.array(means) - np.array(lows), np.array(highs) - np.array(means)],
                fmt="none", ecolor="black", capsize=4, lw=1)
    if per_seed:
        for i, vals in enumerate(per_seed):
            ax.scatter([i] * len(vals), vals, color="black", s=12, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.grid(axis="y", alpha=0.3)


def main() -> int:
    s = load()
    splits = list(s["splits"].keys())
    split = "test" if "test" in splits else splits[-1]
    block = s["splits"][split]
    arms = [a for a in ("A", "B", "C", "D", "E") if a in block]

    # ---- 1. one-step error per arm
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in ((axes[0], "phys_rmse", "one-step  d_proprio RMSE (23-D)"),
                           (axes[1], "ee_rmse", "one-step  d_ee RMSE (9-D)")):
        means = [block[a][key + "_across_seeds"]["mean"] for a in arms]
        lows = [block[a][key + "_across_seeds"]["ci95_low"] for a in arms]
        highs = [block[a][key + "_across_seeds"]["ci95_high"] for a in arms]
        per_seed = [block[a][key + "_per_seed"] for a in arms]
        bar_with_ci(ax, arms, means, lows, highs, "#4C78A8", title, per_seed)
        zero = block["A"]["episode_level_" + key]["mean"] if "A" in block else None
        ax.set_title("%s\nsplit=%s" % (title, split), fontsize=10)
        ax.set_ylabel("RMSE")
        if zero:
            ax.axhline(zero, color="crimson", ls="--", lw=1, label="zero-delta (A)")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "arm_comparison.png", dpi=150)
    plt.close(fig)

    # ---- 2. multi-step
    horizons = sorted({h for a in arms for h in block[a].get("multistep", {})}, key=int)
    if horizons:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for a in arms:
            ys = [block[a]["multistep"][h]["mean"] for h in horizons]
            ax.plot([int(h) for h in horizons], ys, marker="o", label="arm %s" % a)
        ax.set_xlabel("rollout horizon (control steps)")
        ax.set_ylabel("ee RMSE during rollout")
        ax.set_title("multi-step rollout error (episode-level mean, split=%s)" % split, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOTS / "multistep_error.png", dpi=150)
        plt.close(fig)

    # ---- 3. per-component
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = 0.8 / max(1, len(arms))
    x = np.arange(len(BLOCKS))
    for i, a in enumerate(arms):
        vals = [block[a]["per_component_rmse"][b] for b in BLOCKS]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width=width, label="arm %s" % a)
    ax.set_xticks(x)
    ax.set_xticklabels(BLOCKS, rotation=15)
    ax.set_ylabel("RMSE")
    ax.set_title("per-component error (split=%s, seed-averaged)" % split, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "per_component.png", dpi=150)
    plt.close(fig)

    # ---- 4. learning curves
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for a in arms:
        for seed in s["config"]["seeds"]:
            hist_path = ROOT / "models" / "innovation" / "m3_2_4" / ("arm%s_seed%d" % (a, seed)) / "history.json"
            if not hist_path.is_file():
                continue
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            epochs = [e["epoch"] for e in hist.get("epochs", [])]
            if not epochs:
                continue
            vals = [e["val_phys_rmse"] for e in hist["epochs"]]
            ax.plot(epochs, vals, lw=1, alpha=0.75)
        ax.plot([], [], label="arm %s" % a)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val d_proprio RMSE")
    ax.set_title("validation curves (train/val split only)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "learning_curves.png", dpi=150)
    plt.close(fig)

    # ---- 5. paired scatter C vs D on the test split
    pairs = s["paired"].get(split, [])
    cd = next((p for p in pairs if p["comparison"] == "D_vs_C"), None)
    if cd:
        seed0 = s["config"]["seeds"][0]
        def ep_map(arm):
            path = ROOT / "models" / "innovation" / "m3_2_4" / ("arm%s_seed%d" % (arm, seed0)) / ("eval_%s.json" % split)
            data = json.loads(path.read_text(encoding="utf-8"))
            return {e["episode_id"]: e["phys_rmse"] for e in data["per_episode"]}
        c = ep_map("C")
        d = ep_map("D")
        ids = sorted(set(c) & set(d))
        fig, ax = plt.subplots(figsize=(4.8, 4.8))
        ax.scatter([c[i] for i in ids], [d[i] for i in ids], s=28)
        lo = min(min(c[i], d[i]) for i in ids) * 0.98
        hi = max(max(c[i], d[i]) for i in ids) * 1.02
        ax.plot([lo, hi], [lo, hi], color="crimson", ls="--", lw=1)
        ax.set_xlabel("arm C per-episode RMSE")
        ax.set_ylabel("arm D per-episode RMSE")
        ax.set_title("paired per-episode comparison (seed %d, split=%s)\nbelow the line = vision helps"
                     % (seed0, split), fontsize=10)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(PLOTS / "paired_D_vs_C.png", dpi=150)
        plt.close(fig)

    print("PLOTS_WRITTEN", sorted(p.name for p in PLOTS.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
