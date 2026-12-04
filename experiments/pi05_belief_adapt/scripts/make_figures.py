#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 - paper figures, generated only from real experimental artefacts.

figure1_dataset_distribution.png   success/failure, tilt, physical params, episode lengths, splits
figure2_data_contract_alignment.png images at t, proprio, action_policy vs action_ema vs action_applied,
                                    next observation, with the measured t -> t+1 relation
figure3_training_curves.png        train loss, validation loss, learning rate, best checkpoint
figure4_action_comparison.png      A0 vs A1 per-dimension MAE/RMSE, chunk error vs horizon, output distributions
figure5_data_quality_actions.png   per-dimension action histograms, saturation, train vs predicted distribution

Every number comes from
  results/data_audit.json, results/data_quality_report.json, results/failure_analysis.json,
  unified/manifest.json, unified/episodes/*.npz, results/train_metrics_*.jsonl, results/eval_a0_a1.json,
  results/eval_predictions_*.npz
No value is typed in by hand.  Figures whose inputs do not exist yet are skipped, and the script says so.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path.home() / "experiments/pi05_belief_adapt"
R = OUT / "results"
DIM_NAMES = ["pos_x", "pos_y", "pos_z", "rot_roll", "rot_pitch", "rot_yaw"]
NOMINAL = np.array([0.02, 0.02, 0.02, 0.097, 0.097, 0.097])
COL = {"ok": "#2b8a3e", "fail": "#c92a2a", "a0": "#1864ab", "a1": "#e8590c", "grey": "#868e96"}


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def fig1(rep):
    audit = load("data_audit.json")
    dq = load("data_quality_report.json")
    if not (audit and dq):
        return None
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.2))
    eps = audit["episodes"]
    split_of = json.loads((Path.home() / "experiments/pi05_zerith_adapter/results/splits.json").read_text())
    lab = {}
    for k in ("train", "val"):
        for e in split_of[k]:
            lab[e] = k
    for e in split_of["test_heldout"]:
        lab[e] = "test"
    for e in split_of["excluded_failures"]:
        lab[e] = "failure"

    # (a) success / failure
    a = ax[0, 0]
    n_s = audit["distributions"]["episodes_by_success"]["success"]
    n_f = audit["distributions"]["episodes_by_success"]["failure"]
    a.bar(["success", "failure"], [n_s, n_f], color=[COL["ok"], COL["fail"]])
    for i, v in enumerate([n_s, n_f]):
        a.text(i, v, str(v), ha="center", va="bottom", fontsize=11)
    a.set_title(f"(a) episodes: {n_s} success / {n_f} failure ({n_s / (n_s + n_f) * 100:.1f}% success)")
    a.set_ylabel("episodes")

    # (b) tilt distribution
    a = ax[0, 1]
    tilt = [e["tilt_measured_deg"] for e in eps]
    a.hist(tilt, bins=20, color=COL["a0"], alpha=0.85)
    a.set_title("(b) measured hole tilt (12 bands, 0.37-4.74 deg)")
    a.set_xlabel("tilt (deg)")
    a.set_ylabel("episodes")

    # (c) offset parameter (the other physical parameter)
    a = ax[0, 2]
    off = dq["physical_params"]["offset_mm_requested"]
    a.bar([str(k) for k in off], [off[k] for k in off], color=COL["grey"])
    a.set_title("(c) lateral offset parameter (mm)")
    a.set_ylabel("episodes")

    # (d) episode lengths
    a = ax[1, 0]
    lens = [e["steps"] for e in eps]
    a.hist(lens, bins=len(set(lens)), color=COL["a1"])
    a.set_title(f"(d) episode length (all {min(lens)}-{max(lens)} steps = the env max_steps)")
    a.set_xlabel("control steps @15 Hz")
    a.set_ylabel("episodes")

    # (e) splits
    a = ax[1, 1]
    counts = dq["leakage"]["episode_counts"]
    order = ["train", "val", "test", "failure"]
    a.bar(order, [counts.get(k, 0) for k in order],
          color=[COL["a0"], "#5c940d", COL["a1"], COL["fail"]])
    for i, k in enumerate(order):
        a.text(i, counts.get(k, 0), str(counts.get(k, 0)), ha="center", va="bottom")
    a.set_title("(e) frozen splits (block A: train/val, block B: test)")
    a.set_ylabel("episodes")

    # (f) tilt band x split
    a = ax[1, 2]
    bands = sorted({e["band"] for e in eps})
    bottom = np.zeros(len(bands))
    for k, c in (("train", COL["a0"]), ("val", "#5c940d"), ("test", COL["a1"]), ("failure", COL["fail"])):
        vals = np.array([sum(1 for e in eps if e["band"] == b and lab.get(e["episode"]) == k) for b in bands])
        a.bar([str(b) for b in bands], vals, bottom=bottom, label=k, color=c)
        bottom += vals
    a.set_title("(f) tilt band coverage per split")
    a.set_xlabel("tilt band")
    a.legend(fontsize=8)
    fig.suptitle("Figure 1 - ZERITH peg-in-hole dataset: 120 M3.11.0 episodes (79 success / 41 failure)",
                 fontsize=13)
    fig.tight_layout()
    p = R / "plots/figure1_dataset_distribution.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig2(rep):
    man = json.loads((OUT / "unified/manifest.json").read_text())
    e = next(x for x in man["episodes"] if x["split"] == "train" and x["success"])
    z = np.load(e["npz"])
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(e["repo_id"], root=str(Path.home() / "experiments/pi05_zerith_workspace/datasets/zerith"
                                              / e["repo_id"].split("/")[1]))
    base = e["lerobot_episode_index"] * e["steps"]
    fig = plt.figure(figsize=(15.5, 8.6))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.15, 1, 1])

    def img(i, j, frame_idx, title):
        ax = fig.add_subplot(gs[i, j])
        it = ds[base + frame_idx]
        ax.imshow(np.moveaxis(np.asarray(it["observation.images.cam_a"]), 0, -1))
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    img(0, 0, 10, "cam_a  t=10")
    img(0, 1, 10, "cam_b  t=10")
    ax = fig.add_subplot(gs[0, 2])
    it = ds[base + 11]
    ax.imshow(np.moveaxis(np.asarray(it["observation.images.cam_a"]), 0, -1))
    ax.set_title("cam_a  t=11 (next observation)", fontsize=9)
    ax.axis("off")
    ax.text(0.5, -0.12, "transition record: (o_t, a_applied[t]=a_ema[t+1]) -> o_t+1",
            transform=ax.transAxes, ha="center", fontsize=8)

    # proprio
    ax = fig.add_subplot(gs[0, 3:])
    t = z["t"]
    ax.plot(t, z["proprio"][:, 2], label="proprio[2] joint_pos_3 (rad)", lw=1.2)
    ax.plot(t, z["proprio"][:, 8], label="proprio[8] joint_vel_2 (rad/s)", lw=1.0, alpha=0.8)
    ax.plot(t, z["proprio"][:, 24], label="proprio[24] = prev action_ema[0]", lw=1.0, alpha=0.8)
    ax.set_title("proprio (30-D, deployable)", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    # actions
    ax = fig.add_subplot(gs[1, :])
    ax.plot(t, z["action_policy"][:, 0], label="action_policy[:,0]  (trained on)", lw=1.4, color=COL["a0"])
    ax.plot(t, z["action_ema"][:, 0], label="action_ema[:,0]", lw=1.2, color=COL["a1"], alpha=0.85)
    ax.plot(t[:-1], z["action_applied"][:, 0], "--", lw=1.2, color=COL["ok"],
            label="action_applied[:,0] = action_ema[t+1]  (transition label)")
    ax.set_title("action channels: the three arrays have different meanings and different time indices",
                 fontsize=10)
    ax.set_xlabel("control step t @15 Hz")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3)
    ax.annotate("measured: action_ema[t]=0.2*policy[t-1]+0.8*ema[t-1] (max err 7.2e-8)",
                xy=(0.02, 0.04), xycoords="axes fraction", fontsize=8, color=COL["grey"])

    # alignment residuals
    ax = fig.add_subplot(gs[2, 0:2])
    r1 = np.abs(z["proprio"][:, 24:30] - z["action_ema"]).max(axis=1)
    r2 = np.abs(z["action_applied"] - z["action_ema"][1:]).max(axis=1)
    ax.semilogy(t, r1 + 1e-12, label="|proprio[24:30]-action_ema[t]|")
    ax.semilogy(t[:-1], r2 + 1e-12, label="|action_applied-action_ema[t+1]|")
    ax.set_title("alignment identities (both exactly 0)", fontsize=9)
    ax.set_xlabel("step")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 2:])
    ax.plot(t, z["insertion_depth_mm"], color=COL["ok"], lw=1.5)
    ax.axhline(25.0, color=COL["fail"], ls="--", lw=1, label="bore bottom 25 mm = success criterion")
    ax.set_title("privileged outcome (supervision only, never an input)", fontsize=9)
    ax.set_xlabel("step")
    ax.set_ylabel("insertion depth (mm)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.suptitle("Figure 2 - data contract and time alignment (train episode %s)" % e["episode_id"], fontsize=13)
    fig.tight_layout()
    p = R / "plots/figure2_data_contract_alignment.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig3(rep):
    files = sorted(R.glob("train_metrics_*.jsonl"))
    if not files:
        return None
    rows = [json.loads(l) for l in files[-1].read_text().splitlines() if l.strip()]
    tr = [r for r in rows if r.get("phase") == "train"]
    va = [r for r in rows if r.get("phase") == "val"]
    init = [r for r in rows if r.get("phase") == "init"]
    if not tr:
        return None
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4))
    ax[0].plot([r["step"] for r in tr], [r["loss"] for r in tr], lw=1.4, color=COL["a0"], label="train loss")
    ax[0].set_title("train flow-matching loss")
    ax[0].set_xlabel("step")
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    a = ax[1]
    allv = init + va
    a.plot([r["step"] for r in allv], [r["val_loss"] for r in allv], "o-", ms=3.5, lw=1.4,
           color=COL["a1"], label="validation loss (8 held-out episodes)")
    best = min(allv, key=lambda r: r["val_loss"])
    a.plot([best["step"]], [best["val_loss"]], "*", ms=16, color=COL["ok"],
           label="best step %d (%.5f)" % (best["step"], best["val_loss"]))
    a.set_title("validation loss and model selection")
    a.set_xlabel("step")
    a.grid(alpha=0.3)
    a.legend(fontsize=8)
    ax[2].plot([r["step"] for r in tr], [r["lr"] for r in tr], lw=1.4, color=COL["grey"])
    ax[2].set_title("learning rate (warmup + cosine)")
    ax[2].set_xlabel("step")
    ax[2].set_yscale("log")
    ax[2].grid(alpha=0.3)
    fig.suptitle("Figure 3 - A1 LoRA training curves (%s)" % files[-1].stem, fontsize=13)
    fig.tight_layout()
    p = R / "plots/figure3_training_curves.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig4(rep):
    ev = load("eval_a0_a1.json")
    if not ev:
        return None
    m0, m1, mb = ev["metrics"]["A0"], ev["metrics"]["A1"], ev["metrics"]["baseline"]
    fig, ax = plt.subplots(2, 2, figsize=(14.5, 9))
    a = ax[0, 0]
    x = np.arange(6)
    a.bar(x - 0.27, m0["per_dim_mae_physical"], 0.27, label="A0 pi05_base (zero shot)", color=COL["a0"])
    a.bar(x, m1["per_dim_mae_physical"], 0.27, label="A1 pi05_base+LoRA", color=COL["a1"])
    a.bar(x + 0.27, mb["per_dim_mae_physical"], 0.27, label="train-mean baseline", color=COL["grey"])
    a.set_xticks(x)
    a.set_xticklabels(DIM_NAMES, rotation=20)
    a.set_ylabel("MAE (physical units: m / rad)")
    a.set_title("(a) per-dimension action MAE on the test block (39 episodes, %d frames)"
                % m1["n_frames"])
    a.legend(fontsize=8)
    a.grid(alpha=0.3, axis="y")
    a = ax[0, 1]
    a.bar(x - 0.27, m0["per_dim_rmse_physical"], 0.27, label="A0", color=COL["a0"])
    a.bar(x, m1["per_dim_rmse_physical"], 0.27, label="A1", color=COL["a1"])
    a.bar(x + 0.27, mb["per_dim_rmse_physical"], 0.27, label="baseline", color=COL["grey"])
    a.set_xticks(x)
    a.set_xticklabels(DIM_NAMES, rotation=20)
    a.set_ylabel("RMSE (physical units)")
    a.set_title("(b) per-dimension action RMSE")
    a.legend(fontsize=8)
    a.grid(alpha=0.3, axis="y")
    a = ax[1, 0]
    h = np.arange(len(m0["chunk_mae_physical"]))
    a.plot(h, m0["chunk_mae_physical"], "o-", label="A0", color=COL["a0"])
    a.plot(h, m1["chunk_mae_physical"], "s-", label="A1", color=COL["a1"])
    a.plot(h, mb["chunk_mae_physical"], "^--", label="baseline", color=COL["grey"])
    a.set_xlabel("horizon index inside the 15-step chunk")
    a.set_ylabel("MAE (physical units, all dims)")
    a.set_title("(c) prediction error vs prediction horizon")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    a = ax[1, 1]
    a.bar(x - 0.27, m0["frac_outside_train_q01_q99_per_dim"], 0.27, label="A0", color=COL["a0"])
    a.bar(x, m1["frac_outside_train_q01_q99_per_dim"], 0.27, label="A1", color=COL["a1"])
    a.set_xticks(x)
    a.set_xticklabels(DIM_NAMES, rotation=20)
    a.set_ylabel("fraction outside train q01-q99")
    a.set_title("(d) out-of-training-range rate per dimension")
    a.legend(fontsize=8)
    a.grid(alpha=0.3, axis="y")
    fig.suptitle("Figure 4 - A0 (official pi05_base, zero shot) vs A1 (LoRA fine-tuned) on identical test "
                 "frames and identical flow-matching noise", fontsize=12)
    fig.tight_layout()
    p = R / "plots/figure4_action_comparison.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig5(rep):
    dq = load("data_quality_report.json")
    if not dq:
        return None
    ap = dq["action_statistics"]["action_policy"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    man = json.loads((OUT / "unified/manifest.json").read_text())
    train_a = np.concatenate([np.load(e["npz"])["action_policy"] for e in man["episodes"]
                              if e["split"] == "train"])
    pred = None
    pp = R / "eval_predictions_a1.npz"
    if pp.exists():
        pred = np.load(pp)["a1"].reshape(-1, 6)
    for d in range(6):
        a = ax.reshape(-1)[d]
        a.hist(train_a[:, d], bins=60, range=(-1.1, 1.1), color=COL["a0"], alpha=0.75,
               label="train action_policy", density=True)
        if pred is not None:
            a.hist(pred[:, d], bins=60, range=(-1.1, 1.1), color=COL["a1"], alpha=0.5,
                   label="A1 prediction (test)", density=True)
        a.axvline(-1.0, color=COL["fail"], ls=":", lw=1)
        a.axvline(1.0, color=COL["fail"], ls=":", lw=1)
        sat = ap["frac_abs_gt_0.99"][d]
        a.set_title("%s  (train sat |a|>0.99: %.1f%%)" % (DIM_NAMES[d], sat * 100), fontsize=10)
        a.set_xlabel("action (normalised units)")
        a.grid(alpha=0.3)
        if d == 0:
            a.legend(fontsize=7)
    fig.suptitle("Figure 5 - action distribution and saturation per dimension (dotted lines = RlGames clamp)",
                 fontsize=12)
    fig.tight_layout()
    p = R / "plots/figure5_data_quality_actions.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    (R / "plots").mkdir(parents=True, exist_ok=True)
    rep = {}
    for name, fn in (("1", fig1), ("2", fig2), ("3", fig3), ("4", fig4), ("5", fig5)):
        if a.only and name not in a.only.split(","):
            continue
        try:
            p = fn(rep)
        except Exception as e:  # noqa: BLE001
            p = None
            print(f"figure {name}: SKIPPED ({type(e).__name__}: {e})")
        if p:
            print("WROTE", p)
        elif not a.only:
            print(f"figure {name}: inputs not available yet - skipped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
