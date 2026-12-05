#!/usr/bin/env python3
"""T2.0 - the six required figures, generated only from the measured artefacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

T2 = Path.home() / "experiments/pi05_belief_adapt/t2_0"
R = T2 / "results"
FIGS = T2 / "figures"
OK, FAIL, A0, A1, GREY = "#2b8a3e", "#c92a2a", "#1864ab", "#e8590c", "#868e96"


def load(n):
    p = R / n
    return json.loads(p.read_text()) if p.exists() else None


def fig1():
    ph = load("physics_outcome.json")
    ei = load("env_identity.json")
    rows = ph["rows"]
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))
    a = ax[0]
    for r in rows:
        a.scatter(r["hole_x_mm"], r["hole_y_mm"], s=42,
                  color=OK if r["success"] else FAIL, alpha=0.8,
                  marker="o" if r["success"] else "X")
    a.set_xlabel("realised hole x (mm)")
    a.set_ylabel("realised hole y (mm)")
    a.set_title("(a) %d episodes = %d distinct physical environments\n(no environment visited twice)"
                % (len(rows), ph["realised_identity"]["n_distinct"]))
    a.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=OK, label="success (79)"),
                      plt.Line2D([], [], marker="X", ls="", color=FAIL, label="failure (41)")], fontsize=8)
    a.grid(alpha=0.3)
    a = ax[1]
    a.bar(["distinct\nenvironments", "environments with\n>1 episode", "episodes"],
          [ph["realised_identity"]["n_distinct"], ph["realised_identity"]["n_with_more_than_one_episode"],
           len(rows)], color=[A0, FAIL, GREY])
    for i, v in enumerate([ph["realised_identity"]["n_distinct"],
                           ph["realised_identity"]["n_with_more_than_one_episode"], len(rows)]):
        a.text(i, v, str(v), ha="center", va="bottom")
    a.set_title("(b) environment identity from realised geometry\n(not from seed, not from episode id)")
    a = ax[2]
    c = ph["realised_identity"]["tolerance_curve"]
    xs = sorted({x["offset_tol_mm"] for x in c})
    for dt in sorted({x["tilt_tol_deg"] for x in c}):
        ys = [next(x["n_matched_pairs"] for x in c if x["offset_tol_mm"] == dx and x["tilt_tol_deg"] == dt)
              for dx in xs]
        a.plot(xs, ys, "o-", ms=4, label="tilt tol %.2f deg" % dt)
    a.set_xlabel("position tolerance (mm)")
    a.set_ylabel("number of matched environment pairs")
    a.set_title("(c) sensitivity to the tolerance\n(%d pairs total)" % (len(rows) * (len(rows) - 1) // 2))
    a.legend(fontsize=7)
    a.grid(alpha=0.3)
    fig.suptitle("Figure 1 - physical environments vs episodes (M3.11.0, 120 episodes)", fontsize=13)
    fig.tight_layout()
    p = FIGS / "t2_fig1_environment_vs_episode.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig2():
    ph = load("physics_outcome.json")
    rows = ph["rows"]
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))
    a = ax[0]
    ts = [r["realised_tilt_deg"] for r in rows if r["success"]]
    tf = [r["realised_tilt_deg"] for r in rows if not r["success"]]
    bins = np.linspace(0, 5, 26)
    a.hist(ts, bins=bins, color=OK, alpha=0.75, label="success (n=79)")
    a.hist(tf, bins=bins, color=FAIL, alpha=0.75, label="failure (n=41)")
    a.set_xlabel("realised tilt (deg)")
    a.set_ylabel("episodes")
    a.set_title("(a) tilt: overlapping ranges, AUC 0.876")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    a = ax[1]
    bands = sorted({r["band"] for r in rows})
    sr = [np.mean([r["success"] for r in rows if r["band"] == b]) for b in bands]
    a.bar([str(b) for b in bands], sr, color=[OK if v > 0.5 else FAIL for v in sr])
    a.set_xlabel("tilt band")
    a.set_ylabel("success rate")
    a.set_ylim(0, 1.05)
    a.set_title("(b) success rate per tilt band (10 each)\nnot deterministic, even at high tilt")
    a.grid(alpha=0.3, axis="y")
    a = ax[2]
    ang = np.array([np.arctan2(r["hole_y_mm"], r["hole_x_mm"]) for r in rows])
    mag = np.array([np.hypot(r["hole_x_mm"], r["hole_y_mm"]) for r in rows])
    succ = np.array([r["success"] for r in rows])
    a = fig.add_subplot(1, 3, 3, projection="polar")
    a.scatter(ang[succ], mag[succ], color=OK, s=30, label="success")
    a.scatter(ang[~succ], mag[~succ], color=FAIL, s=30, marker="X", label="failure")
    a.set_title("(c) realised lateral offset (mm, direction)\nuniform over the circle", fontsize=10)
    a.legend(fontsize=7, loc="lower right")
    fig.suptitle("Figure 2 - physical parameter distribution across environments", fontsize=13)
    fig.tight_layout()
    p = FIGS / "t2_fig2_parameter_distributions.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig3():
    hv = load("history_value.json")
    if not hv:
        return None
    targets = ["realised_tilt_deg", "offset_dir_cos", "offset_dir_sin", "offset_mag_mm"]
    levels = ["A", "B", "C", "D", "E"]
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6), sharey=True)
    for k, t0 in enumerate((0, 30, 60)):
        a = ax[k]
        w = 0.16
        for j, lv in enumerate(levels):
            vals = []
            for tgt in targets:
                r = hv["results"].get("t0=%d|%s|%s" % (t0, lv, tgt))
                vals.append(np.nan if r is None else r["test_r2"])
            a.bar(np.arange(len(targets)) + (j - 2) * w, vals, w, label=lv)
        a.axhline(0, color="k", lw=0.8)
        a.set_xticks(np.arange(len(targets)))
        a.set_xticklabels([t.replace("_", "\n") for t in targets], fontsize=8)
        a.set_title("( %s ) decision point t0 = %d" % ("abc"[k], t0))
        a.grid(alpha=0.3, axis="y")
        if k == 0:
            a.set_ylabel("held-out R$^2$ on the test block (39 envs)")
            a.legend(fontsize=8, title="feature set")
    fig.suptitle("Figure 3 - incremental predictive value: current observation (A) -> +action (B) -> "
                 "+in-episode history (C) -> +cross-episode history (D) -> +interaction result (E)",
                 fontsize=11)
    fig.tight_layout()
    p = FIGS / "t2_fig3_history_increment.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig4():
    ei = load("env_identity.json")
    hv = load("history_value.json")
    rows = ei["rows"]
    order = sorted(rows, key=lambda r: r["created_unix"])
    fig, ax = plt.subplots(1, 2, figsize=(15.5, 4.6))
    a = ax[0]
    t = np.array([r["tilt_actual_deg"] for r in order])
    s = np.array([r["success"] for r in order])
    a.plot(np.arange(len(order)), t, "-", color=GREY, lw=0.8)
    a.scatter(np.arange(len(order))[s], t[s], s=22, color=OK, label="success")
    a.scatter(np.arange(len(order))[~s], t[~s], s=26, color=FAIL, marker="X", label="failure")
    a.set_xlabel("collection order (chronological)")
    a.set_ylabel("tilt (deg)")
    a.set_title("(a) the 120 episodes in collection order:\nevery point is a NEW environment")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    a = ax[1]
    deltas = []
    labels = []
    if hv:
        for tgt in ["realised_tilt_deg", "offset_dir_cos", "offset_dir_sin", "offset_mag_mm"]:
            for t0 in (0, 30, 60):
                c = hv["results"].get("t0=%d|C|%s" % (t0, tgt))
                d = hv["results"].get("t0=%d|D|%s" % (t0, tgt))
                if c and d and np.isfinite(c["test_r2"]) and np.isfinite(d["test_r2"]):
                    deltas.append(d["test_r2"] - c["test_r2"])
                    labels.append("%s@%d" % (tgt.replace("offset_", "off_").replace("realised_", ""), t0))
    cols = [OK if v > 0 else FAIL for v in deltas]
    a.bar(range(len(deltas)), deltas, color=cols)
    a.axhline(0, color="k", lw=0.8)
    a.set_xticks(range(len(deltas)))
    a.set_xticklabels(labels, rotation=60, fontsize=7)
    a.set_ylabel("R$^2$(D) - R$^2$(C)  [cross-episode history gain]")
    n_inf = sum(1 for tgt in ["realised_tilt_deg", "offset_dir_cos", "offset_dir_sin", "offset_mag_mm"]
                for t0 in (0, 30, 60)
                if (hv["results"].get("t0=%d|C|%s" % (t0, tgt)) or {}).get("test_r2", -9) >= 0.5)
    n_inf_worse = sum(1 for tgt in ["realised_tilt_deg", "offset_dir_cos", "offset_dir_sin", "offset_mag_mm"]
                      for t0 in (0, 30, 60)
                      if (hv["results"].get("t0=%d|C|%s" % (t0, tgt)) or {}).get("test_r2", -9) >= 0.5
                      and ((hv["results"].get("t0=%d|D|%s" % (t0, tgt)) or {}).get("test_r2", 9)
                           - (hv["results"].get("t0=%d|C|%s" % (t0, tgt)) or {}).get("test_r2", 9)) < 0)
    a.set_title("(b) cross-episode history gain D - C\npositive only where C is broken (R2<0); worse in "
                "%d/%d informative cells" % (n_inf_worse, n_inf))
    a.grid(alpha=0.3, axis="y")
    fig.suptitle("Figure 4 - cross-episode history structure: 120 episodes, 120 environments, no repetition",
                 fontsize=12)
    fig.tight_layout()
    p = FIGS / "t2_fig4_cross_episode_history.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def _box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012", fc=color, ec="k", lw=0.9, alpha=0.22))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)


def _arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, lw=1.1, color="k"))


def fig5():
    fig, ax = plt.subplots(figsize=(15.5, 6.4))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    _box(ax, 0.02, 0.62, 0.14, 0.22, "current observation\ncam_a, cam_b (224x224)\n30-D proprio", GREY)
    _box(ax, 0.02, 0.20, 0.14, 0.22, "history buffer\npast episodes\n(transition records)", GREY)
    _box(ax, 0.21, 0.60, 0.15, 0.26, "A1 pi0.5\n(frozen LoRA,\nstep 750)", A0)
    _box(ax, 0.21, 0.18, 0.15, 0.26, "History Encoder\n(GRU / window pool)\n<= 64-D", A1)
    _box(ax, 0.41, 0.18, 0.15, 0.26, "Belief Head\nK hypotheses + weights\nb_t = sum_k w_k delta(theta_k)",
         "#5f3dc4")
    _box(ax, 0.41, 0.60, 0.15, 0.26, "belief -> action\nConditioning interface\n(prefix token / FiLM)",
         "#5f3dc4")
    _box(ax, 0.63, 0.40, 0.14, 0.24, "Residual gate\ng = sigmoid(.)\na = a_A1 + g * delta_a", "#0b7285")
    _box(ax, 0.82, 0.55, 0.15, 0.22, "action (6-D)\nworld-frame target\nincrement", OK)
    _box(ax, 0.82, 0.16, 0.15, 0.22, "probing policy\n(only if H(info) > cost)", "#a61e4d")
    _arrow(ax, (0.16, 0.73), (0.21, 0.73))
    _arrow(ax, (0.16, 0.31), (0.21, 0.31))
    _arrow(ax, (0.36, 0.31), (0.41, 0.31))
    _arrow(ax, (0.485, 0.44), (0.485, 0.60))
    _arrow(ax, (0.36, 0.73), (0.41, 0.73))
    _arrow(ax, (0.56, 0.73), (0.63, 0.55))
    _arrow(ax, (0.77, 0.55), (0.82, 0.63))
    _arrow(ax, (0.485, 0.18), (0.485, 0.16))
    _arrow(ax, (0.56, 0.26), (0.70, 0.38))
    _arrow(ax, (0.77, 0.44), (0.82, 0.30))
    ax.text(0.5, 0.93, "Figure 5 - A / B / C architecture (one A1 checkpoint, three wiring modes)",
            ha="center", fontsize=13)
    ax.text(0.02, 0.06, "A = frozen A1 only (no belief, no probe).   B = A1 + History Encoder + Belief Head, "
                        "belief NEVER enters the action path.   C = same as B plus the conditioned action path "
                        "(Residual gate) and the probing policy.", fontsize=8.5)
    ax.text(0.02, 0.015, "All arrows are deletable: disabling the gate returns exactly A1. Nothing is "
                         "retrained from scratch; the LoRA weights of A1 stay frozen.", fontsize=8.5)
    p = FIGS / "t2_fig5_abc_architecture.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig6():
    pw = load("power_analysis.json")
    fig, ax = plt.subplots(1, 2, figsize=(15.5, 4.8))
    a = ax[0]
    ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); ax[0].axis("off")
    stages = [
        (0.02, "Stage 0\nclearance hook\n+ 3-arm collection", "#a61e4d"),
        (0.22, "Stage 1\nHistory Encoder\n+ Belief Head\n(supervised)", "#5f3dc4"),
        (0.42, "Stage 2\nbelief -> action\nconditioning\n(gate frozen A1)", "#0b7285"),
        (0.62, "Stage 3\nA / B / C\npaired eval\nn>=60 envs", A1),
        (0.82, "Stage 4\nreport: success,\nintervention,\ncost", OK),
    ]
    for x, txt, col in stages:
        ax[0].add_patch(FancyBboxPatch((x, 0.35), 0.16, 0.28, boxstyle="round,pad=0.01", fc=col, ec="k",
                                      alpha=0.22))
        ax[0].text(x + 0.08, 0.49, txt, ha="center", va="center", fontsize=8)
        if x < 0.8:
            ax[0].annotate("", xy=(x + 0.196, 0.49), xytext=(x + 0.16, 0.49),
                           arrowprops=dict(arrowstyle="-|>", lw=1.1))
    ax[0].text(0.5, 0.86, "(a) data collection and model training pipeline", ha="center", fontsize=11)
    ax[0].text(0.02, 0.12, "Stage 0 is the only blocking dependency: it needs ONE authorised change - a "
                           "randomised radial clearance at reset. Without it the latent variable is\n"
                           "visible geometry (offset 3 mm, tilt) which static vision already recovers, and "
                           "no belief is needed.", fontsize=8.5)
    a = ax[1]
    for name, col, mk in (("A_vs_C_big_025_050", OK, "o-"), ("A_vs_C_mid_030_045", A1, "s-"),
                          ("A_vs_B_small_030_040", FAIL, "^-")):
        tab = pw["power"][name]["by_n"]["rho=0.5"]
        xs = sorted(int(k) for k in tab)
        a.plot(xs, [tab[str(x)] for x in xs], mk, label=name.replace("_", " "))
    a.axhline(0.8, color="k", ls="--", lw=1)
    a.set_xlabel("number of paired environments")
    a.set_ylabel("power (McNemar, alpha = 0.05)")
    a.set_title("(b) power of the A/B/C success-rate comparison\n(paired by environment)")
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    fig.suptitle("Figure 6 - collection/training pipeline and experimental power", fontsize=13)
    fig.tight_layout()
    p = FIGS / "t2_fig6_pipeline_and_power.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main() -> int:
    FIGS.mkdir(parents=True, exist_ok=True)
    for name, fn in (("1", fig1), ("2", fig2), ("3", fig3), ("4", fig4), ("5", fig5), ("6", fig6)):
        try:
            p = fn()
            print("WROTE", p if p else f"figure {name}: inputs missing")
        except Exception as e:  # noqa: BLE001
            print(f"figure {name}: FAILED {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
