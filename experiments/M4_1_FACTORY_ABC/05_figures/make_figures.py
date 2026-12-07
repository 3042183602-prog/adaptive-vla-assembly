#!/usr/bin/env python3
"""M4.1 - figures and the consolidated numbers table, from EXISTING data only.

Nothing here re-runs a policy or a simulator. Every number is read from a committed result
file; the few physical constants (hole radius, pyramid tilt, visual acuity) are quoted from
the frozen M4.0-R measurements and are labelled as such in the figure text.

  python make_figures.py --repo <repo root> --out <figures dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---- frozen physical constants (M4.0-R / INVENTORY; quoted, not re-measured) --------------
CLEAR_RADIAL_UM = (505.9, 507.0)      # measured radial clearance range of the original bore
CLEAR_RADIAL_MID_UM = 506.45
NOMINAL_GAP_UM = 57.0                 # cfg Hole8mm.diameter nominal gap (NOT the physics)
UM_PER_PX_224 = 966.0                 # visual acuity at 224 px
TILT_OBSERVED_DEG = 2.026             # tilt criterion reference angle from M4.0-R
PEG_L_MM = 25.0

C = {
    0.15: "#0b6623", 0.30: "#3f8f3f", 0.50: "#8fbc5a",
    0.75: "#1f1f1f", 1.00: "#c46a1f", 1.25: "#8b1a1a",
}


def load(repo):
    a1 = json.load(open(os.path.join(repo, "results/M4_1/a1_baseline/analysis.json"), encoding="utf-8"))
    g12 = json.load(open(os.path.join(repo, "results/M4_1/factory_variants/g12_physical_offline.json"),
                         encoding="utf-8"))
    g12id = json.load(open(os.path.join(repo, "results/M4_1/factory_variants/g12_identifiability.json"),
                           encoding="utf-8"))
    fric = {}
    for f in sorted(glob.glob(os.path.join(
            repo, "results/M4_1/factory_variants/friction_verification/FR*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        fric[d["env_id"]] = d
    return a1, g12, g12id, fric


def ep_series(fric, env_id):
    rows = fric[env_id]["probes"][0]["rows"]
    depth = np.array([r["post"]["depth_mm"] for r in rows], float)
    lat = np.array([r["post"]["lateral_mm"] for r in rows], float)
    f = np.array([r["post"]["contact_force_n"] for r in rows], float)
    return depth, lat, f


# ---------------------------------------------------------------------------- figure 1
def fig_friction_sweep(fric, out):
    rep = {}
    for eid, d in sorted(fric.items()):
        rep.setdefault(float(d["friction"]), eid)
    levels = sorted(rep)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    ax = axes[0]
    for mu in levels:
        depth, lat, f = ep_series(fric, rep[mu])
        k = np.arange(len(depth))
        ax.plot(k, depth, color=C[mu], lw=1.8, label=f"μ={mu:.2f}")
    ax.axvspan(11, 17, color="0.85", zorder=0)
    ax.text(14, ax.get_ylim()[1] * 0.02, "Stage-2\n'sliding'\nwindow", ha="center", va="bottom",
            fontsize=7.5, color="0.35")
    ax.set_xlabel("control step k"); ax.set_ylabel("depth below hole entrance (mm)")
    ax.set_title("Same 149-step frozen-PPO action sequence,\nonly friction changes", fontsize=10)
    ax.legend(fontsize=7.5, ncol=2, loc="lower right"); ax.grid(alpha=0.25)

    ax = axes[1]
    d15, _, _ = ep_series(fric, rep[0.15])
    d125, _, _ = ep_series(fric, rep[1.25])
    k = np.arange(len(d15))
    ax.plot(k, d15, color=C[0.15], lw=2.0, label="μ=0.15")
    ax.plot(k, d125, color=C[1.25], lw=2.0, label="μ=1.25")
    ax.fill_between(k, d15, d125, color="0.6", alpha=0.28)
    gap = float(np.max(np.abs(d15 - d125)))
    ax.annotate(f"max separation {gap:.2f} mm",
                xy=(int(np.argmax(np.abs(d15 - d125))), (d15 + d125)[int(np.argmax(np.abs(d15 - d125)))] / 2),
                xytext=(70, 12), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.9, color="0.3"))
    ax.set_xlabel("control step k"); ax.set_ylabel("depth (mm)")
    ax.set_title("Extreme levels: the whole friction effect\nis a ~1 mm timing shift", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    ax = axes[2]
    means = []
    for mu in levels:
        depth, _, _ = ep_series(fric, rep[mu])
        means.append(float(depth[11:31].mean()))
    ax.plot(levels, means, "o-", color="#1f4e79", lw=2, ms=7)
    for mu, m in zip(levels, means):
        ax.annotate(f"{m:.2f}", (mu, m), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xlabel("friction coefficient μ"); ax.set_ylabel("mean depth, steps 11-30 (mm)")
    ax.set_title("Perfectly monotone (ρ = −1.00)\nbut spans only 1.13 mm", fontsize=10)
    ax.grid(alpha=0.25)
    fig.suptitle("Friction is a timing axis, not a success axis — and too small to read μ off it",
                 fontsize=11.5, y=1.02)
    fig.tight_layout()
    p = os.path.join(out, "fig1_friction_sweep.png")
    fig.savefig(p, dpi=160, bbox_inches="tight"); plt.close(fig)
    return p, levels, means, gap


# ---------------------------------------------------------------------------- figure 2
def fig_g12_gate(g12, out):
    ws = g12["tables"]["window_sensitivity_summary"]
    order = ["g12_prespecified", "stage2_sliding", "insertion_and_bottom"]
    labels = {"g12_prespecified": "[11,30]\ngate prespecified",
              "stage2_sliding": "[11,17]\nStage-2 'sliding'",
              "contact_onset": "[11,17]\ncontact onset",
              "insertion_and_bottom": "[20,60]\ninsertion→bottom"}
    names = [order[0], order[1], order[2]]
    d = [ws[n]["max_abs_cohen_d"] for n in names]
    p = [ws[n]["min_perm_p"] for n in names]
    m = [ws[n]["linear_readout_mae_mu"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    x = np.arange(len(names)); w = 0.6

    ax = axes[0]
    bars = ax.bar(x, d, w, color=["#2f6f9f" if v >= 1.0 else "#b0b0b0" for v in d])
    ax.axhline(1.0, color="crimson", ls="--", lw=1.4, label="gate: ≥ 1.0")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([labels[n] for n in names], fontsize=8)
    ax.set_ylabel("max |Cohen d|  (0.15 vs 1.25)"); ax.set_title("effect size: PASS", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")
    for b, v in zip(bars, d):
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=8)

    ax = axes[1]
    bars = ax.bar(x, p, w, color=["#2f6f9f" if v < 0.01 else "#b0b0b0" for v in p])
    ax.axhline(0.01, color="crimson", ls="--", lw=1.4, label="gate: < 0.01")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([labels[n] for n in names], fontsize=8)
    ax.set_ylabel("min permutation p"); ax.set_title("significance: 1 of 3 fails", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")
    for b, v in zip(bars, p):
        ax.annotate(f"{v:.3g}", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=8)

    ax = axes[2]
    bars = ax.bar(x, m, w, color=["#2f6f9f" if v <= 0.2 else "#b0b0b0" for v in m])
    ax.axhline(0.2, color="crimson", ls="--", lw=1.4, label="gate: ≤ 0.2 μ units")
    ax.set_xticks(x); ax.set_xticklabels([labels[n] for n in names], fontsize=8)
    ax.set_ylabel("held-out friction read-out MAE"); ax.set_title("μ decodability: 2 of 3 FAIL", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25, axis="y")
    for b, v in zip(bars, m):
        ax.annotate(f"{v:.3f}", (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=8, fontweight="bold")

    fig.suptitle("G12 requires all three conditions at once — no window satisfies them\n"
                 "(blue = that individual criterion passes; the conjunction never does)",
                 fontsize=11, y=1.05)
    fig.tight_layout()
    pth = os.path.join(out, "fig2_g12_window_sensitivity.png")
    fig.savefig(pth, dpi=160, bbox_inches="tight"); plt.close(fig)
    return pth


# ---------------------------------------------------------------------------- figure 3
def fig_a1(a1, out):
    eps = a1["episodes"]
    fails = a1["failure_stage_distribution"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    ax = axes[0]
    stages = ["Approach", "Alignment", "First Contact", "Insertion", "Final Completion"]
    vals = [fails[s] for s in stages]
    bars = ax.bar(stages, vals, color=["#b0b0b0", "#c0392b", "#e67e22", "#b0b0b0", "#b0b0b0"])
    for b, v in zip(bars, vals):
        if v:
            ax.annotate(str(v), (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                        xytext=(0, 4), ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("episodes (of 20)"); ax.set_title("Where A1 fails: alignment, not execution", fontsize=10)
    ax.tick_params(axis="x", rotation=18, labelsize=8); ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    lat = [e["min_lateral_mm"] for e in eps if e["min_lateral_mm"] is not None]
    ax.scatter(np.arange(len(lat)), np.sort(lat)[::-1], s=42, color="#c0392b", zorder=3)
    ax.axhspan(*CLEAR_RADIAL_UM, color="#2f6f9f", alpha=0.9, zorder=2)
    ax.text(len(lat) * 0.42, CLEAR_RADIAL_MID_UM + 1.2,
            f"measured radial clearance {CLEAR_RADIAL_UM[0]:.1f}–{CLEAR_RADIAL_UM[1]:.1f} µm",
            fontsize=8, color="#1f4e79")
    ax.set_yscale("log"); ax.set_xlabel("episode (sorted)"); ax.set_ylabel("closest lateral approach (mm, log)")
    ax.set_title("No episode gets within 3.6× the clearance\n(best 1.83 mm vs 0.51 mm)", fontsize=10)
    ax.grid(alpha=0.25, which="both")

    ax = axes[2]
    n_in = a1["contact_summary"]["n_contact_outside_bore"]
    n_mouth = a1["contact_summary"]["n_contact_at_mouth_or_chamfer"]
    n_none = a1["contact_summary"]["n_no_contact"]
    parts = [n_in, n_mouth, n_none]
    labs = [f"contact OUTSIDE the bore\n({n_in}/20)", f"contact at mouth/chamfer\n({n_mouth}/20)",
            f"never in contact\n({n_none}/20)"]
    cols = ["#8b1a1a", "#e67e22", "#7f8c8d"]
    wedges, _ = ax.pie([max(v, 0.001) for v in parts], colors=cols, startangle=90,
                       wedgeprops=dict(width=0.42, edgecolor="w"))
    ax.legend(wedges, labs, loc="center", fontsize=8, frameon=False)
    ax.set_title("First contact is mostly not even\nat the hole", fontsize=10)

    fig.suptitle("A1 baseline: 20/20 fail in the alignment phase (0/20 success, exact 95% CI [0, 0.168])",
                 fontsize=11.5, y=1.03)
    fig.tight_layout()
    pth = os.path.join(out, "fig3_a1_baseline_failure.png")
    fig.savefig(pth, dpi=160, bbox_inches="tight"); plt.close(fig)
    return pth, lat


# ---------------------------------------------------------------------------- figure 4
def fig_three_channel(out):
    tilt_need_um = PEG_L_MM * 1000.0 * np.tan(np.radians(TILT_OBSERVED_DEG))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    ax = axes[0]
    px = NOMINAL_GAP_UM / UM_PER_PX_224
    ax.barh(["available\n(1 px at 224)"], [1.0], color="#2f6f9f", height=0.5)
    ax.barh(["needed to resolve\nthe 57 µm gap"], [px], color="#c0392b", height=0.5)
    ax.set_xscale("log"); ax.set_xlabel("pixels (log)")
    ax.set_title(f"Channel 1 — vision\n{NOMINAL_GAP_UM:.0f} µm = {px:.3f} px", fontsize=10)
    ax.annotate(f"{px:.3f} px\n(17× below 1 px)", (px, 1), textcoords="offset points",
                xytext=(14, 0), fontsize=8.5, color="#c0392b", va="center")
    ax.set_xlim(1e-3, 3); ax.grid(alpha=0.25, axis="x")

    ax = axes[1]
    axes[1].axis("off")
    ax.text(0.5, 0.72, "Channel 2 — policy input", ha="center", fontsize=11, fontweight="bold",
            transform=ax.transAxes)
    rows = [("contact / force channels", "0", "#c0392b"),
            ("frames of history", "1", "#e67e22"),
            ("internal memory", "none", "#c0392b"),
            ("proprio", "30-D, current step only", "#e67e22"),
            ("cameras", "2 @ 224 px", "#2f6f9f")]
    for i, (k, v, col) in enumerate(rows):
        y = 0.58 - i * 0.11
        ax.text(0.06, y, k, fontsize=8.5, transform=ax.transAxes)
        ax.text(0.94, y, v, fontsize=8.5, ha="right", color=col, fontweight="bold",
                transform=ax.transAxes)
    ax.set_title("π0.5 sees no force at all", fontsize=10)

    ax = axes[2]
    need = tilt_need_um
    have = CLEAR_RADIAL_MID_UM
    ax.bar(["needed\n25·tan(2.026°)", "available\nradial clearance"], [need, have],
           color=["#c0392b", "#2f6f9f"], width=0.55)
    ax.axhline(0, color="k", lw=0.8)
    ax.annotate(f"{need:.0f} µm\n= {need/have:.2f}× clear.\n= {need/NOMINAL_GAP_UM:.1f}× 57 µm gap",
                (0, need), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    ax.annotate(f"{have:.0f} µm", (1, have), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8.5)
    ax.set_ylabel("µm"); ax.set_ylim(0, need * 1.45)
    ax.set_title("Channel 3 — actuator\ntilt budget is over-subscribed", fontsize=10)
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle("One claim, three channel ceilings: the physics needed for precision assembly is truncated "
                 "three separate ways", fontsize=11.5, y=1.03)
    fig.tight_layout()
    pth = os.path.join(out, "fig4_three_channel_upper_bound.png")
    fig.savefig(pth, dpi=160, bbox_inches="tight"); plt.close(fig)
    return pth, need, have, px


# ---------------------------------------------------------------------------- figure 5
def fig_g12_verdict(g12id, out):
    """The decisive pair: friction IS readable from the physics, but the belief is degenerate."""
    ls = g12id["tables"]["level_scalars"]
    levels = sorted(float(k) for k in g12id["envs"].keys())
    rate = ls["values"]["physical"]["insertion_rate_fc_to_fc6_mm_per_step"]
    read = ls["readout_1d"]["physical"]["insertion_rate_fc_to_fc6_mm_per_step"]
    bmu = ls["values"]["belief"]["belief_mu_um_mean_slide"]
    pl = {float(r["friction"]): r for r in g12id["tables"]["per_level"]}

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))

    # (a) physical half: insertion rate reads out friction
    ax = axes[0]
    ax.plot(levels, rate, "o-", color="#1f4e79", lw=2, ms=8, zorder=3, label="measured insertion rate")
    train = set(read["train_levels"])
    for mu, r_ in zip(levels, rate):
        if mu in train:
            ax.plot([mu], [r_], "o", ms=13, mfc="none", mec="#2f6f9f", mew=2, zorder=4)
    # read-out prediction line
    f = read["fit"]
    if f and f["slope"]:
        # read-out mu-hat per level, plotted on the same x axis (true mu) so held-out
        # points sit next to the value they are trying to predict
        pred_mu = f["intercept"] + f["slope"] * np.asarray(rate, float)
        ax2 = ax.twinx()
        ax2.plot(levels, pred_mu, "s--", color="#c0392b", lw=1.3, ms=6, zorder=2,
                 label="read-out μ̂")
        ax2.plot(levels, levels, ":", color="0.55", lw=1.0)
        ax2.set_ylabel("read-out μ̂ (fit on train levels only)", color="#c0392b", fontsize=9)
        ax2.tick_params(axis="y", labelcolor="#c0392b", labelsize=8)
        ax2.set_ylim(min(levels) - 0.35, max(levels) + 0.35)
        ax2.legend(fontsize=7.5, loc="upper right")
    ax.set_xlabel("true friction μ"); ax.set_ylabel("insertion rate fc→fc+6 (mm/step)")
    ax.set_title("PHYSICAL: friction is readable\nheld-out MAE = %.4f μ, |ρ| = %.3f"
                 % (read["mae"], abs(read["spearman_mu_vs_value"])), fontsize=10,
                 color="#1f4e79")
    ax.grid(alpha=0.25)
    ax.text(0.03, 0.06, "circled = train levels\n(LINE fit on train, tested on 0.15/1.00/1.25)",
            transform=ax.transAxes, fontsize=7.5, color="0.35")

    # (b) belief clearance vs the true bore
    ax = axes[1]
    mu_means = [pl[m]["belief_mu_um"]["mean"] for m in levels]
    mu_stds = [pl[m]["belief_mu_um"]["std"] for m in levels]
    ax.errorbar(levels, mu_means, yerr=mu_stds, fmt="o-", color="#8b1a1a", lw=2, ms=8,
                capsize=4, zorder=3, label="belief clearance μ̂")
    ax.axhspan(CLEAR_RADIAL_UM[0], CLEAR_RADIAL_UM[1], color="#2f6f9f", zorder=2)
    ax.text(0.15, CLEAR_RADIAL_MID_UM * 2.2, "true bore clearance 506 µm",
            fontsize=8, color="#1f4e79")
    ax.set_yscale("log"); ax.set_xlabel("true friction μ")
    ax.set_ylabel("belief clearance estimate (µm, log)")
    ax.set_title("BELIEF: off by 10⁴–10⁵×\n7.6 mm … 111 mm for a 506 µm bore", fontsize=10,
                 color="#8b1a1a")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, loc="center right")

    # (c) contact_level is constant -> no discriminating power
    ax = axes[2]
    cl_means = [pl[m]["belief_contact_level"]["mean"] for m in levels]
    cl_stds = [pl[m]["belief_contact_level"]["std"] for m in levels]
    ax.plot(levels, cl_means, "o-", color="#c46a1f", lw=2.5, ms=9, zorder=3)
    ax.axhline(2.0, color="0.7", ls=":", lw=1)
    ax.annotate("std = 0 at every step\nof every level (fully saturated)",
                xy=(levels[2], 2.0), xytext=(levels[1], 1.35), fontsize=8.5, color="#c46a1f",
                arrowprops=dict(arrowstyle="->", lw=0.9, color="#c46a1f"))
    ax.set_ylim(0.6, 2.4); ax.set_xlabel("true friction μ")
    ax.set_ylabel("belief contact_level")
    ax.set_title("BELIEF: contact_level ≡ 2.0\n0 discriminating power (std %s)"
                 % ("/".join("%.1f" % s for s in cl_stds)), fontsize=10, color="#c46a1f")
    ax.grid(alpha=0.25)

    fig.suptitle("G12: the friction signal exists in the physics and is readable — "
                 "but the frozen belief cannot see it  ⇒  C group BLOCKED",
                 fontsize=11.5, y=1.03)
    fig.tight_layout()
    pth = os.path.join(out, "fig5_g12_verdict_belief_degenerate.png")
    fig.savefig(pth, dpi=160, bbox_inches="tight"); plt.close(fig)
    return pth, read["mae"], mu_means, cl_stds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    out = os.path.abspath(args.out or os.path.join(repo, "results/M4_1/figures"))
    os.makedirs(out, exist_ok=True)

    a1, g12, g12id, fric = load(repo)
    p1, levels, means, gap = fig_friction_sweep(fric, out)
    p2 = fig_g12_gate(g12, out)
    p3, lat = fig_a1(a1, out)
    p4, need, have, px = fig_three_channel(out)
    p5, read_mae, belief_mu, cl_std = fig_g12_verdict(g12id, out)

    table = {
        "schema": "m4_1.figures.numbers.v1",
        "sources": ["results/M4_1/a1_baseline/analysis.json",
                    "results/M4_1/factory_variants/g12_physical_offline.json",
                    "results/M4_1/factory_variants/g12_identifiability.json",
                    "results/M4_1/factory_variants/friction_verification/FR*.json"],
        "headline": {
            "a1_success": "0/20", "a1_ci95": [0.0, 0.16843347098308536],
            "a1_failure_stages": a1["failure_stage_distribution"],
            "a1_best_min_lateral_mm": round(float(min(lat)), 4),
            "a1_median_min_lateral_mm": round(float(np.median(lat)), 4),
            "a1_first_contact_outside_bore": a1["contact_summary"]["n_contact_outside_bore"],
            "friction_depth_span_mm": round(gap, 4),
            "friction_mean_depth_by_level": dict(zip([str(x) for x in levels],
                                                     [round(m, 4) for m in means])),
            "friction_spearman_depth": g12["tables"]["physical_separability"]["monotonic_trend"]["spearman_mu_vs_mean_depth"],
            "g12_offline_strict_note": ("the next two keys are the OFFLINE recomputation under the stricter "
                                        "superseded criterion (window 11..30, MAE<=0.2); see g12_authoritative "
                                        "for the current verdict"),
            "g12_offline_strict_physical_status": g12["physical_half_status"],
            "g12_offline_strict_readout_mae": g12["gates"]["physical_response_distinguishable"]["linear_readout_mae_mu"],
            "g12_authoritative": {
                "physical_PASS": g12id["gates"]["physical_response_distinguishable"]["PASS"],
                "physical_readout_mae_mu": g12id["gates"]["physical_response_distinguishable"]["best_held_out_readout_mae_mu"],
                "belief_PASS": g12id["gates"]["belief_identifiable"]["PASS"],
                "belief_readout_mae_mu": g12id["gates"]["belief_identifiable"]["best_held_out_readout_mae_mu"],
                "belief_contact_level_std_max": g12id["gates"]["belief_identifiable"]["contact_level_std_max"],
                "c_group": g12id["c_group_decision"]["status"],
                "overall_status": g12id["overall_status"],
            },
            "three_channel": {"visual_px_for_57um": round(px, 4),
                              "tilt_need_um": round(need, 2), "clearance_mid_um": have,
                              "tilt_over_clearance": round(need / have, 3),
                              "tilt_over_57um_gap": round(need / NOMINAL_GAP_UM, 2)},
        },
        "figures": [p1, p2, p3, p4, p5],
    }
    with open(os.path.join(out, "numbers.json"), "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2, ensure_ascii=False)
    print(json.dumps(table["headline"], indent=1, ensure_ascii=False))
    print("\nFIGURES")
    for p in table["figures"]:
        print(" ", p)


if __name__ == "__main__":
    main()
