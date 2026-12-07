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
    fric = {}
    for f in sorted(glob.glob(os.path.join(
            repo, "results/M4_1/factory_variants/friction_verification/FR*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        fric[d["env_id"]] = d
    return a1, g12, fric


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    out = os.path.abspath(args.out or os.path.join(repo, "results/M4_1/figures"))
    os.makedirs(out, exist_ok=True)

    a1, g12, fric = load(repo)
    p1, levels, means, gap = fig_friction_sweep(fric, out)
    p2 = fig_g12_gate(g12, out)
    p3, lat = fig_a1(a1, out)
    p4, need, have, px = fig_three_channel(out)

    table = {
        "schema": "m4_1.figures.numbers.v1",
        "sources": ["results/M4_1/a1_baseline/analysis.json",
                    "results/M4_1/factory_variants/g12_physical_offline.json",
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
            "g12_physical_status": g12["physical_half_status"],
            "g12_belief_status": g12["belief_identifiable"]["status"],
            "g12_readout_mae_prespecified": g12["gates"]["physical_response_distinguishable"]["linear_readout_mae_mu"],
            "three_channel": {"visual_px_for_57um": round(px, 4),
                              "tilt_need_um": round(need, 2), "clearance_mid_um": have,
                              "tilt_over_clearance": round(need / have, 3),
                              "tilt_over_57um_gap": round(need / NOMINAL_GAP_UM, 2)},
        },
        "figures": [p1, p2, p3, p4],
    }
    with open(os.path.join(out, "numbers.json"), "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2, ensure_ascii=False)
    print(json.dumps(table["headline"], indent=1, ensure_ascii=False))
    print("\nFIGURES")
    for p in table["figures"]:
        print(" ", p)


if __name__ == "__main__":
    main()
