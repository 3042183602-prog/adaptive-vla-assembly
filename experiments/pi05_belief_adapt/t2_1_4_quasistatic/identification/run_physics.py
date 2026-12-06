#!/usr/bin/env python3
"""B. Physics of the three contact curves.

Run:
    python3 experiments/pi05_belief_adapt/t2_1_4_quasistatic/identification/run_physics.py

Outputs:
    physics_fits.csv, contact_summary.csv, first_contact.csv,
    failures_effect.csv, repeatability.csv, cross_process.json,
    fig_force_vs_target.png, fig_force_vs_actual.png,
    fig_first_contact.png, fig_contact_spring.png, fig_slope_by_episode.png
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

COLORS = {"tight": "#c0392b", "nominal": "#2c7fb8", "loose": "#27ae60"}


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fit_line(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0:
        return {"slope": np.nan, "intercept": np.nan, "r2": np.nan, "n": int(len(x)), "max_abs_resid": np.nan}
    coef = np.polyfit(x, y, 1)
    pred = np.polyval(coef, x)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {
        "slope": float(coef[0]),
        "intercept": float(coef[1]),
        "r2": float(r2),
        "n": int(len(x)),
        "max_abs_resid": float(np.max(np.abs(y - pred))),
    }


def fit_quadratic(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        return {"q2": np.nan, "q1": np.nan, "q0": np.nan, "r2": np.nan}
    coef = np.polyfit(x, y, 2)
    pred = np.polyval(coef, x)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "q2": float(coef[0]),
        "q1": float(coef[1]),
        "q0": float(coef[2]),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
    }


def main() -> None:
    C.ensure_out()
    out = C.OUT_DIR
    curve = C.load_curve()
    geom = C.load_json(C.DATA_DIR / "process_geometry_check.json")
    sweep_docs = {lv: C.load_json(C.DATA_DIR / f"sweep_{lv}_run1.json") for lv in C.LEVELS}

    # ------------------------------------------------------------------
    # Per-episode fits
    # ------------------------------------------------------------------
    rows = []
    for ep, g in curve.groupby("episode_id", sort=True):
        g = g.sort_values("hold_index")
        det = g[g["steady_force_n"] > C.CONTACT_THRESHOLD_N]
        level = str(g["level"].iloc[0])
        row = {
            "level": level,
            "clearance_um": float(g["clearance_um"].iloc[0]),
            "episode_id": ep,
            "robot_reset_seed": int(g["robot_reset_seed"].iloc[0]),
            "amp_um": float(g["target_offset_um"].max()),
            "n_holds": int(len(g)),
            "n_detected": int(len(det)),
            "max_force_n": float(g["steady_force_n"].max()),
            "max_actual_offset_um": float(g["actual_offset_um"].max()),
        }
        fit_t = fit_line(det["target_offset_um"].to_numpy(), det["steady_force_n"].to_numpy())
        fit_i = fit_line(det["target_interference_um"].to_numpy(), det["steady_force_n"].to_numpy())
        fit_a = fit_line(det["actual_offset_um"].to_numpy(), det["steady_force_n"].to_numpy())
        fit_p = fit_line(
            (det["penetration_mm"].to_numpy(dtype=float) * 1000.0),
            det["steady_force_n"].to_numpy(),
        )
        row.update(
            {
                "slope_vs_target_n_per_um": fit_t["slope"],
                "intercept_vs_target_n": fit_t["intercept"],
                "r2_vs_target": fit_t["r2"],
                "max_resid_vs_target_n": fit_t["max_abs_resid"],
                "slope_vs_interference_n_per_um": fit_i["slope"],
                "intercept_vs_interference_n": fit_i["intercept"],
                "r2_vs_interference": fit_i["r2"],
                "slope_vs_actual_n_per_um": fit_a["slope"],
                "intercept_vs_actual_n": fit_a["intercept"],
                "r2_vs_actual": fit_a["r2"],
                "slope_vs_penetration_n_per_um": fit_p["slope"],
                "intercept_vs_penetration_n": fit_p["intercept"],
                "r2_vs_penetration": fit_p["r2"],
            }
        )
        rows.append(row)
    fits = pd.DataFrame(rows)
    fits.to_csv(out / "physics_fits.csv", index=False)

    # Canonical complete trace per level: the 200-um episode (three reset seeds
    # are bit-identical, so use the first one).
    canonical = {}
    for lv in C.LEVELS:
        sub = curve[(curve["level"] == lv) & (np.isclose(curve["amp_um"], 200.0))]
        ep = sorted(sub["episode_id"].unique())[0]
        canonical[lv] = sub[sub["episode_id"] == ep].sort_values("hold_index")

    # ------------------------------------------------------------------
    # Pooled fits and spring model
    # ------------------------------------------------------------------
    summary_rows = []
    stiffness_rows = []
    for lv in C.LEVELS:
        g = canonical[lv]
        det = g[g["steady_force_n"] > C.CONTACT_THRESHOLD_N]
        x_t = det["target_offset_um"].to_numpy()
        x_i = det["target_interference_um"].to_numpy()
        x_a = det["actual_offset_um"].to_numpy()
        x_p = det["penetration_mm"].to_numpy(dtype=float) * 1000.0
        y = det["steady_force_n"].to_numpy()

        ft = fit_line(x_t, y)
        fi = fit_line(x_i, y)
        fa = fit_line(x_a, y)
        fp = fit_line(x_p, y)
        fq = fit_quadratic(x_i, y)
        k_contact = fp["slope"]
        k_series_pred = (
            1.0 / (1.0 / C.SERVO_STIFFNESS_N_PER_UM + 1.0 / k_contact)
            if k_contact and np.isfinite(k_contact) and k_contact > 0
            else np.nan
        )
        first = det.iloc[0]
        first_idx = int(np.flatnonzero(g["steady_force_n"].to_numpy() > C.CONTACT_THRESHOLD_N)[0])
        prev = g.iloc[first_idx - 1] if first_idx > 0 else None

        summary_rows.append(
            {
                "level": lv,
                "clearance_um": C.CLEARANCE_UM[lv],
                "canonical_episode": str(g["episode_id"].iloc[0]),
                "n_detected": int(len(det)),
                "first_contact_target_um": float(first["target_offset_um"]),
                "first_contact_actual_um": float(first["actual_offset_um"]),
                "first_contact_force_n": float(first["steady_force_n"]),
                "previous_target_um": float(prev["target_offset_um"]) if prev is not None else np.nan,
                "previous_actual_um": float(prev["actual_offset_um"]) if prev is not None else np.nan,
                "previous_force_n": float(prev["steady_force_n"]) if prev is not None else np.nan,
                "slope_vs_target_n_per_um": ft["slope"],
                "intercept_vs_target_n": ft["intercept"],
                "r2_vs_target": ft["r2"],
                "max_resid_vs_target_n": ft["max_abs_resid"],
                "slope_vs_interference_n_per_um": fi["slope"],
                "intercept_vs_interference_n": fi["intercept"],
                "r2_vs_interference": fi["r2"],
                "slope_vs_actual_n_per_um": fa["slope"],
                "r2_vs_actual": fa["r2"],
                "quadratic_coef_n_per_um2": fq["q2"],
                "quadratic_r2": fq["r2"],
                "k_contact_n_per_um": k_contact,
                "k_contact_r2": fp["r2"],
                "k_series_pred_n_per_um": k_series_pred,
                "k_series_over_k_servo": k_series_pred / C.SERVO_STIFFNESS_N_PER_UM if np.isfinite(k_series_pred) else np.nan,
                "measured_over_predicted": ft["slope"] / k_series_pred if np.isfinite(k_series_pred) else np.nan,
                "max_force_n": float(y.max()),
                "max_actual_offset_um": float(g["actual_offset_um"].max()),
                "max_penetration_um": float(x_p.max()),
                "actual_saturation_ratio": float(
                    (g["actual_offset_um"].max() - g["actual_offset_um"].iloc[first_idx])
                    / max(g["target_offset_um"].max() - g["target_offset_um"].iloc[first_idx], 1e-12)
                ),
                "mesh_containment_limit_um": float(geom["levels"][lv]["mesh_containment_limit_um"]),
                "residual_vs_mesh_containment_um": float(geom["levels"][lv]["residual_vs_mesh_containment_um"]),
            }
        )
        stiffness_rows.append(
            {
                "level": lv,
                "n": int(len(det)),
                "k_contact_n_per_um": k_contact,
                "intercept_n": fp["intercept"],
                "r2": fp["r2"],
                "max_penetration_um": float(x_p.max()),
                "min_penetration_um": float(x_p.min()),
                "k_series_pred_n_per_um": k_series_pred,
                "measured_slope_n_per_um": ft["slope"],
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "contact_summary.csv", index=False)
    stiffness = pd.DataFrame(stiffness_rows)
    stiffness.to_csv(out / "contact_stiffness.csv", index=False)

    # Per-episode slope repeatability.  These are not independent: the shorter
    # scans are prefixes of the longer ones and the three seeds are identical.
    rep_rows = []
    for lv in C.LEVELS:
        sub = fits[fits["level"] == lv]
        for scope, s in [("all_episodes", sub), ("unique_amplitudes", sub.drop_duplicates("amp_um"))]:
            vals = s["slope_vs_target_n_per_um"].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            rep_rows.append(
                {
                    "level": lv,
                    "scope": scope,
                    "n": int(len(vals)),
                    "mean_slope_n_per_um": float(np.mean(vals)),
                    "std_slope_n_per_um": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "cv": float(np.std(vals, ddof=1) / np.mean(vals)) if len(vals) > 1 and np.mean(vals) != 0 else 0.0,
                    "min_slope_n_per_um": float(np.min(vals)),
                    "max_slope_n_per_um": float(np.max(vals)),
                }
            )
    repeat_fits = pd.DataFrame(rep_rows)
    repeat_fits.to_csv(out / "slope_repeatability.csv", index=False)

    # ------------------------------------------------------------------
    # First contact table and summary
    # ------------------------------------------------------------------
    fc = C.first_contact_table(curve)
    fc.to_csv(out / "first_contact.csv", index=False)
    fc_summary_rows = []
    for lv in C.LEVELS:
        sub = fc[fc["level"] == lv]
        contact_rows = sub[sub["first_actual_um"].notna()].copy()
        vals = contact_rows["first_actual_um"].to_numpy(dtype=float)
        first = contact_rows.iloc[0]
        fc_summary_rows.append(
            {
                "level": lv,
                "n_episodes": int(len(sub)),
                "n_episodes_with_contact": int(len(contact_rows)),
                "n_unique_first_actual_values": int(len(np.unique(np.round(vals, 9)))),
                "mean_first_actual_um": float(np.mean(vals)),
                "std_first_actual_um": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "min_first_actual_um": float(np.min(vals)),
                "max_first_actual_um": float(np.max(vals)),
                "first_target_um": float(first["first_target_um"]),
                "first_force_n": float(first["first_force_n"]),
                "previous_target_um": float(first["previous_target_um"]),
                "previous_force_n": float(first["previous_force_n"]),
                "mesh_containment_limit_um": float(geom["levels"][lv]["mesh_containment_limit_um"]),
                "residual_um": float(geom["levels"][lv]["residual_vs_mesh_containment_um"]),
            }
        )
    fc_summary = pd.DataFrame(fc_summary_rows)
    fc_summary.to_csv(out / "first_contact_summary.csv", index=False)

    # ------------------------------------------------------------------
    # Repeatability at common offsets
    # ------------------------------------------------------------------
    rep_rows = []
    for (lv, target), g in curve.groupby(["level", "target_offset_um"]):
        if len(g) < 2:
            continue
        rep_rows.append(
            {
                "level": lv,
                "target_offset_um": float(target),
                "n_episodes": int(len(g)),
                "force_range_n": float(g["steady_force_n"].max() - g["steady_force_n"].min()),
                "actual_range_um": float(g["actual_offset_um"].max() - g["actual_offset_um"].min()),
                "force_std_n": float(g["steady_force_n"].std(ddof=0)),
            }
        )
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(out / "common_offset_repeatability.csv", index=False)

    # ------------------------------------------------------------------
    # Failures: fit and first-contact sensitivity
    # ------------------------------------------------------------------
    fail_rows = []
    for lv in C.LEVELS:
        g = canonical[lv].sort_values("hold_index")
        det_all = g[g["steady_force_n"] > C.CONTACT_THRESHOLD_N]
        det_settled = det_all[det_all["settled"].astype(bool)]
        ft_all = fit_line(det_all["target_offset_um"].to_numpy(), det_all["steady_force_n"].to_numpy())
        ft_set = fit_line(det_settled["target_offset_um"].to_numpy(), det_settled["steady_force_n"].to_numpy())
        first_all = det_all.iloc[0] if len(det_all) else None
        first_set = det_settled.iloc[0] if len(det_settled) else None
        fail_rows.append(
            {
                "level": lv,
                "n_detected": int(len(det_all)),
                "n_unsettled": int((~g["settled"].astype(bool)).sum()),
                "unsettled_offsets_um": ",".join(
                    f"{v:g}" for v in sorted(g.loc[~g["settled"].astype(bool), "target_offset_um"].unique())
                ),
                "slope_all_n_per_um": ft_all["slope"],
                "slope_settled_only_n_per_um": ft_set["slope"],
                "slope_delta_n_per_um": ft_set["slope"] - ft_all["slope"],
                "slope_delta_pct": 100.0 * (ft_set["slope"] - ft_all["slope"]) / ft_all["slope"],
                "first_actual_all_um": float(first_all["actual_offset_um"]) if first_all is not None else np.nan,
                "first_actual_settled_only_um": float(first_set["actual_offset_um"]) if first_set is not None else np.nan,
                "first_actual_shift_um": (
                    float(first_set["actual_offset_um"] - first_all["actual_offset_um"])
                    if first_all is not None and first_set is not None
                    else np.nan
                ),
                "first_target_all_um": float(first_all["target_offset_um"]) if first_all is not None else np.nan,
                "first_target_settled_only_um": float(first_set["target_offset_um"]) if first_set is not None else np.nan,
                "first_target_shift_um": (
                    float(first_set["target_offset_um"] - first_all["target_offset_um"])
                    if first_all is not None and first_set is not None
                    else np.nan
                ),
                "max_force_all_n": float(g["steady_force_n"].max()),
                "max_force_settled_only_n": float(g.loc[g["settled"].astype(bool), "steady_force_n"].max()),
            }
        )
    failures_effect = pd.DataFrame(fail_rows)
    failures_effect.to_csv(out / "failures_effect.csv", index=False)

    # ------------------------------------------------------------------
    # Cross-process bookkeeping
    # ------------------------------------------------------------------
    cross = {
        "status": "BLOCKED",
        "reason": (
            "Only one cold-start process per clearance exists (one sweep_*_run1.json per level). "
            "No independent second process/run is present in results/t2_1_4, so cross-process "
            "variance cannot be estimated from these data."
        ),
        "what_is_measured": {
            "process_geometry_residuals_um": {
                lv: float(geom["levels"][lv]["residual_vs_mesh_containment_um"]) for lv in C.LEVELS
            },
            "mesh_containment_limits_um": {
                lv: float(geom["levels"][lv]["mesh_containment_limit_um"]) for lv in C.LEVELS
            },
            "first_contact_actual_um": {
                lv: float(geom["levels"][lv]["measured_first_contact_actual_um"]) for lv in C.LEVELS
            },
            "within_process_first_contact_spread_um": {
                lv: float(fc[fc["level"] == lv]["first_actual_um"].max() - fc[fc["level"] == lv]["first_actual_um"].min())
                for lv in C.LEVELS
            },
            "within_process_effective_radius_stability_um": "reported as <0.05 in process_geometry_check.json; not independently re-derived here",
            "n_processes_per_level": 1,
        },
        "sensitivity_derived": {
            "first_contact_gap_tight_nominal_um": float(
                fc_summary.loc[fc_summary.level == "nominal", "mean_first_actual_um"].iloc[0]
                - fc_summary.loc[fc_summary.level == "tight", "mean_first_actual_um"].iloc[0]
            ),
            "first_contact_gap_nominal_loose_um": float(
                fc_summary.loc[fc_summary.level == "loose", "mean_first_actual_um"].iloc[0]
                - fc_summary.loc[fc_summary.level == "nominal", "mean_first_actual_um"].iloc[0]
            ),
            "residual_difference_tight_nominal_um": float(
                geom["levels"]["nominal"]["residual_vs_mesh_containment_um"]
                - geom["levels"]["tight"]["residual_vs_mesh_containment_um"]
            ),
            "residual_difference_nominal_loose_um": float(
                geom["levels"]["loose"]["residual_vs_mesh_containment_um"]
                - geom["levels"]["nominal"]["residual_vs_mesh_containment_um"]
            ),
        },
        "interpretation_limit": (
            "The scan constrains the sum of effective peg and hole radii; it cannot attribute the "
            "residual to either side.  Any per-side attribution is HYPOTHESIS, not measured."
        ),
    }
    C.save_json(out / "cross_process.json", cross)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for lv in C.LEVELS:
        g = canonical[lv]
        axes[0].plot(g["target_offset_um"], g["steady_force_n"], "o-", ms=3, lw=1.2, color=COLORS[lv], label=lv)
        axes[1].plot(g["actual_offset_um"], g["steady_force_n"], "o-", ms=3, lw=1.2, color=COLORS[lv], label=lv)
    for ax in axes:
        ax.axhline(C.CONTACT_THRESHOLD_N, color="0.5", ls="--", lw=0.8, label="0.04 N threshold")
        ax.set_ylabel("steady force (N)")
        ax.grid(alpha=0.25)
    axes[0].set_xlabel("commanded radial offset (um)")
    axes[1].set_xlabel("measured actual radial offset (um)")
    axes[0].set_title("Force vs commanded offset")
    axes[1].set_title("Force vs measured offset (wall saturation)")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "fig_force_vs_target.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    rng = np.random.default_rng(7)
    for i, lv in enumerate(C.LEVELS):
        vals = fc[fc["level"] == lv]["first_actual_um"].to_numpy(dtype=float)
        jitter = rng.uniform(-0.08, 0.08, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=30, color=COLORS[lv], alpha=0.8, label=lv)
        ax.plot([i - 0.22, i + 0.22], [np.mean(vals)] * 2, color="black", lw=2)
        ax.annotate(f"{np.mean(vals):.2f} um", (i, np.mean(vals)), xytext=(6, 8), textcoords="offset points", fontsize=9)
    ax.set_xticks(range(len(C.LEVELS)))
    ax.set_xticklabels([f"{lv}\n({C.CLEARANCE_UM[lv]:g} um)" for lv in C.LEVELS])
    ax.set_ylabel("first-contact actual offset (um)")
    ax.set_title("First contact per episode (12 per level; points overlap exactly)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_first_contact.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for lv in C.LEVELS:
        g = canonical[lv]
        det = g[g["steady_force_n"] > C.CONTACT_THRESHOLD_N]
        ax.scatter(
            det["penetration_mm"].to_numpy(dtype=float) * 1000.0,
            det["steady_force_n"],
            s=18,
            color=COLORS[lv],
            label=f"{lv} (K={stiffness.loc[stiffness.level == lv, 'k_contact_n_per_um'].iloc[0]:.3f} N/um)",
        )
    ax.set_xlabel("penetration (um)")
    ax.set_ylabel("steady force (N)")
    ax.set_title("Contact spring: force vs penetration (all detected holds)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_contact_spring.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for lv in C.LEVELS:
        s = fits[fits["level"] == lv].sort_values("amp_um")
        ax.plot(s["amp_um"], s["slope_vs_target_n_per_um"], "o-", color=COLORS[lv], label=lv)
    ax.axhline(C.SERVO_STIFFNESS_N_PER_UM, color="black", ls="--", lw=1, label="K_servo = 0.08 N/um")
    ax.set_xlabel("scan amplitude (um)")
    ax.set_ylabel("episode slope vs commanded offset (N/um)")
    ax.set_title("Per-episode effective slope (12 episodes per level)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig_slope_by_episode.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # JSON summary
    # ------------------------------------------------------------------
    doc = {
        "stage": "T2.1.4 identification",
        "kind": "physics_analysis",
        "generated_utc": utc_now(),
        "inputs": {
            "contact_curve": str(C.DATA_DIR / "contact_curve.csv"),
            "contact_curve_sha256": C.sha256_file(C.DATA_DIR / "contact_curve.csv"),
            "process_geometry_check_sha256": C.sha256_file(C.DATA_DIR / "process_geometry_check.json"),
        },
        "contact_summary": summary.to_dict(orient="records"),
        "first_contact_summary": fc_summary.to_dict(orient="records"),
        "stiffness": stiffness.to_dict(orient="records"),
        "slope_repeatability": repeat_fits.to_dict(orient="records"),
        "failures_effect": failures_effect.to_dict(orient="records"),
        "common_offset_repeatability_summary": {
            "n_groups": int(len(rep)),
            "max_force_range_n": float(rep["force_range_n"].max()),
            "max_actual_range_um": float(rep["actual_range_um"].max()),
            "all_groups_zero_force_range": bool(np.all(rep["force_range_n"].to_numpy() == 0.0)),
            "all_groups_zero_actual_range": bool(np.all(rep["actual_range_um"].to_numpy() == 0.0)),
        },
        "cross_process": cross,
        "notes": [
            "Per-episode slopes are not independent: shorter scans are exact prefixes of longer scans and the three reset seeds are bit-identical.",
            "The slope of force vs commanded offset is an effective series stiffness (servo + contact), not a material contact stiffness.",
            "The contact spring slope is obtained from force vs penetration; it is the same within 0.3% across the three assets.",
            "The +3.74/+5.10/+18.34 um residuals are against mesh containment, not a cross-process repeat measurement.",
        ],
    }
    C.save_json(out / "physics_summary.json", doc)

    print("physics summary")
    print(summary[["level", "first_contact_actual_um", "slope_vs_target_n_per_um", "r2_vs_target", "k_contact_n_per_um", "k_series_pred_n_per_um", "measured_over_predicted"]].to_string(index=False))
    print("\nfirst contact")
    print(fc_summary[["level", "n_episodes", "n_unique_first_actual_values", "mean_first_actual_um", "std_first_actual_um"]].to_string(index=False))
    print("\nfailures effect")
    print(failures_effect[["level", "slope_delta_n_per_um", "slope_delta_pct", "first_actual_shift_um"]].to_string(index=False))
    print("wrote", out / "physics_summary.json")


if __name__ == "__main__":
    main()
