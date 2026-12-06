#!/usr/bin/env python3
"""A. Data integrity and consistency checks for T2.1.4.

Run:
    python3 experiments/pi05_belief_adapt/t2_1_4_quasistatic/identification/run_integrity.py

Reads only results/t2_1_4; writes results/t2_1_4/identification/integrity_*.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import common as C


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check(checks, cid, name, status, observed, expected, evidence, note=""):
    checks.append(
        {
            "id": cid,
            "name": name,
            "status": status,
            "observed": C.jsonable(observed),
            "expected": C.jsonable(expected),
            "evidence": evidence,
            "note": note,
        }
    )


def main() -> None:
    C.ensure_out()
    curve = C.load_curve()
    sweep = C.load_sweep_holds()
    zero, zero_series = C.load_zero_episodes()
    footers = C.load_store_footers()
    events = C.load_contact_events()
    failures_doc = C.load_json(C.DATA_DIR / "failures.json")
    gate = C.load_json(C.DATA_DIR / "zero_offset_gate.json")
    thresh = C.load_json(C.DATA_DIR / "contact_threshold.json")
    geom = C.load_json(C.DATA_DIR / "process_geometry_check.json")

    checks = []
    out = C.OUT_DIR

    # ------------------------------------------------------------------
    # Episode inventory
    # ------------------------------------------------------------------
    n_store = len(footers)
    store_by_level = footers.groupby("level").size().to_dict()
    n_zero_store = int((footers["episode_kind"] == "zero_offset").sum())
    n_ramp_store = int((footers["episode_kind"] == "quasi_static_ramp").sum())
    check(
        checks,
        "A01_store_episode_inventory",
        "Persistent store contains 45 episodes = 3 levels x 15",
        "PASS" if n_store == 45 and store_by_level == {lv: 15 for lv in C.LEVELS} else "FAIL",
        {"n_total": n_store, "per_level": store_by_level, "zero": n_zero_store, "ramp": n_ramp_store},
        {"n_total": 45, "per_level": {lv: 15 for lv in C.LEVELS}, "zero": 9, "ramp": 36},
        "results/t2_1_4/store/*/manifest.json + episode footers",
        "3 zero-offset + 12 ramp episodes per level. The task brief's '45 ramp episodes' is not what the store contains.",
    )

    n_curve_eps = curve["episode_id"].nunique()
    curve_by_level = curve.groupby("level")["episode_id"].nunique().to_dict()
    check(
        checks,
        "A02_ramp_episode_inventory",
        "contact_curve.csv contains 36 ramp episodes = 3 x 12",
        "PASS" if n_curve_eps == 36 and curve_by_level == {lv: 12 for lv in C.LEVELS} else "FAIL",
        {"n_episodes": n_curve_eps, "per_level": curve_by_level},
        {"n_episodes": 36, "per_level": {lv: 12 for lv in C.LEVELS}},
        "contact_curve.csv groupby(level, episode_id)",
        "The nine zero-offset episodes are not ramp holds and are not in contact_curve.csv; they are analysed from zero_*.json.",
    )
    check(
        checks,
        "A03_brief_45_ramp_episodes",
        "Task-brief claim: 45 ramp episodes = 3 x 15",
        "FAIL",
        {"n_ramp_episodes": n_curve_eps, "per_level": curve_by_level},
        {"n_ramp_episodes": 45, "per_level": {lv: 15 for lv in C.LEVELS}},
        "contact_curve.csv",
        "This is a data-inventory mismatch, not a data corruption: the store's 45 episodes include 9 zero-offset episodes. All downstream analysis uses the 36 real ramp episodes and states the actual n.",
    )

    hold_counts = curve.groupby(["level", "episode_id"]).size()
    dist = hold_counts.value_counts().sort_index().to_dict()
    n_full = int((hold_counts == 41).sum())
    check(
        checks,
        "A04_holds_per_episode",
        "Every ramp episode has 41 holds (0..200 um)",
        "FAIL",
        {"n_holds_distribution": dist, "n_41_hold_episodes": n_full, "n_ramp_episodes": n_curve_eps},
        {"all_41": n_curve_eps},
        "contact_curve.csv groupby(episode_id).size()",
        "Hold counts are 9 / 17 / 33 / 41 because the four scan amplitudes are 40 / 80 / 160 / 200 um; only the 200-um episodes are complete 41-hold scans.",
    )

    n_holds = len(curve)
    per_level_holds = curve.groupby("level").size().to_dict()
    check(
        checks,
        "A05_total_holds_900",
        "Exactly 900 ramp hold measurements, 300 per level",
        "PASS" if n_holds == 900 and per_level_holds == {lv: 300 for lv in C.LEVELS} else "FAIL",
        {"n_total": n_holds, "per_level": per_level_holds},
        {"n_total": 900, "per_level": {lv: 300 for lv in C.LEVELS}},
        "contact_curve.csv",
        "900 = 3 levels x (3x9 + 3x17 + 3x33 + 3x41).",
    )

    # ------------------------------------------------------------------
    # Settled / failures
    # ------------------------------------------------------------------
    n_settled = int(curve["settled"].astype(bool).sum())
    n_unsettled = int((~curve["settled"].astype(bool)).sum())
    check(
        checks,
        "A06_settled_counts",
        "864 settled / 36 unsettled holds",
        "PASS" if n_settled == 864 and n_unsettled == 36 else "FAIL",
        {"settled": n_settled, "unsettled": n_unsettled},
        {"settled": 864, "unsettled": 36},
        "contact_curve.csv settled column + failures.json",
    )

    fail_df = pd.DataFrame(failures_doc["failures"])
    fail_keys = set(zip(fail_df["episode_id"], fail_df["hold_index"]))
    csv_keys = set(
        zip(
            curve.loc[~curve["settled"].astype(bool), "episode_id"],
            curve.loc[~curve["settled"].astype(bool), "hold_index"],
        )
    )
    check(
        checks,
        "A07_failures_match_csv",
        "failures.json exactly matches the 36 settled=false rows",
        "PASS" if len(fail_df) == 36 and fail_keys == csv_keys else "FAIL",
        {"n_failures_json": len(fail_df), "n_unsettled_csv": len(csv_keys), "keys_equal": fail_keys == csv_keys},
        {"n": 36, "keys_equal": True},
        "failures.json vs contact_curve.csv",
    )

    fail_offsets = (
        fail_df.groupby(["level", "target_offset_um"]).size().reset_index(name="n")
    )
    fail_offsets_str = "; ".join(
        f"{r.level}@{r.target_offset_um:g}um:{r.n}" for r in fail_offsets.itertuples()
    )
    check(
        checks,
        "A08_unsettled_localisation",
        "Unsettled holds are concentrated at the first-contact hold",
        "PASS" if set(fail_df["target_offset_um"].unique()) == {30.0, 65.0, 70.0, 170.0, 175.0} else "FAIL",
        fail_offsets_str,
        "tight 30; nominal 65/70; loose 170/175",
        "failures.json",
        "All 36 are the first or second contact hold; none is a high-force hold.",
    )

    # ------------------------------------------------------------------
    # Zero-offset checks
    # ------------------------------------------------------------------
    zero_force_max = float(zero["max_force_n"].max())
    zero_noise_max = float(zero["noise_max_force_n"].max())
    zero_n_samples = int(zero["noise_n_steps"].sum())
    check(
        checks,
        "A09_zero_force_bit_exact",
        "All zero-offset force samples are bit-exact 0.0",
        "PASS" if zero_force_max == 0.0 and zero_noise_max == 0.0 and zero_n_samples == 540 else "FAIL",
        {
            "n_zero_episodes": int(len(zero)),
            "n_noise_samples": zero_n_samples,
            "max_force_n": zero_force_max,
            "max_noise_force_n": zero_noise_max,
            "max_noise_std_n": float(zero["noise_std_force_n"].max()),
        },
        {"n_zero_episodes": 9, "n_noise_samples": 540, "max_force_n": 0.0},
        "zero_{tight,nominal,loose}_run1.json",
    )
    csv_zero = curve[curve["is_zero_hold"]]
    check(
        checks,
        "A10_zero_hold_in_ramp",
        "The 0-um hold of every ramp has exactly zero force",
        "PASS" if len(csv_zero) == 36 and float(csv_zero["steady_force_n"].abs().max()) == 0.0 else "FAIL",
        {"n": len(csv_zero), "max_abs_force_n": float(csv_zero["steady_force_n"].abs().max())},
        {"n": 36, "max_abs_force_n": 0.0},
        "contact_curve.csv target_offset_um == 0",
    )
    check(
        checks,
        "A11_zero_gate",
        "Independent zero-offset gate overall_pass=true",
        "PASS" if bool(gate.get("overall_pass")) else "FAIL",
        {"overall_pass": gate.get("overall_pass")},
        {"overall_pass": True},
        "zero_offset_gate.json",
    )

    # ------------------------------------------------------------------
    # Physical consistency of force / position / displacement
    # ------------------------------------------------------------------
    rad_diff = float((curve["radial_force_n"] - curve["steady_force_n"]).abs().max())
    axial_frac = float(
        (curve["axial_force_n"].abs() / curve["steady_force_n"].replace(0, np.nan)).max()
    )
    neg_force = int((curve["steady_force_n"] < 0).sum())
    peak_lt_steady = int((curve["peak_force_n"] + 1e-9 < curve["steady_force_n"]).sum())
    peak_deficit_max = float((curve["steady_force_n"] - curve["peak_force_n"]).max())
    actual_over_target = float(
        (curve["actual_offset_um"] - curve["target_offset_um"]).max()
    )
    check(
        checks,
        "A12_force_vector_consistency",
        "Steady force magnitude equals radial component; axial fraction is tiny; no negative force",
        "PASS"
        if rad_diff < 1e-4 and axial_frac < 0.002 and neg_force == 0 and peak_deficit_max < 0.002
        else "FAIL",
        {
            "max_abs_radial_minus_steady_n": rad_diff,
            "max_axial_fraction": axial_frac,
            "negative_force_rows": neg_force,
            "peak_lt_steady_rows": peak_lt_steady,
            "max_peak_deficit_n": peak_deficit_max,
        },
        {"max_abs_radial_minus_steady_n": "<1e-4", "max_axial_fraction": "<0.002"},
        "contact_curve.csv",
    )
    check(
        checks,
        "A13_displacement_consistency",
        "Measured actual offset never exceeds commanded offset by more than numerical noise",
        "PASS" if actual_over_target < 0.05 else "FAIL",
        {"max_actual_minus_target_um": actual_over_target},
        {"max_actual_minus_target_um": "<0.05"},
        "contact_curve.csv",
        "Free travel has actual=target; wall contact has actual<target.",
    )

    # Servo identity: F_servo = K*(target - joint_pos)
    contact_mask = curve["steady_force_n"] > C.CONTACT_THRESHOLD_N
    denom = C.SERVO_STIFFNESS_N_PER_UM * (
        curve.loc[contact_mask, "target_offset_um"]
        - curve.loc[contact_mask, "joint_pos_um"]
    )
    ratio = (
        curve.loc[contact_mask, "servo_force_n"].to_numpy(dtype=float)
        / np.maximum(denom.to_numpy(dtype=float), 1e-12)
    )
    check(
        checks,
        "A14_servo_identity",
        "Measured servo force is consistent with K_servo x (command - joint position)",
        "PASS" if 0.98 < float(np.nanmedian(ratio)) < 1.02 else "FAIL",
        {
            "median_ratio": float(np.nanmedian(ratio)),
            "p05_ratio": float(np.nanpercentile(ratio, 5)),
            "p95_ratio": float(np.nanpercentile(ratio, 95)),
            "n_contact_rows": int(contact_mask.sum()),
        },
        {"median_ratio": "0.98..1.02"},
        "contact_curve.csv with K_servo=0.08 N/um",
    )

    contact_cols = ["wall", "bottom", "edge", "undefined"]
    contact_counts = {c: int(curve[c].sum()) for c in contact_cols}
    check(
        checks,
        "A15_contact_class",
        "All detected contact rows are wall contact; bottom/edge/undefined are zero",
        "PASS"
        if contact_counts["wall"] > 0 and contact_counts["bottom"] == 0 and contact_counts["edge"] == 0 and contact_counts["undefined"] == 0
        else "FAIL",
        contact_counts,
        {"wall": ">0", "bottom": 0, "edge": 0, "undefined": 0},
        "contact_curve.csv + contact_events_*",
    )
    check(
        checks,
        "A16_contact_angle",
        "Contact normal angle is tightly concentrated (wall)",
        "PASS" if float(events["mean_theta_deg"].min()) > 89.0 else "FAIL",
        {
            "n_episode_hold_groups": int(len(events)),
            "min_mean_theta_deg": float(events["mean_theta_deg"].min()),
            "max_mean_theta_deg": float(events["mean_theta_deg"].max()),
        },
        {"min_mean_theta_deg": ">89 deg"},
        "contact_events_{level}_run1.jsonl aggregated to episode/hold",
    )

    # ------------------------------------------------------------------
    # Store vs CSV, and raw JSONL reconstruction vs CSV
    # ------------------------------------------------------------------
    csv_cmp = curve[
        ["level", "episode_id", "hold_index", "steady_force_n", "actual_offset_um", "settled"]
    ].copy()
    cmp = csv_cmp.merge(
        sweep[
            [
                "level",
                "episode_id",
                "hold_index",
                "steady_force_n",
                "steady_actual_offset_um",
                "settled",
                "settle_steps",
            ]
        ],
        on=["level", "episode_id", "hold_index"],
        how="outer",
        suffixes=("_csv", "_sweep"),
        indicator=True,
    )
    cmp["force_diff_n"] = cmp["steady_force_n_csv"] - cmp["steady_force_n_sweep"]
    cmp["actual_diff_um"] = cmp["actual_offset_um"] - cmp["steady_actual_offset_um"]
    cmp["settled_diff"] = cmp["settled_csv"].astype(bool) != cmp["settled_sweep"].astype(bool)
    unmatched = int((cmp["_merge"] != "both").sum())
    max_force_diff = float(cmp["force_diff_n"].abs().max())
    max_actual_diff = float(cmp["actual_diff_um"].abs().max())
    check(
        checks,
        "A17_sweep_json_vs_csv",
        "sweep_*_run1.json per-hold records agree with contact_curve.csv",
        "PASS"
        if unmatched == 0 and max_force_diff < 1e-12 and max_actual_diff < 1e-12 and int(cmp["settled_diff"].sum()) == 0
        else "FAIL",
        {
            "n_merged": int(len(cmp)),
            "unmatched": unmatched,
            "max_abs_force_diff_n": max_force_diff,
            "max_abs_actual_diff_um": max_actual_diff,
            "settled_mismatch": int(cmp["settled_diff"].sum()),
        },
        {"unmatched": 0, "max_abs_force_diff_n": "<1e-12", "max_abs_actual_diff_um": "<1e-12"},
        "sweep_{level}_run1.json vs contact_curve.csv",
    )

    store10 = C.store_last10_means()
    cmp2 = csv_cmp.merge(
        store10[
            [
                "level",
                "episode_id",
                "hold_index",
                "store_last10_force_n",
                "store_last10_actual_offset_um",
                "store_n_steps",
            ]
        ],
        on=["level", "episode_id", "hold_index"],
        how="inner",
        suffixes=("_csv", "_store"),
        indicator=True,
    )
    cmp2["force_diff_n"] = cmp2["steady_force_n"] - cmp2["store_last10_force_n"]
    cmp2["actual_diff_um"] = cmp2["actual_offset_um"] - cmp2["store_last10_actual_offset_um"]
    unmatched2 = int((cmp2["_merge"] != "both").sum())
    max_force_diff2 = float(cmp2["force_diff_n"].abs().max())
    max_actual_diff2 = float(cmp2["actual_diff_um"].abs().max())
    check(
        checks,
        "A18_store_jsonl_vs_csv",
        "Raw store JSONL (last 10 steps of each hold) agrees with contact_curve.csv",
        "PASS"
        if unmatched2 == 0 and max_force_diff2 < 1e-3 and max_actual_diff2 < 0.01
        else "FAIL",
        {
            "n_merged": int(len(cmp2)),
            "unmatched": unmatched2,
            "max_abs_force_diff_n": max_force_diff2,
            "max_abs_actual_diff_um": max_actual_diff2,
            "note": "Only ramp episodes are compared (9 zero-offset store episodes have no ramp CSV row). CSV is the 10-step settled measurement; store reconstruction uses the last 10 transition observations.",
        },
        {"unmatched": 0, "max_abs_force_diff_n": "<1e-3", "max_abs_actual_diff_um": "<0.01"},
        "store/env0_*/episodes/*.jsonl vs contact_curve.csv",
    )

    # ------------------------------------------------------------------
    # SHA256SUMS
    # ------------------------------------------------------------------
    sha_rows = []
    sha_path = C.DATA_DIR / "SHA256SUMS.txt"
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        rel = rel.strip()
        p = C.DATA_DIR / rel
        actual = C.sha256_file(p) if p.exists() else ""
        ok = actual == expected
        sha_rows.append({"path": rel, "status": "PASS" if ok else "FAIL", "expected": expected, "actual": actual})
    sha_df = pd.DataFrame(sha_rows)
    n_sha_ok = int((sha_df["status"] == "PASS").sum())
    check(
        checks,
        "A19_sha256sums",
        "All existing T2.1.4 artifacts match SHA256SUMS.txt",
        "PASS" if n_sha_ok == len(sha_df) == 66 else "FAIL",
        {"n_checked": int(len(sha_df)), "n_pass": n_sha_ok, "n_fail": int((sha_df["status"] == "FAIL").sum())},
        {"n_checked": 66, "n_pass": 66},
        "results/t2_1_4/SHA256SUMS.txt",
    )
    sha_df.to_csv(out / "sha_manifest_check.csv", index=False)

    # ------------------------------------------------------------------
    # Duplicate / independence audit
    # ------------------------------------------------------------------
    # For each level and amplitude, the three robot_reset seeds should be
    # independent repetitions.  Compare their hold arrays exactly.
    seed_diff_rows = []
    for (level, amp), g in curve.groupby(["level", "amp_um"]):
        eps = sorted(g["episode_id"].unique())
        if len(eps) < 2:
            continue
        base = g[g["episode_id"] == eps[0]].sort_values("hold_index")
        for ep in eps[1:]:
            other = g[g["episode_id"] == ep].sort_values("hold_index")
            n = min(len(base), len(other))
            seed_diff_rows.append(
                {
                    "level": level,
                    "amp_um": float(amp),
                    "episode_a": eps[0],
                    "episode_b": ep,
                    "max_abs_force_diff_n": float(
                        np.max(np.abs(base["steady_force_n"].to_numpy()[:n] - other["steady_force_n"].to_numpy()[:n]))
                    ),
                    "max_abs_actual_diff_um": float(
                        np.max(np.abs(base["actual_offset_um"].to_numpy()[:n] - other["actual_offset_um"].to_numpy()[:n]))
                    ),
                    "settled_identical": bool(
                        np.array_equal(base["settled"].to_numpy()[:n], other["settled"].to_numpy()[:n])
                    ),
                }
            )
    seed_diff = pd.DataFrame(seed_diff_rows)
    seed_diff.to_csv(out / "reset_seed_duplicate_audit.csv", index=False)
    check(
        checks,
        "A20_reset_seed_independence",
        "The three robot_reset_seeds are independent physical repetitions",
        "FAIL"
        if len(seed_diff) and float(seed_diff["max_abs_force_diff_n"].max()) == 0.0
        else "PASS",
        {
            "n_pairwise_comparisons": int(len(seed_diff)),
            "max_abs_force_diff_n": float(seed_diff["max_abs_force_diff_n"].max()) if len(seed_diff) else None,
            "max_abs_actual_diff_um": float(seed_diff["max_abs_actual_diff_um"].max()) if len(seed_diff) else None,
            "n_identical": int((seed_diff["max_abs_force_diff_n"] == 0.0).sum()) if len(seed_diff) else 0,
        },
        {"max_abs_force_diff_n": ">0 for independent repeats"},
        "reset_seed_duplicate_audit.csv",
        "All three reset seeds give bit-identical curves because the arm is parked at z=3 m; they are not physical repeats.",
    )

    # Nested-prefix equality across the four amplitudes.
    prefix_rows = []
    amps = [40, 80, 160, 200]
    for level in C.LEVELS:
        sub = curve[curve["level"] == level]
        ref = {}
        for amp in amps:
            eps = sorted(sub[np.isclose(sub["amp_um"], amp)]["episode_id"].unique())
            if eps:
                ref[amp] = sub[sub["episode_id"] == eps[0]].sort_values("hold_index")
        for a, b in [(40, 80), (40, 160), (40, 200), (80, 160), (80, 200), (160, 200)]:
            if a not in ref or b not in ref:
                continue
            n = min(len(ref[a]), len(ref[b]))
            prefix_rows.append(
                {
                    "level": level,
                    "shorter_amp": a,
                    "longer_amp": b,
                    "n_common_holds": n,
                    "max_abs_force_diff_n": float(
                        np.max(np.abs(ref[a]["steady_force_n"].to_numpy()[:n] - ref[b]["steady_force_n"].to_numpy()[:n]))
                    ),
                    "max_abs_actual_diff_um": float(
                        np.max(np.abs(ref[a]["actual_offset_um"].to_numpy()[:n] - ref[b]["actual_offset_um"].to_numpy()[:n]))
                    ),
                }
            )
    prefix_df = pd.DataFrame(prefix_rows)
    prefix_df.to_csv(out / "nested_prefix_duplicate_audit.csv", index=False)
    check(
        checks,
        "A21_nested_prefix_independence",
        "Different scan amplitudes provide independent trajectories",
        "FAIL"
        if len(prefix_df) and float(prefix_df["max_abs_force_diff_n"].max()) == 0.0
        else "PASS",
        {
            "n_pairs": int(len(prefix_df)),
            "max_abs_force_diff_n": float(prefix_df["max_abs_force_diff_n"].max()) if len(prefix_df) else None,
            "max_abs_actual_diff_um": float(prefix_df["max_abs_actual_diff_um"].max()) if len(prefix_df) else None,
        },
        {"max_abs_force_diff_n": ">0 for independent trajectories"},
        "nested_prefix_duplicate_audit.csv",
        "Within a level, every shorter scan is a bit-identical prefix of every longer scan. There is only one unique curve per level.",
    )

    # Feature-level effective sample size at the three stages.
    stage_dup = {}
    for st, budget in C.STAGES.items():
        X, y, groups, cols, meta = C.build_dataset(curve, budget, events, "all")
        stage_dup[st] = {
            "n_episodes": int(len(X)),
            "n_unique_feature_rows": int(len(X.drop_duplicates())),
            "n_per_class": {lv: int((y == lv).sum()) for lv in C.LEVELS},
            "unique_by_level": {lv: int(len(X[y == lv].drop_duplicates())) for lv in C.LEVELS},
        }
    check(
        checks,
        "A22_effective_sample_size",
        "Episodes provide more than one independent feature vector per class",
        "FAIL"
        if any(v["n_unique_feature_rows"] < v["n_episodes"] for v in stage_dup.values())
        else "PASS",
        stage_dup,
        {"n_unique_feature_rows": "== n_episodes for independent episodes"},
        "stage feature extraction",
        "All prefixes within a level are bit-identical, so the effective number of unique curves is 3, not 36.",
    )

    # Exact duplicate key rows in the CSV (not trajectories).
    dup_rows = int(curve.duplicated().sum())
    check(
        checks,
        "A23_duplicate_rows",
        "No duplicate rows in contact_curve.csv",
        "PASS" if dup_rows == 0 else "FAIL",
        {"duplicate_rows": dup_rows, "n_rows": int(len(curve))},
        {"duplicate_rows": 0},
        "pandas.DataFrame.duplicated()",
    )

    # ------------------------------------------------------------------
    # Labels, ordering, manifest
    # ------------------------------------------------------------------
    label_map = {"tight": 20.0, "nominal": 57.0, "loose": 150.0}
    label_ok = all(
        curve.loc[curve["level"] == lv, "clearance_um"].nunique() == 1
        and float(curve.loc[curve["level"] == lv, "clearance_um"].iloc[0]) == val
        for lv, val in label_map.items()
    )
    env_ok = all(
        set(curve.loc[curve["level"] == lv, "environment_id"]) == {f"env0_{lv}"}
        for lv in C.LEVELS
    )
    check(
        checks,
        "A24_labels",
        "level / clearance / environment_id are internally consistent",
        "PASS" if label_ok and env_ok else "FAIL",
        {
            "level_counts": curve.groupby("level")["clearance_um"].unique().apply(list).to_dict(),
            "environment_ids": curve.groupby("level")["environment_id"].unique().apply(list).to_dict(),
        },
        {"tight": [20.0], "nominal": [57.0], "loose": [150.0]},
        "contact_curve.csv",
    )

    order_ok = True
    order_detail = {}
    for level in C.LEVELS:
        sub = curve[curve["level"] == level]
        for ep, g in sub.groupby("episode_id"):
            idx = int(g["episode_index"].iloc[0])
            m = re.search(r"ep(\d+)$", ep)
            order_ok &= bool(m) and int(m.group(1)) == idx
            order_ok &= bool(g["hold_index"].is_monotonic_increasing)
            order_ok &= bool(np.all(np.diff(g["target_offset_um"].to_numpy()) > 0))
            order_detail[ep] = {
                "episode_index": idx,
                "n_holds": int(len(g)),
                "hold_monotonic": bool(g["hold_index"].is_monotonic_increasing),
                "target_monotonic": bool(np.all(np.diff(g["target_offset_um"].to_numpy()) > 0)),
            }
    # store file names and manifest order
    files_ok = True
    for level in C.LEVELS:
        base = C.DATA_DIR / "store" / f"env0_{level}" / "episodes"
        names = sorted(p.name for p in base.glob("*.jsonl"))
        files_ok &= names == sorted(names)
        for name in names:
            m = re.match(r"(\d{4})_env0_", name)
            files_ok &= bool(m)
    check(
        checks,
        "A25_order",
        "Episode indices, filenames and hold/target ordering are consistent",
        "PASS" if order_ok and files_ok else "FAIL",
        {"order_ok": order_ok, "files_ok": files_ok, "n_episodes_checked": len(order_detail)},
        {"order_ok": True, "files_ok": True},
        "contact_curve.csv + store filenames",
    )

    # Footer / CSV hold-count consistency for ramp episodes.
    footer_ramp = footers[footers["episode_kind"] == "quasi_static_ramp"].copy()
    footer_ramp["csv_n_holds"] = footer_ramp["episode_id"].map(
        curve.groupby("episode_id").size()
    )
    footer_ramp["csv_settled"] = footer_ramp["episode_id"].map(
        curve.groupby("episode_id")["settled"].sum()
    )
    footer_ok = bool(
        np.all(footer_ramp["n_holds"].astype(int) == footer_ramp["csv_n_holds"].astype(int))
    )
    check(
        checks,
        "A26_footer_consistency",
        "Episode footers agree with contact_curve.csv on hold counts",
        "PASS" if footer_ok else "FAIL",
        {
            "n_ramp_footers": int(len(footer_ramp)),
            "n_mismatch": int((footer_ramp["n_holds"].astype(int) != footer_ramp["csv_n_holds"].astype(int)).sum()),
        },
        {"n_mismatch": 0},
        "store episode_footer vs contact_curve.csv",
    )

    # Frozen threshold hash and value.
    thresh_hash = C.sha256_file(C.DATA_DIR / "contact_threshold.json")
    check(
        checks,
        "A27_threshold_frozen",
        "Contact threshold is the frozen 0.04 N value with hash e2a2db2b...",
        "PASS"
        if abs(float(thresh.get("event_threshold_n", -1)) - 0.04) < 1e-15
        and thresh_hash == "e2a2db2bf980004256e4ae9aad441f2c363b207bb024eb111695ef985acef81c"
        else "FAIL",
        {"event_threshold_n": thresh.get("event_threshold_n"), "sha256": thresh_hash},
        {
            "event_threshold_n": 0.04,
            "sha256": "e2a2db2bf980004256e4ae9aad441f2c363b207bb024eb111695ef985acef81c",
        },
        "contact_threshold.json",
    )

    # Process geometry residual bookkeeping (measured inputs only).
    residuals = {lv: float(geom["levels"][lv]["residual_vs_mesh_containment_um"]) for lv in C.LEVELS}
    check(
        checks,
        "A28_process_geometry_residuals",
        "Process geometry residuals are reproduced from process_geometry_check.json",
        "PASS"
        if all(abs(residuals[lv] - v) < 1e-9 for lv, v in {"tight": 3.738128344873669, "nominal": 5.102280479639241, "loose": 18.339107616447393}.items())
        else "FAIL",
        residuals,
        {"tight": 3.738128344873669, "nominal": 5.102280479639241, "loose": 18.339107616447393},
        "process_geometry_check.json",
        "These are residuals against mesh containment, not cross-process repeat measurements.",
    )

    # ------------------------------------------------------------------
    # Build audit tables
    # ------------------------------------------------------------------
    fail_key_set = set(zip(fail_df["episode_id"], fail_df["hold_index"]))
    audit = curve.copy()
    audit["in_failures_json"] = [
        (e, h) in fail_key_set for e, h in zip(audit["episode_id"], audit["hold_index"])
    ]
    audit["detected_by_force"] = audit["steady_force_n"] > C.CONTACT_THRESHOLD_N
    audit["unique_prefix_id"] = audit["level"]
    audit["unique_scan_id"] = audit["level"] + "_" + audit["amp_um"].round(0).astype(int).astype(str)
    audit[
        [
            "level",
            "clearance_um",
            "episode_id",
            "episode_index",
            "robot_reset_seed",
            "amp_um",
            "hold_index",
            "target_offset_um",
            "actual_offset_um",
            "interference_um",
            "steady_force_n",
            "radial_force_n",
            "axial_force_n",
            "settled",
            "settle_steps",
            "detected_by_force",
            "in_failures_json",
            "wall",
            "bottom",
            "edge",
            "undefined",
            "unique_prefix_id",
            "unique_scan_id",
        ]
    ].to_csv(out / "hold_audit.csv", index=False)

    cmp.to_csv(out / "sweep_json_vs_curve.csv", index=False)
    cmp2.to_csv(out / "store_jsonl_vs_curve.csv", index=False)

    zero.to_csv(out / "zero_episode_audit.csv", index=False)

    summary = {
        "n_checks": len(checks),
        "pass": sum(1 for c in checks if c["status"] == "PASS"),
        "fail": sum(1 for c in checks if c["status"] == "FAIL"),
        "blocked": sum(1 for c in checks if c["status"] == "BLOCKED"),
        "not_run": sum(1 for c in checks if c["status"] == "NOT RUN"),
    }
    doc = {
        "stage": "T2.1.4 identification",
        "kind": "data_integrity",
        "generated_utc": utc_now(),
        "git_head": subprocess.run(
            ["git", "-C", str(C.REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
        "inputs": {
            "contact_curve": str(C.DATA_DIR / "contact_curve.csv"),
            "contact_curve_sha256": C.sha256_file(C.DATA_DIR / "contact_curve.csv"),
            "store_footers": int(len(footers)),
            "sha_manifest_entries": int(len(sha_df)),
        },
        "summary": summary,
        "checks": checks,
        "stage_effective_sample_size": stage_dup,
        "unsettled_by_offset": fail_offsets.to_dict(orient="records"),
    }
    C.save_json(out / "integrity_checks.json", doc)

    # Compact printed summary.
    print(f"integrity checks: {summary}")
    for c in checks:
        print(f"  {c['status']:6s} {c['id']} {c['name']}")
    print("wrote", out / "integrity_checks.json")


if __name__ == "__main__":
    main()
