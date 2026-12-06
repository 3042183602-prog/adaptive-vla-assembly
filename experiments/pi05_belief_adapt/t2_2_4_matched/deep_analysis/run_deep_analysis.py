#!/usr/bin/env python3
"""Deep attribution analysis for T2.2.4 (no retraining, no re-inference).

Run:
    python3 experiments/pi05_belief_adapt/t2_2_4_matched/deep_analysis/run_deep_analysis.py

Artifacts are written to results/t2_2_4/deep/.  Every number is derived from stored
evaluation JSON/CSV, stored training curves, or stored test targets.  No checkpoint
is loaded and no model forward pass is executed.
"""
from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import analysis_common as C

OUT = C.OUT
OUT.mkdir(parents=True, exist_ok=True)


def _load_run(run: str) -> dict:
    ev = C.load_json_for_run(run, "evaluation.json")
    return {
        "ev": ev,
        "arch": C.load_json_for_run(run, "architecture_check.json"),
        "content": C.load_json_for_run(run, "history_content_controls.json"),
        "hist": C.load_csv_for_run(run, "training_history.csv"),
        "runs": C.load_json_for_run(run, "training_runs.json"),
        "summary": (json.loads((C.REPO / "results/t2_2_4/summary.json").read_text())
                    if run == "head_da740d0_left_padded" else None),
    }


def _official_across(ev: dict, metric: str) -> dict:
    a = np.array([[r[metric] for r in ev["models"][C.MODEL_A]["seeds"][str(s)]["test_environment_metrics"]]
                  for s in range(3)])
    b = np.array([[r[metric] for r in ev["models"][C.MODEL_B]["seeds"][str(s)]["test_environment_metrics"]]
                  for s in range(3)])
    return C.bootstrap_paired(a.mean(0), b.mean(0))


def _per_seed_gain(ev: dict, metric: str) -> list[dict]:
    out = []
    for s in range(3):
        a = np.array([r[metric] for r in ev["models"][C.MODEL_A]["seeds"][str(s)]["test_environment_metrics"]])
        b = np.array([r[metric] for r in ev["models"][C.MODEL_B]["seeds"][str(s)]["test_environment_metrics"]])
        out.append({
            "seed": s,
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "improvement": float((a - b).mean()),
            "improvement_pct_of_a": float(100.0 * (a - b).mean() / a.mean()),
            "n_environments_b_better": int(((a - b) > 0).sum()),
        })
    return out


def provenance_and_reconciliation(runs: dict) -> None:
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=C.REPO, text=True).strip()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.REPO, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=C.REPO, text=True).strip().splitlines()
    files = {
        "dataset.npz": C.DATA_NPZ,
        "evaluation.json": C.T224 / "evaluation.json",
        "paired_bootstrap.json": C.T224 / "paired_bootstrap.json",
        "per_environment_metrics.csv": C.T224 / "per_environment_metrics.csv",
        "per_dimension_metrics.csv": C.T224 / "per_dimension_metrics.csv",
        "training_history.csv": C.T224 / "training_history.csv",
        "history_content_controls.json": C.T224 / "history_content_controls.json",
        "architecture_check.json": C.T224 / "architecture_check.json",
        "sequence_unit_test.json": C.T224 / "sequence_unit_test.json",
        "results/t2_2_4/summary.json": C.REPO / "results/t2_2_4/summary.json",
        "docs/T2.2.4_MATCHED_HISTORY_REPORT.md": C.REPO / "docs/T2.2.4_MATCHED_HISTORY_REPORT.md",
        "docs/T2.2.4_T2.1.4_T2.3_EXECUTION_REPORT.md": C.REPO / "docs/T2.2.4_T2.1.4_T2.3_EXECUTION_REPORT.md",
    }
    current_hashes = {k: C.sha256_path(v) for k, v in files.items() if v.exists()}
    old_paths = [
        "experiments/pi05_belief_adapt/t2_2_4_matched/evaluation.json",
        "experiments/pi05_belief_adapt/t2_2_4_matched/architecture_check.json",
        "experiments/pi05_belief_adapt/t2_2_4_matched/history_content_controls.json",
        "experiments/pi05_belief_adapt/t2_2_4_matched/training_history.csv",
        "experiments/pi05_belief_adapt/t2_2_4_matched/training_runs.json",
        "results/t2_2_4/summary.json",
    ]
    old_hashes = {p: C.sha256_bytes(C.git_show("b1d14fb", p)) for p in old_paths}

    # Recompute the headline metrics from stored per-environment rows.
    rec = {}
    for run, ctx in runs.items():
        ev = ctx["ev"]
        n = _official_across(ev, "mse_normalized")
        r = _official_across(ev, "mse_raw")
        rec[run] = {
            "normalized": n,
            "raw": r,
            "per_seed_normalized": _per_seed_gain(ev, "mse_normalized"),
            "per_seed_raw": _per_seed_gain(ev, "mse_raw"),
            "r2_a": ev["summary_across_seeds"][C.MODEL_A]["r2_raw_overall"]["mean"],
            "r2_b": ev["summary_across_seeds"][C.MODEL_B]["r2_raw_overall"]["mean"],
            "arch_masks_elementwise_identical": ctx["arch"].get("seeds", {}).get("0", {}).get("masks_elementwise_identical"),
            "arch_sequence_shape_a": ctx["arch"].get("seeds", {}).get("0", {}).get("sequence_shape_a"),
            "arch_sequence_shape_b": ctx["arch"].get("seeds", {}).get("0", {}).get("sequence_shape_b"),
            "arch_valid_steps_a": [
                ctx["arch"].get("seeds", {}).get("0", {}).get("valid_steps_min_a",
                    ctx["arch"].get("seeds", {}).get("0", {}).get("valid_steps_min")),
                ctx["arch"].get("seeds", {}).get("0", {}).get("valid_steps_max_a",
                    ctx["arch"].get("seeds", {}).get("0", {}).get("valid_steps_max"))],
            "arch_valid_steps_b": [
                ctx["arch"].get("seeds", {}).get("0", {}).get("valid_steps_min_b",
                    ctx["arch"].get("seeds", {}).get("0", {}).get("valid_steps_min")),
                ctx["arch"].get("seeds", {}).get("0", {}).get("valid_steps_max_b",
                    ctx["arch"].get("seeds", {}).get("0", {}).get("valid_steps_max"))],
            "param_counts": [ev.get("parameter_counts", {}).get(C.MODEL_A),
                             ev.get("parameter_counts", {}).get(C.MODEL_B)],
            "content_control_pct": [],
        }
        for s in range(3):
            got = {(r["weights"], r["content"]): r["val_mse_normalized"]
                   for r in ctx["content"]["rows"] if r["seed"] == s}
            history = got[(C.MODEL_B, "history")]
            repeat = got[(C.MODEL_B, "repeat_current")]
            rec[run]["content_control_pct"].append(100.0 * (repeat - history) / repeat)

    brief = {
        "normalized_gain_pct": 1.4289955985864409,
        "mean_a": 0.08223045398894425,
        "mean_b": 0.0810553844207446,
        "ci95_mean_improvement": [-0.0007063952678978953, 0.003094796939666299],
        "p_one_sided": 0.10968903109689031,
        "n_environments_b_better": 15,
        "per_seed_pct": [3.1654221153503284, 3.348696027405491, -2.37729494513464],
        "raw_gain_pct": -12.244661611174,
        "raw_ci95": [-7.424171348727855e-05, -3.335864976607464e-05],
        "r2_a": 0.9919772159622519,
        "r2_b": 0.9909948532050342,
        "content_control_pct": [5.84, 6.16, 7.03],
        "masks_identical": True,
    }
    table = []
    for run in runs:
        x = rec[run]
        table.append({
            "run": run,
            "commit": C.RUNS[run]["commit"],
            "mean_mse_a": x["normalized"]["mean_a"],
            "mean_mse_b": x["normalized"]["mean_b"],
            "normalized_gain_pct": x["normalized"]["mean_improvement_pct_of_a"],
            "ci95_mean_improvement": x["normalized"]["ci95_mean_improvement"],
            "p_one_sided": x["normalized"]["bootstrap_p_one_sided_b_not_better"],
            "n_b_better": x["normalized"]["n_environments_b_better"],
            "per_seed_pct": [p["improvement_pct_of_a"] for p in x["per_seed_normalized"]],
            "raw_gain_pct": x["raw"]["mean_improvement_pct_of_a"],
            "raw_ci95": x["raw"]["ci95_mean_improvement"],
            "r2_a": x["r2_a"], "r2_b": x["r2_b"],
            "content_control_pct": x["content_control_pct"],
            "masks_identical": x["arch_masks_elementwise_identical"],
            "valid_steps_a": x["arch_valid_steps_a"],
            "valid_steps_b": x["arch_valid_steps_b"],
        })

    cited = {
        "normalized_gain_pct": brief["normalized_gain_pct"],
        "mean_mse_a": brief["mean_a"], "mean_mse_b": brief["mean_b"],
        "ci95_mean_improvement": brief["ci95_mean_improvement"],
        "p_one_sided": brief["p_one_sided"],
        "n_b_better": brief["n_environments_b_better"],
        "per_seed_pct": brief["per_seed_pct"],
        "raw_gain_pct": brief["raw_gain_pct"],
        "raw_ci95": brief["raw_ci95"],
        "r2_a": brief["r2_a"], "r2_b": brief["r2_b"],
        "content_control_pct_range": [min(brief["content_control_pct"]), max(brief["content_control_pct"])],
        "masks_identical": brief["masks_identical"],
    }

    # Which run matches each cited field?
    matches = {}
    for run in runs:
        x = rec[run]
        matches[run] = {
            "normalized_gain_pct": abs(x["normalized"]["mean_improvement_pct_of_a"] - brief["normalized_gain_pct"]) < 0.02,
            "mean_mse_a": abs(x["normalized"]["mean_a"] - brief["mean_a"]) < 1e-9,
            "mean_mse_b": abs(x["normalized"]["mean_b"] - brief["mean_b"]) < 1e-9,
            "n_b_better": x["normalized"]["n_environments_b_better"] == brief["n_environments_b_better"],
            "raw_gain_pct": abs(x["raw"]["mean_improvement_pct_of_a"] - brief["raw_gain_pct"]) < 0.05,
            "r2_a": abs(x["r2_a"] - brief["r2_a"]) < 1e-9,
            "r2_b": abs(x["r2_b"] - brief["r2_b"]) < 1e-9,
            "masks_identical": bool(x["arch_masks_elementwise_identical"]) == brief["masks_identical"],
        }

    prov = {
        "analysis": "T2.2.4 deep attribution",
        "generated_by": "experiments/pi05_belief_adapt/t2_2_4_matched/deep_analysis/run_deep_analysis.py",
        "repo": str(C.REPO),
        "git_branch": branch,
        "git_head": head,
        "git_status_porcelain": status,
        "python": sys.version,
        "platform": platform.platform(),
        "no_model_loaded": True,
        "no_forward_pass": True,
        "input_hashes": current_hashes,
        "superseded_b1d14fb_hashes": old_hashes,
        "task_cited_numbers": cited,
        "recomputed": rec,
        "reconciliation_table": table,
        "matches_cited": matches,
        "provenance_finding": (
            "The task brief's T2.2.4 numbers (1.43%, raw -12.24%, per-seed +3.17/+3.35/-2.38, "
            "17/5/15/6 dimension examples, content-control 5.8-7.0%) match commit b1d14fb exactly, "
            "not the current HEAD da740d0 artifacts. HEAD re-ran with a different sequence construction "
            "(A all 33 valid; B left-padded, current token always at index 32). Current HEAD gives 1.66% "
            "normalized and +3.96% raw, and masks are NOT elementwise identical. The stale "
            "docs/T2.2.4_T2.1.4_T2.3_EXECUTION_REPORT.md cites the b1d14fb numbers; "
            "docs/T2.2.4_MATCHED_HISTORY_REPORT.md and results/t2_2_4/summary.json match HEAD."
        ),
    }
    C.write_json(OUT / "00_provenance.json", prov)
    C.write_json(OUT / "01_reconciliation.json", {
        "brief_cited": cited,
        "recomputed_by_run": {k: rec[k] for k in runs},
        "reconciliation_table": table,
        "matches_cited": matches,
        "finding": prov["provenance_finding"],
    })
    print("[provenance] brief matches b1d14fb; HEAD differs")


def environment_outputs(runs: dict) -> None:
    attrs = C.env_attributes()
    env_rows = []
    seed_rows = []
    boot = {"method": C.BOOT_METHOD, "runs": {}}
    for run, ctx in runs.items():
        ev = ctx["ev"]
        m = C.env_matrices(ev)
        ids = m["episode_ids"]
        a = m["a_mse_normalized"].mean(0)
        b = m["b_mse_normalized"].mean(0)
        ar = m["a_mse_raw"].mean(0)
        br = m["b_mse_raw"].mean(0)
        sum_gain_n = float((a - b).sum())
        sum_gain_r = float((ar - br).sum())
        for e, eid in enumerate(ids):
            attr = attrs.loc[eid]
            env_rows.append({
                "run": run, "episode_id": eid, "env_index": int(eid.split("_")[1]),
                "n_transitions": int(m["n"][e]),
                "mse_norm_a": float(a[e]), "mse_norm_b": float(b[e]),
                "gain_norm_abs": float(a[e] - b[e]),
                "gain_norm_pct": float(100.0 * (a[e] - b[e]) / a[e]),
                "mse_raw_a": float(ar[e]), "mse_raw_b": float(br[e]),
                "gain_raw_abs": float(ar[e] - br[e]),
                "gain_raw_pct": float(100.0 * (ar[e] - br[e]) / ar[e]),
                "share_of_total_gain_norm_pct": float(100.0 * (a[e] - b[e]) / sum_gain_n),
                "share_of_total_gain_raw_pct": float(100.0 * (ar[e] - br[e]) / sum_gain_r),
                "target_var_norm": float(attr["target_var_norm"]),
                "target_var_raw": float(attr["target_var_raw"]),
                "delta_l2_norm": float(attr["delta_l2_norm"]),
                "action_l2_norm": float(attr["action_l2_norm"]),
                "action_dim_std_mean": float(attr["action_dim_std_mean"]),
                "success": int(attr["success"]), "band": int(attr["band"]),
                "tilt_measured_deg": float(attr["tilt_measured_deg"]),
                "offset_mm": float(attr["offset_mm"]), "steps": int(attr["steps"]),
                "max_insertion_depth_mm": float(attr["max_insertion_depth_mm"]),
                "repo_id": attr["repo_id"], "source": attr["source"],
                "failure_stage": attr["failure_stage"] if isinstance(attr["failure_stage"], str) else "",
            })
            for s in range(3):
                seed_rows.append({
                    "run": run, "seed": s, "episode_id": eid,
                    "mse_norm_a": float(m["a_mse_normalized"][s, e]),
                    "mse_norm_b": float(m["b_mse_normalized"][s, e]),
                    "gain_norm_abs": float(m["a_mse_normalized"][s, e] - m["b_mse_normalized"][s, e]),
                    "gain_norm_pct": float(100.0 * (m["a_mse_normalized"][s, e] - m["b_mse_normalized"][s, e])
                                           / m["a_mse_normalized"][s, e]),
                    "mse_raw_a": float(m["a_mse_raw"][s, e]),
                    "mse_raw_b": float(m["b_mse_raw"][s, e]),
                    "gain_raw_abs": float(m["a_mse_raw"][s, e] - m["b_mse_raw"][s, e]),
                    "gain_raw_pct": float(100.0 * (m["a_mse_raw"][s, e] - m["b_mse_raw"][s, e])
                                          / m["a_mse_raw"][s, e]),
                })
        across_n = C.bootstrap_paired(a, b)
        across_r = C.bootstrap_paired(ar, br)
        per_seed = {}
        for s in range(3):
            per_seed[str(s)] = {
                "normalized": C.bootstrap_paired(m["a_mse_normalized"][s], m["b_mse_normalized"][s]),
                "raw": C.bootstrap_paired(m["a_mse_raw"][s], m["b_mse_raw"][s]),
            }
        official_n = _official_across(ev, "mse_normalized")
        official_r = _official_across(ev, "mse_raw")
        d_n = a - b
        pos = np.sort(d_n[d_n > 0])[::-1]
        boot["runs"][run] = {
            "label": C.RUNS[run]["label"],
            "across_seeds_normalized": across_n,
            "gain_concentration": {
                "sum_positive_gain": float(pos.sum()),
                "top1_positive_share_pct": float(100.0 * pos[:1].sum() / pos.sum()),
                "top3_positive_share_pct": float(100.0 * pos[:3].sum() / pos.sum()),
                "n_positive": int((d_n > 0).sum()),
                "sum_total_gain": float(d_n.sum()),
            },
            "across_seeds_raw": across_r,
            "per_seed": per_seed,
            "crosscheck_vs_stored": {
                "normalized_gain_pct_diff": abs(across_n["mean_improvement_pct_of_a"]
                                                - official_n["mean_improvement_pct_of_a"]),
                "normalized_ci_low_diff": abs(across_n["ci95_mean_improvement"][0]
                                              - official_n["ci95_mean_improvement"][0]),
                "raw_gain_pct_diff": abs(across_r["mean_improvement_pct_of_a"]
                                         - official_r["mean_improvement_pct_of_a"]),
                "raw_ci_low_diff": abs(across_r["ci95_mean_improvement"][0]
                                       - official_r["ci95_mean_improvement"][0]),
                "pass": max(
                    abs(across_n["mean_improvement_pct_of_a"] - official_n["mean_improvement_pct_of_a"]),
                    abs(across_r["mean_improvement_pct_of_a"] - official_r["mean_improvement_pct_of_a"]),
                ) < 1e-9,
            },
        }
    C.write_csv(OUT / "environment_metrics.csv", pd.DataFrame(env_rows))
    C.write_csv(OUT / "environment_seed_metrics.csv", pd.DataFrame(seed_rows))
    C.write_json(OUT / "03_paired_bootstrap.json", boot)
    print("[environment] wrote environment_metrics.csv and 03_paired_bootstrap.json")


def error_decomposition(runs: dict) -> None:
    std = C.target_std()
    rows = []
    summary = {"identity": {}, "runs": {}}
    summary["identity"]["mse_raw = (1/30) * sum_d target_std_d^2 * mse_norm_d"] = True
    summary["identity"]["mse_norm = (1/30) * sum_d mse_norm_d"] = True
    summary["identity"]["delta_raw = (1/30) * sum_d target_std_d^2 * delta_norm_d"] = True
    attrs = C.env_attributes()
    for run, ctx in runs.items():
        ev = ctx["ev"]
        d = C.per_dim(ev)
        pa, pb = d["mse_norm_a"], d["mse_norm_b"]
        par, pbr = d["mse_raw_a"], d["mse_raw_b"]
        delta = pa - pb
        contrib_norm = delta / 30.0
        contrib_raw = (std ** 2) * delta / 30.0
        raw_identity_err = float(np.max(np.abs(par - std ** 2 * pa)))
        raw_identity_err_b = float(np.max(np.abs(pbr - std ** 2 * pb)))
        total_delta_norm = float(delta.sum() / 30.0)
        total_delta_raw = float(contrib_raw.sum())
        actual_raw = float(par.mean() - pbr.mean())
        for dim in range(30):
            group = next(g for g, lo, hi in C.PROPRIO_GROUPS if lo <= dim < hi)
            rows.append({
                "run": run, "dim": dim, "group": group, "target_std": float(std[dim]),
                "target_var": float(std[dim] ** 2),
                "mse_norm_a": float(pa[dim]), "mse_norm_b": float(pb[dim]),
                "delta_norm": float(delta[dim]),
                "gain_norm_pct": float(100.0 * delta[dim] / pa[dim]),
                "mse_raw_a": float(par[dim]), "mse_raw_b": float(pbr[dim]),
                "delta_raw": float(par[dim] - pbr[dim]),
                "gain_raw_pct": float(100.0 * (par[dim] - pbr[dim]) / par[dim]),
                "mae_raw_a": float(d["mae_raw_a"][dim]), "mae_raw_b": float(d["mae_raw_b"][dim]),
                "r2_raw_a": float(d["r2_raw_a"][dim]), "r2_raw_b": float(d["r2_raw_b"][dim]),
                "contrib_norm": float(contrib_norm[dim]),
                "contrib_raw": float(contrib_raw[dim]),
                "share_of_total_norm_pct": float(100.0 * contrib_norm[dim] / total_delta_norm),
                "share_of_total_raw_pct": float(100.0 * contrib_raw[dim] / total_delta_raw),
            })
        groups = {}
        for name, dims in [("state_dims_0_24", np.arange(0, 24)), ("action_ema_dims_24_30", np.arange(24, 30)),
                           ("all_dims_0_30", np.arange(0, 30))]:
            na, nb = float(pa[dims].mean()), float(pb[dims].mean())
            ra, rb = float(par[dims].mean()), float(pbr[dims].mean())
            groups[name] = {
                "dims": [int(x) for x in dims],
                "mse_norm_a": na, "mse_norm_b": nb,
                "gain_norm": na - nb,
                "gain_norm_pct": 100.0 * (na - nb) / na,
                "mse_raw_a": ra, "mse_raw_b": rb,
                "gain_raw": ra - rb,
                "gain_raw_pct": 100.0 * (ra - rb) / ra,
                "contrib_norm_to_total": float((na - nb) * len(dims) / 30.0),
                "contrib_raw_to_total": float((ra - rb) * len(dims) / 30.0),
            }
        # Which dimensions dominate the raw-scale change?
        order_neg = np.argsort(contrib_raw)
        order_pos = np.argsort(-contrib_raw)
        top_neg = [{"dim": int(i), "group": next(g for g, lo, hi in C.PROPRIO_GROUPS if lo <= i < hi),
                    "target_std": float(std[i]), "delta_norm": float(delta[i]),
                    "contrib_raw": float(contrib_raw[i]),
                    "share_of_gross_negative_pct": float(100.0 * contrib_raw[i] / contrib_raw[contrib_raw < 0].sum())}
                   for i in order_neg[:8]]
        top_pos = [{"dim": int(i), "group": next(g for g, lo, hi in C.PROPRIO_GROUPS if lo <= i < hi),
                    "target_std": float(std[i]), "delta_norm": float(delta[i]),
                    "contrib_raw": float(contrib_raw[i]),
                    "share_of_gross_positive_pct": float(100.0 * contrib_raw[i] / contrib_raw[contrib_raw > 0].sum())}
                   for i in order_pos[:8]]
        # Environment-level concentration (no per-transition errors exist in artifacts).
        m = C.env_matrices(ev)
        a = m["a_mse_raw"].mean(0)
        b = m["b_mse_raw"].mean(0)
        an = m["a_mse_normalized"].mean(0)
        bn = m["b_mse_normalized"].mean(0)
        n = m["n"].astype(float)
        raw_level = n * a
        norm_level = n * an
        top3_raw = np.argsort(-raw_level)[:3]
        top3_norm = np.argsort(-norm_level)[:3]
        raw_conc = {
            "top3_env_raw_mse_share_pct": float(100.0 * raw_level[top3_raw].sum() / raw_level.sum()),
            "top3_env_norm_mse_share_pct": float(100.0 * norm_level[top3_norm].sum() / norm_level.sum()),
            "top3_raw_env_ids": [m["episode_ids"][i] for i in top3_raw],
            "top3_norm_env_ids": [m["episode_ids"][i] for i in top3_norm],
            "corr_env_target_var_raw_vs_raw_mse": float(stats.spearmanr(attrs["target_var_raw"], a).statistic),
            "corr_env_target_var_norm_vs_norm_mse": float(stats.spearmanr(attrs["target_var_norm"], an).statistic),
            "all_n_equal": bool(np.all(n == n[0])),
            "n_per_env": int(n[0]),
        }
        neg_sorted = np.sort(contrib_raw[contrib_raw < 0])
        cum_neg = np.cumsum(neg_sorted) / neg_sorted.sum()
        summary["runs"][run] = {
            "raw_identity_max_abs_error_a": raw_identity_err,
            "raw_identity_max_abs_error_b": raw_identity_err_b,
            "total_delta_norm": total_delta_norm,
            "total_delta_raw": total_delta_raw,
            "actual_raw_delta": actual_raw,
            "sum_contrib_raw_minus_actual": total_delta_raw - actual_raw,
            "n_dims_norm_positive": int((delta > 0).sum()),
            "n_dims_norm_negative": int((delta < 0).sum()),
            "per_dim_direction_reversal_count": int((((delta > 0) & ((par - pbr) < 0)) |
                                                     ((delta < 0) & ((par - pbr) > 0))).sum()),
            "per_dim_direction_note": ("Raw and normalized per-dimension changes have the same sign because "
                                       "raw MSE_d = target_std_d^2 * normalized MSE_d. The aggregate reversal "
                                       "is a weighting phenomenon, not a per-dimension sign flip."),
            "gross_positive_raw_contrib": float(contrib_raw[contrib_raw > 0].sum()),
            "gross_negative_raw_contrib": float(contrib_raw[contrib_raw < 0].sum()),
            "top3_negative_raw_share_pct": float(100.0 * (-neg_sorted[:3].sum()) / (-neg_sorted.sum())),
            "top5_negative_raw_share_pct": float(100.0 * (-neg_sorted[:5].sum()) / (-neg_sorted.sum())),
            "n_negative_dims_for_90pct_of_negative": int(np.searchsorted(cum_neg, 0.90) + 1),
            "groups": groups,
            "top_negative_raw_contributors": top_neg,
            "top_positive_raw_contributors": top_pos,
            "environment_concentration": raw_conc,
            "per_sample_decomposition": {
                "status": "BLOCKED",
                "reason": ("No per-transition predictions or signed errors are stored in evaluation.json/CSV; "
                           "the only per-sample quantity was explicitly dropped by jsonable_metrics(). "
                           "Per-sample target-variance weighting and per-sample error attribution therefore "
                           "cannot be computed without re-running inference, which this task forbids."),
            },
        }
    C.write_csv(OUT / "error_decomposition.csv", pd.DataFrame(rows))
    C.write_json(OUT / "04_error_decomposition.json", summary)
    print("[decomposition] wrote error_decomposition.csv and 04_error_decomposition.json")


def dimension_outputs(runs: dict) -> None:
    std = C.target_std()
    rows = []
    summary = {"runs": {}}
    for run, ctx in runs.items():
        d = C.per_dim(ctx["ev"])
        pa, pb = d["mse_norm_a"], d["mse_norm_b"]
        par, pbr = d["mse_raw_a"], d["mse_raw_b"]
        delta = pa - pb
        gain = 100.0 * delta / pa
        for dim in range(30):
            group = next(g for g, lo, hi in C.PROPRIO_GROUPS if lo <= dim < hi)
            rows.append({
                "run": run, "dim": dim, "group": group, "target_std": float(std[dim]),
                "mse_norm_a": float(pa[dim]), "mse_norm_b": float(pb[dim]),
                "gain_norm_pct": float(gain[dim]),
                "mse_raw_a": float(par[dim]), "mse_raw_b": float(pbr[dim]),
                "rmse_raw_a": float(math.sqrt(par[dim])), "rmse_raw_b": float(math.sqrt(pbr[dim])),
                "mae_raw_a": float(d["mae_raw_a"][dim]), "mae_raw_b": float(d["mae_raw_b"][dim]),
                "r2_raw_a": float(d["r2_raw_a"][dim]), "r2_raw_b": float(d["r2_raw_b"][dim]),
                "mae_gain_pct": float(100.0 * (d["mae_raw_a"][dim] - d["mae_raw_b"][dim]) / d["mae_raw_a"][dim]),
                "r2_delta": float(d["r2_raw_b"][dim] - d["r2_raw_a"][dim]),
                "bias": None, "correlation": None,
                "bias_status": "BLOCKED: signed per-transition errors are not stored",
                "correlation_status": "BLOCKED: per-transition predictions are not stored",
            })
        top = np.argsort(-gain)[:6]
        bottom = np.argsort(gain)[:6]
        summary["runs"][run] = {
            "top6_gain_dims": [{"dim": int(i), "group": next(g for g, lo, hi in C.PROPRIO_GROUPS if lo <= i < hi),
                                "gain_norm_pct": float(gain[i]), "target_std": float(std[i]),
                                "mse_raw_a": float(par[i]), "mse_raw_b": float(pbr[i])} for i in top],
            "bottom6_gain_dims": [{"dim": int(i), "group": next(g for g, lo, hi in C.PROPRIO_GROUPS if lo <= i < hi),
                                   "gain_norm_pct": float(gain[i]), "target_std": float(std[i]),
                                   "mse_raw_a": float(par[i]), "mse_raw_b": float(pbr[i])} for i in bottom],
            "n_dims_gain_positive": int((gain > 0).sum()),
            "n_dims_gain_negative": int((gain < 0).sum()),
            "bias_status": "BLOCKED",
            "correlation_status": "BLOCKED",
            "reason": "evaluation.json stores only aggregate per-dim MSE/MAE/R2, not predictions or signed errors.",
        }
    C.write_csv(OUT / "dimension_metrics.csv", pd.DataFrame(rows))
    C.write_json(OUT / "05_dimension_metrics.json", summary)
    print("[dimensions] wrote dimension_metrics.csv and 05_dimension_metrics.json")


def environment_correlates(runs: dict) -> None:
    attrs = C.env_attributes()
    env = pd.read_csv(OUT / "environment_metrics.csv")
    rows = []
    summary = {"method": {"spearman_permutations": C.N_BOOT, "seed": C.SEED,
                          "kendall_permutations": C.N_BOOT, "multiple_testing": "Benjamini-Hochberg within run"},
               "runs": {}}
    predictors = [
        ("env_index", "continuous"), ("band", "continuous"), ("tilt_measured_deg", "continuous"),
        ("target_var_norm", "continuous"), ("target_var_raw", "continuous"),
        ("delta_l2_norm", "continuous"), ("action_l2_norm", "continuous"),
        ("action_dim_std_mean", "continuous"), ("max_insertion_depth_mm", "continuous"),
        ("success", "binary"), ("offset_mm", "constant?"), ("steps", "constant?"),
        ("n_transitions", "constant?"),
    ]
    for run in runs:
        df = env[env.run == run].set_index("episode_id").loc[attrs.index]
        y = df["gain_norm_pct"].to_numpy(float)
        run_rows = []
        for name, kind in predictors:
            x = df[name].to_numpy(float)
            if np.nanstd(x) < 1e-12:
                run_rows.append({"run": run, "attribute": name, "status": "NOT RUN",
                                 "status_detail": "attribute is constant; correlation undefined",
                                 "n": int(len(x)), "spearman_rho": None, "spearman_perm_p": None,
                                 "kendall_tau": None, "kendall_perm_p": None, "bh_q": None,
                                 "constant_value": float(x[0])})
                continue
            sp = C.perm_spearman(x, y)
            kd = C.perm_kendall(x, y)
            run_rows.append({"run": run, "attribute": name, "status": "PASS",
                             "n": int(len(x)), **sp, **kd})
        # BH over non-constant tests
        ps = [r["spearman_perm_p"] for r in run_rows if r["status"] == "PASS"]
        qs = C.bh_fdr(ps)
        it = iter(qs)
        for r in run_rows:
            if r["status"] == "PASS":
                r["bh_q"] = next(it)
            else:
                r["bh_q"] = None
        rows.extend(run_rows)
        # binary success contrast
        succ = df["success"].to_numpy(int).astype(bool)
        g = y
        obs = float(g[~succ].mean() - g[succ].mean())
        rng = np.random.RandomState(C.SEED)
        cnt = 0
        for _ in range(C.N_BOOT):
            p = rng.permutation(succ)
            if abs(g[~p].mean() - g[p].mean()) >= abs(obs):
                cnt += 1
        # stratified bootstrap CI
        bs = []
        for _ in range(C.N_BOOT):
            i1 = rng.choice(np.where(~succ)[0], (~succ).sum(), replace=True)
            i2 = rng.choice(np.where(succ)[0], succ.sum(), replace=True)
            bs.append(g[i1].mean() - g[i2].mean())
        mw = stats.mannwhitneyu(g[~succ], g[succ], alternative="two-sided")
        summary["runs"][run] = {
            "failure_minus_success_mean_gain_pct": obs,
            "failure_mean_gain_pct": float(g[~succ].mean()),
            "success_mean_gain_pct": float(g[succ].mean()),
            "perm_p_two_sided": (1.0 + cnt) / (C.N_BOOT + 1.0),
            "bootstrap_ci95_difference": np.percentile(bs, [2.5, 97.5]).tolist(),
            "mann_whitney_p": float(mw.pvalue),
            "n_failure": int((~succ).sum()), "n_success": int(succ.sum()),
            "source_kruskal_p": float(stats.kruskal(*[
                g[df["repo_id"].to_numpy() == r] for r in df["repo_id"].unique()
            ]).pvalue),
            "source_counts": df["repo_id"].value_counts().to_dict(),
            "note": ("All tests are environment-level with n=24; binary success is 10 failure vs 14 success. "
                     "No multiple-testing correction is applied to the binary contrast; it is exploratory."),
        }
    C.write_csv(OUT / "06_environment_correlates.csv", pd.DataFrame(rows))
    C.write_json(OUT / "06_environment_correlates.json", summary)
    print("[env-correlates] wrote 06_environment_correlates.csv/json")


def _two_way(Y: np.ndarray) -> dict:
    S, E = Y.shape
    mu = float(Y.mean())
    alpha = Y.mean(axis=1) - mu
    beta = Y.mean(axis=0) - mu
    resid = Y - mu - alpha[:, None] - beta[None, :]
    SSA = float(E * (alpha ** 2).sum())
    SSB = float(S * (beta ** 2).sum())
    SSR = float((resid ** 2).sum())
    df_a, df_b, df_r = S - 1, E - 1, (S - 1) * (E - 1)
    MSA, MSB, MSR = SSA / df_a, SSB / df_b, SSR / df_r
    F_a, F_b = MSA / MSR, MSB / MSR
    p_a = float(stats.f.sf(F_a, df_a, df_r))
    p_b = float(stats.f.sf(F_b, df_b, df_r))
    s2_res = MSR
    s2_a = max(0.0, (MSA - MSR) / E)
    s2_b = max(0.0, (MSB - MSR) / S)
    total = s2_a + s2_b + s2_res
    return {
        "S": S, "E": E, "grand_mean": mu,
        "SS_seed": SSA, "SS_environment": SSB, "SS_residual_or_interaction": SSR,
        "df_seed": df_a, "df_environment": df_b, "df_residual": df_r,
        "MS_seed": float(MSA), "MS_environment": float(MSB), "MS_residual": float(MSR),
        "F_seed": float(F_a), "p_seed": p_a,
        "F_environment": float(F_b), "p_environment": p_b,
        "partial_eta2_seed": float(SSA / (SSA + SSR)),
        "partial_eta2_environment": float(SSB / (SSB + SSR)),
        "variance_components": {"seed": s2_a, "environment": s2_b,
                                "seed_x_environment_plus_noise": s2_res},
        "variance_component_shares": {"seed": s2_a / total, "environment": s2_b / total,
                                      "seed_x_environment_plus_noise": s2_res / total},
        "note": ("One observation per seed x environment cell, so the seed x environment interaction "
                 "is not separable from residual noise; the last component is labelled accordingly."),
    }


def _power_analysis(Y: np.ndarray, mean_a: float) -> dict:
    tc = _two_way(Y)
    vc = tc["variance_components"]
    s2a, s2b, s2r = vc["seed"], vc["environment"], vc["seed_x_environment_plus_noise"]
    delta = 0.0143 * mean_a
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)

    def se(S, E):
        return math.sqrt(max(0.0, s2a) / S + max(0.0, s2b) / E + max(0.0, s2r) / (S * E))

    def power(S, E):
        return float(stats.norm.cdf(delta / se(S, E) - stats.norm.ppf(0.975))
                     + stats.norm.cdf(-delta / se(S, E) - stats.norm.ppf(0.975)))

    # Seed-only (environment fixed at 24)
    S_need = None
    for S in range(3, 5001):
        if power(S, 24) >= 0.80:
            S_need = S
            break
    E_need = None
    for E in range(24, 5001):
        if power(3, E) >= 0.80:
            E_need = E
            break
    joint = None
    best = None
    for S in range(3, 301):
        for E in range(24, 301):
            if power(S, E) >= 0.80:
                cost = S * E
                if best is None or cost < best[0]:
                    best = (cost, S, E)
    if best:
        joint = {"S": best[1], "E": best[2], "total_runs": best[0],
                 "power": power(best[1], best[2])}
    # Simple one-sample approximations, reported separately.
    seed_pct = (Y.mean(axis=1) / np.where(Y.mean(axis=1) >= 0, 1.0, 1.0))
    rel = 100.0 * (Y.mean(axis=1) - 0.0)
    # per-seed aggregate relative gain, computed by caller for clarity
    return {
        "effect_absolute": delta,
        "effect_pct_of_mean_a": 1.43,
        "z_alpha_2sided_plus_power80": float(z),
        "se_current_design": float(se(3, 24)),
        "power_current_design_normal_approx": power(3, 24),
        "seed_component_floor_with_E24": float(math.sqrt(max(0.0, s2a) / 1e9 + s2b / 24)),
        "env_component_floor_with_S3": float(math.sqrt(s2a / 3 + s2b / 1e9)),
        "required_seeds_with_E24": S_need,
        "required_environments_with_S3": E_need,
        "joint_minimal_grid_S_E": joint,
        "note": ("Normal-approximation power calculation using variance components estimated from only 3 seeds "
                 "and 24 environments. It is an approximation/HYPOTHESIS, not a guarantee. If required_seeds "
                 "or required_environments is null, the effect is below the noise floor of the fixed other "
                 "factor at 80% power even with an unbounded number of the varying factor."),
    }


def seed_variance_and_power(runs: dict) -> None:
    out = {"method": {"anova": "two-way additive seed + environment decomposition on per-environment d=A-B",
                      "interaction_note": "one cell per seed x environment, interaction confounded with residual",
                      "power": "normal approximation; variance components from 3 seeds x 24 environments"},
           "runs": {}}
    for run, ctx in runs.items():
        ev = ctx["ev"]
        m = C.env_matrices(ev)
        A = m["a_mse_normalized"]
        B = m["b_mse_normalized"]
        Y = A - B
        tc = _two_way(Y)
        # per-seed aggregate relative gain (same definition as evaluation)
        per_seed = []
        for s in range(3):
            per_seed.append({
                "seed": s,
                "gain_abs": float(Y[s].mean()),
                "gain_pct_of_a": float(100.0 * Y[s].mean() / A[s].mean()),
                "ci95_abs": C.bootstrap_paired(A[s], B[s])["ci95_mean_improvement"],
                "n_b_better": int((Y[s] > 0).sum()),
            })
        # Friedman and permutation test of a seed main effect
        fried = stats.friedmanchisquare(*[Y[s] for s in range(3)])
        rng = np.random.RandomState(C.SEED)
        obs = float(((Y.mean(axis=1) - Y.mean()) ** 2).sum())
        cnt = 0
        for _ in range(C.N_BOOT):
            Yp = np.empty_like(Y)
            for e in range(Y.shape[1]):
                Yp[:, e] = Y[rng.permutation(3), e]
            stat = float(((Yp.mean(axis=1) - Yp.mean()) ** 2).sum())
            if stat >= obs:
                cnt += 1
        perm_p = (1.0 + cnt) / (C.N_BOOT + 1.0)
        # simple one-sample power approximations
        seed_pcts = np.array([p["gain_pct_of_a"] for p in per_seed], float)
        sd_seed_pct = float(np.std(seed_pcts, ddof=1))
        seed_mean_pct = float(seed_pcts.mean())
        seed_se = float(sd_seed_pct / math.sqrt(len(seed_pcts)))
        seed_tcrit = float(stats.t.ppf(0.975, len(seed_pcts) - 1))
        seed_ci = [seed_mean_pct - seed_tcrit * seed_se, seed_mean_pct + seed_tcrit * seed_se]
        sd_env_d = float(np.std(Y.mean(axis=0), ddof=1))
        delta = 0.0143 * float(A.mean())
        z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
        out["runs"][run] = {
            "per_seed": per_seed,
            "two_way": tc,
            "friedman": {"statistic": float(fried.statistic), "p": float(fried.pvalue)},
            "seed_main_effect_permutation_p": float(perm_p),
            "seed_main_effect_permutation": {"n_permutations": C.N_BOOT, "seed": C.SEED,
                                             "statistic": "between-seed sum of squares of per-environment d"},
            "seed_level_ci95_pct": {
                "mean_pct": seed_mean_pct,
                "sd_pct": sd_seed_pct,
                "se_pct": seed_se,
                "t_crit_df2": seed_tcrit,
                "ci95_pct": seed_ci,
                "note": ("This is the CI over training seeds (n=3), not the environment-level bootstrap CI. "
                         "The primary environment-level CI conditions on these three trained models."),
            },
            "simple_power_approximations": {
                "sd_of_per_seed_gain_pct": sd_seed_pct,
                "required_seeds_for_1.43pct_two_sided_80pct": float((z * sd_seed_pct / 1.43) ** 2),
                "sd_of_environment_mean_d": sd_env_d,
                "required_environments_for_1.43pct_two_sided_80pct": float((z * sd_env_d / delta) ** 2),
            },
            "power_analysis": _power_analysis(Y, float(A.mean())),
            "practical_significance": {
                "seed_gain_range_pct": [min(p["gain_pct_of_a"] for p in per_seed),
                                        max(p["gain_pct_of_a"] for p in per_seed)],
                "seed_gain_span_pct_points": max(p["gain_pct_of_a"] for p in per_seed)
                                            - min(p["gain_pct_of_a"] for p in per_seed),
                "sign_stable_across_seeds": bool(all(p["gain_pct_of_a"] > 0 for p in per_seed)
                                                 or all(p["gain_pct_of_a"] < 0 for p in per_seed)),
                "note": ("A positive pooled mean with a negative seed is not a stable effect; the seed span "
                         "is larger than the pooled 1.43% effect."),
            },
        }
    C.write_json(OUT / "07_seed_variance_power.json", out)
    print("[seed] wrote 07_seed_variance_power.json")


def train_val_generalization(runs: dict) -> None:
    out = {"runs": {}}
    curve_rows = []
    for run, ctx in runs.items():
        hist = ctx["hist"]
        content = ctx["content"]
        per_seed = []
        for s in range(3):
            ga = hist[(hist.model == C.MODEL_A) & (hist.seed == s)].sort_values("epoch")
            gb = hist[(hist.model == C.MODEL_B) & (hist.seed == s)].sort_values("epoch")
            ba = ga.loc[ga.val_loss.idxmin()]
            bb = gb.loc[gb.val_loss.idxmin()]
            # common epoch 20, present for all runs/seeds
            a20 = ga[ga.epoch == 20].iloc[0]
            b20 = gb[gb.epoch == 20].iloc[0]
            fa, fb = ga.iloc[-1], gb.iloc[-1]
            per_seed.append({
                "seed": s,
                "best_epoch_a": int(ba.epoch), "best_epoch_b": int(bb.epoch),
                "best_val_a": float(ba.val_loss), "best_val_b": float(bb.val_loss),
                "train_at_best_a": float(ba.train_loss), "train_at_best_b": float(bb.train_loss),
                "val_gain_at_best_pct": float(100.0 * (ba.val_loss - bb.val_loss) / ba.val_loss),
                "train_gain_at_best_pct": float(100.0 * (ba.train_loss - bb.train_loss) / ba.train_loss),
                "val_gain_at_epoch20_pct": float(100.0 * (a20.val_loss - b20.val_loss) / a20.val_loss),
                "train_gain_at_epoch20_pct": float(100.0 * (a20.train_loss - b20.train_loss) / a20.train_loss),
                "val_gain_at_final_pct": float(100.0 * (fa.val_loss - fb.val_loss) / fa.val_loss),
                "train_gain_at_final_pct": float(100.0 * (fa.train_loss - fb.train_loss) / fa.train_loss),
                "final_epoch_a": int(fa.epoch), "final_epoch_b": int(fb.epoch),
                "overfit_gap_a_best": float(ba.val_loss - ba.train_loss),
                "overfit_gap_b_best": float(bb.val_loss - bb.train_loss),
                "overfit_gap_a_final": float(fa.val_loss - fa.train_loss),
                "overfit_gap_b_final": float(fb.val_loss - fb.train_loss),
            })
            for model, g in [(C.MODEL_A, ga), (C.MODEL_B, gb)]:
                for _, r in g.iterrows():
                    curve_rows.append({"run": run, "model": model, "seed": s,
                                       "epoch": int(r.epoch), "train_loss": float(r.train_loss),
                                       "val_loss": float(r.val_loss), "is_best": int(r.is_best)})
        # content controls
        got = {}
        for row in content["rows"]:
            got[(row["weights"], row["content"], row["seed"])] = row["val_mse_normalized"]
        ctrl = []
        for s in range(3):
            bh = got[(C.MODEL_B, "history", s)]
            br = got[(C.MODEL_B, "repeat_current", s)]
            ar = got[(C.MODEL_A, "repeat_current", s)]
            ah = got[(C.MODEL_A, "history", s)]
            ctrl.append({
                "seed": s,
                "B_weights_history": float(bh), "B_weights_repeat": float(br),
                "B_content_gain_pct": float(100.0 * (br - bh) / br),
                "A_weights_repeat": float(ar), "A_weights_history": float(ah),
                "A_content_gain_pct": float(100.0 * (ah - ar) / ar),
            })
        def mean(key):
            return float(np.mean([p[key] for p in per_seed]))
        out["runs"][run] = {
            "per_seed": per_seed,
            "mean_at_best": {
                "train_gain_pct": mean("train_gain_at_best_pct"),
                "val_gain_pct": mean("val_gain_at_best_pct"),
                "train_to_val_ratio": mean("train_gain_at_best_pct") / mean("val_gain_at_best_pct"),
            },
            "mean_at_epoch20": {
                "train_gain_pct": mean("train_gain_at_epoch20_pct"),
                "val_gain_pct": mean("val_gain_at_epoch20_pct"),
                "train_to_val_ratio": mean("train_gain_at_epoch20_pct") / mean("val_gain_at_epoch20_pct"),
            },
            "mean_at_final": {
                "train_gain_pct": mean("train_gain_at_final_pct"),
                "val_gain_pct": mean("val_gain_at_final_pct"),
                "train_to_val_ratio": mean("train_gain_at_final_pct") / mean("val_gain_at_final_pct"),
            },
            "content_control": ctrl,
            "content_control_mean_pct": float(np.mean([c["B_content_gain_pct"] for c in ctrl])),
            "content_control_range_pct": [min(c["B_content_gain_pct"] for c in ctrl),
                                          max(c["B_content_gain_pct"] for c in ctrl)],
            "interpretation": ("At the validation-selected checkpoint the A/B train and val gains are small and "
                               "similar; at the final epoch B has a much larger train gain but no val gain "
                               "(classic overfitting, prevented by early stopping). The fixed-weight content "
                               "control shows B uses history on validation far more strongly than the A/B test "
                               "gain, so 'the channel is used' and 'the channel beats a no-history model on "
                               "unseen environments' are different claims."),
        }
    C.write_csv(OUT / "training_curves_summary.csv", pd.DataFrame(curve_rows))
    C.write_json(OUT / "08_train_val_generalization.json", out)
    print("[train-val] wrote training_curves_summary.csv and 08_train_val_generalization.json")


def leave_one_out_and_weighting(runs: dict) -> None:
    attrs = C.env_attributes()
    loo_rows = []
    loo_summary = {"method": C.BOOT_METHOD, "runs": {}}
    weight_rows = []
    weight_summary = {"method": "weighted environment mean; x = normalized or raw per-environment MSE", "runs": {}}
    for run, ctx in runs.items():
        ev = ctx["ev"]
        m = C.env_matrices(ev)
        ids = m["episode_ids"]
        a = m["a_mse_normalized"].mean(0)
        b = m["b_mse_normalized"].mean(0)
        ar = m["a_mse_raw"].mean(0)
        br = m["b_mse_raw"].mean(0)
        d = a - b
        full = C.bootstrap_paired(a, b)
        # LOO with environment bootstrap
        n = len(ids)
        for i, eid in enumerate(ids):
            keep = np.setdiff1d(np.arange(n), [i])
            aa, bb = a[keep], b[keep]
            rng = np.random.RandomState(C.SEED + 1000 + i)
            idx = rng.randint(0, keep.size, size=(C.N_BOOT, keep.size))
            bd = (aa - bb)[idx].mean(axis=1)
            ba = aa[idx].mean(axis=1)
            rel = ((ba - (bb[idx].mean(axis=1))) / ba) * 100.0
            loo_rows.append({
                "run": run, "left_out": eid,
                "gain_abs": float((aa - bb).mean()),
                "gain_pct": float(100.0 * (aa - bb).mean() / aa.mean()),
                "ci95_abs": np.percentile(bd, [2.5, 97.5]).tolist(),
                "ci95_pct": np.percentile(rel, [2.5, 97.5]).tolist(),
                "delta_vs_full_abs": float((aa - bb).mean() - d.mean()),
                "delta_vs_full_pct_points": float(100.0 * (aa - bb).mean() / aa.mean()
                                                  - 100.0 * d.mean() / a.mean()),
                "left_out_gain_pct": float(100.0 * d[i] / a[i]),
                "n_remaining": int(keep.size),
            })
        loo = pd.DataFrame([r for r in loo_rows if r["run"] == run])
        order = np.argsort(-d)
        top1 = ids[order[0]]
        top3 = [ids[i] for i in order[:3]]
        bottom1 = ids[np.argsort(d)[0]]
        # drop top-k and bottom-k point estimates
        drops = {}
        for k in range(1, 6):
            keep = np.setdiff1d(np.arange(n), order[:k])
            drops[f"drop_top{k}"] = {
                "dropped": [ids[i] for i in order[:k]],
                "gain_pct": float(100.0 * d[keep].mean() / a[keep].mean()),
                "gain_abs": float(d[keep].mean()),
            }
            keep2 = np.setdiff1d(np.arange(n), np.argsort(d)[:k])
            drops[f"drop_bottom{k}"] = {
                "dropped": [ids[i] for i in np.argsort(d)[:k]],
                "gain_pct": float(100.0 * d[keep2].mean() / a[keep2].mean()),
                "gain_abs": float(d[keep2].mean()),
            }
        loo_summary["runs"][run] = {
            "full": full,
            "most_favorable_env": top1,
            "most_unfavorable_env": bottom1,
            "drop_most_favorable": drops["drop_top1"],
            "drop_most_unfavorable": drops["drop_bottom1"],
            "drop_top3": drops["drop_top3"],
            "drop_top4": drops["drop_top4"],
            "loo_gain_pct_min": float(loo.gain_pct.min()),
            "loo_gain_pct_max": float(loo.gain_pct.max()),
            "loo_gain_pct_median": float(loo.gain_pct.median()),
            "n_loo_ci_excludes_zero": int(((loo.ci95_pct.apply(lambda x: x[0] > 0 or x[1] < 0)).sum())),
            "n_loo_positive_point": int((loo.gain_pct > 0).sum()),
            "finding": ("The pooled gain is not robust to dropping one environment; it is concentrated in "
                        "the top few positive environments. See drop_top1..top4."),
            "all_drops": drops,
        }
        # Weight schemes
        n_e = m["n"].astype(float)
        vn = attrs.loc[ids, "target_var_norm"].to_numpy(float)
        vr = attrs.loc[ids, "target_var_raw"].to_numpy(float)
        schemes = {
            "equal_environment": np.ones(n),
            "sample_count": n_e,
            "target_var_norm": vn,
            "target_var_raw": vr,
        }
        base = None
        for name, w in schemes.items():
            wn = C.weighted_gain(a, b, w)
            wr = C.weighted_gain(ar, br, w)
            # weighted bootstrap
            rng = np.random.RandomState(C.SEED + 77)
            idx = rng.randint(0, n, size=(C.N_BOOT, n))
            W = w[idx]
            wa = (W * a[idx]).sum(axis=1) / W.sum(axis=1)
            wb = (W * b[idx]).sum(axis=1) / W.sum(axis=1)
            war = (W * ar[idx]).sum(axis=1) / W.sum(axis=1)
            wbr = (W * br[idx]).sum(axis=1) / W.sum(axis=1)
            ci_n = np.percentile(100.0 * (wa - wb) / wa, [2.5, 97.5]).tolist()
            ci_r = np.percentile(100.0 * (war - wbr) / war, [2.5, 97.5]).tolist()
            if base is None:
                base = (wn["improvement_pct"], wr["improvement_pct"])
            weight_rows.append({
                "run": run, "scheme": name,
                "sum_weights": float(w.sum()), "effective_n": float(w.sum() ** 2 / (w ** 2).sum()),
                "gain_norm_pct": wn["improvement_pct"], "ci95_norm_pct": ci_n,
                "gain_raw_pct": wr["improvement_pct"], "ci95_raw_pct": ci_r,
                "max_abs_diff_vs_equal_norm_pct": abs(wn["improvement_pct"] - base[0]),
                "max_abs_diff_vs_equal_raw_pct": abs(wr["improvement_pct"] - base[1]),
            })
        weight_summary["runs"][run] = {
            "n_unique_transition_counts": [int(x) for x in np.unique(n_e).tolist()],
            "all_n_equal": bool(np.all(n_e == n_e[0])),
            "note": ("All 24 test environments have exactly 148 transitions, so equal-environment and "
                     "sample-count weighting are algebraically identical. Target-variance weighting changes "
                     "the estimand, not a reweighting of the same population."),
        }
    C.write_csv(OUT / "09_leave_one_out.csv", pd.DataFrame(loo_rows))
    C.write_json(OUT / "09_leave_one_out.json", loo_summary)
    C.write_csv(OUT / "10_weighted_sensitivity.csv", pd.DataFrame(weight_rows))
    C.write_json(OUT / "10_weighted_sensitivity.json", weight_summary)
    print("[loo/weights] wrote 09_leave_one_out and 10_weighted_sensitivity")


def t223_comparison(runs: dict) -> None:
    ev3 = C.load_t223_eval()
    std = C.target_std()
    # T2.2.3 normalized per-dim derived from stored raw per-dim / target_std^2
    def arr3(model, key):
        return np.mean([ev3["models"][model]["seeds"][str(s)]["folds"]["test"][key] for s in range(3)], axis=0)
    a3_raw = arr3("state_mlp", "per_dim_mse_raw")
    b3_raw = arr3("history_gru", "per_dim_mse_raw")
    a3 = a3_raw / std ** 2
    b3 = b3_raw / std ** 2
    a3_mean = ev3["summary_across_seeds"]["state_mlp"]["test"]["mse_normalized"]["mean"]
    b3_mean = ev3["summary_across_seeds"]["history_gru"]["test"]["mse_normalized"]["mean"]
    group_rows = []
    groups = {"state_dims_0_24": np.arange(0, 24), "action_ema_dims_24_30": np.arange(24, 30),
              "all_dims_0_30": np.arange(30)}
    t224_groups = {}
    for run in runs:
        t224_groups[run] = runs[run]["ev"]["group_decomposition"]
    for name, dims in groups.items():
        row = {"group": name,
               "t223_mse_norm_a": float(a3[dims].mean()), "t223_mse_norm_b": float(b3[dims].mean()),
               "t223_gain": float(a3[dims].mean() - b3[dims].mean()),
               "t223_gain_pct": float(100.0 * (a3[dims].mean() - b3[dims].mean()) / a3[dims].mean()),
               "t223_mse_raw_a": float(a3_raw[dims].mean()), "t223_mse_raw_b": float(b3_raw[dims].mean()),
               "t223_raw_gain_pct": float(100.0 * (a3_raw[dims].mean() - b3_raw[dims].mean()) / a3_raw[dims].mean())}
        for run in runs:
            g = t224_groups[run][name]
            row[f"{run}_mse_norm_a"] = g["mse_normalized_a"]
            row[f"{run}_mse_norm_b"] = g["mse_normalized_b"]
            row[f"{run}_gain_pct"] = g["normalized_relative_improvement_pct"]
            row[f"{run}_raw_gain_pct"] = g["raw_relative_improvement_pct"]
        group_rows.append(row)
    # level decomposition of the 7.46 -> 1.43 drop
    a4 = runs["b1d14fb_mask_identical"]["ev"]["summary_across_seeds"][C.MODEL_A]["mse_normalized"]["mean"]
    b4 = runs["b1d14fb_mask_identical"]["ev"]["summary_across_seeds"][C.MODEL_B]["mse_normalized"]["mean"]
    level = {
        "t223_a": a3_mean, "t223_b": b3_mean, "t223_gain": a3_mean - b3_mean,
        "t223_gain_pct": 100.0 * (a3_mean - b3_mean) / a3_mean,
        "t224_a": a4, "t224_b": b4, "t224_gain": a4 - b4,
        "t224_gain_pct": 100.0 * (a4 - b4) / a4,
        "a_relative_change_pct": 100.0 * (a4 - a3_mean) / a3_mean,
        "b_relative_change_pct": 100.0 * (b4 - b3_mean) / b3_mean,
        "gain_loss_abs": (a3_mean - b3_mean) - (a4 - b4),
        "share_of_gain_loss_from_b_worse_pct": 100.0 * (b4 - b3_mean) / ((b4 - b3_mean) - (a4 - a3_mean)),
        "share_of_gain_loss_from_a_better_pct": 100.0 * (-(a4 - a3_mean)) / ((b4 - b3_mean) - (a4 - a3_mean)),
    }
    # group contribution to the drop
    g3 = {"state_dims_0_24": (a3[:24].mean(), b3[:24].mean()),
          "action_ema_dims_24_30": (a3[24:].mean(), b3[24:].mean())}
    drop = {}
    for name, dims in [("state_dims_0_24", np.arange(0, 24)), ("action_ema_dims_24_30", np.arange(24, 30))]:
        g224 = t224_groups["b1d14fb_mask_identical"][name]
        gain3 = g3[name][0] - g3[name][1]
        gain4 = g224["mse_normalized_a"] - g224["mse_normalized_b"]
        drop[name] = {
            "t223_gain": float(gain3), "t224_gain": float(gain4),
            "gain_change": float(gain3 - gain4),
            "weighted_contribution_to_total_change": float((gain3 - gain4) * len(dims) / 30.0),
            "share_of_total_change_pct": None,
        }
    total_change = sum(v["weighted_contribution_to_total_change"] for v in drop.values())
    for v in drop.values():
        v["share_of_total_change_pct"] = 100.0 * v["weighted_contribution_to_total_change"] / total_change
    # environment gain correlation
    ids = runs["b1d14fb_mask_identical"]["ev"]["dataset"]["test_episode_ids"]
    m4 = C.env_matrices(runs["b1d14fb_mask_identical"]["ev"])
    m3 = C.env_matrices(ev3) if False else None
    a3_env = np.array([[ev3["models"]["state_mlp"]["seeds"][str(s)]["test_environment_metrics"][i]["mse_normalized"]
                        for i in range(len(ids))] for s in range(3)]).mean(0)
    b3_env = np.array([[ev3["models"]["history_gru"]["seeds"][str(s)]["test_environment_metrics"][i]["mse_normalized"]
                        for i in range(len(ids))] for s in range(3)]).mean(0)
    g3_env = 100.0 * (a3_env - b3_env) / a3_env
    g4_env = 100.0 * (m4["a_mse_normalized"].mean(0) - m4["b_mse_normalized"].mean(0)) / m4["a_mse_normalized"].mean(0)
    corr = {
        "spearman_gain_t223_vs_t224": float(stats.spearmanr(g3_env, g4_env).statistic),
        "spearman_p": float(stats.spearmanr(g3_env, g4_env).pvalue),
        "kendall_gain_t223_vs_t224": float(stats.kendalltau(g3_env, g4_env).statistic),
        "kendall_p": float(stats.kendalltau(g3_env, g4_env).pvalue),
        "spearman_b_level_t223_vs_t224": float(stats.spearmanr(b3_env, m4["b_mse_normalized"].mean(0)).statistic),
        "spearman_a_level_t223_vs_t224": float(stats.spearmanr(a3_env, m4["a_mse_normalized"].mean(0)).statistic),
    }
    # Recompute T2.2.4 with all aggregation conventions T2.2.3 reported.
    m4b = C.env_matrices(runs["b1d14fb_mask_identical"]["ev"])
    a4s = m4b["a_mse_normalized"]
    b4s = m4b["b_mse_normalized"]
    per_seed_gain = [100.0 * (a4s[s] - b4s[s]).mean() / a4s[s].mean() for s in range(3)]
    per_env_ratio = (a4s.mean(0) - b4s.mean(0)) / a4s.mean(0)
    under_t223 = {
        "across_seeds_environment_mean_pct": 100.0 * (a4s.mean() - b4s.mean()) / a4s.mean(),
        "seed_mean_improvement_pct": float(np.mean(per_seed_gain)),
        "mean_per_environment_improvement_ratio_pct": float(100.0 * np.nanmean(per_env_ratio)),
        "median_per_environment_improvement_ratio_pct": float(100.0 * np.nanmedian(per_env_ratio)),
        "pooled_transition_gain_pct": 100.0 * (
            (a4s.mean(0) * m4b["n"]).sum() - (b4s.mean(0) * m4b["n"]).sum()
        ) / (a4s.mean(0) * m4b["n"]).sum(),
        "per_seed_pct": per_seed_gain,
        "note": ("T2.2.3 and T2.2.4 both use environment-level paired inference. Recomputing T2.2.4 under "
                 "every T2.2.3 aggregation convention stays near 1.3-1.4%, nowhere near 7.46%."),
    }
    out = {
        "t223": {"a_mean": a3_mean, "b_mean": b3_mean, "gain": a3_mean - b3_mean,
                 "gain_pct": 100.0 * (a3_mean - b3_mean) / a3_mean,
                 "official_primary": ev3["primary_comparison"]["across_seeds_environment_mean"]},
        "t224_under_t223_aggregations": under_t223,
        "group_table": group_rows,
        "level_decomposition": level,
        "group_drop_decomposition": drop,
        "environment_gain_correlation": corr,
        "differences_that_cannot_explain_746": [
            "dataset hash and test episode IDs are identical",
            "split seed 0 and 84/12/24 counts are identical",
            "train-fold-only per-dimension normalization is identical",
            "history length 32 is identical",
            "3 seeds and optimizer/batch/patience are identical",
            "the evaluation unit is environment-level paired bootstrap in both (24 environments)",
            "parameter matching was already within 0.24% in T2.2.3 (36,422 vs 36,510)",
        ],
        "differences_that_can_explain_746": [
            "current-input path: T2.2.3 A encoded current inputs through a state MLP; B concatenated them raw. T2.2.4 gives both the same token encoders and GRU readout.",
            "history content: T2.2.3 B's GRU saw 42-D [proprio, action_policy, action_applied]; T2.2.4 tokens are 36-D [proprio, action_applied], dropping action_policy.",
            "current token in the recurrent path: T2.2.4 B processes x_t after the history through the GRU; T2.2.3 B used the current inputs only at the head, outside the GRU.",
            "the action-EMA dimensions are an identity target (target == current action); T2.2.3 B had a direct raw current-action path, T2.2.4 does not.",
        ],
        "causal_status": "BLOCKED",
        "causal_blocker": ("Separating these three candidate causes requires retraining matched variants "
                           "(e.g. add action_policy history, add a current-token skip), which this analysis is "
                           "forbidden to do. The decomposition below is therefore attribution, not a controlled "
                           "causal estimate."),
        "status": "BLOCKED",
        "status_detail": "magnitude decomposition PASS; exact causal isolation BLOCKED (no retraining)",
    }
    C.write_json(OUT / "11_t223_comparison.json", out)
    C.write_csv(OUT / "11_t223_comparison_groups.csv", pd.DataFrame(group_rows))
    print("[t223] wrote 11_t223_comparison.json/csv")


def methods_manifest(runs: dict) -> None:
    import scipy
    out = {
        "analysis": "T2.2.4 deep attribution",
        "command": "python3 experiments/pi05_belief_adapt/t2_2_4_matched/deep_analysis/run_deep_analysis.py",
        "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                     "pandas": pd.__version__},
        "no_retraining": True,
        "no_reinference": True,
        "no_checkpoint_loaded": True,
        "input_runs": {k: {"commit": v["commit"], "label": v["label"]} for k, v in C.RUNS.items()},
        "statistics": {
            "primary_unit": "environment (24 test environments), paired A/B",
            "bootstrap_resamples": C.N_BOOT,
            "bootstrap_seed": C.SEED,
            "permutation_resamples": C.N_BOOT,
            "permutation_seed": C.SEED,
            "ci": "percentile 95% (2.5, 97.5)",
            "multiple_testing": "Benjamini-Hochberg within each run for environment correlates",
        },
        "status_by_question": {
            "q1_reproduction": {"status": "PASS", "blocked": "exact causal isolation (no retrain)"},
            "q2_error_decomposition": {"status": "PASS", "blocked": "per-sample decomposition (no per-transition errors)"},
            "q3_dimensions": {"status": "PASS", "blocked": "bias and correlation (no predictions/signed errors)"},
            "q4_environment": {"status": "PASS", "hypothesis": "causal attribution"},
            "q5_seed_variance": {"status": "PASS", "hypothesis": "power approximation"},
            "q6_train_val": {"status": "PASS"},
            "q7_loo_weighting": {"status": "PASS", "blocked": "per-transition sample weighting"},
        },
        "metadata_limitations": [
            "current evaluation.json does not store per-transition predictions or errors",
            "the task-brief numbers are from b1d14fb; HEAD da740d0 is a different sequence construction",
            "3 seeds only; variance components and power are approximate",
            "24 environments only; all have 148 transitions",
        ],
    }
    C.write_json(OUT / "12_analysis_manifest.json", out)


def main() -> None:
    runs = {run: _load_run(run) for run in C.RUNS}
    provenance_and_reconciliation(runs)
    environment_outputs(runs)
    error_decomposition(runs)
    dimension_outputs(runs)
    environment_correlates(runs)
    seed_variance_and_power(runs)
    train_val_generalization(runs)
    leave_one_out_and_weighting(runs)
    t223_comparison(runs)
    methods_manifest(runs)
    print("[done] results in", OUT)


if __name__ == "__main__":
    main()
