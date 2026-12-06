#!/usr/bin/env python3
"""Verify the key claims and internal consistency of the T2.2.4 deep analysis.

Run after run_deep_analysis.py.  Writes results/t2_2_4/deep/13_verification.json
and exits non-zero on a failed check.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_common as C

OUT = C.OUT
checks = []


def check(name, ok, detail):
    checks.append({"check": name, "status": "PASS" if bool(ok) else "FAIL", "detail": detail})


def main() -> int:
    prov = json.loads((OUT / "01_reconciliation.json").read_text())
    table = {r["run"]: r for r in prov["reconciliation_table"]}
    old = table["b1d14fb_mask_identical"]
    head = table["head_da740d0_left_padded"]
    brief = prov["brief_cited"]

    check("brief_normalized_gain_matches_b1d14fb",
          abs(old["normalized_gain_pct"] - 1.4289955985864409) < 1e-9,
          old["normalized_gain_pct"])
    check("brief_raw_gain_matches_b1d14fb",
          abs(old["raw_gain_pct"] - (-12.244661611174)) < 1e-9,
          old["raw_gain_pct"])
    check("brief_masks_identical_true_for_b1d14fb",
          old["masks_identical"] is True, old["masks_identical"])
    check("head_is_a_different_run",
          abs(head["normalized_gain_pct"] - 1.6595483382282203) < 1e-9
          and abs(head["raw_gain_pct"] - 3.960832173863966) < 1e-9
          and head["masks_identical"] is False,
          {"normalized_gain_pct": head["normalized_gain_pct"],
           "raw_gain_pct": head["raw_gain_pct"], "masks_identical": head["masks_identical"]})

    boot = json.loads((OUT / "03_paired_bootstrap.json").read_text())
    for run in C.RUNS:
        x = boot["runs"][run]["crosscheck_vs_stored"]
        check(f"bootstrap_crosscheck_{run}", x["pass"], x)

    dec = json.loads((OUT / "04_error_decomposition.json").read_text())
    for run in C.RUNS:
        v = dec["runs"][run]
        check(f"raw_identity_{run}",
              max(v["raw_identity_max_abs_error_a"], v["raw_identity_max_abs_error_b"]) < 1e-15,
              max(v["raw_identity_max_abs_error_a"], v["raw_identity_max_abs_error_b"]))
        check(f"no_per_dim_sign_reversal_{run}", v["per_dim_direction_reversal_count"] == 0,
              v["per_dim_direction_reversal_count"])
    v = dec["runs"]["b1d14fb_mask_identical"]
    check("old_top_negative_dims_are_27_6_25_24_15",
          [x["dim"] for x in v["top_negative_raw_contributors"][:5]] == [27, 6, 25, 24, 15],
          [x["dim"] for x in v["top_negative_raw_contributors"][:5]])
    check("old_top3_negative_share_gt_75pct", v["top3_negative_raw_share_pct"] > 75.0,
          v["top3_negative_raw_share_pct"])

    dim = json.loads((OUT / "05_dimension_metrics.json").read_text())
    old_top = [x["dim"] for x in dim["runs"]["b1d14fb_mask_identical"]["top6_gain_dims"]]
    old_bottom = [x["dim"] for x in dim["runs"]["b1d14fb_mask_identical"]["bottom6_gain_dims"]]
    check("old_top_dims_include_17_and_5", 17 in old_top and 5 in old_top, old_top)
    check("old_bottom_dims_include_15_and_6", 15 in old_bottom and 6 in old_bottom, old_bottom)

    env = pd.read_csv(OUT / "environment_metrics.csv")
    check("all_environments_have_148_transitions", bool((env.n_transitions == 148).all()),
          sorted(env.n_transitions.unique().tolist()))
    check("offset_is_constant_3mm", bool((env.offset_mm == 3.0).all()),
          sorted(env.offset_mm.unique().tolist()))

    seed = json.loads((OUT / "07_seed_variance_power.json").read_text())
    check("old_seed_main_effect_detected",
          seed["runs"]["b1d14fb_mask_identical"]["two_way"]["p_seed"] < 0.05,
          seed["runs"]["b1d14fb_mask_identical"]["two_way"]["p_seed"])
    check("head_seed_main_effect_not_detected",
          seed["runs"]["head_da740d0_left_padded"]["two_way"]["p_seed"] >= 0.05,
          seed["runs"]["head_da740d0_left_padded"]["two_way"]["p_seed"])
    for run in C.RUNS:
        ci = seed["runs"][run]["seed_level_ci95_pct"]["ci95_pct"]
        check(f"seed_level_ci_includes_zero_{run}", ci[0] < 0 < ci[1], ci)

    tv = json.loads((OUT / "08_train_val_generalization.json").read_text())
    ratio = tv["runs"]["b1d14fb_mask_identical"]["mean_at_best"]["train_to_val_ratio"]
    check("old_best_checkpoint_train_val_ratio_near_one", 0.8 < ratio < 1.2, ratio)

    loo = json.loads((OUT / "09_leave_one_out.json").read_text())
    lv = loo["runs"]["b1d14fb_mask_identical"]
    check("old_drop_top3_removes_gain", abs(lv["drop_top3"]["gain_pct"]) < 0.2,
          lv["drop_top3"]["gain_pct"])
    check("old_all_loo_cis_include_zero", lv["n_loo_ci_excludes_zero"] == 0,
          lv["n_loo_ci_excludes_zero"])

    w = pd.read_csv(OUT / "10_weighted_sensitivity.csv")
    for run in C.RUNS:
        sub = w[w.run == run].set_index("scheme")
        check(f"sample_weight_equals_equal_{run}",
              abs(sub.loc["sample_count", "gain_norm_pct"] - sub.loc["equal_environment", "gain_norm_pct"]) < 1e-9,
              sub.loc["sample_count", "gain_norm_pct"] - sub.loc["equal_environment", "gain_norm_pct"])

    t = json.loads((OUT / "11_t223_comparison.json").read_text())
    check("t223_gain_is_7_46",
          abs(t["t223"]["gain_pct"] - 7.46066694115039) < 1e-9, t["t223"]["gain_pct"])
    drop = t["group_drop_decomposition"]
    total = drop["state_dims_0_24"]["weighted_contribution_to_total_change"] + \
        drop["action_ema_dims_24_30"]["weighted_contribution_to_total_change"]
    check("t223_group_drop_sums_to_total_gain_loss",
          abs(total - t["level_decomposition"]["gain_loss_abs"]) < 1e-12, total)
    check("t223_b_worse_is_majority_of_drop",
          t["level_decomposition"]["share_of_gain_loss_from_b_worse_pct"] > 70.0,
          t["level_decomposition"]["share_of_gain_loss_from_b_worse_pct"])

    ev = json.loads((C.T224 / "evaluation.json").read_text())
    per_sample_keys = []
    for model in (C.MODEL_A, C.MODEL_B):
        for s in range(3):
            per_sample_keys += [k for k in ev["models"][model]["seeds"][str(s)]["test_metrics"]
                                if "sample" in k.lower()]
    check("no_per_sample_predictions_in_artifacts", len(per_sample_keys) == 0, per_sample_keys)

    overall = all(c["status"] == "PASS" for c in checks)
    out = {
        "analysis": "T2.2.4 deep analysis verification",
        "overall": "PASS" if overall else "FAIL",
        "n_checks": len(checks),
        "n_pass": sum(c["status"] == "PASS" for c in checks),
        "n_fail": sum(c["status"] == "FAIL" for c in checks),
        "checks": checks,
    }
    C.write_json(OUT / "13_verification.json", out)
    print(json.dumps({k: out[k] for k in ("overall", "n_checks", "n_pass", "n_fail")}, indent=1))
    for c in checks:
        print(f"  {c['status']:4s}  {c['check']}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
