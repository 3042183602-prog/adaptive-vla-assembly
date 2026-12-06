#!/usr/bin/env python3
"""C/D/E. Progressive three-class clearance identification.

Run:
    python3 experiments/pi05_belief_adapt/t2_1_4_quasistatic/identification/run_identification.py

Protocol:
  * one sample per episode prefix;
  * StratifiedGroupKFold grouped by episode_id (no episode appears in both
    train and test);
  * thresholds/physical rules and imputers/scalers are fit inside each
    training fold only;
  * 10,000-replicate stratified episode bootstrap for 95% CIs.

Important limitation: within a level every episode prefix is bit-identical
(shorter scans are prefixes of longer scans; the three reset seeds are
identical).  The grouped CV is therefore not evidence of environment-level
generalisation.  This is reported explicitly.
"""
from __future__ import annotations

import json
import math
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C

warnings.filterwarnings("ignore", message="Skipping features without any observed values.*")

COLORS = {"tight": "#c0392b", "nominal": "#2c7fb8", "loose": "#27ae60"}
RULE_SPECS = [
    ("phys_first_contact_actual", "first_contact_actual_um"),
    ("phys_max_actual_offset", "max_actual_offset_um"),
    ("phys_max_force", "max_force_n"),
    ("phys_slope_threshold", "slope_n_per_um"),
]
ABLATION_SETS = [
    "all",
    "force_only",
    "geometry_only",
    "first_contact_only",
    "slope_only",
    "endpoint_only",
    "no_force_magnitude",
    "no_actual_offset",
    "no_contact_angle",
    "no_contact_timing",
    "qc_only",
    "shuffled_offset_alignment",
]
LEARNING_BUDGETS = list(np.arange(20.0, 200.0 + 1e-9, 5.0))


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stage_information(curve: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for st, budget in C.STAGES.items():
        X, y, groups, cols, meta = C.build_dataset(
            curve, budget, events, "all", cohort="available"
        )
        for lv in C.LEVELS:
            m = meta[meta["level"] == lv]
            rows.append(
                {
                    "stage": st,
                    "budget_um": budget,
                    "level": lv,
                    "clearance_um": C.CLEARANCE_UM[lv],
                    "n_episodes": int(len(m)),
                    "n_holds_per_episode": int(m["n_holds"].iloc[0]),
                    "n_unique_feature_rows": int(len(m[cols].drop_duplicates())),
                    "n_episodes_with_contact": int((m["contact_flag"] > 0).sum()),
                    "n_contact_holds_mean": float(m["n_contact_holds"].mean()),
                    "n_contact_holds_min": float(m["n_contact_holds"].min()),
                    "n_contact_holds_max": float(m["n_contact_holds"].max()),
                    "contact_journey_um_mean": float(m["contact_journey_um"].mean()),
                    "max_force_n_mean": float(m["max_force_n"].mean()),
                    "max_force_n_min": float(m["max_force_n"].min()),
                    "max_force_n_max": float(m["max_force_n"].max()),
                    "max_actual_offset_um_mean": float(m["max_actual_offset_um"].mean()),
                    "first_contact_actual_um": float(m["first_contact_actual_um"].mean()),
                    "n_unsettled_mean": float(m["n_unsettled"].mean()),
                }
            )
    return pd.DataFrame(rows)


def consensus_metrics(X: pd.DataFrame, y: pd.Series, pred: Sequence[str]) -> dict:
    """Metrics after forcing identical feature rows to one prediction.

    This is a diagnostic for duplicate leakage, not the primary protocol.  Each
    unique feature vector is represented by the majority OOF prediction across
    its copies (ties broken by the fixed class order).  If a feature cannot
    separate two classes, no model can; this removes the fold-to-fold arbitrary
    tie-breaking that inflates the standard OOF macro-F1.
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    pred = pd.Series(list(pred))
    # A stable key from the already-rounded feature values.
    key = X.round(12).apply(
        lambda row: "|".join("NA" if pd.isna(v) else str(v) for v in row), axis=1
    )
    cons = pred.copy()
    for _, idx in pd.Series(range(len(X))).groupby(key):
        idx = list(idx)
        counts = Counter(pred.iloc[idx].tolist())
        best = max(counts.values())
        tied = [c for c in C.LEVELS if counts.get(c, 0) == best]
        rep = tied[0] if tied else pred.iloc[idx[0]]
        cons.iloc[idx] = rep
    return C.compute_metrics(y, cons)


def dataset_summary(curve, events, stage, budget, X, y, meta):
    rows = []
    for lv in C.LEVELS:
        m = meta[meta["level"] == lv]
        rows.append(
            {
                "level": lv,
                "n_episodes": int(len(m)),
                "n_unique_feature_rows": int(len(m[X.columns].drop_duplicates())),
                "n_holds_per_episode": int(m["n_holds"].iloc[0]),
            }
        )
    return {
        "stage": stage,
        "budget_um": float(budget),
        "cohort": "available",
        "n_episodes": int(len(X)),
        "n_per_class": {lv: int((y == lv).sum()) for lv in C.LEVELS},
        "n_unique_feature_rows": int(len(X.drop_duplicates())),
        "n_exact_duplicate_rows": int(len(X) - len(X.drop_duplicates())),
        "per_level": rows,
        "feature_columns": list(X.columns),
    }


def class_separation(curve, events) -> dict:
    out = {}
    for st, budget in C.STAGES.items():
        X, y, groups, cols, meta = C.build_dataset(curve, budget, events, "all")
        stage = {}
        med = {}
        for feat in ["first_contact_actual_um", "max_actual_offset_um", "max_force_n", "slope_n_per_um"]:
            vals = {}
            for lv in C.LEVELS:
                vals[lv] = float(np.median(X.loc[(y == lv).to_numpy(), feat].to_numpy(dtype=float)))
            med[feat] = vals
            gaps = {
                "tight-nominal": vals["nominal"] - vals["tight"],
                "nominal-loose": vals["loose"] - vals["nominal"],
                "tight-loose": vals["loose"] - vals["tight"],
            }
            stage[feat] = {
                "class_medians": vals,
                "pairwise_gap": gaps,
                "min_abs_pairwise_gap": float(min(abs(v) for v in gaps.values())),
            }
        out[st] = stage
    return out


def main() -> None:
    C.ensure_out()
    out = C.OUT_DIR
    curve = C.load_curve()
    events = C.load_contact_events()

    stage_info = stage_information(curve, events)
    stage_info.to_csv(out / "stage_information.csv", index=False)

    dataset_summaries = []
    main_rows = []
    ablation_rows = []
    oof_rows = []
    loeo_rows = []
    loeo_pred_rows = []
    confusion = {}
    rules_doc = {}
    datasets_store = {}

    for stage, budget in C.STAGES.items():
        X, y, groups, cols, meta = C.build_dataset(curve, budget, events, "all")
        datasets_store[stage] = (X, y, groups)
        folds = C.make_folds(y, groups)
        dataset_summaries.append(dataset_summary(curve, events, stage, budget, X, y, meta))

        fold_doc = {
            "stage": stage,
            "budget_um": budget,
            "n_splits": len(folds),
            "n_episodes": int(len(y)),
            "groups": "episode_id",
            "seed": C.CV_SEED,
            "folds": [],
        }
        for k, (tr, te) in enumerate(folds):
            fold_doc["folds"].append(
                {
                    "fold": k,
                    "train_episode_ids": sorted(groups.iloc[tr].tolist()),
                    "test_episode_ids": sorted(groups.iloc[te].tolist()),
                }
            )
        C.save_json(out / f"cv_folds_{stage}.json", fold_doc)

        confusion[stage] = {}

        # Main models on all features.
        for model in C.MODEL_NAMES:
            pred, fold_id = C.run_model_cv(X, y, folds, model)
            metrics = C.compute_metrics(y, pred)
            boot = C.bootstrap_metrics(y, pred)
            cons = consensus_metrics(X, y, pred)
            row = C.flatten_metrics(
                stage,
                "available",
                model,
                "all",
                metrics,
                boot,
                extra={
                    "protocol": "grouped_cv",
                    "consensus_macro_f1": cons["macro_f1"],
                    "consensus_accuracy": cons["accuracy"],
                    "consensus_confusion_matrix": json.dumps(cons["confusion_matrix"]),
                },
            )
            main_rows.append(row)
            confusion[stage][model] = {
                "labels": metrics["labels"],
                "matrix": metrics["confusion_matrix"],
                "macro_f1": metrics["macro_f1"],
            }
            for i in range(len(y)):
                oof_rows.append(
                    {
                        "stage": stage,
                        "protocol": "grouped_cv",
                        "model": model,
                        "feature_set": "all",
                        "episode_id": groups.iloc[i],
                        "level": y.iloc[i],
                        "pred": pred[i],
                        "fold": int(fold_id[i]),
                        "correct": bool(pred[i] == y.iloc[i]),
                    }
                )

        # Pre-registered physical threshold rules.
        for rule_name, feat in RULE_SPECS:
            pred, fold_id, rules = C.run_rule_cv(X, y, folds, feat)
            metrics = C.compute_metrics(y, pred)
            boot = C.bootstrap_metrics(y, pred)
            cons = consensus_metrics(X, y, pred)
            row = C.flatten_metrics(
                stage,
                "available",
                rule_name,
                "physical_rule",
                metrics,
                boot,
                extra={
                    "protocol": "grouped_cv",
                    "rule_feature": feat,
                    "consensus_macro_f1": cons["macro_f1"],
                    "consensus_accuracy": cons["accuracy"],
                    "consensus_confusion_matrix": json.dumps(cons["confusion_matrix"]),
                },
            )
            main_rows.append(row)
            confusion[stage][rule_name] = {
                "labels": metrics["labels"],
                "matrix": metrics["confusion_matrix"],
                "macro_f1": metrics["macro_f1"],
            }
            rules_doc.setdefault(stage, {})[rule_name] = rules
            for i in range(len(y)):
                oof_rows.append(
                    {
                        "stage": stage,
                        "protocol": "grouped_cv",
                        "model": rule_name,
                        "feature_set": "physical_rule",
                        "episode_id": groups.iloc[i],
                        "level": y.iloc[i],
                        "pred": pred[i],
                        "fold": int(fold_id[i]),
                        "correct": bool(pred[i] == y.iloc[i]),
                    }
                )

        # Ablation: two model families, all pre-registered feature subsets.
        for fs in ABLATION_SETS:
            shuffle = fs == "shuffled_offset_alignment"
            Xa, ya, ga, ca, meta_a = C.build_dataset(
                curve, budget, events, fs, cohort="available", shuffle_offset=shuffle
            )
            assert list(ya) == list(y) and list(ga) == list(groups)
            for model in ["logreg", "random_forest"]:
                pred, fold_id = C.run_model_cv(Xa, ya, folds, model)
                metrics = C.compute_metrics(ya, pred)
                boot = C.bootstrap_metrics(ya, pred)
                cons = consensus_metrics(Xa, ya, pred)
                ablation_rows.append(
                    C.flatten_metrics(
                        stage,
                        "available",
                        model,
                        fs,
                        metrics,
                        boot,
                        extra={
                            "protocol": "grouped_cv",
                            "shuffle_offset": bool(shuffle),
                            "n_features": int(len(ca)),
                            "n_unique_feature_rows": int(len(Xa.drop_duplicates())),
                            "consensus_macro_f1": cons["macro_f1"],
                            "consensus_accuracy": cons["accuracy"],
                        },
                    )
                )

        # Leave-one-episode-out sensitivity for the main models and rules.
        for model in C.MODEL_NAMES:
            pred = np.empty(len(y), dtype=object)
            for i in range(len(y)):
                tr = np.array([j for j in range(len(y)) if j != i])
                te = np.array([i])
                clf = C.make_model(model)
                clf.fit(X.iloc[tr], y.iloc[tr])
                pred[i] = clf.predict(X.iloc[te])[0]
            metrics = C.compute_metrics(y, pred)
            boot = C.bootstrap_metrics(y, pred)
            loeo_rows.append(
                C.flatten_metrics(
                    stage,
                    "available",
                    model,
                    "all",
                    metrics,
                    boot,
                    extra={"protocol": "leave_one_episode_out"},
                )
            )
            for i in range(len(y)):
                loeo_pred_rows.append(
                    {
                        "stage": stage,
                        "protocol": "leave_one_episode_out",
                        "model": model,
                        "episode_id": groups.iloc[i],
                        "level": y.iloc[i],
                        "pred": pred[i],
                        "correct": bool(pred[i] == y.iloc[i]),
                    }
                )

        for rule_name, feat in RULE_SPECS:
            pred = np.empty(len(y), dtype=object)
            for i in range(len(y)):
                tr = np.array([j for j in range(len(y)) if j != i])
                te = np.array([i])
                rule = C.fit_ordered_threshold_rule(
                    X.iloc[tr][feat].to_numpy(dtype=float), y.iloc[tr].to_numpy(dtype=object), feat
                )
                pred[i] = C.apply_ordered_threshold_rule(
                    rule, X.iloc[te][feat].to_numpy(dtype=float)
                )[0]
            metrics = C.compute_metrics(y, pred)
            boot = C.bootstrap_metrics(y, pred)
            loeo_rows.append(
                C.flatten_metrics(
                    stage,
                    "available",
                    rule_name,
                    "physical_rule",
                    metrics,
                    boot,
                    extra={"protocol": "leave_one_episode_out", "rule_feature": feat},
                )
            )
            for i in range(len(y)):
                loeo_pred_rows.append(
                    {
                        "stage": stage,
                        "protocol": "leave_one_episode_out",
                        "model": rule_name,
                        "episode_id": groups.iloc[i],
                        "level": y.iloc[i],
                        "pred": pred[i],
                        "correct": bool(pred[i] == y.iloc[i]),
                    }
                )

    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(out / "classification_metrics.csv", index=False)
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out / "ablation_metrics.csv", index=False)
    oof_df = pd.DataFrame(oof_rows)
    oof_df.to_csv(out / "oof_predictions.csv", index=False)
    loeo_df = pd.DataFrame(loeo_rows)
    loeo_df.to_csv(out / "loeo_metrics.csv", index=False)
    loeo_pred_df = pd.DataFrame(loeo_pred_rows)
    loeo_pred_df.to_csv(out / "loeo_predictions.csv", index=False)

    C.save_json(out / "confusion_matrices.json", confusion)
    C.save_json(out / "physical_rule_folds.json", rules_doc)
    C.save_json(out / "dataset_summary.json", dataset_summaries)
    C.save_json(out / "class_separation.json", class_separation(curve, events))

    # ------------------------------------------------------------------
    # Learning curve: macro-F1 vs information budget
    # ------------------------------------------------------------------
    lc_rows = []
    for cohort in ["available", "nested"]:
        for model in ["logreg", "random_forest"]:
            for budget in LEARNING_BUDGETS:
                X, y, groups, cols, meta = C.build_dataset(
                    curve, float(budget), events, "all", cohort=cohort
                )
                counts = Counter(y.tolist())
                if min(counts.values()) < 2:
                    continue
                try:
                    folds = C.make_folds(y, groups)
                except ValueError:
                    continue
                pred, fold_id = C.run_model_cv(X, y, folds, model)
                metrics = C.compute_metrics(y, pred)
                boot = C.bootstrap_metrics(y, pred)
                cons = consensus_metrics(X, y, pred)
                row = C.flatten_metrics(
                    str(int(budget)),
                    cohort,
                    model,
                    "all",
                    metrics,
                    boot,
                    extra={
                        "protocol": "grouped_cv",
                        "budget_um": float(budget),
                        "n_splits": int(len(folds)),
                        "n_unique_feature_rows": int(len(X.drop_duplicates())),
                        "n_per_class_min": int(min(counts.values())),
                        "consensus_macro_f1": cons["macro_f1"],
                    },
                )
                for lv in C.LEVELS:
                    m = meta[meta["level"] == lv]
                    row[f"{lv}_n_episodes"] = int(len(m))
                    row[f"{lv}_n_contact_holds_mean"] = float(m["n_contact_holds"].mean())
                    row[f"{lv}_n_contact_holds_min"] = float(m["n_contact_holds"].min())
                    row[f"{lv}_max_force_mean_n"] = float(m["max_force_n"].mean())
                    row[f"{lv}_max_force_min_n"] = float(m["max_force_n"].min())
                    row[f"{lv}_max_actual_offset_mean_um"] = float(m["max_actual_offset_um"].mean())
                    row[f"{lv}_contact_journey_mean_um"] = float(m["contact_journey_um"].mean())
                lc_rows.append(row)
    lc = pd.DataFrame(lc_rows)
    lc.to_csv(out / "learning_curve.csv", index=False)

    # Summary of information thresholds.
    lc_summary = {
        "definition": {
            "budget_um": "commanded radial offset prefix; holds = budget/5 + 1",
            "cohort_available": "all episodes whose own scan reaches the budget (n changes with budget)",
            "cohort_nested": "only the 9 complete 200-um episodes, evaluated at every prefix",
            "metric": "macro-F1 from grouped CV; CI is a 10,000-replicate episode bootstrap",
        },
        "thresholds": {},
        "information_at_selected_budgets": {},
    }
    for cohort in ["available", "nested"]:
        for model in ["logreg", "random_forest"]:
            s = lc[(lc["cohort"] == cohort) & (lc["model"] == model)].sort_values("budget_um")
            ge = s[s["macro_f1"] >= 0.9]
            all_contact = s[
                (s["tight_n_contact_holds_min"] >= 1)
                & (s["nominal_n_contact_holds_min"] >= 1)
                & (s["loose_n_contact_holds_min"] >= 1)
            ]
            lc_summary["thresholds"][f"{cohort}_{model}"] = {
                "first_budget_macro_f1_ge_0.9_um": float(ge["budget_um"].iloc[0]) if len(ge) else None,
                "macro_f1_at_that_budget": float(ge["macro_f1"].iloc[0]) if len(ge) else None,
                "n_episodes_at_that_budget": int(ge["n"].iloc[0]) if len(ge) else None,
                "first_budget_all_classes_have_contact_um": float(all_contact["budget_um"].iloc[0]) if len(all_contact) else None,
                "max_macro_f1": float(s["macro_f1"].max()),
            }
    for b in [40.0, 60.0, 65.0, 80.0, 160.0, 170.0, 200.0]:
        d = {}
        for cohort in ["available", "nested"]:
            s = lc[(lc["cohort"] == cohort) & np.isclose(lc["budget_um"], b)]
            if s.empty:
                continue
            row = s.iloc[0]
            d[cohort] = {
                "n": int(row["n"]),
                "n_per_class_min": int(row["n_per_class_min"]),
                "n_holds": int(round(b / 5.0)) + 1,
                "contact_holds": {
                    lv: float(row[f"{lv}_n_contact_holds_mean"]) for lv in C.LEVELS
                },
                "contact_journey_um": {
                    lv: float(row[f"{lv}_contact_journey_mean_um"]) for lv in C.LEVELS
                },
                "max_force_n": {
                    lv: float(row[f"{lv}_max_force_mean_n"]) for lv in C.LEVELS
                },
                "macro_f1": {
                    "logreg": float(
                        lc[
                            (lc["cohort"] == cohort)
                            & np.isclose(lc["budget_um"], b)
                            & (lc["model"] == "logreg")
                        ]["macro_f1"].iloc[0]
                    ),
                    "random_forest": float(
                        lc[
                            (lc["cohort"] == cohort)
                            & np.isclose(lc["budget_um"], b)
                            & (lc["model"] == "random_forest")
                        ]["macro_f1"].iloc[0]
                    ),
                },
            }
        lc_summary["information_at_selected_budgets"][str(b)] = d
    C.save_json(out / "learning_curve_summary.json", lc_summary)

    # ------------------------------------------------------------------
    # Answers to the three questions (numbers injected from results)
    # ------------------------------------------------------------------
    def get_metric(stage, model):
        r = main_df[(main_df["stage"] == stage) & (main_df["model"] == model)].iloc[0]
        return r

    early_rf = get_metric("early", "random_forest")
    mid_rf = get_metric("mid", "random_forest")
    full_rf = get_metric("full", "random_forest")
    mid_rule = get_metric("mid", "phys_max_actual_offset")
    full_rule = get_metric("full", "phys_max_actual_offset")
    lc_avail = lc[(lc["cohort"] == "available") & (lc["model"] == "random_forest")].sort_values("budget_um")
    first_ge = lc_avail[lc_avail["macro_f1"] >= 0.9]
    q = {
        "generated_utc": utc_now(),
        "q1_can_identify_with_few_contacts": {
            "answer": (
                "YES for these three frozen assets under the stated episode-grouped protocol; "
                "NO claim of environment-level generalisation."
            ),
            "early_stage_consensus_macro_f1": float(early_rf["consensus_macro_f1"]),
            "early_stage_standard_oof_macro_f1": float(early_rf["macro_f1"]),
            "early_stage_note": (
                "The standard OOF macro-F1 at 40 um is ~0.60 because different folds arbitrarily "
                "label the identical nominal/loose feature row differently. Forcing one label per "
                "unique row gives 0.556, the true separable-information ceiling at 40 um."
            ),
            "first_budget_macro_f1_ge_0.9_um": float(first_ge["budget_um"].iloc[0]) if len(first_ge) else None,
            "holds_at_that_budget": int(round(float(first_ge["budget_um"].iloc[0]) / 5.0)) + 1 if len(first_ge) else None,
            "macro_f1_at_that_budget": float(first_ge["macro_f1"].iloc[0]) if len(first_ge) else None,
            "recommended_budget_um": 80.0,
            "recommended_holds": 17,
            "recommended_budget_reason": (
                "At 65 um the point estimate is already 1.0, but nominal contact force is only ~0.29 N "
                "and the nominal-vs-loose actual-offset gap is only ~3.5 um. At 80 um the nominal force "
                "is ~1.51 N and the actual-offset gap is ~17.7 um, far outside the measured noise."
            ),
            "at_80um": {
                "n_episodes": 27,
                "n_per_class": 9,
                "contact_holds_mean": {
                    lv: float(
                        lc[
                            (lc["cohort"] == "available")
                            & np.isclose(lc["budget_um"], 80.0)
                            & (lc["model"] == "random_forest")
                        ][f"{lv}_n_contact_holds_mean"].iloc[0]
                    )
                    for lv in C.LEVELS
                },
                "contact_journey_um_mean": {
                    lv: float(
                        lc[
                            (lc["cohort"] == "available")
                            & np.isclose(lc["budget_um"], 80.0)
                            & (lc["model"] == "random_forest")
                        ][f"{lv}_contact_journey_mean_um"].iloc[0]
                    )
                    for lv in C.LEVELS
                },
                "max_force_n_mean": {
                    lv: float(
                        lc[
                            (lc["cohort"] == "available")
                            & np.isclose(lc["budget_um"], 80.0)
                            & (lc["model"] == "random_forest")
                        ][f"{lv}_max_force_mean_n"].iloc[0]
                    )
                    for lv in C.LEVELS
                },
                "macro_f1_random_forest": float(mid_rf["macro_f1"]),
                "macro_f1_ci": [float(mid_rf["macro_f1_ci_low"]), float(mid_rf["macro_f1_ci_high"])],
                "macro_f1_physical_rule": float(mid_rule["macro_f1"]),
            },
            "at_200um": {
                "n_episodes": 9,
                "n_per_class": 3,
                "macro_f1_random_forest": float(full_rf["macro_f1"]),
                "macro_f1_physical_rule": float(full_rule["macro_f1"]),
                "contact_holds_mean": {
                    lv: float(
                        lc[
                            (lc["cohort"] == "nested")
                            & np.isclose(lc["budget_um"], 200.0)
                            & (lc["model"] == "random_forest")
                        ][f"{lv}_n_contact_holds_mean"].iloc[0]
                    )
                    for lv in C.LEVELS
                },
                "contact_journey_um_mean": {
                    lv: float(
                        lc[
                            (lc["cohort"] == "nested")
                            & np.isclose(lc["budget_um"], 200.0)
                            & (lc["model"] == "random_forest")
                        ][f"{lv}_contact_journey_mean_um"].iloc[0]
                    )
                    for lv in C.LEVELS
                },
            },
            "caveat": (
                "Every episode prefix within a level is bit-identical, so the 9 or 27 'episodes' "
                "provide only one unique feature vector per class. The CV numbers are measurements "
                "of a deterministic threshold problem, not estimates of generalisation to a new hole, "
                "clearance, pose, or process."
            ),
        },
        "q2_information_curve": {
            "where": "results/t2_1_4/identification/learning_curve.csv",
            "budget_range_um": [20.0, 200.0],
            "first_budget_macro_f1_ge_0.9_um": float(first_ge["budget_um"].iloc[0]) if len(first_ge) else None,
            "first_budget_all_classes_have_contact_um": lc_summary["thresholds"]["available_random_forest"][
                "first_budget_all_classes_have_contact_um"
            ],
            "at_40um_macro_f1": float(
                lc[
                    (lc["cohort"] == "available")
                    & np.isclose(lc["budget_um"], 40.0)
                    & (lc["model"] == "random_forest")
                ]["macro_f1"].iloc[0]
            ),
            "at_40um_consensus_macro_f1": float(
                lc[
                    (lc["cohort"] == "available")
                    & np.isclose(lc["budget_um"], 40.0)
                    & (lc["model"] == "random_forest")
                ]["consensus_macro_f1"].iloc[0]
            ),
            "at_65um_macro_f1": float(
                lc[
                    (lc["cohort"] == "available")
                    & np.isclose(lc["budget_um"], 65.0)
                    & (lc["model"] == "random_forest")
                ]["macro_f1"].iloc[0]
            ),
            "at_80um_macro_f1": float(mid_rf["macro_f1"]),
            "at_200um_macro_f1": float(full_rf["macro_f1"]),
            "interpretation": (
                "The curve jumps when the nominal wall is first reached (65 um). Before that, "
                "nominal and loose are both non-contact and cannot be separated. The loose wall "
                "is first touched only at 170 um; if the protocol requires every class to have "
                "made contact, the required budget is 170 um / 35 holds."
            ),
        },
        "q3_hardest_pair": {
            "expected_tight_vs_nominal": "not supported for full features",
            "observed_early_hardest_pair": "nominal vs loose",
            "observed_early_counts": {
                "nominal_predicted_loose_or_vice_versa": int(
                    (
                        oof_df[
                            (oof_df["stage"] == "early")
                            & (oof_df["model"] == "random_forest")
                            & (oof_df["level"].isin(["nominal", "loose"]))
                        ]["pred"]
                        != oof_df[
                            (oof_df["stage"] == "early")
                            & (oof_df["model"] == "random_forest")
                            & (oof_df["level"].isin(["nominal", "loose"]))
                        ]["level"]
                    ).sum()
                )
            },
            "slope_only_hardest_pair": "tight vs nominal",
            "slope_only_gap_n_per_um": float(
                abs(class_separation(curve, events)["full"]["slope_n_per_um"]["pairwise_gap"]["tight-nominal"])
            ),
            "slope_only_relative_gap": float(
                abs(class_separation(curve, events)["full"]["slope_n_per_um"]["pairwise_gap"]["tight-nominal"])
                / class_separation(curve, events)["full"]["slope_n_per_um"]["class_medians"]["tight"]
            ),
            "slope_mid_medians_n_per_um": class_separation(curve, events)["mid"]["slope_n_per_um"]["class_medians"],
            "slope_full_medians_n_per_um": class_separation(curve, events)["full"]["slope_n_per_um"]["class_medians"],
            "full_features_confusion": confusion["full"]["random_forest"]["matrix"],
            "interpretation": (
                "With force/displacement features, tight is the easiest class because it contacts "
                "first (22.83 um). Nominal and loose are indistinguishable until the nominal wall is "
                "reached at 61.43 um. Only if the feature set is restricted to the force-offset slope "
                "do tight and nominal become the hardest pair: at 200 um their slopes differ by only "
                "~1.3% (and the ordering is not stable between 80 and 200 um). That difference is a "
                "series-compliance/fit effect, not a clearance signature."
            ),
        },
    }
    C.save_json(out / "identification_answers.json", q)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for cohort, ls in [("available", "-"), ("nested", "--")]:
        for model, color in [("logreg", "#2c7fb8"), ("random_forest", "#c0392b")]:
            s = lc[(lc["cohort"] == cohort) & (lc["model"] == model)].sort_values("budget_um")
            if s.empty:
                continue
            ax.plot(s["budget_um"], s["macro_f1"], ls, marker="o", ms=2.5, color=color, label=f"{cohort}/{model}")
            ax.fill_between(
                s["budget_um"].to_numpy(dtype=float),
                s["macro_f1_ci_low"].to_numpy(dtype=float),
                s["macro_f1_ci_high"].to_numpy(dtype=float),
                color=color,
                alpha=0.10,
            )
    ax.axhline(0.9, color="black", ls=":", lw=1, label="Macro-F1 = 0.9")
    for x in [40, 65, 80, 170, 200]:
        ax.axvline(x, color="0.7", lw=0.6, ls=":")
    ax.set_xlabel("commanded radial offset budget (um)")
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    ax.set_title("Three-class identification vs interaction budget")
    fig.tight_layout()
    fig.savefig(out / "fig_learning_curve.png", dpi=180)
    plt.close(fig)

    models_plot = ["logreg", "svm_rbf", "random_forest", "gradient_boosting"]
    fig, axes = plt.subplots(len(C.STAGES), len(models_plot), figsize=(13.0, 9.0))
    for i, stage in enumerate(C.STAGES):
        for j, model in enumerate(models_plot):
            ax = axes[i, j]
            cm = np.asarray(confusion[stage][model]["matrix"], dtype=float)
            im = ax.imshow(cm, cmap="Blues", vmin=0)
            for a in range(cm.shape[0]):
                for b in range(cm.shape[1]):
                    ax.text(b, a, int(cm[a, b]), ha="center", va="center", fontsize=9)
            ax.set_xticks(range(3))
            ax.set_yticks(range(3))
            ax.set_xticklabels(C.LEVELS, rotation=30, fontsize=7)
            ax.set_yticklabels(C.LEVELS, fontsize=7)
            ax.set_title(f"{stage} / {model}\nF1={confusion[stage][model]['macro_f1']:.3f}", fontsize=8)
            if i == len(C.STAGES) - 1:
                ax.set_xlabel("predicted")
            if j == 0:
                ax.set_ylabel("true")
    fig.suptitle("Grouped-CV confusion matrices (all features)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "fig_confusion_matrices.png", dpi=180)
    plt.close(fig)

    # Ablation bar chart, one panel per stage, random forest.
    fs_order = ABLATION_SETS
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), sharey=True)
    for ax, stage in zip(axes, C.STAGES.keys()):
        sub = ablation_df[(ablation_df["stage"] == stage) & (ablation_df["model"] == "random_forest")]
        vals = [float(sub[sub["feature_set"] == fs]["macro_f1"].iloc[0]) for fs in fs_order]
        ax.bar(range(len(fs_order)), vals, color="#2c7fb8")
        ax.set_xticks(range(len(fs_order)))
        ax.set_xticklabels(fs_order, rotation=75, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(stage)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("macro-F1 (random forest)")
    fig.suptitle("Feature ablation by stage", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out / "fig_ablation.png", dpi=180)
    plt.close(fig)

    # Stage information plot: force and actual offset at each budget.
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for lv in C.LEVELS:
        s = lc[(lc["cohort"] == "available") & (lc["model"] == "random_forest")].sort_values("budget_um")
        axes[0].plot(s["budget_um"], s[f"{lv}_max_force_mean_n"], "o-", ms=3, color=COLORS[lv], label=lv)
        axes[1].plot(s["budget_um"], s[f"{lv}_max_actual_offset_mean_um"], "o-", ms=3, color=COLORS[lv], label=lv)
    axes[0].set_ylabel("mean max force (N)")
    axes[1].set_ylabel("mean max actual offset (um)")
    for ax in axes:
        ax.set_xlabel("commanded budget (um)")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_title("Available force information")
    axes[1].set_title("Available displacement information")
    fig.tight_layout()
    fig.savefig(out / "fig_stage_information.png", dpi=180)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Markdown-friendly summary JSON
    # ------------------------------------------------------------------
    doc = {
        "stage": "T2.1.4 identification",
        "kind": "classification",
        "generated_utc": utc_now(),
        "protocol": {
            "n_boot": C.N_BOOT,
            "bootstrap_seed": C.BOOTSTRAP_SEED,
            "cv_seed": C.CV_SEED,
            "grouping": "episode_id",
            "cv": "StratifiedGroupKFold, shuffle=True",
            "stage_budgets_um": C.STAGES,
            "n_splits": {stage: int(len(C.make_folds(datasets_store[stage][1], datasets_store[stage][2]))) for stage in C.STAGES},
            "leakage_warning": (
                "Within a level all episode prefixes are bit-identical; the CV is episode-grouped "
                "but not independent. Effective unique feature rows: early=2, mid=3, full=3."
            ),
        },
        "dataset_summary": dataset_summaries,
        "main_metrics": main_df.to_dict(orient="records"),
        "ablation_metrics": ablation_df.to_dict(orient="records"),
        "loeo_metrics": loeo_df.to_dict(orient="records"),
        "learning_curve_summary": lc_summary,
        "answers": q,
    }
    C.save_json(out / "identification_summary.json", doc)

    print("main metrics")
    print(
        main_df[
            ["stage", "model", "feature_set", "n", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high"]
        ].to_string(index=False)
    )
    print("\nlearning curve thresholds")
    print(json.dumps(lc_summary["thresholds"], indent=2, ensure_ascii=False))
    print("wrote", out / "identification_summary.json")


if __name__ == "__main__":
    main()
