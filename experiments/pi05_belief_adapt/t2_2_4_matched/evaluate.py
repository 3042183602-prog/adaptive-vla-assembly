#!/usr/bin/env python3
"""T2.2.4 - one-shot held-out test evaluation for the strictly matched pair.

All inference is CPU-only.  Test is read only here, after checkpoint selection,
and each model/seed is evaluated exactly once.  Primary inference is
environment-level paired (n=24), with at least 10,000 bootstrap resamples.

Outputs:
  evaluation.json
  per_environment_metrics.csv
  per_environment_paired.csv
  per_dimension_metrics.csv
  per_environment_dimension_metrics.csv
  negative_gain_environments.csv
  paired_bootstrap.json
  binned_history_gain.csv
  training_curves.png
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

from t2_2_4_common import (ACTION_DIM, MODEL_A, MODEL_B, MODEL_LABELS, MODEL_NAMES,
                           PROPRIO_DIM, TARGET_DIM, compute_metrics, count_params,
                           describe_model, environment_dimension_metrics,
                           environment_metrics, fold_from_npz, jsonable_metrics,
                           make_model, paired_bootstrap, pearson, predict, set_seed,
                           spearman, stats_from_npz)

T22 = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain")
OUTDIR = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_4_matched")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(T22, "dataset.npz"))
    p.add_argument("--dataset-manifest", default=os.path.join(OUTDIR, "dataset_manifest.json"))
    p.add_argument("--config", default=os.path.join(OUTDIR, "training_config.yaml"))
    p.add_argument("--history-csv", default=os.path.join(OUTDIR, "training_history.csv"))
    p.add_argument("--out-dir", default=OUTDIR)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--device", default="cpu")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=20260702)
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_config(path: str) -> dict:
    try:
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    except Exception:
        with open(path) as f:
            return json.load(f)


def mean_std(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "std_ddof1": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
        "values": [float(v) for v in a.tolist()],
    }


def comparison_record(primary_arrays: dict, seeds: list[int], episode_ids: list[str],
                      n_boot: int, bootstrap_seed: int, boot_indices: np.ndarray,
                      metric_name: str = "mse_normalized") -> dict:
    per_seed = {}
    for s in seeds:
        per_seed[str(s)] = paired_bootstrap(
            primary_arrays[MODEL_A][s], primary_arrays[MODEL_B][s], episode_ids,
            n_boot=n_boot, seed=bootstrap_seed, boot_indices=boot_indices,
        )
    a_mean = np.mean([primary_arrays[MODEL_A][s] for s in seeds], axis=0)
    b_mean = np.mean([primary_arrays[MODEL_B][s] for s in seeds], axis=0)
    across = paired_bootstrap(
        a_mean, b_mean, episode_ids, n_boot=n_boot, seed=bootstrap_seed,
        boot_indices=boot_indices,
    )
    seed_means = [per_seed[str(s)]["mean_improvement_a_minus_b"] for s in seeds]
    seed_pcts = [per_seed[str(s)]["mean_improvement_pct_of_a"] for s in seeds]
    return {
        "metric": metric_name,
        "model_a": MODEL_A,
        "model_b": MODEL_B,
        "model_a_label": MODEL_LABELS[MODEL_A],
        "model_b_label": MODEL_LABELS[MODEL_B],
        "improvement_definition": "MSE_A - MSE_B; positive means history B has lower error",
        "per_seed": per_seed,
        "across_seeds_environment_mean": across,
        "seed_mean_improvement": mean_std(seed_means),
        "seed_mean_improvement_pct_of_a": mean_std(seed_pcts),
        "per_seed_n_environments_b_better": {
            str(s): per_seed[str(s)]["n_environments_b_better"] for s in seeds
        },
        "per_seed_mean_improvement": {str(s): per_seed[str(s)]["mean_improvement_a_minus_b"]
                                      for s in seeds},
        "per_seed_mean_improvement_pct_of_a": {
            str(s): per_seed[str(s)]["mean_improvement_pct_of_a"] for s in seeds
        },
        "per_seed_ci95_mean_improvement": {
            str(s): per_seed[str(s)]["ci95_mean_improvement"] for s in seeds
        },
    }


def quantile_edges(x: np.ndarray, qs=(0.0, 0.25, 0.5, 0.75, 1.0)) -> np.ndarray:
    edges = np.quantile(np.asarray(x, dtype=np.float64), qs)
    edges = np.unique(edges)
    return edges


def bin_labels(n: int, prefix: str) -> list[str]:
    return ["%s_%d" % (prefix, i + 1) for i in range(n)]


def binned_gain(pred_by_model: dict, target: np.ndarray, stats: dict, fold: dict,
                analysis: str, edges: np.ndarray, seeds: list[int]) -> list[dict]:
    """Descriptive pooled-transition gain in fixed data-derived bins.

    The bin edges are computed once from the 3,552 test transitions and are never
    varied by seed or model.  These are descriptive splits, not causal claims.
    """
    if edges.size < 2:
        return []
    cut = edges[1:-1]
    if analysis == "delta_magnitude":
        prop_norm = fold["decision"][:, 0:PROPRIO_DIM].detach().cpu().numpy().astype(np.float64)
        prop_raw = prop_norm * stats["proprio_std"] + stats["proprio_mean"]
        tgt_raw = target.astype(np.float64) * stats["target_std"] + stats["target_mean"]
        delta = tgt_raw - prop_raw
        values = np.linalg.norm(delta, axis=1)
    elif analysis == "episode_phase":
        ti = fold["transition_index"].detach().cpu().numpy().astype(np.int64)
        epi = fold["episode_index"].detach().cpu().numpy().astype(np.int64)
        values = np.empty(ti.size, dtype=np.float64)
        for e in np.unique(epi):
            sel = epi == e
            n_tr = int(ti[sel].max()) + 1
            values[sel] = ti[sel] / float(max(n_tr - 1, 1))
    else:
        raise ValueError(analysis)
    idx = np.digitize(values, cut, right=False)
    rows = []
    n_bins = int(edges.size - 1)
    labels = bin_labels(n_bins, analysis)
    for seed in list(seeds) + ["across_seeds"]:
        if seed == "across_seeds":
            pa = np.mean([pred_by_model[MODEL_A][s] for s in seeds], axis=0)
            pb = np.mean([pred_by_model[MODEL_B][s] for s in seeds], axis=0)
        else:
            pa = pred_by_model[MODEL_A][seed]
            pb = pred_by_model[MODEL_B][seed]
        for b in range(n_bins):
            sel = idx == b
            if not bool(sel.any()):
                continue
            mse_a = float(np.mean((pa[sel] - target[sel]) ** 2))
            mse_b = float(np.mean((pb[sel] - target[sel]) ** 2))
            rows.append({
                "analysis": analysis,
                "seed": seed,
                "bin": labels[b],
                "bin_index": b,
                "edge_low": float(edges[b]),
                "edge_high": float(edges[b + 1]),
                "n_transitions": int(sel.sum()),
                "mse_a": mse_a,
                "mse_b": mse_b,
                "improvement_a_minus_b": mse_a - mse_b,
                "relative_improvement_pct": (100.0 * (mse_a - mse_b) / mse_a) if mse_a > 0 else None,
                "mean_bin_variable": float(values[sel].mean()),
            })
    return rows


def main() -> None:
    args = parse_args()
    if args.device != "cpu":
        raise SystemExit("T2.2.4 is CPU-only; --device must be cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(int(args.threads))
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    man = json.load(open(args.dataset_manifest))
    data_sha = sha256_file(args.data)
    assert data_sha == man["source_dataset_npz_sha256"], "dataset.npz does not match dataset_manifest.json"
    unit_test_path = os.path.join(args.out_dir, "sequence_unit_test.json")
    if not os.path.exists(unit_test_path):
        raise SystemExit("missing sequence_unit_test.json; run test_sequence_construction.py first")
    unit_test = json.load(open(unit_test_path))
    assert unit_test["all_passed"] is True, "sequence-construction unit test did not pass"
    cfg = read_config(args.config)
    z = np.load(args.data)
    stats_t = stats_from_npz(z)
    stats = {
        "target_mean": stats_t["target_mean"].numpy().astype(np.float64),
        "target_std": stats_t["target_std"].numpy().astype(np.float64),
        "proprio_mean": stats_t["proprio_mean"].numpy().astype(np.float64),
        "proprio_std": stats_t["proprio_std"].numpy().astype(np.float64),
    }
    test_fold = fold_from_npz(z, "test")
    test_episode_ids = list(man["folds"]["test"]["episode_ids"])
    assert len(test_episode_ids) == 24
    assert int(test_fold["decision"].size(0)) == 3552
    assert int(test_fold["episode_index"].max().item()) == 23
    print("[data] %s sha256=%s" % (args.data, data_sha))
    print("[data] test=%d transitions; test environments=%d" %
          (test_fold["decision"].size(0), len(test_episode_ids)))
    print("[data] test environments: %s" % ", ".join(test_episode_ids))

    if len(args.seeds) < 2:
        print("[warn] fewer than 2 seeds requested; across-seed std will be 0", file=sys.stderr)

    rng = np.random.RandomState(int(args.bootstrap_seed))
    boot_indices = rng.randint(0, len(test_episode_ids),
                               size=(int(args.n_boot), len(test_episode_ids)))
    print("[bootstrap] %d resamples over %d paired environments, seed=%d" %
          (args.n_boot, len(test_episode_ids), args.bootstrap_seed))

    models_report = {}
    per_env = {name: {} for name in MODEL_NAMES}
    per_env_dim = {name: {} for name in MODEL_NAMES}
    env_mse = {name: {} for name in MODEL_NAMES}
    env_mse_raw = {name: {} for name in MODEL_NAMES}
    test_pred = {name: {} for name in MODEL_NAMES}
    test_metrics = {name: {} for name in MODEL_NAMES}
    checkpoint_hashes = {}
    for name in MODEL_NAMES:
        seed_reports = {}
        for seed in args.seeds:
            ckpt = os.path.join(args.out_dir, "checkpoints", "%s_seed%d.pt" % (name, seed))
            if not os.path.exists(ckpt):
                raise FileNotFoundError("missing checkpoint: " + ckpt)
            checkpoint_hashes["%s_seed%d" % (name, seed)] = sha256_file(ckpt)
            set_seed(seed)
            model = make_model(name)
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)
            model.eval()
            n_params = count_params(model)
            expected = int(cfg["models"][name]["n_params"])
            assert n_params == expected, (name, seed, n_params, expected)
            pred = predict(model, test_fold, batch_size=512, device=args.device)
            met = compute_metrics(pred, test_fold["target"], test_fold["valid"],
                                  stats_t["target_mean"], stats_t["target_std"])
            test_pred[name][seed] = pred.numpy().astype(np.float64)
            test_metrics[name][seed] = met
            env_rows = environment_metrics(
                pred, test_fold["target"], test_fold["valid"], test_fold["episode_index"],
                test_episode_ids, stats_t["target_mean"], stats_t["target_std"],
            )
            env_dim_rows = environment_dimension_metrics(
                pred, test_fold["target"], test_fold["valid"], test_fold["episode_index"],
                test_episode_ids, stats_t["target_mean"], stats_t["target_std"],
            )
            per_env[name][seed] = env_rows
            per_env_dim[name][seed] = env_dim_rows
            env_mse[name][seed] = np.asarray([r["mse_normalized"] for r in env_rows],
                                             dtype=np.float64)
            env_mse_raw[name][seed] = np.asarray([r["mse_raw"] for r in env_rows],
                                                 dtype=np.float64)
            seed_reports[str(seed)] = {
                "checkpoint": ckpt,
                "checkpoint_sha256": checkpoint_hashes["%s_seed%d" % (name, seed)],
                "n_params": n_params,
                "best_epoch": int(cfg["models"][name]["best_epoch_by_seed"][str(seed)]),
                "best_val_loss": float(cfg["models"][name]["best_val_loss_by_seed"][str(seed)]),
                "test_metrics": jsonable_metrics(met),
                "test_environment_metrics": env_rows,
            }
            print("[eval] %-12s seed=%d test n=%5d mse_norm=%.8f rmse_norm=%.8f rmse_raw=%.8f r2=%.8f" %
                  (name, seed, met["n_transitions"], met["mse_normalized"],
                   met["rmse_normalized"], met["rmse_raw"], met["r2_raw_overall"]), flush=True)
            del model
        models_report[name] = {
            "label": MODEL_LABELS[name],
            "architecture": describe_model(name),
            "n_params": int(cfg["models"][name]["n_params"]),
            "seeds": seed_reports,
        }

    # Across-seed aggregate test metrics.
    summary = {}
    for name in MODEL_NAMES:
        keys = ("mse_normalized", "rmse_normalized", "mse_raw", "rmse_raw",
                "mae_raw", "r2_raw_overall")
        summary[name] = {
            k: mean_std([test_metrics[name][s][k] for s in args.seeds]) for k in keys
        }

    primary = comparison_record(env_mse, args.seeds, test_episode_ids,
                                args.n_boot, args.bootstrap_seed, boot_indices,
                                metric_name="mse_normalized")
    primary_raw = comparison_record(env_mse_raw, args.seeds, test_episode_ids,
                                    args.n_boot, args.bootstrap_seed, boot_indices,
                                    metric_name="mse_raw")
    across = primary["across_seeds_environment_mean"]
    ci_low, ci_high = across["ci95_mean_improvement"]
    verdict = {
        "criterion": ("History B adds value under strict matching iff the environment-level paired "
                      "mean MSE improvement (A - B) is positive and its 95% bootstrap CI excludes zero."),
        "mean_improvement_a_minus_b": across["mean_improvement_a_minus_b"],
        "mean_improvement_pct_of_a": across["mean_improvement_pct_of_a"],
        "ci95_mean_improvement": [ci_low, ci_high],
        "n_environments_b_better": across["n_environments_b_better"],
        "n_environments_a_better": across["n_environments_a_better"],
        "n_environments": across["n_environments"],
        "history_adds_significant_value": bool(
            across["mean_improvement_a_minus_b"] > 0 and ci_low > 0
        ),
        "raw_mse_secondary": {
            "mean_improvement_a_minus_b": primary_raw["across_seeds_environment_mean"]["mean_improvement_a_minus_b"],
            "mean_improvement_pct_of_a": primary_raw["across_seeds_environment_mean"]["mean_improvement_pct_of_a"],
            "ci95_mean_improvement": primary_raw["across_seeds_environment_mean"]["ci95_mean_improvement"],
            "n_environments_b_better": primary_raw["across_seeds_environment_mean"]["n_environments_b_better"],
            "ci_excludes_zero": bool(
                primary_raw["across_seeds_environment_mean"]["ci95_mean_improvement"][0] > 0.0
                or primary_raw["across_seeds_environment_mean"]["ci95_mean_improvement"][1] < 0.0
            ),
            "direction": ("B_better" if primary_raw["across_seeds_environment_mean"]["mean_improvement_a_minus_b"] > 0 else "B_worse"),
            "agrees_in_sign_with_normalised": bool(
                (primary_raw["across_seeds_environment_mean"]["mean_improvement_a_minus_b"] > 0)
                == (across["mean_improvement_a_minus_b"] > 0)
            ),
            "note": ("Raw MSE mixes 30 physical dimensions with different units and is dominated by "
                     "the high-variance dimensions; it is reported because the task requires it, not "
                     "because it is the primary scale."),
        },
        "compared_to_t2_2_3_7_46pct": {
            "t2_2_3_reference_pct": 7.46,
            "t2_2_4_pct": across["mean_improvement_pct_of_a"],
            "difference_pct_points": across["mean_improvement_pct_of_a"] - 7.46,
            "larger_than_t2_2_3": bool(across["mean_improvement_pct_of_a"] > 7.46),
        },
    }

    # Per-dimension aggregate test metrics.
    per_dim_summary = {}
    for name in MODEL_NAMES:
        ms = [test_metrics[name][s] for s in args.seeds]
        per_dim_summary[name] = {
            "mse_normalized": mean_std([np.mean(m["per_dim_mse_normalized"]) for m in ms]),
            "mse_raw": mean_std([np.mean(m["per_dim_mse_raw"]) for m in ms]),
            "per_dim_mse_normalized_mean_over_seeds": [
                float(np.mean([m["per_dim_mse_normalized"][d] for m in ms]))
                for d in range(TARGET_DIM)
            ],
            "per_dim_mse_raw_mean_over_seeds": [
                float(np.mean([m["per_dim_mse_raw"][d] for m in ms]))
                for d in range(TARGET_DIM)
            ],
            "per_dim_mae_raw_mean_over_seeds": [
                float(np.mean([m["per_dim_mae_raw"][d] for m in ms]))
                for d in range(TARGET_DIM)
            ],
            "per_dim_r2_raw_mean_over_seeds": [
                float(np.mean([m["per_dim_r2_raw"][d] for m in ms]))
                for d in range(TARGET_DIM)
            ],
        }
    dim_relative_gain = {}
    for d in range(TARGET_DIM):
        a = per_dim_summary[MODEL_A]["per_dim_mse_raw_mean_over_seeds"][d]
        b = per_dim_summary[MODEL_B]["per_dim_mse_raw_mean_over_seeds"][d]
        an = per_dim_summary[MODEL_A]["per_dim_mse_normalized_mean_over_seeds"][d]
        bn = per_dim_summary[MODEL_B]["per_dim_mse_normalized_mean_over_seeds"][d]
        dim_relative_gain[str(d)] = {
            "mse_raw_a": a, "mse_raw_b": b,
            "mse_normalized_a": an, "mse_normalized_b": bn,
            "improvement_a_minus_b": a - b,
            "relative_improvement_pct": 100.0 * (a - b) / a if a > 0 else None,
            "normalized_relative_improvement_pct": 100.0 * (an - bn) / an if an > 0 else None,
            "is_state_dim": bool(d < 24),
            "is_action_ema_dim": bool(d >= 24),
        }
    group_decomposition = {}
    for label, dims in (("state_dims_0_24", list(range(24))),
                        ("action_ema_dims_24_30", list(range(24, 30))),
                        ("all_dims_0_30", list(range(30)))):
        ga_n = float(np.mean([per_dim_summary[MODEL_A]["per_dim_mse_normalized_mean_over_seeds"][d]
                              for d in dims]))
        gb_n = float(np.mean([per_dim_summary[MODEL_B]["per_dim_mse_normalized_mean_over_seeds"][d]
                              for d in dims]))
        ga_r = float(np.mean([per_dim_summary[MODEL_A]["per_dim_mse_raw_mean_over_seeds"][d]
                              for d in dims]))
        gb_r = float(np.mean([per_dim_summary[MODEL_B]["per_dim_mse_raw_mean_over_seeds"][d]
                              for d in dims]))
        group_decomposition[label] = {
            "dims": dims,
            "mse_normalized_a": ga_n, "mse_normalized_b": gb_n,
            "normalized_improvement_a_minus_b": ga_n - gb_n,
            "normalized_relative_improvement_pct": 100.0 * (ga_n - gb_n) / ga_n if ga_n > 0 else None,
            "mse_raw_a": ga_r, "mse_raw_b": gb_r,
            "raw_improvement_a_minus_b": ga_r - gb_r,
            "raw_relative_improvement_pct": 100.0 * (ga_r - gb_r) / ga_r if ga_r > 0 else None,
        }
    state_dim_order = sorted(
        [d for d in range(24)], key=lambda d: dim_relative_gain[str(d)]["relative_improvement_pct"],
        reverse=True,
    )
    action_dim_order = sorted(
        [d for d in range(24, 30)],
        key=lambda d: dim_relative_gain[str(d)]["relative_improvement_pct"], reverse=True,
    )

    # Descriptive binned history gain.  Fixed edges over all test transitions.
    prop_norm = test_fold["decision"][:, 0:PROPRIO_DIM].numpy().astype(np.float64)
    prop_raw = prop_norm * stats["proprio_std"] + stats["proprio_mean"]
    tgt_norm = test_fold["target"].numpy().astype(np.float64)
    tgt_raw = tgt_norm * stats["target_std"] + stats["target_mean"]
    delta_mag = np.linalg.norm(tgt_raw - prop_raw, axis=1)
    delta_edges = quantile_edges(delta_mag, (0.0, 0.25, 0.5, 0.75, 1.0))
    phase_edges = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
    bin_rows = []
    bin_rows.extend(binned_gain(test_pred, tgt_norm, stats, test_fold,
                                "delta_magnitude", delta_edges, args.seeds))
    bin_rows.extend(binned_gain(test_pred, tgt_norm, stats, test_fold,
                                "episode_phase", phase_edges, args.seeds))

    # Per-environment relation between gain and mean |delta| (descriptive).
    ratio = np.asarray([r["improvement_ratio"] for r in across["per_environment"]], dtype=np.float64)
    epi_np = test_fold["episode_index"].numpy().astype(np.int64)
    env_mean_delta = np.asarray([delta_mag[epi_np == e].mean() for e in range(24)], dtype=np.float64)
    env_mean_abs_delta = env_mean_delta
    correlation = {
        "n_environments": 24,
        "pearson_gain_ratio_vs_mean_delta_magnitude": pearson(ratio, env_mean_abs_delta),
        "spearman_gain_ratio_vs_mean_delta_magnitude": spearman(ratio, env_mean_abs_delta),
        "note": ("descriptive only; |delta_proprio| is a state-change proxy, not a contact label. "
                 "No contact or privileged signal is used."),
    }

    report = {
        "stage": "T2.2.4_strictly_matched_history_evaluation",
        "single_question": cfg["single_question"],
        "experiment_type": ("action-conditioned next-state DYNAMICS PREDICTION; not a decision-time "
                            "Belief experiment and not a deployment-performance claim"),
        "evaluated_once_on_test": True,
        "test_policy": ("The T2.2.2 24 test environments are reused unchanged. Test is loaded only by "
                        "this script, after checkpoint selection; each model/seed is evaluated once. "
                        "No test result is used for tuning or selection."),
        "device": "cpu",
        "cuda_used": False,
        "seeds": [int(s) for s in args.seeds],
        "dataset": {
            "npz": os.path.abspath(args.data),
            "npz_sha256": data_sha,
            "manifest": os.path.abspath(args.dataset_manifest),
            "manifest_sha256": sha256_file(args.dataset_manifest),
            "n_test": int(test_fold["decision"].size(0)),
            "n_test_environments": len(test_episode_ids),
            "test_episode_ids": test_episode_ids,
            "split": man["split"],
            "padding_counts": man.get("padding_counts"),
            "normalization": ("train-fold-only per-dim mean/std; recomputed and verified in "
                              "dataset_manifest.json"),
        },
        "sequence_unit_test": unit_test,
        "strict_architecture_matching": cfg["strict_architecture_matching"],
        "parameter_counts": {name: int(cfg["models"][name]["n_params"]) for name in MODEL_NAMES},
        "parameter_counts_exactly_equal": bool(
            int(cfg["models"][MODEL_A]["n_params"]) == int(cfg["models"][MODEL_B]["n_params"])
        ),
        "wall_clock_training_seconds": cfg["wall_clock_training_seconds"],
        "checkpoint_sha256": checkpoint_hashes,
        "models": models_report,
        "summary_across_seeds": summary,
        "per_dimension_summary": per_dim_summary,
        "per_dimension_relative_gain": dim_relative_gain,
        "group_decomposition": group_decomposition,
        "per_dimension_ranking": {
            "state_dims_0_23_by_relative_gain_desc": state_dim_order,
            "action_ema_dims_24_29_by_relative_gain_desc": action_dim_order,
        },
        "primary_comparison": primary,
        "primary_comparison_raw_scale": primary_raw,
        "binned_history_gain": {
            "definition": ("Per-bin normalised MSE pooled over test transitions, computed separately "
                           "for A and B; gain = MSE_A - MSE_B. Bins and edges are data-derived and fixed "
                           "across models/seeds. Descriptive split, not a causal claim."),
            "delta_magnitude_bin_edges_normalized_l2": delta_edges.tolist(),
            "delta_magnitude_bin_edges_raw_l2": np.quantile(
                delta_mag, (0.0, 0.25, 0.5, 0.75, 1.0)
            ).tolist(),
            "episode_phase_bin_edges": phase_edges.tolist(),
            "rows": bin_rows,
            "per_environment_correlation": correlation,
        },
        "verdict": verdict,
        "statistics_note": ("All primary inference is environment-level paired with n=24 environments "
                            "and 10,000 bootstrap resamples. Per-transition and per-bin MSE are "
                            "descriptive; they are not treated as independent evidence."),
    }
    out_json = os.path.join(args.out_dir, "evaluation.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2, allow_nan=True)
    print("[write] %s" % out_json)

    paired_path = os.path.join(args.out_dir, "paired_bootstrap.json")
    with open(paired_path, "w") as f:
        json.dump({
            "stage": "T2.2.4_environment_level_paired_bootstrap",
            "n_bootstrap_resamples": int(args.n_boot),
            "bootstrap_seed": int(args.bootstrap_seed),
            "resampling_unit": "environment (24 test environments), paired by episode_id",
            "primary_A_no_history_vs_B_history_normalized_mse": primary,
            "secondary_A_no_history_vs_B_history_raw_mse": primary_raw,
            "verdict": verdict,
        }, f, indent=2, allow_nan=True)
    print("[write] %s" % paired_path)

    # CSV: per environment.
    env_csv = os.path.join(args.out_dir, "per_environment_metrics.csv")
    with open(env_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "seed", "episode_id", "n_transitions", "mse_normalized",
            "rmse_normalized", "mse_raw", "rmse_raw", "mae_raw", "r2_raw",
        ])
        w.writeheader()
        for name in MODEL_NAMES:
            for seed in args.seeds:
                for row in per_env[name][seed]:
                    w.writerow({"model": name, "seed": seed, **row})
    print("[write] %s" % env_csv)

    # CSV: paired per environment.
    pair_csv = os.path.join(args.out_dir, "per_environment_paired.csv")
    raw_lookup = {}
    for seed_key, rec in primary_raw["per_seed"].items():
        raw_lookup[seed_key] = {row["episode_id"]: row for row in rec["per_environment"]}
    raw_lookup["across_seeds"] = {
        row["episode_id"]: row for row in primary_raw["across_seeds_environment_mean"]["per_environment"]
    }
    with open(pair_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "comparison", "seed", "episode_id", "mse_a", "mse_b",
            "improvement_a_minus_b", "improvement_ratio", "b_better",
            "mse_raw_a", "mse_raw_b", "improvement_raw_a_minus_b", "improvement_raw_ratio",
        ])
        w.writeheader()
        for seed_key, rec in primary["per_seed"].items():
            for row in rec["per_environment"]:
                rr = raw_lookup[seed_key][row["episode_id"]]
                w.writerow({
                    "comparison": "A_no_history_vs_B_history", "seed": seed_key, **row,
                    "mse_raw_a": rr["mse_a"], "mse_raw_b": rr["mse_b"],
                    "improvement_raw_a_minus_b": rr["improvement_a_minus_b"],
                    "improvement_raw_ratio": rr["improvement_ratio"],
                })
        for row in across["per_environment"]:
            rr = raw_lookup["across_seeds"][row["episode_id"]]
            w.writerow({
                "comparison": "A_no_history_vs_B_history", "seed": "across_seeds", **row,
                "mse_raw_a": rr["mse_a"], "mse_raw_b": rr["mse_b"],
                "improvement_raw_a_minus_b": rr["improvement_a_minus_b"],
                "improvement_raw_ratio": rr["improvement_ratio"],
            })
    print("[write] %s" % pair_csv)

    # CSV: per dimension (aggregate over environments, per seed).
    dim_csv = os.path.join(args.out_dir, "per_dimension_metrics.csv")
    with open(dim_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "seed", "dim", "mse_normalized", "mse_raw", "mae_raw", "r2_raw",
            "is_state_dim", "is_action_ema_dim",
        ])
        w.writeheader()
        for name in MODEL_NAMES:
            for seed in args.seeds:
                m = test_metrics[name][seed]
                for dim in range(TARGET_DIM):
                    w.writerow({
                        "model": name, "seed": seed, "dim": dim,
                        "mse_normalized": m["per_dim_mse_normalized"][dim],
                        "mse_raw": m["per_dim_mse_raw"][dim],
                        "mae_raw": m["per_dim_mae_raw"][dim],
                        "r2_raw": m["per_dim_r2_raw"][dim],
                        "is_state_dim": int(dim < 24),
                        "is_action_ema_dim": int(dim >= 24),
                    })
    print("[write] %s" % dim_csv)

    # CSV: per environment x dimension.
    env_dim_csv = os.path.join(args.out_dir, "per_environment_dimension_metrics.csv")
    with open(env_dim_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "model", "seed", "episode_id", "dim", "mse_raw", "mae_raw", "r2_raw",
        ])
        w.writeheader()
        for name in MODEL_NAMES:
            for seed in args.seeds:
                for row in per_env_dim[name][seed]:
                    w.writerow({"model": name, "seed": seed, **row})
    print("[write] %s" % env_dim_csv)

    # CSV: negative-gain environments (across-seed mean).
    neg_csv = os.path.join(args.out_dir, "negative_gain_environments.csv")
    with open(neg_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "episode_id", "mse_a", "mse_b", "improvement_a_minus_b", "improvement_ratio",
        ])
        w.writeheader()
        for row in across["negative_gain_environments"]:
            w.writerow(row)
    print("[write] %s" % neg_csv)

    # CSV: binned gain.
    bin_csv = os.path.join(args.out_dir, "binned_history_gain.csv")
    with open(bin_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "analysis", "seed", "bin", "bin_index", "edge_low", "edge_high",
            "n_transitions", "mse_a", "mse_b", "improvement_a_minus_b",
            "relative_improvement_pct", "mean_bin_variable",
        ])
        w.writeheader()
        for row in bin_rows:
            w.writerow(row)
    print("[write] %s" % bin_csv)

    # Training curves.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = list(csv.DictReader(open(args.history_csv)))
        colors = {MODEL_A: "#1f77b4", MODEL_B: "#d62728"}
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
        for name in MODEL_NAMES:
            for seed in args.seeds:
                rr = [r for r in rows if r["model"] == name and int(r["seed"]) == int(seed)]
                if not rr:
                    continue
                ep = [int(r["epoch"]) for r in rr]
                tr = [float(r["train_loss"]) for r in rr]
                va = [float(r["val_loss"]) for r in rr]
                best_i = int(np.argmin(va))
                axes[0].plot(ep, tr, color=colors[name], alpha=0.42, lw=1.35,
                             label=("%s seed%d" % (name, seed)) if seed == args.seeds[0] else None)
                axes[1].plot(ep, va, color=colors[name], alpha=0.55, lw=1.35,
                             label=("%s seed%d" % (name, seed)) if seed == args.seeds[0] else None)
                axes[1].scatter([ep[best_i]], [va[best_i]], color=colors[name], s=24, zorder=5)
        axes[0].set_title("Training loss (normalised MSE)")
        axes[1].set_title("Validation loss (best checkpoint marked)")
        for ax in axes:
            ax.set_xlabel("epoch")
            ax.set_ylabel("normalised MSE")
            ax.grid(alpha=0.25)
        axes[1].set_yscale("log")
        handles, labels = axes[1].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False)
        fig.suptitle("T2.2.4 strictly matched history ablation (CPU)", fontsize=12)
        fig.tight_layout(rect=(0, 0.08, 1, 0.95))
        png = os.path.join(args.out_dir, "training_curves.png")
        fig.savefig(png, dpi=160)
        plt.close(fig)
        print("[write] %s" % png)
    except Exception as exc:
        print("[warn] training_curves.png not written: %r" % (exc,), file=sys.stderr)

    print("[verdict] " + json.dumps(verdict, indent=2))
    print("[done] evaluation")


if __name__ == "__main__":
    main()
