#!/usr/bin/env python3
"""T2.2.3 - one-shot evaluation on the held-out test environments.

All inference is CPU-only.  The test fold is read only here, after training and
checkpoint selection, and is evaluated once per seed.  There is no test-time
tuning or model selection.

Primary statistics are ENVIRONMENT-LEVEL PAIRED: each of the 24 test
environments contributes one MSE for Model A and one for Model B; the 24 paired
differences are bootstrapped 10,000 times.  Transitions are never treated as
independent observations.

Outputs:
  evaluation.json
  per_environment_metrics.csv
  per_environment_paired.csv
  per_dimension_metrics.csv
  paired_bootstrap.json
  training_curves.png
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

from t2_2_3_common import (MODEL_LABELS, MODEL_NAMES, build_model, compute_metrics,
                           count_params, describe_model, environment_metrics,
                           fold_from_npz, jsonable_metrics, paired_bootstrap, predict,
                           set_seed, stats_from_npz)

T22 = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain")
OUTDIR = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_3_state_matched")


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
    p.add_argument("--bootstrap-seed", type=int, default=20260701)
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


def comparison_record(primary_arrays: dict, model_a: str, model_b: str,
                      seeds: list[int], episode_ids: list[str],
                      n_boot: int, bootstrap_seed: int, boot_indices: np.ndarray) -> dict:
    per_seed = {}
    for s in seeds:
        per_seed[str(s)] = paired_bootstrap(
            primary_arrays[model_a][s], primary_arrays[model_b][s], episode_ids,
            n_boot=n_boot, seed=bootstrap_seed, boot_indices=boot_indices,
        )
    a_mean = np.mean([primary_arrays[model_a][s] for s in seeds], axis=0)
    b_mean = np.mean([primary_arrays[model_b][s] for s in seeds], axis=0)
    across = paired_bootstrap(
        a_mean, b_mean, episode_ids, n_boot=n_boot, seed=bootstrap_seed,
        boot_indices=boot_indices,
    )
    seed_means = [per_seed[str(s)]["mean_improvement_a_minus_b"] for s in seeds]
    return {
        "model_a": model_a,
        "model_b": model_b,
        "model_a_label": MODEL_LABELS[model_a],
        "model_b_label": MODEL_LABELS[model_b],
        "improvement_definition": "MSE_A - MSE_B; positive means history/added input B has lower error",
        "per_seed": per_seed,
        "across_seeds_environment_mean": across,
        "seed_mean_improvement": mean_std(seed_means),
        "per_seed_n_environments_b_better": {
            str(s): per_seed[str(s)]["n_environments_b_better"] for s in seeds
        },
        "per_seed_mean_improvement": {str(s): per_seed[str(s)]["mean_improvement_a_minus_b"]
                                      for s in seeds},
        "per_seed_mean_improvement_pct_of_a": {
            str(s): per_seed[str(s)]["mean_improvement_pct_of_a"] for s in seeds
        },
    }


def main() -> None:
    args = parse_args()
    if args.device != "cpu":
        raise SystemExit("T2.2.3 is CPU-only; --device must be cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(int(args.threads))
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    man = json.load(open(args.dataset_manifest))
    data_sha = sha256_file(args.data)
    assert data_sha == man["source_dataset_npz_sha256"], "dataset.npz does not match dataset_manifest.json"
    cfg = read_config(args.config)
    z = np.load(args.data)
    stats = stats_from_npz(z)
    folds = {name: fold_from_npz(z, name) for name in ("train", "val", "test")}
    test_episode_ids = list(man["folds"]["test"]["episode_ids"])
    assert len(test_episode_ids) == 24
    assert int(folds["test"]["decision"].size(0)) == 3552
    assert int(folds["test"]["episode_index"].max().item()) == 23
    print("[data] %s sha256=%s" % (args.data, data_sha))
    print("[data] train=%d val=%d test=%d transitions; test environments=%d" %
          (folds["train"]["decision"].size(0), folds["val"]["decision"].size(0),
           folds["test"]["decision"].size(0), len(test_episode_ids)))
    print("[data] test environments: %s" % ", ".join(test_episode_ids))

    if len(args.seeds) < 2:
        print("[warn] fewer than 2 seeds requested; across-seed std will be 0", file=sys.stderr)

    # One fixed resampling matrix for every comparison with n=24 environments.
    rng = np.random.RandomState(int(args.bootstrap_seed))
    boot_indices = rng.randint(0, len(test_episode_ids), size=(int(args.n_boot), len(test_episode_ids)))
    print("[bootstrap] %d resamples over %d paired environments, seed=%d" %
          (args.n_boot, len(test_episode_ids), args.bootstrap_seed))

    # Load every checkpoint and evaluate train/val/test exactly once per seed.
    models_report = {}
    per_env = {name: {} for name in MODEL_NAMES}
    env_mse = {name: {} for name in MODEL_NAMES}
    test_pred = {}
    test_metrics = {}
    checkpoint_hashes = {}
    for name in MODEL_NAMES:
        seed_reports = {}
        for seed in args.seeds:
            ckpt = os.path.join(args.out_dir, "checkpoints", "%s_seed%d.pt" % (name, seed))
            if not os.path.exists(ckpt):
                raise FileNotFoundError("missing checkpoint: " + ckpt)
            checkpoint_hashes["%s_seed%d" % (name, seed)] = sha256_file(ckpt)
            set_seed(seed)
            model = build_model(name, seed)
            sd = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)
            model.eval()
            n_params = count_params(model)
            expected_params = int(cfg["models"][name]["n_params"])
            assert n_params == expected_params, (name, seed, n_params, expected_params)
            seed_report = {
                "checkpoint": ckpt,
                "checkpoint_sha256": checkpoint_hashes["%s_seed%d" % (name, seed)],
                "n_params": n_params,
                "best_epoch": int(cfg["models"][name]["best_epoch_by_seed"][str(seed)]),
                "best_val_loss": float(cfg["models"][name]["best_val_loss_by_seed"][str(seed)]),
                "folds": {},
            }
            for fold_name in ("train", "val", "test"):
                pred = predict(model, name, folds[fold_name], batch_size=512, device=args.device)
                met = compute_metrics(pred, folds[fold_name]["target"], folds[fold_name]["valid"],
                                      stats["target_mean"], stats["target_std"])
                seed_report["folds"][fold_name] = jsonable_metrics(met)
                if fold_name == "test":
                    test_pred[(name, seed)] = pred
                    test_metrics[(name, seed)] = met
                    env_rows = environment_metrics(
                        pred, folds["test"]["target"], folds["test"]["valid"],
                        folds["test"]["episode_index"], test_episode_ids,
                        stats["target_mean"], stats["target_std"],
                    )
                    per_env[name][seed] = env_rows
                    env_mse[name][seed] = np.asarray([r["mse_normalized"] for r in env_rows], dtype=np.float64)
                    seed_report["test_environment_metrics"] = env_rows
                print("[eval] %-12s seed=%d %-5s n=%5d mse_norm=%.8f rmse_norm=%.8f "
                      "rmse_raw=%.8f r2=%.8f" %
                      (name, seed, fold_name, met["n_transitions"], met["mse_normalized"],
                       met["rmse_normalized"], met["rmse_raw"], met["r2_raw_overall"]), flush=True)
            seed_reports[str(seed)] = seed_report
            del model
        models_report[name] = {
            "label": MODEL_LABELS[name],
            "architecture": describe_model(name),
            "n_params": int(cfg["models"][name]["n_params"]),
            "seeds": seed_reports,
        }

    # Summary across seeds for the aggregate test metrics.
    summary = {}
    for name in MODEL_NAMES:
        folds_summary = {}
        for fold_name in ("train", "val", "test"):
            keys = ("mse_normalized", "rmse_normalized", "mse_raw", "rmse_raw", "r2_raw_overall")
            folds_summary[fold_name] = {
                k: mean_std([models_report[name]["seeds"][str(s)]["folds"][fold_name][k]
                             for s in args.seeds])
                for k in keys
            }
        summary[name] = folds_summary

    # Primary comparison: A = state_mlp (proprio + action, no history),
    # B = history_gru (history + proprio + action).
    primary = comparison_record(env_mse, "state_mlp", "history_gru", args.seeds,
                                test_episode_ids, args.n_boot, args.bootstrap_seed, boot_indices)
    abl_a_vs_b = comparison_record(env_mse, "proprio_only", "state_mlp", args.seeds,
                                   test_episode_ids, args.n_boot, args.bootstrap_seed, boot_indices)
    abl_a_vs_c = comparison_record(env_mse, "proprio_only", "history_gru", args.seeds,
                                   test_episode_ids, args.n_boot, args.bootstrap_seed, boot_indices)

    # Per-dimension summary by groups.  Dims 24:30 are the contract action-EMA
    # dimensions, which equal the current action input in the target.
    dim_summary = {}
    for name in MODEL_NAMES:
        per_seed = []
        for seed in args.seeds:
            m = models_report[name]["seeds"][str(seed)]["folds"]["test"]
            per_seed.append({
                "mse_raw_dims_0_24": float(np.mean(m["per_dim_mse_raw"][0:24])),
                "mse_raw_dims_24_30": float(np.mean(m["per_dim_mse_raw"][24:30])),
                "r2_mean_dims_0_24": float(np.mean(m["per_dim_r2_raw"][0:24])),
                "r2_mean_dims_24_30": float(np.mean(m["per_dim_r2_raw"][24:30])),
            })
        dim_summary[name] = {
            k: mean_std([p[k] for p in per_seed])
            for k in ("mse_raw_dims_0_24", "mse_raw_dims_24_30",
                      "r2_mean_dims_0_24", "r2_mean_dims_24_30")
        }

    # Verdict for the primary question, declared in advance:
    # evidence of extra history value requires a positive mean environment-level
    # improvement whose 95% paired-bootstrap CI excludes zero.
    across = primary["across_seeds_environment_mean"]
    ci_low, ci_high = across["ci95_mean_improvement"]
    verdict = {
        "criterion": ("B (history + proprio + action) improves over A (proprio + action) iff the "
                      "environment-level paired mean MSE improvement (A - B) is positive and its "
                      "95% bootstrap CI excludes zero."),
        "mean_improvement_a_minus_b": across["mean_improvement_a_minus_b"],
        "ci95_mean_improvement": [ci_low, ci_high],
        "n_environments_b_better": across["n_environments_b_better"],
        "n_environments": across["n_environments"],
        "history_adds_significant_value": bool(across["mean_improvement_a_minus_b"] > 0 and ci_low > 0),
    }

    report = {
        "stage": "T2.2.3_state_matched_evaluation",
        "single_question": cfg["single_question"],
        "evaluated_once_on_test": True,
        "test_policy": ("The T2.2.2 24 test environments are reused unchanged. Test is loaded only by "
                        "this script, after checkpoint selection; each model/seed is evaluated on it once. "
                        "No test result is used for tuning or selection."),
        "device": "cpu",
        "cuda_used": False,
        "seeds": [int(s) for s in args.seeds],
        "dataset": {
            "npz": os.path.abspath(args.data),
            "npz_sha256": data_sha,
            "manifest": os.path.abspath(args.dataset_manifest),
            "manifest_sha256": sha256_file(args.dataset_manifest),
            "n_train": int(folds["train"]["decision"].size(0)),
            "n_val": int(folds["val"]["decision"].size(0)),
            "n_test": int(folds["test"]["decision"].size(0)),
            "n_test_environments": len(test_episode_ids),
            "test_episode_ids": test_episode_ids,
            "split": man["split"],
            "normalization": "train-fold-only per-dim mean/std; recomputed and verified in dataset_manifest.json",
        },
        "checkpoint_sha256": checkpoint_hashes,
        "models": models_report,
        "summary_across_seeds": summary,
        "per_dimension_summary": dim_summary,
        "primary_comparison": primary,
        "ablations": {
            "proprio_only_vs_state_mlp": abl_a_vs_b,
            "proprio_only_vs_history_gru": abl_a_vs_c,
        },
        "verdict": verdict,
        "statistics_note": ("All primary inference is environment-level paired with n=24 environments and "
                            "10,000 bootstrap resamples. Per-transition MSE is reported only as a "
                            "descriptive aggregate; it is not treated as independent evidence."),
    }

    out_json = os.path.join(args.out_dir, "evaluation.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2, allow_nan=True)
    print("[write] %s" % out_json)

    paired_path = os.path.join(args.out_dir, "paired_bootstrap.json")
    with open(paired_path, "w") as f:
        json.dump({
            "stage": "T2.2.3_environment_level_paired_bootstrap",
            "n_bootstrap_resamples": int(args.n_boot),
            "bootstrap_seed": int(args.bootstrap_seed),
            "resampling_unit": "environment (24 test environments), paired by episode_id",
            "primary_A_state_mlp_vs_B_history_gru": primary,
            "ablations": {
                "proprio_only_vs_state_mlp": abl_a_vs_b,
                "proprio_only_vs_history_gru": abl_a_vs_c,
            },
            "verdict": verdict,
        }, f, indent=2, allow_nan=True)
    print("[write] %s" % paired_path)

    # ---------------- CSV: per environment and per dimension ----------------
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

    pair_csv = os.path.join(args.out_dir, "per_environment_paired.csv")
    with open(pair_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "comparison", "seed", "episode_id", "mse_a", "mse_b",
            "improvement_a_minus_b", "improvement_ratio", "b_better",
        ])
        w.writeheader()
        comparisons_for_csv = [
            ("A_state_mlp_vs_B_history_gru", primary),
            ("proprio_only_vs_state_mlp", abl_a_vs_b),
            ("proprio_only_vs_history_gru", abl_a_vs_c),
        ]
        for comp_name, comp in comparisons_for_csv:
            for seed_key, rec in comp["per_seed"].items():
                for row in rec["per_environment"]:
                    w.writerow({"comparison": comp_name, "seed": seed_key, **row})
            for row in comp["across_seeds_environment_mean"]["per_environment"]:
                w.writerow({"comparison": comp_name, "seed": "across_seeds", **row})
    print("[write] %s" % pair_csv)

    dim_csv = os.path.join(args.out_dir, "per_dimension_metrics.csv")
    with open(dim_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "seed", "fold", "dim", "mse_raw", "mae_raw", "r2_raw"])
        w.writeheader()
        for name in MODEL_NAMES:
            for seed in args.seeds:
                for fold_name in ("train", "val", "test"):
                    m = models_report[name]["seeds"][str(seed)]["folds"][fold_name]
                    for dim in range(30):
                        w.writerow({
                            "model": name, "seed": seed, "fold": fold_name, "dim": dim,
                            "mse_raw": m["per_dim_mse_raw"][dim],
                            "mae_raw": m["per_dim_mae_raw"][dim],
                            "r2_raw": m["per_dim_r2_raw"][dim],
                        })
    print("[write] %s" % dim_csv)

    # ---------------- training curves --------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = list(csv.DictReader(open(args.history_csv)))
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
        colors = {"proprio_only": "#7f7f7f", "state_mlp": "#1f77b4", "history_gru": "#d62728"}
        for name in MODEL_NAMES:
            for seed in args.seeds:
                rr = [r for r in rows if r["model"] == name and int(r["seed"]) == int(seed)]
                if not rr:
                    continue
                ep = [int(r["epoch"]) for r in rr]
                tr = [float(r["train_loss"]) for r in rr]
                va = [float(r["val_loss"]) for r in rr]
                best_i = int(np.argmin(va))
                axes[0].plot(ep, tr, color=colors[name], alpha=0.45, lw=1.4,
                             label=("%s seed%d" % (name, seed)) if seed == args.seeds[0] else None)
                axes[1].plot(ep, va, color=colors[name], alpha=0.55, lw=1.4,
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
        fig.suptitle("T2.2.3 CPU training: state-matched vs history-conditioned", fontsize=12)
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
