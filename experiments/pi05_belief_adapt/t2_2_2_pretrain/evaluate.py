#!/usr/bin/env python3
"""T2.2.2 - evaluate the two trained models ONCE on the held-out TEST environments.

Uses the best checkpoints selected on validation loss during train.py.  Reports:
  * train-fold fit (so the reader can see whether the model fit at all)
  * validation
  * TEST environments, evaluated once
  * paired comparison of the history model vs the no-history MLP baseline on test transitions
  * an explicit gate verdict
Also writes training_curves.png (matplotlib Agg, no display).

Test is not used for any tuning in this script.  There is no model selection here.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os

import numpy as np
import torch

from t2_2_2_common import (MLPBaseline, HistoryDynamicsModel, compute_metrics, count_params,
                           fold_from_npz, jsonable_metrics, load_dataset, predict, set_seed,
                           stats_from_npz)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain/dataset.npz"))
    p.add_argument("--manifest", default=os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain/dataset_manifest.json"))
    p.add_argument("--config", default=os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain/training_config.yaml"))
    p.add_argument("--history-csv", default=os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain/training_history.csv"))
    p.add_argument("--out-dir", default=os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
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


def load_best(path: str) -> dict:
    sd = torch.load(path, map_location="cpu")
    if not isinstance(sd, dict):
        raise RuntimeError("checkpoint %s is not a state_dict" % path)
    return {k: v for k, v in sd.items()}


def paired_stats(hist: np.ndarray, base: np.ndarray) -> dict:
    d = base - hist  # positive => history has lower per-sample MSE
    n = int(d.size)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    out = {"n": n, "mean_diff_baseline_minus_history": mean, "std_diff": sd, "se_diff": float(se),
           "fraction_samples_history_better": float((d > 0).mean()),
           "median_diff": float(np.median(d))}
    if n > 1 and se > 0:
        t = mean / se
        out["t_stat"] = float(t)
        try:
            from scipy import stats
            out["p_value_two_sided"] = float(2.0 * stats.t.sf(abs(t), df=n - 1))
            crit = float(stats.t.ppf(0.975, df=n - 1))
        except Exception:
            import math
            out["p_value_two_sided"] = float(math.erfc(abs(t) / np.sqrt(2.0)))
            crit = 1.959963984540054
        out["ci95"] = [mean - crit * se, mean + crit * se]
    else:
        out["t_stat"] = None
        out["p_value_two_sided"] = None
        out["ci95"] = [mean, mean]
    return out


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_num_threads(8)
    os.makedirs(args.out_dir, exist_ok=True)

    data = load_dataset(args.data)
    stats = data["stats"]
    dman = json.load(open(args.manifest))
    cfg = read_config(args.config)
    test_episode_ids = dman["folds"]["test"]["episode_ids"]

    # Rebuild the exact model definitions and load the best checkpoints.
    hist = HistoryDynamicsModel()
    hist.encoder.load_state_dict(load_best(os.path.join(args.out_dir, "history_encoder_best.pt")))
    hist.head.load_state_dict(load_best(os.path.join(args.out_dir, "dynamics_head_best.pt")))
    base = MLPBaseline()
    base.head.load_state_dict(load_best(os.path.join(args.out_dir, "mlp_baseline_best.pt")))
    hist.eval()
    base.eval()

    models = {
        "history_dynamics": {"model": hist, "n_params": count_params(hist),
                             "best_epoch": cfg["models"]["history_dynamics"]["best_epoch"],
                             "best_val_loss": cfg["models"]["history_dynamics"]["best_val_loss"],
                             "epochs_run": cfg["models"]["history_dynamics"]["epochs_run"]},
        "mlp_baseline": {"model": base, "n_params": count_params(base),
                         "best_epoch": cfg["models"]["mlp_baseline"]["best_epoch"],
                         "best_val_loss": cfg["models"]["mlp_baseline"]["best_val_loss"],
                         "epochs_run": cfg["models"]["mlp_baseline"]["epochs_run"]},
    }

    report = {
        "stage": "T2.2.2_pretrain_evaluation",
        "evaluated_once_on_test": True,
        "test_policy": ("Test fold was never read by train.py and is evaluated exactly once here after "
                        "checkpoint selection; no hyper-parameter or architecture choice uses test."),
        "scope_statement": dman["environment_identity"]["statement"],
        "device": "cpu",
        "seed": int(args.seed),
        "dataset": {
            "npz": os.path.abspath(args.data),
            "npz_sha256": sha256_file(args.data),
            "manifest": os.path.abspath(args.manifest),
            "manifest_sha256": sha256_file(args.manifest),
            "n_train": int(data["train"]["context"].size(0)),
            "n_val": int(data["val"]["context"].size(0)),
            "n_test": int(data["test"]["context"].size(0)),
            "n_test_episodes": len(test_episode_ids),
            "normalization": "train-fold-only per-dim mean/std (see dataset_manifest.json)",
        },
        "checkpoints": {
            "history_encoder": {"file": "history_encoder_best.pt",
                               "sha256": sha256_file(os.path.join(args.out_dir, "history_encoder_best.pt"))},
            "dynamics_head": {"file": "dynamics_head_best.pt",
                              "sha256": sha256_file(os.path.join(args.out_dir, "dynamics_head_best.pt"))},
            "mlp_baseline": {"file": "mlp_baseline_best.pt",
                             "sha256": sha256_file(os.path.join(args.out_dir, "mlp_baseline_best.pt"))},
        },
        "models": {},
    }

    per_sample = {}
    per_fold_pred = {}
    for name, m in models.items():
        report["models"][name] = {"n_params": m["n_params"], "best_epoch": m["best_epoch"],
                                  "best_val_loss": m["best_val_loss"], "epochs_run": m["epochs_run"],
                                  "folds": {}}
        for fold_name in ("train", "val", "test"):
            pred = predict(m["model"], data[fold_name], batch_size=512, device=args.device)
            met = compute_metrics(pred, data[fold_name]["target"], data[fold_name]["valid"],
                                  stats["target_mean"], stats["target_std"])
            report["models"][name]["folds"][fold_name] = jsonable_metrics(met)
            per_sample.setdefault(fold_name, {})[name] = met["per_sample_mse_normalized"].numpy()
            per_fold_pred.setdefault(fold_name, {})[name] = pred
            print("[eval] %-16s %-5s n=%5d  mse_norm=%.6f  rmse_norm=%.6f  mse_raw=%.6f  mae_raw=%.6f  r2=%.6f" %
                  (name, fold_name, met["n_transitions"], met["mse_normalized"], met["rmse_normalized"],
                   met["mse_raw"], met["mae_raw"], met["r2_raw_overall"]))

    # Paired test comparison (per transition and per test environment).
    h_test = per_sample["test"]["history_dynamics"]
    b_test = per_sample["test"]["mlp_baseline"]
    ps = paired_stats(h_test, b_test)
    test_ep_idx = data["test"]["episode_index"].numpy()
    ep_diffs = []
    for e in range(len(test_episode_ids)):
        mask = test_ep_idx == e
        if mask.any():
            ep_diffs.append(float((b_test[mask] - h_test[mask]).mean()))
    ep_diffs = np.asarray(ep_diffs, dtype=np.float64)

    h_train = per_sample["train"]["history_dynamics"]
    b_train = per_sample["train"]["mlp_baseline"]
    ps_train = paired_stats(h_train, b_train)

    h_mse = report["models"]["history_dynamics"]["folds"]["test"]["mse_normalized"]
    b_mse = report["models"]["mlp_baseline"]["folds"]["test"]["mse_normalized"]
    abs_imp = float(b_mse - h_mse)
    rel_imp = float(100.0 * abs_imp / b_mse) if b_mse > 0 else float("nan")

    ci_low = ps["ci95"][0]
    gate_strict = bool(ps["mean_diff_baseline_minus_history"] > 0 and ci_low > 0)
    gate_raw = bool(h_mse < b_mse)

    report["comparison"] = {
        "test": {
            "history_test_mse_normalized": h_mse,
            "baseline_test_mse_normalized": b_mse,
            "absolute_improvement": abs_imp,
            "relative_improvement_pct": rel_imp,
            "paired_per_transition": ps,
            "per_test_environment_mean_diff": {
                "n_environments": int(ep_diffs.size),
                "mean_diff_baseline_minus_history": float(ep_diffs.mean()) if ep_diffs.size else None,
                "median_diff": float(np.median(ep_diffs)) if ep_diffs.size else None,
                "fraction_environments_history_better": float((ep_diffs > 0).mean()) if ep_diffs.size else None,
                "n_environments_history_better": int((ep_diffs > 0).sum()),
                "per_environment": [{"episode_id": eid, "mean_diff_baseline_minus_history": d}
                                    for eid, d in zip(test_episode_ids, ep_diffs.tolist())],
            },
        },
        "train_fit": {
            "history_train_mse_normalized": report["models"]["history_dynamics"]["folds"]["train"]["mse_normalized"],
            "baseline_train_mse_normalized": report["models"]["mlp_baseline"]["folds"]["train"]["mse_normalized"],
            "paired_per_transition": ps_train,
        },
        "gate": {
            "definition": ("PASS iff the history-conditioned dynamics head has a lower per-transition normalised "
                           "MSE on the held-out TEST environments than the no-history MLP baseline AND the paired "
                           "95% CI of (baseline MSE - history MSE) excludes zero."),
            "history_beats_baseline_point_estimate": gate_raw,
            "paired_95pct_ci_excludes_zero": bool(ci_low > 0),
            "passed": gate_strict,
        },
    }

    out_json = os.path.join(args.out_dir, "evaluation.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print("[write] %s" % out_json)

    # ---------------- plots (Agg, no display) ----------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = []
        with open(args.history_csv) as f:
            for row in csv.DictReader(f):
                rows.append(row)
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        ax = axes[0, 0]
        for name, color in (("history_dynamics", "tab:blue"), ("mlp_baseline", "tab:orange")):
            sub = [r for r in rows if r["model"] == name]
            ep = [int(r["epoch"]) for r in sub]
            ax.plot(ep, [float(r["train_loss"]) for r in sub], color=color, linestyle="-", label="%s train" % name)
            ax.plot(ep, [float(r["val_loss"]) for r in sub], color=color, linestyle="--", label="%s val" % name)
        ax.set_xlabel("epoch"); ax.set_ylabel("masked MSE (normalised)")
        ax.set_title("Training / validation loss"); ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        ax = axes[0, 1]
        folds = ["train", "val", "test"]
        x = np.arange(len(folds)); width = 0.36
        hv = [report["models"]["history_dynamics"]["folds"][f]["mse_normalized"] for f in folds]
        bv = [report["models"]["mlp_baseline"]["folds"][f]["mse_normalized"] for f in folds]
        ax.bar(x - width / 2, hv, width, label="history", color="tab:blue")
        ax.bar(x + width / 2, bv, width, label="MLP baseline", color="tab:orange")
        for i, (h, b) in enumerate(zip(hv, bv)):
            ax.text(i - width / 2, h, "%.4f" % h, ha="center", va="bottom", fontsize=8)
            ax.text(i + width / 2, b, "%.4f" % b, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(folds); ax.set_ylabel("masked MSE (normalised)")
        ax.set_title("Fit by fold (test evaluated once)"); ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1, 0]
        hd = report["models"]["history_dynamics"]["folds"]["test"]["per_dim_mse_raw"]
        bd = report["models"]["mlp_baseline"]["folds"]["test"]["per_dim_mse_raw"]
        dims = np.arange(30)
        ax.plot(dims, hd, marker="o", ms=3, label="history", color="tab:blue")
        ax.plot(dims, bd, marker="s", ms=3, label="MLP baseline", color="tab:orange")
        ax.set_xlabel("proprio dimension"); ax.set_ylabel("test MSE (raw units)")
        ax.set_title("Per-dimension test MSE"); ax.set_yscale("log"); ax.grid(alpha=0.3); ax.legend(fontsize=8)

        ax = axes[1, 1]
        d = b_test - h_test
        ax.hist(d, bins=60, color="tab:green", alpha=0.8)
        ax.axvline(0, color="red", linestyle="--")
        ax.set_xlabel("per-transition MSE(baseline) - MSE(history)")
        ax.set_title("Paired test difference (positive = history better)")
        ax.grid(alpha=0.3)
        fig.suptitle("T2.2.2 history encoder vs no-history baseline (CPU, real M3.11.0 data)", fontsize=13)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        png = os.path.join(args.out_dir, "training_curves.png")
        fig.savefig(png, dpi=150)
        plt.close(fig)
        print("[write] %s" % png)
    except Exception as e:  # plotting must never invalidate measured metrics
        print("[warn] plotting failed: %r" % (e,))

    print("=" * 86)
    print("T2.2.2 TEST RESULT (test evaluated once)")
    print("=" * 86)
    print("%-18s %10s %10s %12s %12s %10s" % ("model", "MSE_norm", "RMSE_norm", "MSE_raw", "MAE_raw", "R2_raw"))
    for name in ("history_dynamics", "mlp_baseline"):
        m = report["models"][name]["folds"]["test"]
        print("%-18s %10.6f %10.6f %12.6f %12.6f %10.6f" %
              (name, m["mse_normalized"], m["rmse_normalized"], m["mse_raw"], m["mae_raw"], m["r2_raw_overall"]))
    print("-" * 86)
    print("absolute improvement (baseline - history, normalised MSE): %.6f  (%.3f%%)" % (abs_imp, rel_imp))
    print("paired diff mean=%.6f  95%% CI=[%.6f, %.6f]  p=%s" %
          (ps["mean_diff_baseline_minus_history"], ps["ci95"][0], ps["ci95"][1], ps["p_value_two_sided"]))
    print("test transitions where history beats baseline: %.2f%%" % (100.0 * ps["fraction_samples_history_better"]))
    print("test environments where history beats baseline: %d/%d (%.2f%%)" %
          (int((ep_diffs > 0).sum()), int(ep_diffs.size), 100.0 * (ep_diffs > 0).mean()))
    print("GATE passed=%s  (point estimate=%s, paired CI excludes zero=%s)" %
          (gate_strict, gate_raw, bool(ci_low > 0)))
    print("=" * 86)


if __name__ == "__main__":
    main()
