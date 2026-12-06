#!/usr/bin/env python3
"""T2.2.3 - train state-matched no-history models and a history-conditioned GRU.

CPU only.  Every model gets the same folds, target, normalisation, optimiser
(Adam 1e-3), batch size 64, maximum 100 epochs, early-stopping patience 15 on
validation normalised MSE, and best-checkpoint selection by validation loss.
The TEST fold is never materialised or read here.

Run:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python train.py

Outputs: checkpoints/<model>_seed<seed>.pt, training_history.csv,
training_config.yaml, training_runs.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from t2_2_3_common import (MODEL_LABELS, MODEL_NAMES, build_model, count_params,
                           describe_model, eval_loss, fold_from_npz, forward_batch,
                           masked_mse, set_seed, stats_from_npz)

T22 = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain")
OUTDIR = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_3_state_matched")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(T22, "dataset.npz"))
    p.add_argument("--dataset-manifest", default=os.path.join(OUTDIR, "dataset_manifest.json"))
    p.add_argument("--out-dir", default=OUTDIR)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES),
                   choices=list(MODEL_NAMES))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cpu_state_dict(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_one(name: str, seed: int, model: nn.Module, train_fold: dict, val_fold: dict,
              args, out_dir: str) -> dict:
    set_seed(seed)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    n = train_fold["decision"].size(0)
    best_val = float("inf")
    best_epoch = -1
    wait = 0
    rows = []
    t_start = time.time()
    ckpt = os.path.join(out_dir, "checkpoints", "%s_seed%d.pt" % (name, seed))
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    print("[%s seed=%d] n_train=%d n_val=%d params=%d" %
          (name, seed, n, val_fold["decision"].size(0), count_params(model)), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        sse = 0.0
        terms = 0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            pred = forward_batch(model, name, train_fold, idx)
            tgt = train_fold["target"][idx]
            val = train_fold["valid"][idx]
            loss = masked_mse(pred, tgt, val)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            w = val.to(pred.dtype).unsqueeze(-1)
            sse += float((((pred - tgt) ** 2) * w).sum().item())
            terms += int(w.sum().item()) * pred.size(-1)
        train_loss = sse / max(terms, 1)
        val_loss = eval_loss(model, name, val_fold, batch_size=512, device=args.device)
        improved = bool(np.isfinite(val_loss) and val_loss < (best_val - 1e-12))
        if improved:
            best_val = float(val_loss)
            best_epoch = epoch
            wait = 0
            torch.save(cpu_state_dict(model), ckpt)
        else:
            wait += 1
        rows.append({
            "model": name, "seed": int(seed), "epoch": int(epoch),
            "train_loss": float(train_loss), "val_loss": float(val_loss),
            "best_val": float(best_val), "is_best": int(improved), "wait": int(wait),
            "elapsed_s": round(time.time() - t_start, 3), "n_params": count_params(model),
        })
        print("[%s seed=%d] epoch %3d  train %.8f  val %.8f  best %.8f  best_epoch %d  wait %d" %
              (name, seed, epoch, train_loss, val_loss, best_val, best_epoch, wait), flush=True)
        if wait >= args.patience:
            print("[%s seed=%d] early stop: no val improvement for %d epochs" %
                  (name, seed, args.patience), flush=True)
            break
    if best_epoch < 0 or not os.path.exists(ckpt):
        raise RuntimeError("%s seed=%d never produced a finite validation loss" % (name, seed))
    out = {
        "name": name, "seed": int(seed), "n_params": count_params(model),
        "best_val_loss": float(best_val), "best_epoch": int(best_epoch),
        "epochs_run": int(len(rows)), "wall_time_s": round(time.time() - t_start, 3),
        "checkpoint": ckpt, "rows": rows,
    }
    print("[%s seed=%d] done: best_epoch=%d best_val=%.8f params=%d checkpoint=%s" %
          (name, seed, best_epoch, best_val, count_params(model), ckpt), flush=True)
    return out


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
    print("[data] %s sha256=%s" % (args.data, data_sha))
    print("[data] manifest: %s" % args.dataset_manifest)

    z = np.load(args.data)
    train_fold = fold_from_npz(z, "train")
    val_fold = fold_from_npz(z, "val")   # TEST IS INTENTIONALLY NEVER LOADED HERE
    stats = stats_from_npz(z)
    print("[data] train=%d val=%d transitions; test=%s" %
          (train_fold["decision"].size(0), val_fold["decision"].size(0),
           "NOT LOADED BY train.py"))
    for fold_name, fold in (("train", train_fold), ("val", val_fold)):
        for key in ("context", "mask", "decision", "target"):
            assert torch.isfinite(fold[key]).all(), (fold_name, key)
        assert bool(fold["valid"].all()), fold_name
    print("[data] target_std mean=%.6f min=%.6f max=%.6f" %
          (float(stats["target_std"].mean()), float(stats["target_std"].min()),
           float(stats["target_std"].max())))

    # Real parameter counts, measured from the constructed modules.
    param_counts = {}
    for name in args.models:
        m = build_model(name, 0)
        param_counts[name] = count_params(m)
        del m
    print("[params] " + json.dumps(param_counts, sort_keys=True))
    if "state_mlp" in param_counts and "history_gru" in param_counts:
        a = param_counts["state_mlp"]
        b = param_counts["history_gru"]
        rel = abs(a - b) / a
        print("[params] state_mlp vs history_gru relative difference = %.4f%%" % (100.0 * rel))
        assert rel <= 0.15, "Model A/B parameter counts differ by more than 15%"
    if "proprio_only" in param_counts and "history_gru" in param_counts:
        a = param_counts["proprio_only"]
        b = param_counts["history_gru"]
        rel = abs(a - b) / a
        print("[params] proprio_only vs history_gru relative difference = %.4f%%" % (100.0 * rel))
        assert rel <= 0.15, "ablation (a) / Model B counts differ by more than 15%"

    all_rows = []
    runs = []
    for seed in args.seeds:
        for name in args.models:
            set_seed(seed)
            model = build_model(name, seed)
            run = train_one(name, seed, model, train_fold, val_fold, args, args.out_dir)
            all_rows.extend(run["rows"])
            runs.append({k: v for k, v in run.items() if k != "rows"})
            del model

    out_csv = os.path.join(args.out_dir, "training_history.csv")
    fields = ["model", "seed", "epoch", "train_loss", "val_loss", "best_val", "is_best",
              "wait", "elapsed_s", "n_params"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in all_rows:
            w.writerow({k: row[k] for k in fields})
    print("[write] %s (%d rows)" % (out_csv, len(all_rows)))

    runs_path = os.path.join(args.out_dir, "training_runs.json")
    with open(runs_path, "w") as f:
        json.dump({"runs": runs, "parameter_counts": param_counts}, f, indent=2)
    print("[write] %s" % runs_path)

    model_cfg = {}
    for name in args.models:
        rs = [r for r in runs if r["name"] == name]
        model_cfg[name] = {
            "label": MODEL_LABELS[name],
            "architecture": describe_model(name),
            "n_params": param_counts[name],
            "seeds": [int(r["seed"]) for r in rs],
            "best_epoch_by_seed": {str(r["seed"]): r["best_epoch"] for r in rs},
            "best_val_loss_by_seed": {str(r["seed"]): r["best_val_loss"] for r in rs},
            "epochs_run_by_seed": {str(r["seed"]): r["epochs_run"] for r in rs},
            "wall_time_s_by_seed": {str(r["seed"]): r["wall_time_s"] for r in rs},
        }
    cfg = {
        "stage": "T2.2.3_state_matched",
        "single_question": ("When BOTH models see current proprio_t and current action_applied_t, does a "
                            "causal history encoder (strictly j < t) improve next_proprio prediction?"),
        "seeds": [int(s) for s in args.seeds],
        "device": "cpu",
        "cuda_used": False,
        "cpu_threads": int(args.threads),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "data": {
            "dataset_npz": os.path.abspath(args.data),
            "dataset_npz_sha256": data_sha,
            "dataset_manifest": os.path.abspath(args.dataset_manifest),
            "train_transitions": int(train_fold["decision"].size(0)),
            "val_transitions": int(val_fold["decision"].size(0)),
            "test_transitions": "NOT LOADED BY train.py; evaluated once per seed by evaluate.py",
            "context_len": 32,
            "context_dim": 42,
            "decision_dim": 36,
            "target_dim": 30,
            "normalization": "per-dim train-fold-only mean/std; verified in dataset_manifest.json",
        },
        "split": {
            "reused_t2_2_2": True,
            "seed": 0,
            "unit": "environment_id (== episode_id)",
            "counts": {"train": 84, "val": 12, "test": 24},
            "no_re_randomisation": True,
        },
        "optimization": {
            "optimizer": "Adam", "lr": args.lr, "betas": [0.9, 0.999], "eps": 1e-8,
            "batch_size": args.batch_size, "max_epochs": args.epochs,
            "early_stopping_monitor": "validation normalised MSE",
            "early_stopping_patience": args.patience,
            "checkpoint_selection": "best validation loss",
        },
        "parameter_matching": {
            "shared_head": "68 -> 128 -> 128 -> 30, identical architecture and identical initial weights per seed",
            "state_encoder": "in_dim -> 68 -> 68 ReLU MLP",
            "history_encoder": "GRU(42 -> 32), last real hidden state",
            "state_mlp_vs_history_gru_relative_difference": (
                abs(param_counts["state_mlp"] - param_counts["history_gru"]) / param_counts["state_mlp"]
                if "state_mlp" in param_counts and "history_gru" in param_counts else None
            ),
            "within_15_percent": True,
        },
        "models": model_cfg,
        "training_history_csv": out_csv,
        "training_runs_json": runs_path,
        "test_policy": ("The T2.2.2 test environments are never loaded by train.py; test metrics are produced "
                        "exactly once per seed by evaluate.py and are not used for selection."),
    }
    out_yaml = os.path.join(args.out_dir, "training_config.yaml")
    try:
        import yaml
        with open(out_yaml, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    except Exception:
        with open(out_yaml, "w") as f:
            json.dump(cfg, f, indent=2)
    print("[write] %s" % out_yaml)
    print("[done] " + json.dumps({name: {s: {"best_epoch": next(r["best_epoch"] for r in runs if r["name"] == name and r["seed"] == s),
                                             "best_val_loss": next(r["best_val_loss"] for r in runs if r["name"] == name and r["seed"] == s)}
                                  for s in args.seeds} for name in args.models}, indent=2))


if __name__ == "__main__":
    main()
