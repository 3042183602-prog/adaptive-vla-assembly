#!/usr/bin/env python3
"""T2.2.2 - train the history encoder + action-conditioned dynamics head and the no-history MLP baseline.

CPU only.  Fixed seed 0.  Batch 64, Adam 1e-3, max 100 epochs, early stopping patience 15 on validation
normalised MSE, best checkpoint by validation loss.  The TEST fold is never materialised or read here;
evaluate.py loads it once after training.

Outputs (all under --out-dir):
  history_encoder_best.pt, dynamics_head_best.pt, mlp_baseline_best.pt
  training_history.csv, training_config.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from t2_2_2_common import (MLPBaseline, HistoryDynamicsModel, count_params, eval_loss,
                           fold_from_npz, masked_mse, set_seed, stats_from_npz)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain/dataset.npz"))
    p.add_argument("--out-dir", default=os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=8)
    return p.parse_args()


def cpu_state_dict(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_one(name: str, model: nn.Module, train_fold: dict, val_fold: dict, args, out_dir: str) -> dict:
    set_seed(args.seed)  # same seed for every model construction / shuffle stream
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    n = train_fold["context"].size(0)
    best_val = float("inf")
    best_epoch = -1
    wait = 0
    rows = []
    t_start = time.time()
    print("[%s] n_train=%d n_val=%d params=%d" % (name, n, val_fold["context"].size(0), count_params(model)))
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        sse = 0.0
        terms = 0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            ctx = train_fold["context"][idx]
            mask = train_fold["mask"][idx]
            action = train_fold["decision"][idx, 30:]
            tgt = train_fold["target"][idx]
            val = train_fold["valid"][idx]
            pred = model(ctx, mask, action)
            w = val.to(pred.dtype).unsqueeze(-1)
            loss = ((pred - tgt) ** 2 * w).sum() / (w.sum() * pred.size(-1)).clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sse += float((((pred - tgt) ** 2) * w).sum().item())
            terms += int(w.sum().item()) * pred.size(-1)
        train_loss = sse / max(terms, 1)
        val_loss = eval_loss(model, val_fold, batch_size=512, device=args.device)
        improved = val_loss < (best_val - 1e-12)
        if improved:
            best_val = val_loss
            best_epoch = epoch
            wait = 0
            if name == "history_dynamics":
                torch.save(cpu_state_dict(model.encoder), os.path.join(out_dir, "history_encoder_best.pt"))
                torch.save(cpu_state_dict(model.head), os.path.join(out_dir, "dynamics_head_best.pt"))
            else:
                torch.save(cpu_state_dict(model.head), os.path.join(out_dir, "mlp_baseline_best.pt"))
        else:
            wait += 1
        rows.append({"model": name, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                     "best_val": best_val, "is_best": int(improved), "wait": wait,
                     "elapsed_s": round(time.time() - t_start, 3)})
        print("[%s] epoch %3d  train %.8f  val %.8f  best %.8f  best_epoch %d  wait %d" %
              (name, epoch, train_loss, val_loss, best_val, best_epoch, wait), flush=True)
        if wait >= args.patience:
            print("[%s] early stop: no val improvement for %d epochs" % (name, args.patience), flush=True)
            break
    if best_epoch < 0:
        raise RuntimeError("%s never produced a finite validation loss" % name)
    return {"name": name, "best_val_loss": best_val, "best_epoch": best_epoch,
            "epochs_run": len(rows), "n_params": count_params(model),
            "wall_time_s": round(time.time() - t_start, 3), "rows": rows}


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(int(args.threads))
    torch.set_num_interop_threads(1) if torch.get_num_interop_threads() > 1 else None
    set_seed(args.seed)

    z = np.load(args.data)
    train_fold = fold_from_npz(z, "train")
    val_fold = fold_from_npz(z, "val")   # TEST IS INTENTIONALLY NEVER LOADED HERE
    stats = stats_from_npz(z)
    print("[data] %s" % args.data)
    print("[data] train=%d val=%d transitions (test not loaded by train.py)" %
          (train_fold["context"].size(0), val_fold["context"].size(0)))
    print("[data] target std mean=%.6f  min=%.6f  max=%.6f" %
          (float(stats["target_std"].mean()), float(stats["target_std"].min()), float(stats["target_std"].max())))

    results = []
    set_seed(args.seed)
    hist_model = HistoryDynamicsModel()
    results.append(train_one("history_dynamics", hist_model, train_fold, val_fold, args, args.out_dir))
    set_seed(args.seed)
    base_model = MLPBaseline()
    results.append(train_one("mlp_baseline", base_model, train_fold, val_fold, args, args.out_dir))

    # training_history.csv (one row per epoch per model)
    out_csv = os.path.join(args.out_dir, "training_history.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "epoch", "train_loss", "val_loss", "best_val",
                                          "is_best", "wait", "elapsed_s"])
        w.writeheader()
        for r in results:
            for row in r["rows"]:
                w.writerow(row)
    print("[write] %s" % out_csv)

    # training_config.yaml (YAML is a JSON superset; use pyyaml if available)
    cfg = {
        "stage": "T2.2.2_pretrain",
        "seed": args.seed,
        "device": args.device,
        "cuda_used": False,
        "cpu_threads": int(args.threads),
        "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__),
        "data": {
            "dataset_npz": os.path.abspath(args.data),
            "train_transitions": int(train_fold["context"].size(0)),
            "val_transitions": int(val_fold["context"].size(0)),
            "test_transitions": "NOT LOADED BY train.py; evaluated once by evaluate.py",
            "context_len": 32,
            "context_dim": 42,
            "decision_dim": 36,
            "target_dim": 30,
            "normalization": "per-dim train-fold-only mean/std; see dataset_manifest.json",
        },
        "optimization": {
            "optimizer": "Adam", "lr": args.lr, "betas": [0.9, 0.999], "eps": 1e-8,
            "batch_size": args.batch_size, "max_epochs": args.epochs,
            "early_stopping_monitor": "validation normalised MSE",
            "early_stopping_patience": args.patience,
            "checkpoint_selection": "best validation loss",
        },
        "models": {
            "history_dynamics": {
                "encoder": "GRU(input=42, hidden=64, batch_first=True) + masked mean+last pooling -> Linear(128,64)+Tanh",
                "head": "Linear(70,128)+ReLU -> Linear(128,128)+ReLU -> Linear(128,30)",
                "n_params": results[0]["n_params"],
                "best_epoch": results[0]["best_epoch"],
                "best_val_loss": results[0]["best_val_loss"],
                "epochs_run": results[0]["epochs_run"],
            },
            "mlp_baseline": {
                "history": "zeros(64) (no history at all)",
                "head": "identical Linear(70,128)+ReLU -> Linear(128,128)+ReLU -> Linear(128,30)",
                "n_params": results[1]["n_params"],
                "best_epoch": results[1]["best_epoch"],
                "best_val_loss": results[1]["best_val_loss"],
                "epochs_run": results[1]["epochs_run"],
            },
        },
        "training_history_csv": out_csv,
        "note": "All tensors are CPU float32. No GPU is touched. Test fold is evaluated exactly once by evaluate.py.",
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
    print("[done] %s" % json.dumps({r["name"]: {k: r[k] for k in ("best_epoch", "best_val_loss", "epochs_run", "n_params")} for r in results}))


if __name__ == "__main__":
    main()
