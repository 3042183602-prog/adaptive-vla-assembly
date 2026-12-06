#!/usr/bin/env python3
"""T2.2.4 - train the strictly matched no-history / history pair.

Both models are built from the same class with identical modules and, per seed,
literally identical initial weights (B is a deep copy of A before training).
Only the token content fed to the shared GRU differs.

CPU only.  Adam 1e-3, batch 64, max 100 epochs, early stopping patience 15 on
validation normalised MSE, best checkpoint by validation loss.  The test fold is
never loaded here.

Run on m361-lab:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python train.py --seeds 0 1 2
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

from t2_2_4_common import (ACTION_DIM, MODEL_A, MODEL_B, MODEL_LABELS, MODEL_NAMES,
                           PROPRIO_DIM, SEQ_LEN, build_pair, count_params,
                           describe_model, eval_loss, fold_from_npz, forward_batch,
                           masked_mse, set_seed, stats_from_npz)

T22 = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain")
OUTDIR = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_4_matched")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.path.join(T22, "dataset.npz"))
    p.add_argument("--dataset-manifest", default=os.path.join(OUTDIR, "dataset_manifest.json"))
    p.add_argument("--out-dir", default=OUTDIR)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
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


def architecture_check(train_fold: dict, seeds: list[int]) -> dict:
    """Verify literal equality of modules, keys, counts, shapes and masks."""
    out = {"stage": "T2.2.4_architecture_check", "seeds": {}, "passed": True}
    idx = torch.arange(min(64, train_fold["decision"].size(0)))
    for seed in seeds:
        a, b = build_pair(seed)
        sa = a.state_dict()
        sb = b.state_dict()
        keys_a = list(sa.keys())
        keys_b = list(sb.keys())
        pa = count_params(a)
        pb = count_params(b)
        init_diff = max(float((sa[k].double() - sb[k].double()).abs().max().item()) for k in keys_a)
        hp = train_fold["context"][idx, :, 0:PROPRIO_DIM]
        ha = train_fold["context"][idx, :, PROPRIO_DIM + 6:PROPRIO_DIM + 6 + ACTION_DIM]
        mask = train_fold["mask"][idx]
        pt = train_fold["decision"][idx, 0:PROPRIO_DIM]
        at = train_fold["decision"][idx, PROPRIO_DIM:PROPRIO_DIM + ACTION_DIM]
        ta, ma, la = a.build_sequence(hp, ha, mask, pt, at)
        tb, mb, lb = b.build_sequence(hp, ha, mask, pt, at)
        with torch.no_grad():
            current_a = a.encode_tokens(pt, at)
            current_b = b.encode_tokens(pt, at)
        first_valid_b = mb.float().argmax(dim=1)
        expected_b = (
            torch.arange(mb.size(1)).unsqueeze(0).to(mb.device)
            >= first_valid_b.unsqueeze(1)
        )
        rec = {
            "state_dict_key_sets_identical": bool(keys_a == keys_b),
            "state_dict_keys": keys_a,
            "n_params_a": pa,
            "n_params_b": pb,
            "parameter_counts_exactly_equal": bool(pa == pb),
            "initial_state_dict_max_abs_diff": init_diff,
            "initial_weights_identical": bool(init_diff == 0.0),
            "sequence_shape_a": list(ta.shape),
            "sequence_shape_b": list(tb.shape),
            "sequence_shapes_identical": bool(ta.shape == tb.shape),
            "mask_shape_a": list(ma.shape),
            "mask_shape_b": list(mb.shape),
            "mask_shapes_identical": bool(ma.shape == mb.shape),
            "masks_elementwise_identical": bool(torch.equal(ma, mb)),
            "mask_semantics_differ_by_design": not bool(torch.equal(ma, mb)),
            "readout_index_a": int(a.readout_index),
            "readout_index_b": int(b.readout_index),
            "readout_indices_identical": bool(a.readout_index == b.readout_index),
            "last_valid_index_a": int(ma.long().cumsum(1).argmax(1).max().item()),
            "last_valid_index_b": int(mb.long().cumsum(1).argmax(1).max().item()),
            "last_valid_index_is_L_minus_1_a": bool(int(ma.long().cumsum(1).argmax(1).max().item()) == a.readout_index),
            "last_valid_index_is_L_minus_1_b": bool(int(mb.long().cumsum(1).argmax(1).max().item()) == b.readout_index),
            "a_all_positions_valid": bool(ma.all()),
            "b_mask_is_left_padded_prefix": bool(torch.equal(mb, expected_b)),
            "x_t_at_index_L_minus_1_a": bool(torch.allclose(ta[:, -1, :], current_a, atol=1e-6, rtol=0.0)),
            "x_t_at_index_L_minus_1_b": bool(torch.allclose(tb[:, -1, :], current_b, atol=1e-6, rtol=0.0)),
            "valid_steps_min_a": int(la.min().item()),
            "valid_steps_max_a": int(la.max().item()),
            "valid_steps_min_b": int(lb.min().item()),
            "valid_steps_max_b": int(lb.max().item()),
            "padded_positions_exactly_zero_a": bool(torch.all(ta[ma == 0] == 0.0)),
            "padded_positions_exactly_zero_b": bool(torch.all(tb[mb == 0] == 0.0)),
            "n_samples_with_different_token_content": int(
                (torch.abs(ta - tb).sum(dim=-1) > 0).any(dim=1).sum().item()
            ),
            "n_samples_with_history": int((lb > 1).sum().item()),
            "n_samples_with_left_padding_b": int((first_valid_b > 0).sum().item()),
            "output_shape_a": None,
            "output_shape_b": None,
        }
        with torch.no_grad():
            ya = a(hp, ha, mask, pt, at)
            yb = b(hp, ha, mask, pt, at)
        rec["output_shape_a"] = list(ya.shape)
        rec["output_shape_b"] = list(yb.shape)
        rec["output_shapes_identical"] = bool(ya.shape == yb.shape)
        rec["outputs_finite"] = bool(torch.isfinite(ya).all() and torch.isfinite(yb).all())
        rec["passed"] = bool(
            rec["state_dict_key_sets_identical"] and rec["parameter_counts_exactly_equal"]
            and rec["initial_weights_identical"] and rec["sequence_shapes_identical"]
            and rec["mask_shapes_identical"] and rec["readout_indices_identical"]
            and rec["last_valid_index_is_L_minus_1_a"] and rec["last_valid_index_is_L_minus_1_b"]
            and rec["a_all_positions_valid"] and rec["b_mask_is_left_padded_prefix"]
            and rec["x_t_at_index_L_minus_1_a"] and rec["x_t_at_index_L_minus_1_b"]
            and rec["padded_positions_exactly_zero_a"] and rec["padded_positions_exactly_zero_b"]
            and rec["output_shapes_identical"] and rec["outputs_finite"]
            and rec["n_samples_with_different_token_content"] > 0
        )
        out["seeds"][str(seed)] = rec
        out["passed"] = bool(out["passed"] and rec["passed"])
        print("[arch] seed=%d keys=%d params A=%d B=%d equal=%s shapes_equal=%s "
              "readout=%d/%d x_t_at_last=%s/%s left_pad_rows=%d init_diff=%.3g" %
              (seed, len(keys_a), pa, pb, rec["parameter_counts_exactly_equal"],
               rec["sequence_shapes_identical"], rec["readout_index_a"], rec["readout_index_b"],
               rec["x_t_at_index_L_minus_1_a"], rec["x_t_at_index_L_minus_1_b"],
               rec["n_samples_with_left_padding_b"], init_diff), flush=True)
        assert rec["passed"], "strict architecture check failed for seed %d" % seed
    return out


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
    print("[%s seed=%d] n_train=%d n_val=%d params=%d seq_len=%d" %
          (name, seed, n, val_fold["decision"].size(0), count_params(model), SEQ_LEN), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        sse = 0.0
        terms = 0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            pred = forward_batch(model, train_fold, idx)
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
        val_loss = eval_loss(model, val_fold, batch_size=512, device=args.device)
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
        print("[%s seed=%d] epoch %3d train %.8f val %.8f best %.8f best_epoch %d wait %d" %
              (name, seed, epoch, train_loss, val_loss, best_val, best_epoch, wait), flush=True)
        if wait >= args.patience:
            print("[%s seed=%d] early stop: no val improvement for %d epochs" %
                  (name, seed, args.patience), flush=True)
            break
    if best_epoch < 0 or not os.path.exists(ckpt):
        raise RuntimeError("%s seed=%d never produced a finite validation loss" % (name, seed))
    return {
        "name": name, "seed": int(seed), "n_params": count_params(model),
        "best_val_loss": float(best_val), "best_epoch": int(best_epoch),
        "epochs_run": int(len(rows)), "wall_time_s": round(time.time() - t_start, 3),
        "checkpoint": ckpt, "checkpoint_sha256": sha256_file(ckpt), "rows": rows,
    }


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
    print("[data] %s sha256=%s" % (args.data, data_sha))
    print("[data] manifest: %s" % args.dataset_manifest)

    z = np.load(args.data)
    train_fold = fold_from_npz(z, "train")
    val_fold = fold_from_npz(z, "val")  # TEST IS NEVER LOADED HERE
    stats = stats_from_npz(z)
    print("[data] train=%d val=%d transitions; test=NOT LOADED BY train.py" %
          (train_fold["decision"].size(0), val_fold["decision"].size(0)))
    for fold_name, fold in (("train", train_fold), ("val", val_fold)):
        for key in ("context", "mask", "decision", "target"):
            assert torch.isfinite(fold[key]).all(), (fold_name, key)
        assert bool(fold["valid"].all()), fold_name
    print("[data] target_std mean=%.6f min=%.6f max=%.6f" %
          (float(stats["target_std"].mean()), float(stats["target_std"].min()),
           float(stats["target_std"].max())))

    arch = architecture_check(train_fold, args.seeds)
    arch["torch_version"] = str(torch.__version__)
    arch["numpy_version"] = str(np.__version__)
    arch["cpu_threads"] = int(args.threads)
    arch["sequence_construction_doc"] = (
        "H=32, L=33. For history length m-1=min(t,32): B fills valid positions 0..m-2 with "
        "real history tokens j<t and position m-1 with current_token. A fills positions 0..m-1 "
        "with current_token repeated. Both use the identical mask (1 on 0..m-1), padding after "
        "m is exact zero, and both use the same GRU/head. Only token content differs."
    )
    arch_path = os.path.join(args.out_dir, "architecture_check.json")
    with open(arch_path, "w") as f:
        json.dump(arch, f, indent=2)
    print("[write] %s" % arch_path)

    all_rows = []
    runs = []
    seed_history = {}
    for seed in args.seeds:
        a, b = build_pair(seed)
        by_name = {MODEL_A: a, MODEL_B: b}
        for name in args.models:
            set_seed(seed)
            # The data-order generator is seeded identically for A and B.
            run = train_one(name, seed, by_name[name], train_fold, val_fold, args, args.out_dir)
            all_rows.extend(run["rows"])
            seed_history.setdefault(seed, []).extend(run["rows"])
            runs.append({k: v for k, v in run.items() if k != "rows"})
            del by_name[name]
        del a, b

    out_csv = os.path.join(args.out_dir, "training_history.csv")
    fields = ["model", "seed", "epoch", "train_loss", "val_loss", "best_val", "is_best",
              "wait", "elapsed_s", "n_params"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in all_rows:
            w.writerow({k: row[k] for k in fields})
    for seed in args.seeds:
        p = os.path.join(args.out_dir, "training_history_seed%d.csv" % seed)
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in seed_history.get(seed, []):
                w.writerow({k: row[k] for k in fields})
        print("[write] %s" % p)
    print("[write] %s (%d rows)" % (out_csv, len(all_rows)))

    runs_path = os.path.join(args.out_dir, "training_runs.json")
    with open(runs_path, "w") as f:
        json.dump({"runs": runs}, f, indent=2)
    print("[write] %s" % runs_path)

    parameter_counts = {}
    model_cfg = {}
    for name in args.models:
        rs = [r for r in runs if r["name"] == name]
        parameter_counts[name] = int(rs[0]["n_params"])
        model_cfg[name] = {
            "label": MODEL_LABELS[name],
            "architecture": describe_model(name),
            "n_params": int(rs[0]["n_params"]),
            "seeds": [int(r["seed"]) for r in rs],
            "best_epoch_by_seed": {str(r["seed"]): r["best_epoch"] for r in rs},
            "best_val_loss_by_seed": {str(r["seed"]): r["best_val_loss"] for r in rs},
            "epochs_run_by_seed": {str(r["seed"]): r["epochs_run"] for r in rs},
            "wall_time_s_by_seed": {str(r["seed"]): r["wall_time_s"] for r in rs},
            "checkpoint_sha256_by_seed": {str(r["seed"]): r["checkpoint_sha256"] for r in rs},
        }
    if MODEL_A in parameter_counts and MODEL_B in parameter_counts:
        assert parameter_counts[MODEL_A] == parameter_counts[MODEL_B], "A/B parameter counts differ"
    total_time = float(sum(r["wall_time_s"] for r in runs))
    cfg = {
        "stage": "T2.2.4_matched_history_ablation",
        "single_question": ("After strict architecture matching, does causal history j<t still add "
                            "anything to next_proprio prediction beyond current proprio_t and "
                            "action_applied_t?"),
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
            "history_window": 32,
            "sequence_length": SEQ_LEN,
            "readout_index": SEQ_LEN - 1,
            "token_dim": 96,
            "decision_dim": 36,
            "target_dim": 30,
            "padding_counts_by_fold": man.get("padding_counts"),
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
        "strict_architecture_matching": {
            "shared_modules": "E_proprio(30->64)+ReLU; E_action(6->32)+ReLU; GRU(96->64); head(64->128->30)",
            "same_initial_weights_per_seed": True,
            "state_dict_key_sets_identical": True,
            "parameter_counts_exactly_equal": parameter_counts.get(MODEL_A) == parameter_counts.get(MODEL_B),
            "n_params_a": parameter_counts.get(MODEL_A),
            "n_params_b": parameter_counts.get(MODEL_B),
            "sequence_length": SEQ_LEN,
            "readout_index": SEQ_LEN - 1,
            "model_a_sequence": "L copies of current_token; all L positions valid; no padding",
            "model_b_sequence": ("left-pad if fewer than L-1 prior tokens; real history j<t; "
                                 "current_token always at index L-1"),
            "mask_semantics": ("A all True; B False on leading padding, True on real tokens and current. "
                               "Masks differ by design because A has no padding."),
            "readout_rule": "hidden state at index L-1 in both; x_t is at index L-1 in both",
            "difference": ("token content and B's leading-padding mask; shapes, modules, readout index "
                           "and parameter count are identical"),
        },
        "models": model_cfg,
        "wall_clock_training_seconds": {
            "per_run": {("%s_seed%d" % (r["name"], r["seed"])): r["wall_time_s"] for r in runs},
            "total_all_runs": total_time,
        },
        "training_history_csv": out_csv,
        "training_runs_json": runs_path,
        "architecture_check_json": arch_path,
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
    print("[done] params=%s total_train_s=%.1f" % (json.dumps(parameter_counts), total_time))


if __name__ == "__main__":
    main()
