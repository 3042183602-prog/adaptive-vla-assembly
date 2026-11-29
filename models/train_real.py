"""Real-trajectory behavior-cloning entry point.

This is the real-data successor to train_il.py. It requires an on-disk episode
dataset (see real_dataset.py and docs/DATA_CONTRACT.md), performs episode-level
train/val/test splitting, computes action and proprio normalization statistics
from the TRAIN split only, evaluates all three splits every epoch, records
per-group gradient norms, and saves a deployment-compatible checkpoint.

It deliberately does not evaluate assembly success rate. Success-rate claims
require closed-loop Isaac Lab evaluation with enough successful expert data;
that is a separate step (isaac_deploy.py). This script reports MSE/MAE on held
out episodes only.

Ablations (same split, seed, optimizer, epochs, and batch size):
    rgb_proprio            full model
    proprio_only           CNN disabled; visual slot is zeros
    rgb_only               proprio encoder disabled; proprio slot is zeros
    rgb_shuffled_proprio   full model with image<->sample pairing permuted
                           within each split (destroys visual information)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from real_dataset import (
        RealTrajectoryDataset,
        compute_action_stats,
        compute_proprio_stats,
        load_episode_splits,
    )
except ImportError as exc:  # pragma: no cover - clearer failure for missing Agent 3 module
    raise ImportError(
        "real_dataset.py is required; Agent 3 owns the real trajectory dataset interface"
    ) from exc

from isaac_deploy import OFFICIAL_ACTION_CONTRACT, PROPRIO_DIM, describe_proprio_layout
from preprocessing import ObservationPreprocessor
from vision_policy import VisionProprioPolicy

ABLATIONS: dict[str, tuple[bool, bool]] = {
    "rgb_proprio": (True, True),
    "proprio_only": (False, True),
    "rgb_only": (True, False),
    "rgb_shuffled_proprio": (True, True),
}
GRADIENT_GROUPS: "OrderedDict[str, str]" = OrderedDict(
    (
        ("cnn", "vision_encoder."),
        ("proprio_mlp", "proprio_encoder."),
        ("fusion", "fusion."),
        ("action_head", "action_head."),
    )
)


class ShuffledImageDataset(Dataset):
    """Deterministically pair each sample with another image in the same split.

    The permutation never crosses split boundaries, so this ablation cannot
    introduce train/test leakage. It preserves image pixels and batch shape
    while removing the image->action correspondence.
    """

    def __init__(self, base: Dataset, seed: int) -> None:
        self.base = base
        generator = torch.Generator().manual_seed(int(seed))
        self.permutation = torch.randperm(len(base), generator=generator).tolist()
        if len(self.permutation) != len(base):
            raise RuntimeError("permutation length mismatch")

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.base[index])
        other = self.base[self.permutation[index]]
        item["image"] = other["image"]
        return item


def real_collate(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Collate without relying on default handling of string episode ids."""
    if not batch:
        raise ValueError("empty batch")
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "proprio": torch.stack([item["proprio"] for item in batch], dim=0),
        "action": torch.stack([item["action"] for item in batch], dim=0),
        "instruction_id": torch.stack([item["instruction_id"] for item in batch], dim=0),
        "episode_id": [item["episode_id"] for item in batch],
        "step": torch.stack([item["step"] for item in batch], dim=0),
        "success": torch.stack([item["success"] for item in batch], dim=0),
    }


def grad_norm(parameters: Sequence[torch.nn.Parameter]) -> float:
    grads = [parameter.grad.detach() for parameter in parameters if parameter.grad is not None]
    if not grads:
        return 0.0
    squared = [grad.pow(2).sum() for grad in grads]
    return float(torch.sqrt(torch.stack(squared).sum()).item())


def grad_norms_by_group(model: torch.nn.Module) -> dict[str, float]:
    """Separate L2 gradient norms for CNN, proprio MLP, fusion, and head."""
    named = dict(model.named_parameters())
    result: dict[str, float] = {}
    for group, prefix in GRADIENT_GROUPS.items():
        params = [parameter for name, parameter in named.items() if name.startswith(prefix)]
        result[group] = grad_norm(params)
    return result


def _prepare_inputs(
    batch: Mapping[str, Any],
    model: VisionProprioPolicy,
    preprocessor: ObservationPreprocessor,
    device: torch.device,
) -> tuple[Tensor | None, Tensor | None, Tensor, Tensor]:
    images = batch["image"].to(device, non_blocking=True)
    proprio = batch["proprio"].to(device, non_blocking=True)
    actions = batch["action"].to(device, non_blocking=True)
    if actions.ndim != 2 or actions.shape[1] != model.action_dim:
        raise ValueError(f"actions must be [B, {model.action_dim}], got {tuple(actions.shape)}")
    instruction_ids = batch["instruction_id"].to(device=device, dtype=torch.long)
    model_images = preprocessor.process_images(images) if model.use_vision else None
    model_proprio = preprocessor.process_proprio(proprio) if model.use_proprio else None
    return model_images, model_proprio, instruction_ids, actions


@torch.no_grad()
def evaluate_split(
    model: VisionProprioPolicy,
    preprocessor: ObservationPreprocessor,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    squared_sum = 0.0
    absolute_sum = 0.0
    element_count = 0
    sample_count = 0
    for batch in loader:
        model_images, model_proprio, instruction_ids, actions = _prepare_inputs(
            batch, model, preprocessor, device
        )
        predictions = model(model_images, model_proprio, instruction_ids)
        targets = model.normalize(actions)
        squared_sum += float((predictions - targets).pow(2).sum().item())
        absolute_sum += float((predictions - targets).abs().sum().item())
        element_count += targets.numel()
        sample_count += targets.shape[0]
    if sample_count == 0:
        raise RuntimeError("evaluation split is empty")
    return {
        "loss": squared_sum / element_count,
        "mae": absolute_sum / element_count,
        "samples": float(sample_count),
    }


def save_real_checkpoint(
    path: Path,
    *,
    model: VisionProprioPolicy,
    optimizer: torch.optim.Optimizer,
    preprocessor: ObservationPreprocessor,
    ablation: str,
    splits: Mapping[str, Sequence[str]],
    image_size: int,
    epoch: int,
    train_step: int,
    metrics: Mapping[str, Any],
) -> None:
    payload = {
        "format_version": 2,
        "created_by": "train_real.py",
        "model_config": model.model_config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "action_stats": {
            "mean": model.action_mean.detach().cpu().tolist(),
            "std": model.action_std.detach().cpu().tolist(),
            "fit_split": "train",
        },
        "preprocessing": preprocessor.to_dict(),
        "ablation": ablation,
        "image_size": int(image_size),
        "splits": {name: list(ids) for name, ids in splits.items()},
        "proprio_layout": describe_proprio_layout(),
        "action_contract": OFFICIAL_ACTION_CONTRACT,
        "epoch": int(epoch),
        "train_step": int(train_step),
        "metrics": dict(metrics),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-trajectory IL training with episode-level splits")
    parser.add_argument("--root", type=Path, required=True, help="episode dataset root")
    parser.add_argument("--split-file", default="splits.json")
    parser.add_argument("--image-size", type=int, default=64, help="model input size (multiple of 16)")
    parser.add_argument(
        "--dataset-min-image-size",
        type=int,
        default=256,
        help="minimum native image side length in the dataset (target: 256)",
    )
    parser.add_argument("--ablation", choices=tuple(ABLATIONS), default="rgb_proprio")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-shuffle-seed", type=int, default=1234)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=0, help="0 leaves torch default")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "real_runs")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--max-batches", type=int, default=0, help="0 = all; diagnostic/plumbing only")
    parser.add_argument("--min-train-episodes", type=int, default=10)
    parser.add_argument("--allow-small-data", action="store_true", help="explicitly allow fewer than min episodes")
    parser.add_argument(
        "--allow-failed-episodes",
        action="store_true",
        help="allow non-successful episodes in the training split (default: reject)",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive")
    if args.image_size < 16 or args.image_size % 16 != 0:
        raise ValueError("image-size must be a positive multiple of 16")
    if args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    root = Path(args.root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root does not exist: {root}")
    split_list = load_episode_splits(root, split_file=args.split_file)
    splits = {"train": tuple(split_list.train), "val": tuple(split_list.val), "test": tuple(split_list.test)}
    if set(splits["train"]) & set(splits["val"]) or set(splits["train"]) & set(splits["test"]) or set(splits["val"]) & set(splits["test"]):
        raise ValueError("episode splits overlap; refusing to train with leakage")
    if not splits["val"] or not splits["test"]:
        raise ValueError("val and test splits must both be non-empty")
    if len(splits["train"]) < args.min_train_episodes and not args.allow_small_data:
        raise SystemExit(
            f"only {len(splits['train'])} train episodes; minimum is {args.min_train_episodes}. "
            "Do not run a formal capability evaluation with insufficient expert data; "
            "pass --allow-small-data only for plumbing diagnostics."
        )

    use_vision, use_proprio = ABLATIONS[args.ablation]
    base_train = RealTrajectoryDataset(
        root, "train", image_size=args.dataset_min_image_size, split_file=args.split_file
    )
    base_val = RealTrajectoryDataset(
        root, "val", image_size=args.dataset_min_image_size, split_file=args.split_file
    )
    base_test = RealTrajectoryDataset(
        root, "test", image_size=args.dataset_min_image_size, split_file=args.split_file
    )
    if base_train.proprio_dim != PROPRIO_DIM:
        raise ValueError(
            f"dataset proprio_dim={base_train.proprio_dim}, deployment layout requires {PROPRIO_DIM}. "
            "See docs/DATA_CONTRACT.md and isaac_deploy.describe_proprio_layout()."
        )
    if not (base_train.episode_ids and base_val.episode_ids and base_test.episode_ids):
        raise ValueError("each split must contain at least one episode")

    split_successes = {
        "train": tuple(bool(x) for x in getattr(base_train, "episode_successes", ())),
        "val": tuple(bool(x) for x in getattr(base_val, "episode_successes", ())),
        "test": tuple(bool(x) for x in getattr(base_test, "episode_successes", ())),
    }
    if split_successes["train"] and not all(split_successes["train"]) and not args.allow_failed_episodes:
        failed = [
            episode_id
            for episode_id, success in zip(base_train.episode_ids, split_successes["train"])
            if not success
        ]
        raise SystemExit(
            "training split contains non-successful episodes "
            f"{failed}; refuse to train a success-only behavior policy. "
            "Collect successful expert episodes or pass --allow-failed-episodes."
        )

    train_ds: Dataset = base_train
    val_ds: Dataset = base_val
    test_ds: Dataset = base_test
    if args.ablation == "rgb_shuffled_proprio":
        train_ds = ShuffledImageDataset(base_train, args.image_shuffle_seed + 1)
        val_ds = ShuffledImageDataset(base_val, args.image_shuffle_seed + 2)
        test_ds = ShuffledImageDataset(base_test, args.image_shuffle_seed + 3)

    action_mean, action_std = compute_action_stats(base_train)
    proprio_mean, proprio_std = compute_proprio_stats(base_train)
    preprocessor = ObservationPreprocessor.from_train_stats(
        image_size=args.image_size,
        proprio_mean=proprio_mean,
        proprio_std=proprio_std,
    )

    model = VisionProprioPolicy(
        image_size=args.image_size,
        proprio_dim=base_train.proprio_dim,
        num_instructions=4,
        use_vision=use_vision,
        use_proprio=use_proprio,
    )
    model.set_action_stats(action_mean, action_std)
    device = torch.device(args.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=real_collate,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=real_collate,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=real_collate,
        pin_memory=device.type == "cuda",
    )

    run_name = args.run_name or f"real_{args.ablation}"
    run_dir = Path(args.out_dir) / run_name
    if run_dir.exists() and any(run_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"run directory exists: {run_dir}; pass --overwrite or choose --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, Any] = {
        "format": "real_il_metrics_v1",
        "created_by": "train_real.py",
        "dataset_root": str(root.resolve()),
        "ablation": args.ablation,
        "use_vision": use_vision,
        "use_proprio": use_proprio,
        "image_size": args.image_size,
        "dataset_min_image_size": args.dataset_min_image_size,
        "device": str(device),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "loss": "MSE normalized action; per-dimension action normalization uses train mean/std",
        "proprio_layout": describe_proprio_layout(),
        "action_contract": OFFICIAL_ACTION_CONTRACT,
        "splits": {
            "train": list(splits["train"]),
            "val": list(splits["val"]),
            "test": list(splits["test"]),
        },
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "episode_successes": {name: list(values) for name, values in split_successes.items()},
        "success_counts": {
            name: {"successful": sum(values), "total": len(values)}
            for name, values in split_successes.items()
        },
        "action_stats": {"mean": action_mean.tolist(), "std": action_std.tolist(), "fit_split": "train"},
        "proprio_stats": {"mean": proprio_mean.tolist(), "std": proprio_std.tolist(), "fit_split": "train"},
        "train_samples": len(base_train),
        "val_samples": len(base_val),
        "test_samples": len(base_test),
        "gradient_groups": list(GRADIENT_GROUPS),
        "history": [],
        "formal_capability_evaluation": False,
    }

    best_val_loss = math.inf
    best_epoch = -1
    global_step = 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss_sum = 0.0
        epoch_loss_count = 0
        group_values: dict[str, list[float]] = {name: [] for name in GRADIENT_GROUPS}
        for batch_index, batch in enumerate(train_loader):
            if args.max_batches and batch_index >= args.max_batches:
                break
            model_images, model_proprio, instruction_ids, actions = _prepare_inputs(
                batch, model, preprocessor, device
            )
            optimizer.zero_grad(set_to_none=True)
            predictions = model(model_images, model_proprio, instruction_ids)
            targets = model.normalize(actions)
            loss = F.mse_loss(predictions, targets)
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"non-finite train loss at epoch {epoch}, batch {batch_index}")
            loss.backward()
            group_norms = grad_norms_by_group(model)
            for name, value in group_norms.items():
                group_values[name].append(value)
            optimizer.step()
            global_step += 1
            epoch_loss_sum += float(loss.item())
            epoch_loss_count += 1
        if epoch_loss_count == 0:
            raise RuntimeError("no training batches; check --max-batches and dataset")

        train_eval = evaluate_split(model, preprocessor, train_loader, device)
        val_eval = evaluate_split(model, preprocessor, val_loader, device)
        test_eval = evaluate_split(model, preprocessor, test_loader, device)
        group_summary = {}
        for name, values in group_values.items():
            group_summary[name] = {
                "mean": sum(values) / len(values) if values else 0.0,
                "last": values[-1] if values else 0.0,
                "max": max(values) if values else 0.0,
            }
        record = {
            "epoch": epoch,
            "train_loss": epoch_loss_sum / epoch_loss_count,
            "train_eval": train_eval,
            "val": val_eval,
            "test": test_eval,
            "grad_norms_by_group": group_summary,
            "seconds": round(time.time() - start, 3),
        }
        metrics["history"].append(record)
        print(
            f"epoch={epoch} train_loss={record['train_loss']:.6f} "
            f"val_loss={val_eval['loss']:.6f} test_loss={test_eval['loss']:.6f} "
            f"grad_cnn={group_summary['cnn']['mean']:.6g} "
            f"grad_proprio={group_summary['proprio_mlp']['mean']:.6g} "
            f"grad_fusion={group_summary['fusion']['mean']:.6g} "
            f"grad_head={group_summary['action_head']['mean']:.6g}"
        )
        if val_eval["loss"] < best_val_loss:
            best_val_loss = val_eval["loss"]
            best_epoch = epoch
            metrics["best_epoch"] = best_epoch
            save_real_checkpoint(
                run_dir / "ckpt_best.pt",
                model=model,
                optimizer=optimizer,
                preprocessor=preprocessor,
                ablation=args.ablation,
                splits=splits,
                image_size=args.image_size,
                epoch=epoch,
                train_step=global_step,
                metrics=metrics,
            )
        save_real_checkpoint(
            run_dir / "ckpt_last.pt",
            model=model,
            optimizer=optimizer,
            preprocessor=preprocessor,
            ablation=args.ablation,
            splits=splits,
            image_size=args.image_size,
            epoch=epoch,
            train_step=global_step,
            metrics=metrics,
        )
        (run_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    metrics["best_val_loss"] = best_val_loss
    metrics["best_epoch"] = best_epoch
    metrics["run_dir"] = str(run_dir.resolve())
    metrics["checkpoint_best"] = str((run_dir / "ckpt_best.pt").resolve())
    metrics["checkpoint_last"] = str((run_dir / "ckpt_last.pt").resolve())
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"metrics={run_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
