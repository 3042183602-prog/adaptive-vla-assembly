"""Behavior-cloning smoke trainer for the vision-proprio-instruction policy.

The smoke mode is deliberately self-contained: it builds random synthetic
tensors on CPU, runs a forward pass + backward pass with batch size 8, applies
AdamW to MSE loss on normalized actions, saves a checkpoint, reloads it, and
writes a machine-readable metrics JSON file.

Reproducible smoke command (run from this directory):

    /srv/drone/Desktop/零次方/zerith_h1_mujoco/.venv/bin/python train_il.py \
        --smoke --seed 0 --steps 50 --batch-size 8 --device cpu
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

# Make direct execution (python train_il.py) and package imports work.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from vision_policy import VisionProprioPolicy
except ImportError:  # pragma: no cover - only used for package-style imports
    from .vision_policy import VisionProprioPolicy


ACTION_MEAN = (0.0, 0.01, -0.01, 0.0, 0.0, 0.0)
ACTION_STD = (0.20, 0.15, 0.20, 0.10, 0.10, 0.08)
TARGET_RULE = "raw_action = mean + std * (0.6 * proprio[:, :6] + 0.25 * normal)"


def _make_synthetic_batch(
    batch_size: int,
    proprio_dim: int,
    num_instructions: int,
    generator: torch.Generator,
    device: torch.device,
) -> dict[str, Tensor]:
    """Create one reproducible synthetic batch.

    Images are independent Gaussian RGB tensors, proprioception is Gaussian,
    and the target action has a learnable linear dependence on the first six
    proprio dimensions plus Gaussian noise. This gives the smoke run a real
    signal without requiring Isaac Lab, a robot, or a dataset.
    """
    images = torch.randn(
        batch_size, 3, 64, 64, generator=generator, dtype=torch.float32
    ).to(device)
    proprio = torch.randn(
        batch_size, proprio_dim, generator=generator, dtype=torch.float32
    ).to(device)
    instruction_ids = torch.randint(
        0, num_instructions, (batch_size,), generator=generator
    ).to(device=device, dtype=torch.long)

    normalized_signal = 0.6 * proprio[:, :6] + 0.25 * torch.randn(
        batch_size, 6, generator=generator, dtype=torch.float32
    ).to(device)
    mean = torch.tensor(ACTION_MEAN, dtype=torch.float32, device=device).view(1, 6)
    std = torch.tensor(ACTION_STD, dtype=torch.float32, device=device).view(1, 6)
    raw_actions = mean + std * normalized_signal

    return {
        "images": images,
        "proprio": proprio,
        "instruction_ids": instruction_ids,
        "raw_actions": raw_actions,
    }


def _batch_targets(model: VisionProprioPolicy, batch: dict[str, Tensor]) -> Tensor:
    return model.normalize(batch["raw_actions"])


@torch.no_grad()
def evaluate_loss(model: VisionProprioPolicy, batch: dict[str, Tensor]) -> float:
    """MSE on normalized actions for a fixed evaluation batch."""
    model.eval()
    predictions = model(batch["images"], batch["proprio"], batch["instruction_ids"])
    loss = F.mse_loss(predictions, _batch_targets(model, batch))
    model.train()
    if not math.isfinite(float(loss.item())):
        raise RuntimeError("non-finite evaluation loss")
    return float(loss.item())


def global_grad_norm(model: torch.nn.Module) -> float:
    """L2 norm over all parameter gradients present after backward()."""
    squared = [parameter.grad.detach().pow(2).sum() for parameter in model.parameters() if parameter.grad is not None]
    if not squared:
        return 0.0
    return float(torch.sqrt(torch.stack(squared).sum()).item())


def _state_snapshot(model: torch.nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _max_abs_parameter_delta(model: torch.nn.Module, initial_state: dict[str, Tensor]) -> float:
    deltas = []
    for name, parameter in model.named_parameters():
        if name not in initial_state:
            raise KeyError(f"missing initial parameter {name}")
        deltas.append((parameter.detach() - initial_state[name]).abs().max().item())
    if not deltas:
        raise RuntimeError("model has no trainable parameters")
    return float(max(deltas))


def _max_abs_state_dict_delta(model: torch.nn.Module, initial_state: dict[str, Tensor]) -> float:
    current = model.state_dict()
    if set(current) != set(initial_state):
        raise RuntimeError("state_dict keys changed during training")
    return float(max((current[name].detach() - initial_state[name]).abs().max().item() for name in current))


def save_checkpoint(
    path: Path,
    model: VisionProprioPolicy,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    learning_rate: float,
    weight_decay: float,
) -> None:
    """Save model, optimizer, model config, and action statistics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "model_class": "VisionProprioPolicy",
        "model_config": model.model_config,
        "model_state_dict": model.state_dict(),
        "optimizer": {
            "name": "AdamW",
            "learning_rate": float(learning_rate),
            "weight_decay": float(weight_decay),
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "train_step": int(step),
        "action_stats": {
            "mean": model.action_mean.detach().cpu().tolist(),
            "std": model.action_std.detach().cpu().tolist(),
        },
    }
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    device: torch.device | str = "cpu",
) -> tuple[VisionProprioPolicy, torch.optim.Optimizer | None, dict[str, Any]]:
    """Rebuild a model and optional optimizer from a checkpoint."""
    loaded = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(loaded, dict):
        raise TypeError("checkpoint must contain a dictionary payload")
    config = loaded.get("model_config")
    if not isinstance(config, dict):
        raise KeyError("checkpoint is missing model_config")
    model = VisionProprioPolicy(**config)
    model.load_state_dict(loaded["model_state_dict"])
    model.to(device)
    model.eval()

    optimizer = None
    optimizer_state = loaded.get("optimizer_state_dict")
    if optimizer_state is not None:
        optimizer_config = loaded.get("optimizer", {})
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(optimizer_config.get("learning_rate", 1e-3)),
            weight_decay=float(optimizer_config.get("weight_decay", 1e-4)),
        )
        optimizer.load_state_dict(optimizer_state)
    return model, optimizer, loaded


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Small IL trainer with a reproducible smoke mode")
    parser.add_argument("--smoke", action="store_true", help="use smoke artifact names and summary output")
    parser.add_argument("--steps", type=int, default=50, help="number of optimizer steps (default: 50)")
    parser.add_argument("--batch-size", type=int, default=8, help="batch size (default: 8)")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate (default: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4)")
    parser.add_argument("--seed", type=int, default=0, help="global and data-generator seed (default: 0)")
    parser.add_argument("--proprio-dim", type=int, default=8)
    parser.add_argument("--action-dim", type=int, default=6)
    parser.add_argument("--num-instructions", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="torch device (default: cpu)")
    parser.add_argument("--num-threads", type=int, default=1, help="torch CPU threads (default: 1 for determinism)")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--ckpt-name", default=None)
    parser.add_argument("--metrics-name", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.action_dim != 6:
        raise ValueError("this smoke pipeline expects --action-dim 6")
    if args.proprio_dim < 6:
        raise ValueError("--proprio-dim must be at least 6 for the synthetic target rule")

    torch.set_num_threads(max(1, int(args.num_threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Safe when another torch operation has already initialized inter-op parallelism.
        pass
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    model = VisionProprioPolicy(
        proprio_dim=args.proprio_dim,
        action_dim=args.action_dim,
        num_instructions=args.num_instructions,
    )
    model.set_action_stats(ACTION_MEAN, ACTION_STD)
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    eval_batch = _make_synthetic_batch(
        args.batch_size,
        args.proprio_dim,
        args.num_instructions,
        torch.Generator(device="cpu").manual_seed(args.seed + 10_000),
        device,
    )
    train_generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    initial_state = _state_snapshot(model)
    initial_loss = evaluate_loss(model, eval_batch)

    grad_norms: list[float] = []
    for step in range(1, args.steps + 1):
        batch = _make_synthetic_batch(
            args.batch_size,
            args.proprio_dim,
            args.num_instructions,
            train_generator,
            device,
        )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        predictions = model(batch["images"], batch["proprio"], batch["instruction_ids"])
        target = _batch_targets(model, batch)
        loss = F.mse_loss(predictions, target)
        if not math.isfinite(float(loss.item())):
            raise RuntimeError(f"non-finite training loss at step {step}")
        loss.backward()

        grad_norm = global_grad_norm(model)
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"non-finite gradient norm at step {step}")
        grad_norms.append(grad_norm)
        optimizer.step()

    final_loss = evaluate_loss(model, eval_batch)
    max_abs_parameter_delta = _max_abs_parameter_delta(model, initial_state)
    max_abs_state_dict_delta = _max_abs_state_dict_delta(model, initial_state)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = args.ckpt_name or ("ckpt_smoke.pt" if args.smoke else "ckpt_il.pt")
    metrics_name = args.metrics_name or ("smoke_metrics.json" if args.smoke else "train_metrics.json")
    ckpt_path = out_dir / ckpt_name
    metrics_path = out_dir / metrics_name

    model.eval()
    with torch.no_grad():
        pre_save_outputs = model(
            eval_batch["images"], eval_batch["proprio"], eval_batch["instruction_ids"]
        ).detach().cpu().clone()

    save_checkpoint(
        ckpt_path,
        model,
        optimizer,
        step=args.steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
    )
    loaded_model, loaded_optimizer, checkpoint = load_checkpoint(ckpt_path, device=device)
    with torch.no_grad():
        reloaded_outputs = loaded_model(
            eval_batch["images"], eval_batch["proprio"], eval_batch["instruction_ids"]
        ).detach().cpu()

    outputs_identical = bool(torch.equal(pre_save_outputs, reloaded_outputs))
    max_abs_output_diff = float((pre_save_outputs - reloaded_outputs).abs().max().item())
    loaded_state = loaded_model.state_dict()
    saved_state = model.state_dict()
    state_dict_identical = bool(
        set(loaded_state) == set(saved_state)
        and all(torch.equal(loaded_state[name], saved_state[name]) for name in saved_state)
    )

    if not outputs_identical:
        raise RuntimeError(
            f"checkpoint reload changed outputs: max_abs_output_diff={max_abs_output_diff}"
        )
    if not state_dict_identical:
        raise RuntimeError("checkpoint reload changed the model state_dict")

    param_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    metrics: dict[str, Any] = {
        "run": {
            "mode": "smoke" if args.smoke else "synthetic_il",
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "device": str(device),
            "seed": args.seed,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "optimizer": "AdamW",
            "learning_rate": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "loss": "MSE(predicted normalized actions, target normalized actions)",
            "deterministic_algorithms": True,
            "num_threads": torch.get_num_threads(),
        },
        "model": model.model_config,
        "parameter_count": int(param_count),
        "trainable_parameter_count": int(trainable_count),
        "data": {
            "kind": "synthetic",
            "images_shape": list(eval_batch["images"].shape),
            "proprio_shape": list(eval_batch["proprio"].shape),
            "instruction_ids_shape": list(eval_batch["instruction_ids"].shape),
            "actions_shape": list(eval_batch["raw_actions"].shape),
            "action_mean": list(ACTION_MEAN),
            "action_std": list(ACTION_STD),
            "target_rule": TARGET_RULE,
        },
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_delta": initial_loss - final_loss,
        "max_abs_parameter_delta": max_abs_parameter_delta,
        "max_abs_state_dict_delta": max_abs_state_dict_delta,
        "grad_norm_first": grad_norms[0],
        "grad_norm_last": grad_norms[-1],
        "grad_norm_min": min(grad_norms),
        "grad_norm_max": max(grad_norms),
        "grad_norm_mean": sum(grad_norms) / len(grad_norms),
        "all_grad_norms_nonzero": all(norm > 0.0 for norm in grad_norms),
        "nonzero_grad_steps": sum(1 for norm in grad_norms if norm > 0.0),
        "grad_norms": grad_norms,
        "checkpoint": {
            "path": str(ckpt_path),
            "train_step": checkpoint.get("train_step"),
            "reloaded": True,
            "outputs_identical": outputs_identical,
            "max_abs_output_diff": max_abs_output_diff,
            "state_dict_identical": state_dict_identical,
            "optimizer_state_loaded": loaded_optimizer is not None,
        },
    }
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"mode={'smoke' if args.smoke else 'synthetic_il'} steps={args.steps} batch_size={args.batch_size}")
    print(f"initial_loss={initial_loss:.9f}")
    print(f"final_loss={final_loss:.9f}")
    print(f"loss_delta={initial_loss - final_loss:.9f}")
    print(
        "grad_norm first/last/min/max/mean="
        f"{grad_norms[0]:.9f}/{grad_norms[-1]:.9f}/{min(grad_norms):.9f}/"
        f"{max(grad_norms):.9f}/{sum(grad_norms) / len(grad_norms):.9f}"
    )
    print(f"all_grad_norms_nonzero={metrics['all_grad_norms_nonzero']}")
    print(f"max_abs_parameter_delta={max_abs_parameter_delta:.9e}")
    print(f"max_abs_state_dict_delta={max_abs_state_dict_delta:.9e}")
    print(f"parameter_count={param_count} trainable={trainable_count}")
    print(
        f"checkpoint={ckpt_path} outputs_identical={outputs_identical} "
        f"max_abs_output_diff={max_abs_output_diff:.9e}"
    )
    print(f"metrics_json={metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
