"""Run the four visual-ablation arms with an identical budget and split.

Modes:
    rgb_proprio
    proprio_only
    rgb_only
    rgb_shuffled_proprio

The script shells out to train_real.py for each arm. It does not evaluate
closed-loop success and does not claim capability from validation MSE. Use
the resulting checkpoints only for the controlled representation comparison:
if full RGB+proprio is no better than shuffled-RGB and proprio-only, the policy
is not demonstrably using vision.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

ABLATIONS = ("rgb_proprio", "proprio_only", "rgb_only", "rgb_shuffled_proprio")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled visual ablations for the real IL policy")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split-file", default="splits.json")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-shuffle-seed", type=int, default=1234)
    parser.add_argument("--min-train-episodes", type=int, default=10)
    parser.add_argument("--allow-small-data", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "real_runs")
    parser.add_argument("--run-prefix", default="ablation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    commands: list[list[str]] = []
    for ablation in ABLATIONS:
        run_name = f"{args.run_prefix}_{ablation}"
        command = [
            sys.executable,
            str(Path(__file__).resolve().parent / "train_real.py"),
            "--root",
            str(args.root),
            "--split-file",
            args.split_file,
            "--image-size",
            str(args.image_size),
            "--ablation",
            ablation,
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--learning-rate",
            str(args.learning_rate),
            "--weight-decay",
            str(args.weight_decay),
            "--seed",
            str(args.seed),
            "--image-shuffle-seed",
            str(args.image_shuffle_seed),
            "--device",
            args.device,
            "--out-dir",
            str(out_dir),
            "--run-name",
            run_name,
            "--min-train-episodes",
            str(args.min_train_episodes),
        ]
        if args.allow_small_data:
            command.append("--allow-small-data")
        if args.overwrite:
            command.append("--overwrite")
        commands.append(command)
        if args.dry_run:
            continue
        print("RUN", " ".join(command), flush=True)
        subprocess.run(command, check=True)
        metrics_path = out_dir / run_name / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        history = metrics.get("history", [])
        last = history[-1] if history else {}
        results[ablation] = {
            "run_name": run_name,
            "use_vision": metrics.get("use_vision"),
            "use_proprio": metrics.get("use_proprio"),
            "best_epoch": metrics.get("best_epoch"),
            "best_val_loss": metrics.get("best_val_loss"),
            "last_train_eval": last.get("train_eval"),
            "last_val": last.get("val"),
            "last_test": last.get("test"),
            "last_grad_norms_by_group": last.get("grad_norms_by_group"),
            "checkpoint_best": metrics.get("checkpoint_best"),
            "checkpoint_last": metrics.get("checkpoint_last"),
        }

    if args.dry_run:
        print(json.dumps({"commands": commands}, indent=2))
        return 0

    summary = {
        "format": "visual_ablation_summary_v1",
        "dataset_root": str(Path(args.root).resolve()),
        "split_file": args.split_file,
        "common_budget": {
            "image_size": args.image_size,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "image_shuffle_seed": args.image_shuffle_seed,
        },
        "results": results,
        "caveat": (
            "These are held-out behavior-cloning losses, not assembly success. "
            "Do not claim policy capability or visual grounding from this table alone; "
            "a full-vs-shuffled-vs-proprio-only comparison must be interpreted with "
            "confidence intervals and, when data is sufficient, closed-loop Isaac Lab episodes."
        ),
    }
    summary_path = out_dir / f"{args.run_prefix}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
