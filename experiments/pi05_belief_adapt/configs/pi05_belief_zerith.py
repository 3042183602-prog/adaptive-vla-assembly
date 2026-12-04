"""PI05-BELIEF-ADAPT-0 / T1 - the ZERITH pi0.5 LoRA training configuration.

This module ADDS a configuration on top of the pinned official OpenPI checkout
(215abfb217dbac7d5f1273282331b9b1866c0479).  It does not modify any upstream file: it imports the
official classes and composes them.

What is official and unchanged
------------------------------
model        openpi.models.pi0_config.Pi0Config(pi05=True, action_horizon=15) with the two official
             LoRA variants gemma_2b_lora / gemma_300m_lora  ->  exactly the recipe of the upstream
             config "pi0_libero_low_mem_finetune"
freeze       Pi0Config.get_freeze_filter() - the upstream helper.  It freezes every base weight of
             both LLM stacks (the vision-language backbone included) and keeps only the LoRA factors
             trainable.
loader       openpi.training.weight_loaders.CheckpointWeightLoader(<pi05_base>/params): the official
             loader that merges the missing ".*lora.*" tensors from the freshly initialised model
filter       ModelTransformFactory (ResizeImages 224 / TokenizePrompt / PadStatesAndActions 32)
loss         Pi0.compute_loss - the official flow-matching loss
data         LeRobotZerithDataConfig from PI05-ZERITH-ADAPT-0 (LeRobot -> observation, official
             Normalize with the train-only norm stats)

What is chosen here, and why (measured, not invented)
-----------------------------------------------------
action_horizon 15   the M3.11.0 experts act at 15 Hz and the ADAPT-0/1 contract is (15, 6)
batch_size         set from results/budget_probe.json - the largest batch that fits GPU 0 with a
                   measured forward+backward, not from a guess
num_train_steps    from the step time measured in the budget probe and the 4,768-frame train split
lr                 CosineDecaySchedule(peak 5e-5) - the upstream value for pi05_libero finetuning
ema_decay          None - upstream turns EMA off for LoRA finetuning
tests              32 train / 8 val episodes from the frozen splits.json; block B (39 episodes) is
                   never loaded here
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

W = Path.home() / "experiments/pi05_zerith_workspace"
OUT = Path.home() / "experiments/pi05_belief_adapt"
ADAPTER_CFG = Path.home() / "experiments/pi05_zerith_adapter/configs"
PI05_BASE = W / "checkpoints/openpi-assets/checkpoints/pi05_base"
if str(ADAPTER_CFG) not in sys.path:
    sys.path.insert(0, str(ADAPTER_CFG))

import flax.nnx as nnx  # noqa: E402

import pi05_zerith as Z  # noqa: E402  the ADAPT-0 adapter (unchanged)
import openpi.models.pi0_config as pi0_config  # noqa: E402
import openpi.shared.nnx_utils as nnx_utils  # noqa: E402
import openpi.training.config as _config  # noqa: E402
import openpi.training.optimizer as _optimizer  # noqa: E402
import openpi.training.weight_loaders as weight_loaders  # noqa: E402

CONFIG_NAME = "pi05_belief_zerith"
REPO_ID = "zerith/m3_11_0_peg_in_hole_full"
ASSET_ID = "zerith_m3_11_0"
ACTION_HORIZON = 15

# Default schedule; the launcher overrides what the budget probe says.
DEFAULTS = {
    "batch_size": 32,
    "num_train_steps": 3000,
    "warmup_steps": 300,
    "peak_lr": 5e-5,
    "decay_lr": 5e-6,
    "log_interval": 10,
    "val_interval": 250,
    "ckpt_interval": 250,
    "num_workers": 8,
    "seed": 42,
}


def lora_model_config(action_horizon: int = ACTION_HORIZON) -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(
        pi05=True,
        action_horizon=action_horizon,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )


# Path of the SigLIP vision tower inside the parameter tree.
VISION_TOWER_REGEX = ".*PaliGemma/img.*"


def lora_freeze_filter(freeze_vision: bool = True):
    """Which parameters receive no gradient.

    The official helper (Pi0Config.get_freeze_filter) freezes the *language* base weights of both
    Gemma stacks and keeps the LoRA factors trainable.  It does NOT freeze the SigLIP vision tower:
    measured on this checkpoint that leaves 466,957,072 trainable parameters (13.7% of 3.40B),
    almost all of them inside PaliGemma/img.

    The A1 recipe additionally freezes the vision tower, because this task requires the
    vision-language backbone to stay frozen in the first training stage and because 32 episodes
    (4,768 frames) cannot support adapting a 400M-parameter image encoder.  This is a project-side
    filter composition - no upstream file is modified - and both parameter counts are reported.
    """
    base = lora_model_config().get_freeze_filter()
    if not freeze_vision:
        return base
    return nnx.Any(base, nnx_utils.PathRegex(VISION_TOWER_REGEX))


def build_train_config(*, exp_name: str = "lora_a1", freeze_vision: bool = True, batch_size: int | None = None,
                       num_train_steps: int | None = None, warmup_steps: int | None = None,
                       peak_lr: float | None = None, decay_lr: float | None = None,
                       log_interval: int | None = None, val_interval: int | None = None,
                       ckpt_interval: int | None = None, num_workers: int | None = None,
                       seed: int | None = None, checkpoint_base_dir: str | None = None,
                       full_finetune: bool = False,
                       repo_id: str = REPO_ID) -> _config.TrainConfig:
    """The single source of truth for the A1 baseline run."""
    d = dict(DEFAULTS)
    for k, v in (("batch_size", batch_size), ("num_train_steps", num_train_steps),
                 ("warmup_steps", warmup_steps), ("peak_lr", peak_lr), ("decay_lr", decay_lr),
                 ("log_interval", log_interval), ("val_interval", val_interval),
                 ("ckpt_interval", ckpt_interval), ("num_workers", num_workers), ("seed", seed)):
        if v is not None:
            d[k] = v

    if full_finetune:
        # NOT used for A1.  Kept only so the preflight can prove the LoRA filter is not a no-op.
        model = pi0_config.Pi0Config(pi05=True, action_horizon=ACTION_HORIZON)
        freeze = model.get_freeze_filter()
    else:
        model = lora_model_config()
        freeze = lora_freeze_filter(freeze_vision=freeze_vision)

    return _config.TrainConfig(
        name=CONFIG_NAME,
        project_name="pi05_belief_adapt",
        exp_name=exp_name,
        model=model,
        data=Z.LeRobotZerithDataConfig(repo_id=repo_id, camera_slots=("cam_a", "cam_b"),
                                       asset_id=ASSET_ID),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(PI05_BASE / "params")),
        freeze_filter=freeze,
        ema_decay=None,                      # upstream turns EMA off for LoRA finetuning
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=d["warmup_steps"], peak_lr=d["peak_lr"],
            decay_steps=d["num_train_steps"], decay_lr=d["decay_lr"]),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        assets_base_dir=str(W / "assets"),
        checkpoint_base_dir=checkpoint_base_dir or str(OUT / "checkpoints"),
        batch_size=d["batch_size"],
        num_train_steps=d["num_train_steps"],
        log_interval=d["log_interval"],
        save_interval=d["ckpt_interval"],
        keep_period=None,
        overwrite=False,
        resume=False,
        wandb_enabled=False,
        num_workers=d["num_workers"],
        seed=d["seed"],
        fsdp_devices=1,
    )


def register(name: str = CONFIG_NAME, **kw) -> _config.TrainConfig:
    """Make the config visible to the official tyro CLI (openpi/scripts/train.py --config-name ...)."""
    cfg = build_train_config(**kw)
    _config._CONFIGS_DICT[cfg.name] = cfg
    if cfg not in _config._CONFIGS:
        _config._CONFIGS.append(cfg)
    return cfg


if __name__ == "__main__":
    c = build_train_config()
    print("config name      :", c.name)
    print("model            :", c.model)
    print("freeze_filter    :", c.freeze_filter)
    print("weight_loader    :", c.weight_loader)
    print("assets_dirs      :", c.assets_dirs)
    print("checkpoint_dir   :", c.checkpoint_dir)
    print("batch_size       :", c.batch_size, "steps:", c.num_train_steps)
    print("lr               :", c.lr_schedule)
    print("ema_decay        :", c.ema_decay)
    print("data repo_id     :", c.data.repo_id)
