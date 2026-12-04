"""PI05-BELIEF-ADAPT-0 / T1 - helpers that wrap the PINNED official OpenPI training code.

The official entry point (scripts/train.py of the pinned checkout) is loaded as a module BY PATH and
its functions are used unchanged:
    init_train_state()   official: model init, weight load + validation, freeze/trainable filters,
                         EMA setup, sharding
    train_step()         official: flow-matching loss, gradient of the trainable subset only,
                         optax update, EMA update, loss/grad_norm/param_norm
Nothing upstream is edited.  What is added here (project side only):
    * a LoRA-only checkpoint (the official saver always writes the FULL 3.35B params, 6.7 GB per
      checkpoint, which does not fit in the 26 GB of free disk this machine has)
    * a deterministic validation loss (the official script has no validation at all)
"""
from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import flax.traverse_util
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

REPO = Path.home() / "experiments/pi05_bootstrap/repos/openpi"
CACHE = Path.home() / "experiments/pi05_belief_adapt/cache/jax"


def enable_compile_cache() -> str:
    """Turn on the JAX persistent compilation cache.

    The pi0.5 training step is a 3.35B-parameter graph and its XLA compilation is single threaded and
    takes several minutes on this machine.  Without the cache every process (preflight, budget probe,
    training, evaluation) pays that cost again for the same shapes; with it, only the first process
    does.  This changes no numerics - it only reuses compiled executables.
    """
    import jax
    CACHE.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(CACHE))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    return str(CACHE)


def load_official_train():
    name = "official_openpi_train"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts/train.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


OFFICIAL = load_official_train()
COMPILE_CACHE_DIR = enable_compile_cache()
init_train_state = OFFICIAL.init_train_state
train_step = OFFICIAL.train_step


def make_mesh(fsdp_devices: int = 1):
    from openpi.training import sharding
    return sharding.make_mesh(fsdp_devices)


# ---------------------------------------------------------------- parameter bookkeeping
def flat_pure(state_or_dict) -> dict:
    """nnx.State -> flat {path: array}.  Uses the same State.to_pure_dict() call as the official
    scripts/train.py."""
    if isinstance(state_or_dict, nnx.State):
        state_or_dict = state_or_dict.to_pure_dict()
    return flax.traverse_util.flatten_dict(state_or_dict, sep="/")


def param_report(config, params: nnx.State) -> dict:
    """How many tensors/parameters are frozen, how many are trainable, which ones."""
    trainable = params.filter(config.trainable_filter)
    frozen = params.filter(nnx.All(nnx.Param, nnx.Not(config.trainable_filter)))
    ft = flat_pure(trainable)
    ff = flat_pure(frozen)
    n_t = sum(int(np.prod(v.shape)) for v in ft.values())
    n_f = sum(int(np.prod(v.shape)) for v in ff.values())
    lora_b = {k: v for k, v in ft.items() if "lora_b" in k}
    lora_a = {k: v for k, v in ft.items() if "lora_a" in k}
    n_lora = sum(int(np.prod(v.shape)) for k, v in ft.items() if "lora" in k)
    other = {k: v for k, v in ft.items() if "lora" not in k}
    vision_trainable = [k for k in ft if "PaliGemma/img" in k]
    return {
        "n_params_trainable_lora": n_lora,
        "n_params_trainable_other": n_t - n_lora,
        "n_tensors_trainable_other": len(other),
        "other_trainable_keys": sorted(other)[:40],
        "n_vision_tower_tensors_trainable": len(vision_trainable),
        "vision_tower_frozen": len(vision_trainable) == 0,
        "n_tensors_total": len(flat_pure(params)),
        "n_tensors_trainable": len(ft),
        "n_tensors_frozen": len(ff),
        "n_params_trainable": n_t,
        "n_params_frozen": n_f,
        "trainable_fraction": n_t / max(1, n_t + n_f),
        "trainable_bytes_bf16": int(n_t * 2),
        "n_lora_a": len(lora_a),
        "n_lora_b": len(lora_b),
        "all_trainable_are_lora": all("lora" in k for k in ft),
        "example_trainable_keys": sorted(ft)[:6],
        "lora_b_abs_mean": float(np.mean([float(jnp.abs(v).mean()) for v in lora_b.values()])),
        "lora_a_abs_mean": float(np.mean([float(jnp.abs(v).mean()) for v in lora_a.values()])),
    }


# ---------------------------------------------------------------- LoRA-only checkpointing
@dataclasses.dataclass
class LoraCheckpoint:
    """Only what training changes: the LoRA factors and the optimizer state that belongs to them.

    The frozen 3.35B parameters are NOT copied into the checkpoint: they are deterministic given the
    pinned pi05_base checkpoint + the pinned model config, and the preflight proves that a restored
    state is bit-identical to the uninterrupted one.
    """

    @staticmethod
    def items(train_state, config, step: int, include_opt_state: bool = True) -> dict:
        with jax.transfer_guard("allow"):
            params = {k: np.asarray(v) for k, v in flat_pure(train_state.params.filter(config.trainable_filter)).items()}
        # orbax's standard handler accepts arrays, not numpy scalars: keep the step as a 0-d array
        out = {"step": np.asarray(step, dtype=np.int64), "lora_params_flat": params}
        # The AdamW moments are two fp32 tensors per trainable parameter and are what make a
        # checkpoint large.  Only the resume slot needs them; the "best validation" slot is used for
        # evaluation and needs the parameters alone.
        if include_opt_state:
            out["opt_state"] = jax.device_get(train_state.opt_state)
        return out


def save_lora(manager: ocp.CheckpointManager, train_state, config, step: int,
              include_opt_state: bool = True):
    # The checkpoint payload is ONE pytree (a dict), so it has to be passed as a single item through
    # ocp.args.StandardSave; passing the dict positionally makes orbax read its keys as item names.
    manager.save(step, args=ocp.args.StandardSave(
        LoraCheckpoint.items(train_state, config, step, include_opt_state=include_opt_state)))


def restore_lora(manager: ocp.CheckpointManager, train_state, config, step: int | None = None,
                 include_opt_state: bool = True):
    """Restore into a freshly initialised train state whose frozen params come from pi05_base."""
    ref = LoraCheckpoint.items(train_state, config, 0, include_opt_state=include_opt_state)
    restored = manager.restore(step, args=ocp.args.StandardRestore(ref))
    flat = restored["lora_params_flat"]
    pure = flax.traverse_util.unflatten_dict({k: jnp.asarray(v) for k, v in flat.items()}, sep="/")
    train_state.params.replace_by_pure_dict(pure)
    if not include_opt_state:
        return dataclasses.replace(train_state, step=int(restored["step"])), restored
    return dataclasses.replace(train_state, step=int(restored["step"]),
                               opt_state=restored["opt_state"]), restored


def make_manager(ckpt_dir, max_to_keep: int = 4) -> ocp.CheckpointManager:
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # No item_handlers -> single-item mode: the whole payload is ONE pytree, saved with
    # ocp.args.StandardSave(item) and restored with ocp.args.StandardRestore(reference).
    return ocp.CheckpointManager(
        ckpt_dir,
        options=ocp.CheckpointManagerOptions(max_to_keep=max_to_keep, create=True),
    )


# ---------------------------------------------------------------- validation loss
def make_val_loss_fn(config):
    """Mean flow-matching loss over a fixed, deterministic set of validation batches.

    Same loss function as training (official Pi0.compute_loss), but with a FIXED noise key per batch
    so that the value is comparable across steps and across checkpoints; the model is put in eval
    mode (compute_loss(..., train=False)).
    """
    import openpi.shared.array_typing as at

    @at.typecheck
    def loss_fn(model, rng, observation, actions):
        return jnp.mean(model.compute_loss(rng, observation, actions, train=False))

    def step(state, batch, rng):
        model = nnx.merge(state.model_def, state.params)
        model.eval()
        return loss_fn(model, rng, *batch)

    return jax.jit(step, static_argnums=())


def val_rng(seed: int, batch_index: int):
    return jax.random.fold_in(jax.random.key(seed + 7919), batch_index)
