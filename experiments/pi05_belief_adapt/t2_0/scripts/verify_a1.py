#!/usr/bin/env python3
"""T2.0 - confirm the A1 baseline that every later experiment is compared against.

Checks on the real artefact: checkpoint path, per-file SHA256, freeze configuration (LoRA filter and
whether the SigLIP vision tower is frozen), parameter counts, restorability of the val-selected
checkpoint, and that it produces finite actions on a real training observation.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

OUT = Path.home() / "experiments/pi05_belief_adapt"
sys.path.insert(0, str(OUT / "scripts"))
sys.path.insert(0, str(OUT / "configs"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import openpi.shared.nnx_utils as nnx_utils  # noqa: E402
import openpi.training.data_loader as _data_loader  # noqa: E402
import openpi.training.sharding as _sharding  # noqa: E402
import openpi_train_util as U  # noqa: E402
import pi05_belief_zerith as CFG  # noqa: E402


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    rep = {"milestone": "T2.0", "purpose": "confirm the A1 baseline before any belief work"}
    cfg_yaml = yaml.safe_load((OUT / "configs/train_a1.yaml").read_text())
    rep["a1_run"] = json.loads((OUT / "results/train_summary_lora_a1.json").read_text())

    ck = OUT / "checkpoints/pi05_belief_zerith/lora_a1_best"
    rep["checkpoint"] = {"dir": str(ck), "exists": ck.is_dir(), "files": []}
    for p in sorted(ck.rglob("*")):
        if p.is_file():
            rep["checkpoint"]["files"].append({"path": str(p.relative_to(ck)),
                                               "bytes": p.stat().st_size, "sha256": sha256(p)})
    rep["checkpoint"]["n_files"] = len(rep["checkpoint"]["files"])
    rep["checkpoint"]["total_bytes"] = sum(f["bytes"] for f in rep["checkpoint"]["files"])

    config = CFG.build_train_config(exp_name="t2_verify", batch_size=32, num_workers=0,
                                    num_train_steps=3000,
                                    repo_id=cfg_yaml["data"]["train_repo"])
    mesh = U.make_mesh(1)
    ds = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    state, _ = U.init_train_state(config, jax.random.key(0), mesh, resume=False)
    jax.block_until_ready(state)
    preport = U.param_report(config, state.params)
    rep["freeze_configuration"] = {
        "freeze_filter": str(config.freeze_filter),
        "model": str(config.model),
        "trainable_parameters": preport["n_params_trainable"],
        "frozen_parameters": preport["n_params_frozen"],
        "trainable_fraction": preport["trainable_fraction"],
        "lora_parameters": preport["n_params_trainable_lora"],
        "other_trainable_parameters": preport["n_params_trainable_other"],
        "vision_tower_frozen": preport["vision_tower_frozen"],
        "n_vision_tower_tensors_trainable": preport["n_vision_tower_tensors_trainable"],
    }
    mgr = U.make_manager(ck, max_to_keep=1)
    steps = tuple(mgr.all_steps())
    st2, _ = U.restore_lora(mgr, state, config, step=max(steps) if steps else None,
                            include_opt_state=False)
    jax.block_until_ready(st2)
    mgr.close()
    rep["restore"] = {"available_steps": list(steps), "restored_step": int(st2.step),
                      "matches_reported_best_step": int(st2.step) == int(rep["a1_run"]["best_step"])}

    loader = _data_loader.create_data_loader(config, sharding=ds, shuffle=False, num_batches=1)
    obs, _act = next(iter(loader))
    model = nnx_utils.module_jit(__import__("flax.nnx", fromlist=["nnx"]).merge(
        st2.model_def, st2.params).sample_actions)
    noise = jax.random.normal(jax.random.key(1234), (32, config.model.action_horizon,
                                                     config.model.action_dim))
    with _sharding.set_mesh(mesh):
        out = model(jax.random.key(7), obs, noise=noise)
        jax.block_until_ready(out)
    arr = np.asarray(out, dtype=np.float32)
    rep["inference"] = {"actions_shape": list(arr.shape), "has_nan": bool(np.isnan(arr).any()),
                        "has_inf": bool(np.isinf(arr).any()), "min": float(arr.min()),
                        "max": float(arr.max()),
                        "first_action_head": arr[0, 0, :6].tolist()}
    (OUT / "t2_0/results/a1_checkpoint_verification.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "t2_0/results/a1_checkpoint_verification.json").write_text(
        json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("freeze_configuration", "restore", "inference")},
                     indent=1)[:2500])
    print("checkpoint files:", rep["checkpoint"]["n_files"], "bytes:", rep["checkpoint"]["total_bytes"])
    print("WROTE", OUT / "t2_0/results/a1_checkpoint_verification.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
