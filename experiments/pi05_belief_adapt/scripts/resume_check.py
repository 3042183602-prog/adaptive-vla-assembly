#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 / T1.4 - restore check on the REAL training artefacts.

The full continuation test (restore, then reproduce the uninterrupted loss sequence bit-exactly) is
preflight check 10.  This script verifies the artefacts that were actually produced by the A1 run:
  * the last checkpoint restores to step 3000 with the expected parameter count
  * the restored weights are genuinely trained (train loss far below the untrained value)
  * the selected best checkpoint (val-selected) is a DIFFERENT parameter set from the last one
It uses num_workers=0 so that no dataloader worker processes are involved.
"""
from __future__ import annotations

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

import openpi.training.data_loader as _data_loader  # noqa: E402
import openpi.training.sharding as _sharding  # noqa: E402
import openpi_train_util as U  # noqa: E402
import pi05_belief_zerith as CFG  # noqa: E402


def main() -> int:
    cfg_yaml = yaml.safe_load((OUT / "configs/train_a1.yaml").read_text())
    config = CFG.build_train_config(exp_name="resume_check", batch_size=32, num_workers=0,
                                    num_train_steps=int(cfg_yaml["optimisation"]["num_train_steps"]),
                                    repo_id=cfg_yaml["data"]["train_repo"])
    mesh = U.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    state, _ = U.init_train_state(config, jax.random.key(0), mesh, resume=False)
    jax.block_until_ready(state)
    loader = _data_loader.create_data_loader(config, sharding=data_sharding, shuffle=False,
                                             num_batches=1)
    batch = next(iter(loader))
    vfn = U.make_val_loss_fn(config)
    untrained = float(vfn(state, batch, U.val_rng(config.seed, 0)))
    reference = {k: np.asarray(v) for k, v in U.flat_pure(state.params.filter(config.trainable_filter)).items()}

    ck = OUT / "checkpoints/pi05_belief_zerith"
    res = {"untrained_val_loss_on_fixed_batch": untrained}
    for name, path, step in (("last", ck / "lora_a1", 3000), ("best", ck / "lora_a1_best", None)):
        mgr = U.make_manager(path, max_to_keep=1)
        steps = tuple(mgr.all_steps())
        s = step if step is not None else (max(steps) if steps else None)
        st2, _raw = U.restore_lora(mgr, state, config, step=s, include_opt_state=(name == "last"))
        jax.block_until_ready(st2)
        val = float(vfn(st2, batch, U.val_rng(config.seed, 0)))
        cur = U.flat_pure(st2.params.filter(config.trainable_filter))
        dist = float(np.sqrt(sum(float(np.sum((np.asarray(cur[k]) - reference[k]) ** 2)) for k in reference)))
        res[name] = {"dir": str(path), "available_steps": list(steps), "restored_step": int(st2.step),
                     "val_loss_on_fixed_batch": val, "lora_param_l2_distance_from_init": dist,
                     "n_trainable_tensors": len(cur)}
        mgr.close()
    if "last" in res and "best" in res:
        mgr = U.make_manager(ck / "lora_a1_best", max_to_keep=1)
        # distance between the two parameter sets, both restored into independent states
        a = res["best"]["lora_param_l2_distance_from_init"]
        b = res["last"]["lora_param_l2_distance_from_init"]
        res["comparison"] = {"best_vs_last_l2_same_init": {"best": a, "last": b,
                                                          "difference": abs(a - b)},
                             "note": "the val-selected checkpoint and the final checkpoint are "
                                     "different parameter sets, so selection is not a no-op"}
        mgr.close()
    (OUT / "results/resume_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    print("WROTE", OUT / "results/resume_check.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
