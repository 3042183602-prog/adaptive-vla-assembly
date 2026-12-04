#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 / T1.4 - the A1 baseline run: pi05_base + LoRA on the ZERITH train split.

The optimisation itself is the official one: init_train_state() and train_step() are called
unmodified from the pinned checkout scripts/train.py (see scripts/openpi_train_util.py).  This file
only adds what the official script does not have and what this task requires:
  * a deterministic validation loss on the 8 held-out validation episodes
  * LoRA-only checkpoints (6.7 GB full checkpoints do not fit on this disk)
  * a "best validation" checkpoint slot, selection by validation loss only
  * a machine-readable training history (loss, lr, grad norm, step time, GPU utilisation/memory)

The test split is never referenced here.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

OUT = Path.home() / "experiments/pi05_belief_adapt"
sys.path.insert(0, str(OUT / "scripts"))
sys.path.insert(0, str(OUT / "configs"))

import flax.nnx as nnx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import openpi.training.data_loader as _data_loader  # noqa: E402
import openpi.training.sharding as _sharding  # noqa: E402
import openpi_train_util as U  # noqa: E402
import pi05_belief_zerith as CFG  # noqa: E402


def sha256(p) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gpu_stat() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip()
        util, mem, power, temp = [x.strip() for x in out.split(",")]
        return {"gpu_util_pct": float(util), "gpu_mem_mib": float(mem),
                "power_w": float(power), "temp_c": float(temp)}
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="the YAML of this run")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None, help="debug override")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text())
    opt = cfg["optimisation"]
    log = cfg["logging"]
    data_cfg = cfg["data"]

    n_steps = a.max_steps or int(opt["num_train_steps"])
    config = CFG.build_train_config(
        exp_name=cfg["meta"]["run_id"] + (a.tag and "_" + a.tag or ""),
        batch_size=int(opt["batch_size"]), num_train_steps=n_steps,
        warmup_steps=int(opt["warmup_steps"]), peak_lr=float(opt["peak_lr"]),
        decay_lr=float(opt["decay_lr"]), log_interval=int(log["log_interval"]),
        val_interval=int(log["val_interval"]), ckpt_interval=int(log["ckpt_interval"]),
        num_workers=int(opt["num_workers"]), seed=int(opt["seed"]),
        repo_id=data_cfg["train_repo"])
    val_config = CFG.build_train_config(exp_name=config.exp_name + "_val", batch_size=config.batch_size,
                                       num_workers=int(opt["num_workers"]), seed=config.seed,
                                       repo_id=data_cfg["val_repo"])

    ckpt_dir = Path(config.checkpoint_dir)
    best_dir = ckpt_dir.parent / (ckpt_dir.name + "_best")
    metrics_path = OUT / "results" / f"train_metrics_{config.exp_name}.jsonl"
    for p in (ckpt_dir, best_dir):
        if p.exists() and not a.resume:
            raise SystemExit(f"{p} exists; pass --resume or use another --tag")
    if metrics_path.exists() and not a.resume:
        metrics_path.unlink()

    mesh = U.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    print("=" * 100)
    print("run           :", config.exp_name)
    print("config        :", a.config, "sha256", sha256(a.config)[:16])
    print("ckpt dir      :", ckpt_dir, "| best:", best_dir)
    print("train repo    :", data_cfg["train_repo"], "| val repo:", data_cfg["val_repo"])
    print("batch         :", config.batch_size, "| steps:", config.num_train_steps,
          "| lr peak", opt["peak_lr"], "warmup", opt["warmup_steps"])
    print("=" * 100, flush=True)

    t_setup = time.time()
    train_loader = _data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True)
    # DataLoaderImpl has no __len__, so the number of validation batches is derived from the dataset
    # length and then fixed explicitly; that also makes the validation set finite and identical for
    # every evaluation.
    val_dc = val_config.data.create(val_config.assets_dirs, val_config.model)
    val_frames = len(_data_loader.create_torch_dataset(val_dc, val_config.model.action_horizon,
                                                      val_config.model))
    n_val_batches = max(1, math.ceil(val_frames / config.batch_size))
    val_loader = _data_loader.create_data_loader(val_config, sharding=data_sharding, shuffle=False,
                                                 num_batches=n_val_batches)
    print(f"train loader + val loader ({val_frames} val frames -> {n_val_batches} batches) ready in "
          f"{time.time() - t_setup:.1f}s", flush=True)

    # fixed validation batch set: materialise once so every evaluation sees identical data
    val_batches = []
    it = iter(val_loader)
    for _ in range(n_val_batches):
        val_batches.append(next(it))
    vfn = U.make_val_loss_fn(config)

    def evaluate(state) -> float:
        tot = 0.0
        for i, b in enumerate(val_batches):
            tot += float(vfn(state, b, U.val_rng(config.seed, i)))
        return tot / max(1, len(val_batches))

    rng = jax.random.key(config.seed)
    train_rng = jax.random.key(config.seed + 1)
    t0 = time.time()
    train_state, state_sharding = U.init_train_state(config, rng, mesh, resume=False)
    jax.block_until_ready(train_state)
    print(f"train state initialised in {time.time() - t0:.1f}s", flush=True)
    preport = U.param_report(config, train_state.params)
    print("trainable params:", preport["n_params_trainable"], f"({preport['trainable_fraction'] * 100:.3f}% of "
          f"{preport['n_params_trainable'] + preport['n_params_frozen']})", flush=True)

    val_interval = int(log["val_interval"])
    keep_last = int(log.get("keep_last")
                    or cfg.get("budget", {}).get("checkpoint_policy", {}).get("keep_last", 5))
    print(f"checkpoint policy: keep_last={keep_last} resume checkpoints (params+AdamW), "
          f"1 params-only best slot", flush=True)
    mgr = U.make_manager(ckpt_dir, max_to_keep=keep_last)
    best_mgr = U.make_manager(best_dir, max_to_keep=1)
    start_step = 0
    best_val = float("inf")
    best_step = -1
    if a.resume:
        steps = tuple(mgr.all_steps())
        if steps:
            train_state, _ = U.restore_lora(mgr, train_state, config, step=max(steps))
            jax.block_until_ready(train_state)
            start_step = int(train_state.step)
            print(f"resumed from step {start_step}", flush=True)
    else:
        v0 = evaluate(train_state)
        best_val, best_step = v0, 0
        with open(metrics_path, "a") as f:
            f.write(json.dumps({"step": 0, "val_loss": v0, "phase": "init", "wall": time.time()}) + "\n")
        print(f"step 0 validation loss = {v0:.6f}", flush=True)
        # base model checkpoint slot 0 == pi05_base + fresh LoRA, so the zero-shot baseline is comparable
        U.save_lora(best_mgr, train_state, config, step=0, include_opt_state=False)
        best_mgr.wait_until_finished()

    ptrain = jax.jit(functools.partial(U.train_step, config),
                     in_shardings=(replicated, state_sharding, data_sharding),
                     out_shardings=(state_sharding, replicated), donate_argnums=(1,))

    data_iter = iter(train_loader)
    infos = []
    t_step_prev = time.time()
    run_start = time.time()
    for step in range(start_step, config.num_train_steps):
        batch = next(data_iter)
        with _sharding.set_mesh(mesh):
            train_state, info = ptrain(train_rng, train_state, batch)
        infos.append({k: float(v) for k, v in info.items()})
        step_dt = time.time() - t_step_prev
        t_step_prev = time.time()

        if step % config.log_interval == 0 or step == config.num_train_steps - 1:
            mean = {k: float(np.mean([i[k] for i in infos])) for k in infos[0]}
            dev = jax.local_devices()[0].memory_stats() or {}
            rec = {"step": step, "phase": "train", "wall": time.time(), "step_time_s": round(step_dt, 4),
                   "lr": float(config.lr_schedule.create()(step)),
                   "jax_peak_gb": round(float(dev.get("peak_bytes_in_use", 0)) / 1e9, 3),
                   "jax_inuse_gb": round(float(dev.get("bytes_in_use", 0)) / 1e9, 3),
                   **{k: round(v, 6) for k, v in mean.items()}, **gpu_stat()}
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            el = time.time() - run_start
            eta = el / max(1, step - start_step + 1) * (config.num_train_steps - step - 1)
            print(f"step {step:6d}  loss {mean['loss']:.5f}  grad {mean['grad_norm']:.3f}  "
                  f"lr {rec['lr']:.2e}  {step_dt * 1e3:.0f} ms/step  gpu {rec.get('gpu_util_pct', -1):.0f}% "
                  f"{rec.get('gpu_mem_mib', -1):.0f} MiB  eta {eta / 60:.1f} min", flush=True)
            infos = []

        last = step == config.num_train_steps - 1
        if (step + 1) % val_interval == 0 or last:
            v = evaluate(train_state)
            best = v < best_val
            if best:
                best_val, best_step = v, step + 1
                U.save_lora(best_mgr, train_state, config, step=step + 1, include_opt_state=False)
                best_mgr.wait_until_finished()
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"step": step + 1, "phase": "val", "val_loss": v,
                                    "best": bool(best), "wall": time.time()}) + "\n")
            print(f"  VAL step {step + 1}: {v:.6f}{'  <- best' if best else ''} (best {best_val:.6f} @ "
                  f"{best_step})", flush=True)

        if (step + 1) % config.save_interval == 0 or last:
            U.save_lora(mgr, train_state, config, step=step + 1)
            mgr.wait_until_finished()

    mgr.close()
    best_mgr.close()

    summary = {
        "run_id": config.exp_name, "config_yaml": str(a.config), "config_yaml_sha256": sha256(a.config),
        "train_repo": data_cfg["train_repo"], "val_repo": data_cfg["val_repo"],
        "batch_size": config.batch_size, "num_train_steps": int(train_state.step),
        "final_step": int(train_state.step),
        "best_val_loss": best_val, "best_step": best_step,
        "best_checkpoint": str(best_dir), "last_checkpoint": str(ckpt_dir),
        "metrics_jsonl": str(metrics_path),
        "trainable_params": preport["n_params_trainable"],
        "frozen_params": preport["n_params_frozen"],
        "wall_minutes": round((time.time() - run_start) / 60, 2),
    }
    (OUT / "results" / f"train_summary_{config.exp_name}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
