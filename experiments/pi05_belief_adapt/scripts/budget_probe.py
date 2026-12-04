#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 / T1.2 - measure the real GPU budget for one batch size.

Runs the official init + train_step on the real ZERITH training split, measures the steady-state step
time and the peak device memory, and writes a JSON.  The batch size of the A1 run is chosen from these
measurements, not guessed.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path.home() / "experiments/pi05_belief_adapt"
sys.path.insert(0, str(OUT / "scripts"))
sys.path.insert(0, str(OUT / "configs"))

import jax  # noqa: E402

import openpi.training.data_loader as _data_loader  # noqa: E402
import openpi.training.sharding as _sharding  # noqa: E402
import openpi_train_util as U  # noqa: E402
import pi05_belief_zerith as CFG  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--timed", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    mesh = U.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    config = CFG.build_train_config(batch_size=a.batch_size, num_train_steps=100000, num_workers=8,
                                    exp_name="budget")
    rec = {"batch_size": a.batch_size, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        loader = _data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True)
        t0 = time.time()
        train_state, state_sharding = U.init_train_state(config, jax.random.key(config.seed), mesh,
                                                        resume=False)
        jax.block_until_ready(train_state)
        rec["init_seconds"] = round(time.time() - t0, 2)
        ptrain = jax.jit(functools.partial(U.train_step, config),
                         in_shardings=(replicated, state_sharding, data_sharding),
                         out_shardings=(state_sharding, replicated), donate_argnums=(1,))
        rng = jax.random.key(config.seed + 1)
        it = iter(loader)
        times, losses = [], []
        for i in range(a.warmup + a.timed):
            b = next(it)
            t0 = time.time()
            with _sharding.set_mesh(mesh):
                train_state, info = ptrain(rng, train_state, b)
                jax.block_until_ready(info)
            dt = time.time() - t0
            if i >= a.warmup:
                times.append(dt)
                losses.append(float(info["loss"]))
        dev = jax.local_devices()[0].memory_stats() or {}
        smi = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        rec.update({
            "step_time_s_median": round(float(np.median(times)), 4),
            "step_time_s_min": round(float(np.min(times)), 4),
            "step_time_s_max": round(float(np.max(times)), 4),
            "steps_per_second": round(1.0 / float(np.median(times)), 4),
            "frames_per_second": round(a.batch_size / float(np.median(times)), 2),
            "loss_first": losses[0], "loss_last": losses[-1],
            "jax_peak_gb": round(float(dev.get("peak_bytes_in_use", 0)) / 1e9, 3),
            "jax_inuse_gb": round(float(dev.get("bytes_in_use", 0)) / 1e9, 3),
            "nvidia_smi": smi, "ok": True,
        })
    except Exception as e:  # OOM and friends
        rec.update({"ok": False, "error": f"{type(e).__name__}: {e}"[:2000]})
    out = Path(a.out or OUT / "results" / f"budget_probe_bs{a.batch_size}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))
    return 0 if rec.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
