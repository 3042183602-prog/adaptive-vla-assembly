#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 / T1 evaluation - A0 (pi05_base, zero shot) vs A1 (LoRA fine-tuned).

Both models are evaluated on exactly the same test frames, through exactly the same official data
pipeline (repack -> ZerithInputs -> Normalize(train-only stats) -> ResizeImages/TokenizePrompt/
PadStatesAndActions), with the SAME flow-matching noise per frame, the same prompt and the same
number of sampling steps.  Predictions are mapped back with the official Unnormalize and then
truncated to the 6 real ZERITH channels by ZerithOutputs.

Reported (all on the test block B, 39 episodes, never used for training, normalisation or selection):
  * action MAE / RMSE per dimension and overall, in normalised and in physical units
  * chunk error as a function of the horizon index (does the error grow with the horizon?)
  * output distribution per dimension, smoothness inside the chunk, fraction outside the TRAIN q01-q99
  * NaN/Inf, inference latency, device memory
  * a constant "predict the training-mean action" baseline, so the numbers have a reference

The test split is opened exactly once, by this script, after the model and every hyper-parameter were
frozen.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path.home() / "experiments/pi05_belief_adapt"
sys.path.insert(0, str(OUT / "scripts"))
sys.path.insert(0, str(OUT / "configs"))

import flax.nnx as nnx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import openpi.models.pi0_config as pi0_config  # noqa: E402
import openpi.shared.nnx_utils as nnx_utils  # noqa: E402
import openpi.training.data_loader as _data_loader  # noqa: E402
import openpi.training.sharding as _sharding  # noqa: E402
import openpi.transforms as T  # noqa: E402
import openpi_train_util as U  # noqa: E402
import pi05_belief_zerith as CFG  # noqa: E402

NOMINAL_SCALE = np.array([0.02, 0.02, 0.02, 0.097, 0.097, 0.097])  # metres / radians per action unit
DIM_NAMES = ["pos_x", "pos_y", "pos_z", "rot_roll", "rot_pitch", "rot_yaw"]


def build_data_config(repo_id: str, config):
    return config.data.create(config.assets_dirs, config.model)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=str(OUT / "checkpoints/pi05_belief_zerith/lora_a1_best"))
    ap.add_argument("--step", type=int, default=None, help="checkpoint step; default = the latest")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--out", default=str(OUT / "results/eval_a0_a1.json"))
    ap.add_argument("--tag", default="a1")
    a = ap.parse_args()

    base_config = CFG.build_train_config(batch_size=a.batch_size, num_workers=8, exp_name="eval",
                                        repo_id="zerith/m3_11_0_test")
    lora_config = CFG.build_train_config(batch_size=a.batch_size, num_workers=8, exp_name="eval",
                                        repo_id="zerith/m3_11_0_test")
    mesh = U.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))

    # ------------------------------------------------------------------ data (test only)
    t0 = time.time()
    test_dc = build_data_config("zerith/m3_11_0_test", base_config)
    test_frames = len(_data_loader.create_torch_dataset(test_dc, base_config.model.action_horizon,
                                                        base_config.model))
    n_all = max(1, math.ceil(test_frames / a.batch_size))
    n_batches = n_all if a.max_batches is None else min(a.max_batches, n_all)
    loader = _data_loader.create_data_loader(base_config, sharding=data_sharding, shuffle=False,
                                             num_batches=n_batches)
    batches = []
    it = iter(loader)
    for _ in range(n_batches):
        batches.append(next(it))
    print(f"test batches: {len(batches)} (batch {a.batch_size}) in {time.time() - t0:.1f}s", flush=True)

    dc = build_data_config("zerith/m3_11_0_test", base_config)
    unnorm = T.Unnormalize(dc.norm_stats, use_quantiles=dc.use_quantile_norm)
    to6 = T.compose(dc.data_transforms.outputs)
    train_stats = dc.norm_stats
    q01 = np.asarray(train_stats["actions"].q01)[:6]
    q99 = np.asarray(train_stats["actions"].q99)[:6]

    def to_physical(x_normalized: np.ndarray) -> np.ndarray:
        """Official Unnormalize, then the official output transform (keeps the 6 real channels).

        openpi's Unnormalize is a Selector over every key present in the norm stats, so the "state"
        key must be present in the dict even though only the actions are needed; a zero state of the
        right width satisfies the selector and does not influence the action statistics.
        """
        out = unnorm({"state": np.zeros((1, 30), dtype=np.float32),
                      "actions": np.asarray(x_normalized)})
        return np.asarray(to6(out)["actions"])

    # ------------------------------------------------------------------ models
    rng = jax.random.key(0)
    print("building A0 (official pi05_base, zero shot, no LoRA)...", flush=True)
    t0 = time.time()
    # exactly the official inference path (openpi/policies/policy_config.py):
    #   config.model.load(restore_params(checkpoint/"params", dtype=bfloat16))
    import etils.epath as epath
    import openpi.models.model as _model
    a0_cfg = pi0_config.Pi0Config(pi05=True, action_horizon=base_config.model.action_horizon)
    model_a0 = a0_cfg.load(_model.restore_params(epath.Path(str(CFG.PI05_BASE / "params")),
                                                dtype=jnp.bfloat16))
    model_a0.eval()
    print(f"  A0 ready in {time.time() - t0:.1f}s", flush=True)

    print("building A1 (pi05_base + trained LoRA)...", flush=True)
    t0 = time.time()
    state_a1, shard1 = U.init_train_state(lora_config, rng, mesh, resume=False)
    mgr = U.make_manager(a.ckpt_dir, max_to_keep=1)
    steps = tuple(mgr.all_steps())
    step = a.step if a.step is not None else (max(steps) if steps else None)
    state_a1, _ = U.restore_lora(mgr, state_a1, lora_config, step=step, include_opt_state=False)
    jax.block_until_ready(state_a1)
    model_a1 = nnx.merge(state_a1.model_def, state_a1.params)
    model_a1.eval()
    mgr.close()
    print(f"  A1 ready in {time.time() - t0:.1f}s at checkpoint step {step}", flush=True)

    # ------------------------------------------------------------------ inference
    def run(model, label: str):
        # the official Policy wrapper compiles sample_actions with nnx_utils.module_jit; without that
        # jit the 10 flow-matching steps run eagerly op-by-op (measured 4.1 s/batch, heavy temporary
        # allocations that fragmented the pool until it OOMed)
        sample_fn = nnx_utils.module_jit(model.sample_actions)
        acts_norm, acts_phys, latencies = [], [], []
        first = None
        for bi, (obs, act) in enumerate(batches):
            obs = jax.tree.map(lambda x: jnp.asarray(x), obs)
            b = int(obs.state.shape[0])
            noise = jax.random.normal(U.val_rng(12345, bi), (b, lora_config.model.action_horizon,
                                                             lora_config.model.action_dim))
            t0 = time.time()
            with _sharding.set_mesh(mesh):
                out = sample_fn(U.val_rng(999, bi), obs, noise=noise)
                jax.block_until_ready(out)
            dt = time.time() - t0
            if bi == 0:
                first = dt
            else:
                latencies.append(dt)
            o = np.asarray(out, dtype=np.float32)
            acts_norm.append(o)
            acts_phys.append(to_physical(o))
            if bi % 20 == 0:
                print(f"  {label} batch {bi}/{len(batches)} ({dt * 1e3:.0f} ms)", flush=True)
        return {"norm": np.concatenate(acts_norm), "phys": np.concatenate(acts_phys),
                "first_s": first, "latency_s": latencies}

    print("A0 inference...", flush=True)
    t0 = time.time()
    r0 = run(model_a0, "A0")
    a0_total = time.time() - t0
    print("A1 inference...", flush=True)
    t0 = time.time()
    r1 = run(model_a1, "A1")
    a1_total = time.time() - t0

    expert_norm = np.concatenate([np.asarray(act, dtype=np.float32) for _, act in batches])
    expert_phys = to_physical(expert_norm)

    # ------------------------------------------------------------------ metrics
    p0 = r0["phys"][:, :, :6]
    p1 = r1["phys"][:, :, :6]
    e = expert_phys
    mean_action_norm = np.asarray(train_stats["actions"].mean)
    baseline_phys = to_physical(np.broadcast_to(mean_action_norm, p0.shape).copy())

    def metrics(pred, target, name):
        err = pred - target
        mae = np.abs(err)
        per_dim_mae = mae.mean(axis=(0, 1))
        per_dim_rmse = np.sqrt((err ** 2).mean(axis=(0, 1)))
        chunk_rmse = np.sqrt((err ** 2).mean(axis=(0, 2)))
        chunk_mae = mae.mean(axis=(0, 2))
        smooth = np.abs(np.diff(pred, axis=1)).mean()
        return {
            "name": name,
            "n_frames": int(pred.shape[0]), "horizon": int(pred.shape[1]),
            "mae_overall_physical": float(mae.mean()),
            "rmse_overall_physical": float(np.sqrt((err ** 2).mean())),
            "per_dim_mae_physical": per_dim_mae.tolist(),
            "per_dim_rmse_physical": per_dim_rmse.tolist(),
            "per_dim_mae_normalized_units": (per_dim_mae / NOMINAL_SCALE).tolist(),
            "mae_overall_nominal_metres": float((per_dim_mae[:3]).mean()),
            "chunk_mae_physical": chunk_mae.tolist(),
            "chunk_rmse_physical": chunk_rmse.tolist(),
            "smoothness_mean_abs_delta": float(smooth),
            "per_dim_mean": pred.mean(axis=(0, 1)).tolist(),
            "per_dim_std": pred.std(axis=(0, 1)).tolist(),
            "per_dim_min": pred.min(axis=(0, 1)).tolist(),
            "per_dim_max": pred.max(axis=(0, 1)).tolist(),
            "frac_outside_train_q01_q99": float(((pred < q01) | (pred > q99)).mean()),
            "frac_outside_train_q01_q99_per_dim":
                ((pred < q01) | (pred > q99)).mean(axis=(0, 1)).tolist(),
            "has_nan": bool(np.isnan(pred).any()), "has_inf": bool(np.isinf(pred).any()),
            "expert_smoothness_mean_abs_delta": float(np.abs(np.diff(target, axis=1)).mean()),
            "expert_per_dim_mean": target.mean(axis=(0, 1)).tolist(),
            "expert_per_dim_std": target.std(axis=(0, 1)).tolist(),
        }

    m_a0 = metrics(p0, e, "A0_pi05_base_zero_shot")
    m_a1 = metrics(p1, e, "A1_lora_finetuned")
    m_bl = metrics(baseline_phys[:, :, :6], e, "baseline_train_mean_action")
    delta = (np.array(m_a1["per_dim_mae_physical"]) / np.maximum(1e-12, np.array(m_a0["per_dim_mae_physical"])) - 1.0)
    cross = float(np.corrcoef(p0.reshape(-1), p1.reshape(-1))[0, 1])

    dev = jax.local_devices()[0].memory_stats() or {}
    rep = {
        "evaluation": "test split (block B, 39 episodes) - used once, after freezing the model",
        "test_repo": "zerith/m3_11_0_test",
        "n_frames_evaluated": int(p0.shape[0]),
        "nominal_scale_per_unit": {"pos_x": 0.02, "pos_y": 0.02, "pos_z": 0.02,
                                   "rot_roll": 0.097, "rot_pitch": 0.097, "rot_yaw": 0.097},
        "dim_names": DIM_NAMES,
        "sampling": {"num_steps": 10, "noise": "identical per-frame key for both models",
                     "key_rule": "jax.random.fold_in(key(12345+7919), batch_index)"},
        "checkpoint": {"dir": a.ckpt_dir, "step": int(step) if step is not None else None},
        "metrics": {"A0": m_a0, "A1": m_a1, "baseline": m_bl},
        "relative_improvement_A1_vs_A0_per_dim": delta.tolist(),
        "relative_improvement_A1_vs_A0_overall":
            float(m_a1["mae_overall_physical"] / m_a0["mae_overall_physical"] - 1.0),
        "relative_improvement_A1_vs_baseline_overall":
            float(m_a1["mae_overall_physical"] / m_bl["mae_overall_physical"] - 1.0),
        "model_agreement_correlation_A0_A1": cross,
        "latency": {
            "A0_first_s": r0["first_s"], "A1_first_s": r1["first_s"],
            "A0_steady_ms_per_batch": float(np.median(r0["latency_s"]) * 1e3),
            "A1_steady_ms_per_batch": float(np.median(r1["latency_s"]) * 1e3),
            "A0_ms_per_observation": float(np.median(r0["latency_s"]) * 1e3 / a.batch_size),
            "A1_ms_per_observation": float(np.median(r1["latency_s"]) * 1e3 / a.batch_size),
            "A0_total_s": round(a0_total, 1), "A1_total_s": round(a1_total, 1),
            "note": "latency excludes data loading; it is the model.sample_actions call only",
        },
        "memory": {"jax_inuse_gb": round(float(dev.get("bytes_in_use", 0)) / 1e9, 2),
                   "jax_peak_gb": round(float(dev.get("peak_bytes_in_use", 0)) / 1e9, 2),
                   "note": "both models were resident in the same process"},
        "caveat": ("these are open-loop action-prediction errors against the frozen PPO expert on the "
                   "held-out block; they are NOT task success rates. No closed-loop deployment was run "
                   "in T0/T1, so no robot success rate is reported."),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    np.savez_compressed(OUT / "results" / f"eval_predictions_{a.tag}.npz",
                        a0=p0, a1=p1, expert=e, baseline=baseline_phys[:, :, :6])
    print(json.dumps({k: rep[k] for k in ("metrics", "relative_improvement_A1_vs_A0_overall",
                                         "relative_improvement_A1_vs_baseline_overall",
                                         "model_agreement_correlation_A0_A1", "latency")}, indent=1)[:4000])
    print("WROTE", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
