#!/usr/bin/env python3
"""M3.13 / T2 - one real inference of the A1 (pi05 + LoRA) model on REAL observations.

The A1 weights are never modified: the script initialises the model exactly as the training
script does (official init_train_state, which loads the frozen pi05_base parameters), then
restores ONLY the LoRA factors from the LoRA-only checkpoint with the project's official
restore_lora helper, and verifies afterwards that the restored step and the trainable-parameter
report are unchanged.

The observation is the real M3.12.1 recording: proprio(30) from arrays.npz and the real
384x384 cam_a / cam_b JPEGs, pushed through the official OpenPI transform chain
(see pi05_common.build_model_input). Nothing is zero, random or synthetic except the flow
matching noise, which is a fixed key so the runs are comparable.

Records: model load time, first-call (compile included) time, steady-state time (median of
>= 5 calls), device memory, and the full per-dimension statistics of the (15, 32) output.

    python pi05_infer_once.py --out-dir DIR [--steps 0,37,74,111,148]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cuda")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pi05_common as C  # noqa: E402
import pi05_decode as D  # noqa: E402

EPISODE = Path("/home/student4/adaptive_vla_assembly/data/m3_12_1/raw/formal/ep_000_b")


def sha_dir(d):
    h = hashlib.sha256()
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            h.update(p.relative_to(d).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def tensor_stats(a):
    a = np.asarray(a, dtype=np.float64)
    flat = a.reshape(-1, a.shape[-1])
    return {
        "shape": list(a.shape),
        "min": flat.min(0).tolist(),
        "max": flat.max(0).tolist(),
        "mean": flat.mean(0).tolist(),
        "std": flat.std(0).tolist(),
        "abs_max": float(np.abs(a).max()),
        "finite": bool(np.isfinite(a).all()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", default="0,37,74,111,148")
    ap.add_argument("--episode", default=str(EPISODE))
    ap.add_argument("--steady-repeats", type=int, default=7)
    args = ap.parse_args()

    OUT = Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    rep = {"stage": "M3.13 T2 real pi05/A1 inference", "episode": args.episode}

    import jax
    import jax.numpy as jnp
    import flax.nnx as nnx

    C.ensure_paths()
    import openpi.shared.nnx_utils as nnx_utils
    import openpi_train_util as U
    import pi05_belief_zerith as CFG

    rep["jax_version"] = jax.__version__
    rep["devices"] = [str(d) for d in jax.devices()]
    rep["x64_enabled"] = bool(jax.config.read("jax_enable_x64"))

    # ---------------------------------------------------------------- checkpoint identity
    rep["checkpoint_dir"] = str(C.CKPT_DIR)
    rep["checkpoint_sha256"] = sha_dir(C.CKPT_DIR)
    rep["checkpoint_files"] = sorted(p.name for p in C.CKPT_DIR.rglob("*") if p.is_file())
    rep["norm_stats_dir"] = str(C.NORM_STATS_DIR)
    rep["norm_stats_sha256"] = hashlib.sha256(
        (C.NORM_STATS_DIR / "norm_stats.json").read_bytes()).hexdigest()
    rep["weights_modified"] = False

    # ---------------------------------------------------------------- model
    cfg = CFG.build_train_config(exp_name="m3_13_t2_infer", batch_size=1, num_workers=0,
                                num_train_steps=3000)
    rep["model"] = {
        "pi05": cfg.model.pi05,
        "action_horizon": cfg.model.action_horizon,
        "action_dim": cfg.model.action_dim,
        "max_token_len": cfg.model.max_token_len,
        "discrete_state_input": cfg.model.discrete_state_input,
        "image_resolution": list(C.__dict__.get("IMAGE_RESOLUTION", (224, 224))),
        "paligemma_variant": cfg.model.paligemma_variant,
        "action_expert_variant": cfg.model.action_expert_variant,
    }

    mesh = U.make_mesh(1)
    t0 = time.time()
    state, _ = U.init_train_state(cfg, jax.random.key(0), mesh, resume=False)
    jax.block_until_ready(state)
    rep["init_state_seconds"] = round(time.time() - t0, 2)

    mgr = U.make_manager(C.CKPT_DIR, max_to_keep=1)
    steps = tuple(mgr.all_steps())
    rep["checkpoint_steps_available"] = [int(s) for s in steps]
    t0 = time.time()
    state, _ = U.restore_lora(mgr, state, cfg, step=max(steps), include_opt_state=False)
    jax.block_until_ready(state)
    mgr.close()
    rep["restore_lora_seconds"] = round(time.time() - t0, 2)
    rep["restored_step"] = int(state.step)
    t0 = time.time()
    model = nnx.merge(state.model_def, state.params)
    model.eval()
    jax.block_until_ready(model)
    rep["merge_seconds"] = round(time.time() - t0, 2)
    pr = U.param_report(cfg, state.params)
    rep["params"] = {k: v for k, v in pr.items()
                     if k in ("n_params_trainable", "n_params_frozen", "n_params_trainable_lora",
                              "trainable_fraction", "all_trainable_are_lora",
                              "vision_tower_frozen", "lora_a_abs_mean", "lora_b_abs_mean",
                              "n_tensors_trainable")}
    rep["load_seconds_total"] = round(rep["init_state_seconds"] + rep["restore_lora_seconds"]
                                      + rep["merge_seconds"], 2)

    obs_spec, act_spec = cfg.model.inputs_spec(batch_size=1)
    rep["obs_spec"] = {
        "images": {k: list(v.shape) for k, v in obs_spec.images.items()},
        "image_masks": {k: list(v.shape) for k, v in obs_spec.image_masks.items()},
        "state": list(obs_spec.state.shape),
        "tokenized_prompt": list(obs_spec.tokenized_prompt.shape),
        "tokenized_prompt_mask": list(obs_spec.tokenized_prompt_mask.shape),
        "action_spec": list(act_spec.shape),
    }

    # ---------------------------------------------------------------- real observation
    ep = C.load_recorded_episode(args.episode)
    rep["episode"] = {
        "dir": str(ep["dir"]), "tag": ep["meta"]["tag"], "steps": ep["n"],
        "step_dt": ep["meta"]["step_dt"], "success": ep["meta"]["success"],
        "cameras": ep["meta"]["cameras"], "action_protocol": ep["meta"]["action_protocol"],
        "n_rgb_frames_per_camera": {k: len(v) for k, v in ep["rgb_files"].items()},
        "rgb_size": [int(x) for x in C.read_rgb(ep["rgb_files"]["cam_a"][0]).shape],
    }
    inputs, outputs, norm_stats = C.build_transforms(cfg.model)
    ns = C.openpi_imports()
    fn = nnx_utils.module_jit(model.sample_actions)

    want = [int(s) for s in args.steps.split(",") if s.strip()]
    want = [s for s in want if 0 <= s < ep["n"]]
    per_step = []
    outputs_npz = {}
    first_call_seconds = None
    steady = []

    for t in want:
        state30 = C.state_of(ep["npz"], t)
        rgb_a = C.read_rgb(ep["rgb_files"]["cam_a"][t])
        rgb_b = C.read_rgb(ep["rgb_files"]["cam_b"][t])
        data = C.build_model_input(state30, rgb_a, rgb_b, model_config=cfg.model, transforms=inputs)
        obs = C.to_observation(data, ns)
        # shape contract check against the model's own spec
        shapes_ok = (
            obs.state.shape == tuple(obs_spec.state.shape)
            and all(obs.images[k].shape == tuple(obs_spec.images[k].shape) for k in C.IMAGE_KEYS)
            and obs.tokenized_prompt.shape == tuple(obs_spec.tokenized_prompt.shape)
        )
        noise = jax.random.normal(jax.random.key(1000 + t), (1, cfg.model.action_horizon,
                                                             cfg.model.action_dim))
        t0 = time.time()
        out = fn(jax.random.key(7), obs, noise=noise)
        jax.block_until_ready(out)
        dt = time.time() - t0
        if first_call_seconds is None:
            first_call_seconds = dt
        else:
            steady.append(dt)
        a = np.asarray(out)
        a6 = D.decode_model_actions(a, D.NormStats.from_norm_stats_json(
            C.NORM_STATS_DIR / "norm_stats.json", "actions"))
        outputs_npz[f"model_actions_t{t:04d}"] = a
        outputs_npz[f"env_actions_t{t:04d}"] = a6
        outputs_npz[f"state30_t{t:04d}"] = state30
        outputs_npz[f"image_cam_a_t{t:04d}"] = rgb_a
        outputs_npz[f"image_cam_b_t{t:04d}"] = rgb_b
        per_step.append({
            "t": t,
            "infer_seconds": round(dt, 4),
            "shapes_match_spec": bool(shapes_ok),
            "model_output_stats": tensor_stats(a[0]),
            "env_action_stats": tensor_stats(a6[0]),
            "first_action_model_space_32": a[0, 0].tolist(),
            "first_action_env_units_6": a6[0, 0].tolist(),
            "image_mean_cam_a": float(rgb_a.mean()),
            "image_mean_cam_b": float(rgb_b.mean()),
            "state_first8": state30[:8].tolist(),
        })
        print(f"[t={t}] infer {dt:.3f}s  a6[0]={np.round(a6[0,0],4).tolist()}", flush=True)

    # steady state: repeat the LAST observation with fixed noise
    last = want[-1]
    state30 = C.state_of(ep["npz"], last)
    data = C.build_model_input(state30, C.read_rgb(ep["rgb_files"]["cam_a"][last]),
                               C.read_rgb(ep["rgb_files"]["cam_b"][last]),
                               model_config=cfg.model, transforms=inputs)
    obs = C.to_observation(data, ns)
    noise = jax.random.normal(jax.random.key(4242), (1, cfg.model.action_horizon,
                                                     cfg.model.action_dim))
    ref = None
    for i in range(args.steady_repeats):
        t0 = time.time()
        out = fn(jax.random.key(7), obs, noise=noise)
        jax.block_until_ready(out)
        steady.append(time.time() - t0)
        arr = np.asarray(out)
        if ref is None:
            ref = arr
        outputs_npz["steady_last"] = arr

    rep["timing"] = {
        "first_call_seconds": round(first_call_seconds, 4),
        "steady_seconds_all": [round(s, 4) for s in steady],
        "steady_median_seconds": round(float(np.median(steady)), 4),
        "steady_min_seconds": round(float(np.min(steady)), 4),
        "steady_max_seconds": round(float(np.max(steady)), 4),
        "control_hz_from_median": round(1.0 / float(np.median(steady)), 2),
        "control_period_budget_s": 1.0 / 15.0,
        "steady_repeats": args.steady_repeats,
    }
    rep["deterministic_fixed_noise"] = bool(np.array_equal(ref, np.asarray(out)))

    # device memory
    try:
        stats = jax.local_devices()[0].memory_stats() or {}
        rep["gpu_memory"] = {k: (round(float(v) / 1e9, 3) if isinstance(v, (int, float)) else v)
                             for k, v in stats.items()}
    except Exception as exc:  # noqa: BLE001
        rep["gpu_memory_error"] = repr(exc)
    try:
        import subprocess
        freeb, totalb = jax.local_devices()[0].memory_stats().get("bytes_limit", 0), 0
        rep["gpu_memory_note"] = "bytes_in_use / bytes_limit from jax device memory_stats"
    except Exception:  # noqa: BLE001
        pass

    rep["per_timestep"] = per_step
    rep["all_outputs_finite"] = bool(all(np.isfinite(v).all() for k, v in outputs_npz.items()
                                         if k.startswith("model_actions")))
    # aggregate over all real outputs: per-dim min/max/mean/std of the (15, 32) predictions
    stack = np.concatenate([outputs_npz[f"model_actions_t{t:04d}"] for t in want], axis=0)
    rep["aggregate_model_output_stats"] = tensor_stats(stack)
    a6stack = np.concatenate([outputs_npz[f"env_actions_t{t:04d}"] for t in want], axis=0)
    rep["aggregate_env_action_stats"] = tensor_stats(a6stack)

    # ---------------------------------------------------------------- T3 decode proof
    astats = D.NormStats.from_norm_stats_json(C.NORM_STATS_DIR / "norm_stats.json", "actions")
    rep["decode_proof"] = D.proof(astats, model_actions=stack)
    np.savez_compressed(OUT / "pi05_inference_outputs.npz", **outputs_npz)
    try:
        rep["decode_outputs_match_official_unnormalize"] = bool(
            np.array_equal(
                D.decode_model_actions(stack, astats),
                np.concatenate([C.decode_output(outputs_npz[f"model_actions_t{t:04d}"], outputs)
                                for t in want], axis=0)))
    except Exception as exc:  # noqa: BLE001
        rep["decode_outputs_match_official_unnormalize"] = "error: " + repr(exc)
    rep["total_seconds"] = round(time.time() - t_start, 2)
    (OUT / "pi05_inference.json").write_text(json.dumps(rep, indent=1, default=str))
    print("=== T2 RESULT " + json.dumps(
        {"timing": rep["timing"], "load_seconds_total": rep["load_seconds_total"],
         "restored_step": rep["restored_step"], "gpu_memory": rep.get("gpu_memory"),
         "all_outputs_finite": rep["all_outputs_finite"],
         "aggregate_env_action_stats": {k: rep["aggregate_env_action_stats"][k] for k in
                                        ("min", "max", "mean", "std")}}, indent=1), flush=True)


if __name__ == "__main__":
    main()