#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 / T1.3 - pre-flight checks before the A1 LoRA run.

Every check prints PASS/FAIL with the evidence behind it and the whole report goes to JSON so the
training run can cite it.  Nothing is mocked: the weights are the real pi05_base checkpoint, the data
comes through the real official loader, the forward/backward is a real step of the official
train_step, and the checkpoint round trip is a real orbax save/restore of a real training state.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path.home() / "experiments/pi05_belief_adapt"
sys.path.insert(0, str(OUT / "scripts"))
sys.path.insert(0, str(OUT / "configs"))

import flax.nnx as nnx  # noqa: E402
import jax  # noqa: E402

import openpi.models.model as _model  # noqa: E402
import openpi.training.data_loader as _data_loader  # noqa: E402
import openpi.training.sharding as _sharding  # noqa: E402
import openpi_train_util as U  # noqa: E402
import pi05_belief_zerith as CFG  # noqa: E402


def gpu_snapshot():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    rows = []
    for line in out.splitlines():
        i, used, total, util = [x.strip() for x in line.split(",")]
        rows.append({"index": int(i), "used_mib": int(used), "total_mib": int(total), "util": int(util)})
    return rows


def _downcast_bf16(x: np.ndarray) -> np.ndarray:
    """Round a float32 array to the nearest bfloat16 and back, without a bf16 numpy dtype."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    rounded = u + 0x7FFF + ((u >> 16) & 1)
    return (rounded & 0xFFFF0000).view(np.float32)


def free_gb() -> float:
    st = os.statvfs(str(Path.home()))
    return st.f_bavail * st.f_frsize / 1e9


def ensure_assets(config) -> dict:
    """The norm stats must be loaded by the OFFICIAL code path, from <assets_dirs>/<asset_id>.

    The ADAPT-1 statistics live under assets/pi05_zerith/zerith_m3_11_0; this run's config name makes
    assets_dirs a different directory, so the file is copied there (4 KB) and the copy is verified to
    be byte-identical.  No content is regenerated and nothing upstream is touched.
    """
    src = CFG.W / "assets/pi05_zerith" / CFG.ASSET_ID / "norm_stats.json"
    dst = config.assets_dirs / CFG.ASSET_ID / "norm_stats.json"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        action = "copied"
    else:
        action = "already present"
    h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    d = {"action": action, "source": str(src), "target": str(dst),
         "sha256_source": h(src), "sha256_target": h(dst)}
    d["identical"] = d["sha256_source"] == d["sha256_target"]
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default=str(OUT / "results/preflight.json"))
    ap.add_argument("--repo-id", default="zerith/m3_11_0_train",
                    help="dataset the training run will consume (train split only)")
    ap.add_argument("--keep-checkpoint", action="store_true", default=False)
    a = ap.parse_args()

    devs = jax.devices()
    print("jax devices:", devs, "| CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"))
    mesh = U.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(_sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    config = CFG.build_train_config(batch_size=a.batch_size, num_train_steps=100000,
                                    num_workers=8, exp_name="preflight", repo_id=a.repo_id)
    print("config:", config.name, "| batch", config.batch_size, "| data repo", config.data.repo_id,
          "| compile cache", U.COMPILE_CACHE_DIR)
    rep = {"batch_size": a.batch_size, "jax_devices": [str(d) for d in devs], "checks": {}}

    def check(name, ok, detail):
        rep["checks"][name] = {"pass": bool(ok), "detail": detail}
        print(("PASS " if ok else "FAIL ") + name + "  " + json.dumps(detail, default=str)[:700], flush=True)

    # ------------------------------------------------------------------ 5. norm stats provenance
    assets = ensure_assets(config)
    dc = config.data.create(config.assets_dirs, config.model)
    ns = dc.norm_stats
    check("5_norm_stats_source", (
        assets["identical"] and ns is not None and bool(dc.use_quantile_norm)
        and np.asarray(ns["state"].mean).shape[0] == 30 and np.asarray(ns["actions"].mean).shape[0] == 6),
        {**assets, "loaded_by_official_data_config": ns is not None,
         "use_quantile_norm": bool(dc.use_quantile_norm),
         "state_dim": int(np.asarray(ns["state"].mean).shape[0]) if ns else None,
         "action_dim": int(np.asarray(ns["actions"].mean).shape[0]) if ns else None,
         "action_q01": [round(float(x), 4) for x in np.asarray(ns["actions"].q01)] if ns else None,
         "action_q99": [round(float(x), 4) for x in np.asarray(ns["actions"].q99)] if ns else None,
         "note": "statistics computed by ADAPT-1 from the 32 training episodes only; T0.1 re-proved "
                 "that (train-only recompute is bit-exact, all-79 recompute differs by up to 0.052)"})

    # ------------------------------------------------------------------ 2/3/4/6. data batch
    t0 = time.time()
    loader = _data_loader.create_data_loader(config, sharding=data_sharding, shuffle=False)
    batch = next(iter(loader))
    obs, act = batch
    print(f"data loader ready in {time.time() - t0:.1f}s")
    imgs = {k: np.asarray(v) for k, v in obs.images.items()}
    masks = {k: np.asarray(v) for k, v in obs.image_masks.items()}
    st = np.asarray(obs.state)
    ac = np.asarray(act)
    tok = np.asarray(obs.tokenized_prompt)
    tm = np.asarray(obs.tokenized_prompt_mask)
    b = config.batch_size
    check("2_dataloader_shapes", (
        st.shape == (b, 32) and ac.shape == (b, 15, 32) and tok.shape == (b, 200)
        and all(v.shape == (b, 224, 224, 3) for v in imgs.values())),
        {"state": list(st.shape), "actions": list(ac.shape), "tokens": list(tok.shape),
         "images": {k: list(v.shape) for k, v in imgs.items()}})
    check("3_dimensions_and_padding", (
        float(np.abs(st[:, 30:]).max()) == 0.0 and float(np.abs(ac[..., 6:]).max()) == 0.0
        and ac.shape[1] == 15),
        {"state_pad_cols30_32_maxabs": float(np.abs(st[:, 30:]).max()),
         "action_pad_cols6_32_maxabs": float(np.abs(ac[..., 6:]).max()),
         "action_horizon": int(ac.shape[1]),
         "note": "32-D is the official PadStatesAndActions padding; ZERITH is 30-D state / 6-D action, "
                 "these are NOT additional robot degrees of freedom"})
    rw = imgs["right_wrist_0_rgb"]
    check("4_image_masks", (
        bool(masks["base_0_rgb"].all()) and bool(masks["left_wrist_0_rgb"].all())
        and not bool(masks["right_wrist_0_rgb"].any())
        and float(rw.max()) == float(rw.min())),
        {"masks_sum": {k: int(v.sum()) for k, v in masks.items()},
         "right_wrist_constant_value": float(rw.max()),
         "image_value_range": [float(np.min([v.min() for v in imgs.values()])),
                               float(np.max([v.max() for v in imgs.values()]))],
         "note": "cam_a -> base_0_rgb, cam_b -> left_wrist_0_rgb (exterior view, reused slot), "
                 "right_wrist_0_rgb zeroed and masked"})
    check("6_no_nan_inf_batch", (
        all(np.isfinite(v).all() for v in imgs.values()) and bool(np.isfinite(st).all())
        and bool(np.isfinite(ac).all())),
        {"state_finite": bool(np.isfinite(st).all()), "action_finite": bool(np.isfinite(ac).all()),
         "state_absmax": float(np.abs(st).max()), "action_absmax": float(np.abs(ac).max()),
         "prompt_tokens_nonzero": int((tok != 0).sum()), "prompt_mask_true": int(tm.sum()),
         "pixel_mean": float(np.mean([v.mean() for v in imgs.values()]))})

    # ------------------------------------------------------------------ 1. weights
    rng = jax.random.key(config.seed)
    t0 = time.time()
    train_state, state_sharding = U.init_train_state(config, rng, mesh, resume=False)
    jax.block_until_ready(train_state)
    init_s = time.time() - t0
    preport = U.param_report(config, train_state.params)
    check("1_weights_loaded", (
        preport["n_lora_a"] > 0 and preport["n_lora_b"] > 0
        and preport["n_params_trainable"] > 0
        and preport["n_vision_tower_tensors_trainable"] == 0),
        {"init_seconds": round(init_s, 2), **preport,
         "weight_loader": str(config.weight_loader.params_path),
         "note": "trainable = LoRA factors + the non-LLM modules the official filter leaves open "
                 "(action projection, extra embedding, norms); the vision tower is additionally "
                 "frozen by the A1 filter, which is why its trainable tensor count must be 0"})
    print("trainable:", preport["n_params_trainable"], "frozen:", preport["n_params_frozen"])

    t0 = time.time()
    import etils.epath as epath
    base = _model.restore_params(epath.Path(str(CFG.PI05_BASE / "params")), restore_type=np.ndarray)
    t_load = time.time() - t0
    base_flat = U.flat_pure(base)
    train_flat = U.flat_pure(train_state.params)
    diffs, missing, ncmp, max_fp32_gap = {}, [], 0, 0.0
    for k, v in base_flat.items():
        if k not in train_flat:
            missing.append(k)
            continue
        got = np.asarray(train_flat[k])
        ncmp += 1
        if got.shape != np.asarray(v).shape:
            diffs[k] = "shape_mismatch"
            continue
        # The pi05_base checkpoint stores float32; the official training path casts every FROZEN
        # parameter to bfloat16 (train.py: state_map(..., freeze_filter, p.astype(jnp.bfloat16))).
        # So the correct equality test is "the state equals the official bf16 cast of the checkpoint",
        # which must hold bit-exactly.  The raw fp32-vs-bf16 gap is reported separately.
        ref32 = np.asarray(v).astype(np.float32)
        got32 = got.astype(np.float32)
        if got.dtype == np.dtype("bfloat16") or str(got.dtype) == "bfloat16":
            ok = bool(np.array_equal(got32, _downcast_bf16(ref32)))
            kind = "frozen_bf16_cast"
        else:
            # a trainable non-LoRA tensor stays float32, so it must equal the checkpoint exactly
            ok = bool(np.array_equal(got32, ref32))
            kind = "trainable_fp32_exact"
        if not ok:
            diffs[k] = {"kind": kind, "max_abs_gap": float(np.abs(got32 - ref32).max())}
        else:
            max_fp32_gap = max(max_fp32_gap, float(np.abs(got32 - ref32).max()))
    check("1b_base_weights_bitwise", len(diffs) == 0 and not missing,
          {"tensors_in_pi05_base": len(base_flat), "tensors_compared": ncmp,
           "missing_in_train_state": missing, "n_tensors_not_bf16_cast_equal": len(diffs),
           "max_fp32_vs_bf16_state_gap": max_fp32_gap,
           "checkpoint_dtype": str(np.asarray(next(iter(base_flat.values()))).dtype),
           "state_dtype": str(np.asarray(next(iter(train_flat.values()))).dtype),
           "base_reload_seconds": round(t_load, 1),
           "note": "every tensor of the official pi05_base checkpoint is compared with the frozen part "
                   "of the initialised training state; the official training path casts frozen "
                   "parameters to bfloat16, so the equality that must hold bit-exactly is against "
                   "that bf16 cast"})
    del base, base_flat

    # ------------------------------------------------------------------ 9. forward/backward
    ptrain = jax.jit(functools.partial(U.train_step, config),
                     in_shardings=(replicated, state_sharding, data_sharding),
                     out_shardings=(state_sharding, replicated), donate_argnums=(1,))
    train_rng = jax.random.key(config.seed + 1)
    tr_keys = set(U.flat_pure(train_state.params.filter(config.trainable_filter)))
    lora0 = {k: np.asarray(v) for k, v in U.flat_pure(train_state.params.filter(config.trainable_filter)).items()}
    frozen0 = {k: np.asarray(v) for k, v in U.flat_pure(train_state.params).items() if k not in tr_keys}
    with _sharding.set_mesh(mesh):
        t0 = time.time()
        new_state, info = ptrain(train_rng, train_state, batch)
        jax.block_until_ready((new_state, info))
        first_step_s = time.time() - t0
    lora1 = {k: np.asarray(v) for k, v in U.flat_pure(new_state.params.filter(config.trainable_filter)).items()}
    frozen1 = {k: np.asarray(v) for k, v in U.flat_pure(new_state.params).items() if k not in tr_keys}
    moved = {k: float(np.abs(lora1[k] - lora0[k]).max()) for k in lora0}
    frozen_moved = max(float(np.abs(frozen1[k] - frozen0[k]).max()) for k in frozen0)
    check("9_forward_backward", (
        bool(np.isfinite(float(info["loss"]))) and bool(np.isfinite(float(info["grad_norm"])))
        and max(moved.values()) > 0.0 and frozen_moved == 0.0),
        {"loss": float(info["loss"]), "grad_norm": float(info["grad_norm"]),
         "param_norm": float(info["param_norm"]),
         "max_lora_param_change": max(moved.values()),
         "n_lora_tensors_changed": int(sum(v > 0 for v in moved.values())),
         "n_lora_tensors": len(moved),
         "max_frozen_param_change": frozen_moved,
         "first_step_seconds": round(first_step_s, 2),
         "note": "one real optimisation step of the official train_step: loss finite, gradient finite, "
                 "LoRA factors changed, frozen backbone bit-identical (no weight decay leak)"})

    # ------------------------------------------------------------------ 10. checkpoint round trip
    ckdir = OUT / "checkpoints/preflight_roundtrip"
    if ckdir.exists():
        shutil.rmtree(ckdir)
    mgr = U.make_manager(ckdir, max_to_keep=2)
    step_saved = int(new_state.step)
    t0 = time.time()
    U.save_lora(mgr, new_state, config, step=step_saved)
    mgr.wait_until_finished()
    save_s = time.time() - t0
    size_mb = sum(f.stat().st_size for f in ckdir.rglob("*") if f.is_file()) / 1e6
    fresh, _ = U.init_train_state(config, rng, mesh, resume=False)
    # The optimizer object (tx) is part of the pytree metadata that jax.jit matches against, so the
    # independently initialised state has to carry the SAME tx as the state that was saved - otherwise
    # the comparison fails on metadata, not on numbers.  tx is stateless; the parameters and the
    # optimizer state being compared still come from disk.
    fresh = dataclasses.replace(fresh, tx=new_state.tx)
    restored, _raw = U.restore_lora(mgr, fresh, config, step=step_saved)
    jax.block_until_ready(restored)
    a_flat = U.flat_pure(new_state.params.filter(config.trainable_filter))
    b_flat = U.flat_pure(restored.params.filter(config.trainable_filter))
    rt_diff = max(float(np.abs(np.asarray(a_flat[k]) - np.asarray(b_flat[k])).max()) for k in a_flat)
    la = jax.tree_util.tree_leaves(jax.device_get(new_state.opt_state))
    lb = jax.tree_util.tree_leaves(jax.device_get(restored.opt_state))
    opt_diff = max(float(np.abs(np.asarray(x) - np.asarray(y)).max()) for x, y in zip(la, lb))
    # continue BOTH trajectories for three more optimisation steps on identical batches: a correct
    # resume must reproduce the uninterrupted loss sequence and end in the same parameters
    cont_loader = _data_loader.create_data_loader(config, sharding=data_sharding, shuffle=False)
    cont = [next(iter(cont_loader)) for _ in range(3)]
    s_a, s_b = new_state, restored
    la_losses, lb_losses = [], []
    with _sharding.set_mesh(mesh):
        for b in cont:
            s_a, i_a = ptrain(train_rng, s_a, b)
            s_b, i_b = ptrain(train_rng, s_b, b)
            jax.block_until_ready((i_a, i_b))
            la_losses.append(float(i_a["loss"]))
            lb_losses.append(float(i_b["loss"]))
    sa_flat = U.flat_pure(s_a.params.filter(config.trainable_filter))
    sb_flat = U.flat_pure(s_b.params.filter(config.trainable_filter))
    end_diff = max(float(np.abs(np.asarray(sa_flat[k]) - np.asarray(sb_flat[k])).max()) for k in sa_flat)
    loss_gap = max(abs(x - y) for x, y in zip(la_losses, lb_losses))
    check("10_checkpoint_roundtrip", (
        rt_diff == 0.0 and opt_diff == 0.0 and int(restored.step) == step_saved
        and loss_gap < 1e-6 and end_diff == 0.0),
        {"restored_step": int(restored.step), "saved_step": step_saved,
         "lora_params_max_abs_diff": rt_diff, "opt_state_max_abs_diff": opt_diff,
         "uninterrupted_losses_3_steps": la_losses, "restored_losses_3_steps": lb_losses,
         "max_loss_gap_over_3_steps": loss_gap,
         "lora_params_after_3_more_steps_max_abs_diff": end_diff,
         "checkpoint_size_mb": round(size_mb, 1), "save_seconds": round(save_s, 2),
         "note": "LoRA-only checkpoint (frozen params are re-derived from pi05_base). The restored "
                 "optimizer state is compared elementwise, and both trajectories are continued for "
                 "three optimisation steps: losses and final parameters must coincide"})
    mgr.close()
    if not a.keep_checkpoint:
        shutil.rmtree(ckdir, ignore_errors=True)
        rep["roundtrip_checkpoint_removed"] = True

    # ------------------------------------------------------------------ 7/8. budgets
    dev_stats = jax.local_devices()[0].memory_stats() or {}
    gpus = gpu_snapshot()
    vb = next(iter(_data_loader.create_data_loader(config, sharding=data_sharding, shuffle=False)))
    vfn = U.make_val_loss_fn(config)
    t0 = time.time()
    # note: new_state's buffers were donated to the continuation steps above, so the live state here
    # is s_a (the uninterrupted trajectory after three more steps)
    vl = float(vfn(s_a, vb, U.val_rng(config.seed, 0)))
    val_s = time.time() - t0
    peak = float(dev_stats.get("peak_bytes_in_use", 0)) / 1e9
    check("7_gpu_memory", dev_stats.get("bytes_in_use", 0) > 0,
          {"jax_bytes_in_use_gb": round(float(dev_stats.get("bytes_in_use", 0)) / 1e9, 2),
           "jax_peak_bytes_in_use_gb": round(peak, 2),
           "jax_mem_reserved_gb": round(float(dev_stats.get("bytes_reserved", 0)) / 1e9, 2),
           "nvidia_smi": gpus, "val_loss": vl, "val_loss_seconds": round(val_s, 2),
           "note": "only GPU 0 is visible to this process (CUDA_VISIBLE_DEVICES=0)"})
    free = free_gb()
    check("8_disk_budget", free > 5.0,
          {"free_gb": round(free, 1), "resume_checkpoint_mb": round(size_mb, 1),
           "planned_kept_resume_checkpoints": 5,
           "total_planned_gb": round(6 * size_mb / 1e3, 3),
           "official_full_checkpoint_gb_avoided": 6.7,
           "note": "the official saver writes the full 3.35B params per checkpoint (6.7 GB); with "
                   "26 GB free the run uses LoRA-only checkpoints instead"})

    rep["summary"] = {"n_checks": len(rep["checks"]),
                      "n_pass": sum(1 for c in rep["checks"].values() if c["pass"]),
                      "n_fail": sum(1 for c in rep["checks"].values() if not c["pass"]),
                      "failed": [k for k, c in rep["checks"].items() if not c["pass"]]}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print("SUMMARY:", rep["summary"])
    print("WROTE", out)
    return 0 if rep["summary"]["n_fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
