#!/usr/bin/env python3
"""pi05_bootstrap - official pi0.5 (pi05_droid) inference smoke test.

Runs the UNMODIFIED official OpenPI inference path:

    from openpi.training import config as _config
    from openpi.policies import policy_config
    from openpi.shared import download
    config = _config.get_config("pi05_droid")
    checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")
    policy = policy_config.create_trained_policy(config, checkpoint_dir)

with the standard DROID example input from openpi/policies/droid_policy.py::make_droid_example()
and a caller-supplied language instruction.

Everything it reports is measured at run time: shapes and dtypes come from the tensors the official
transforms produce, and the expected output shape is derived from the loaded config
(action_horizon) plus the official DroidOutputs transform (actions[..., :8]), never assumed.

Usage:
    python scripts/pi05_smoke_test.py --prompt "insert the peg into the hole" --runs 4
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = "gs://openpi-assets/checkpoints/pi05_droid"

ap = argparse.ArgumentParser()
ap.add_argument("--prompt", default="insert the peg into the hole")
ap.add_argument("--runs", type=int, default=4, help=">=4: the first call includes compilation")
ap.add_argument("--ckpt", default=DEFAULT_CKPT)
ap.add_argument("--out", default=str(W / "results/smoke_test.json"))
ap.add_argument("--log", default=str(W / "logs/inference.log"))
ap.add_argument("--save-npy", default=str(W / "results/smoke_actions.npy"))
ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES for this process")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

# The work dir owns the checkpoint cache; GPU 1 belongs to other users, so only GPU 0 is exposed.
os.environ.setdefault("OPENPI_DATA_HOME", str(W / "model_cache"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("HF_HOME", "/dev/shm/pi05_hf")

import numpy as np  # noqa: E402


def log(msg, fh=None):
    line = "%s %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    if fh is not None:
        fh.write(line + "\n")
        fh.flush()


def gpu_mem():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        rows = [r.split(",") for r in out.strip().splitlines()]
        return [{"index": int(r[0]), "used_MiB": int(r[1]), "total_MiB": int(r[2]),
                 "util_pct": int(r[3])} for r in rows]
    except Exception as e:  # noqa: BLE001
        return [{"error": str(e)}]


def shape_dtype(x):
    if isinstance(x, np.ndarray):
        return {"shape": list(x.shape), "dtype": str(x.dtype)}
    if isinstance(x, dict):
        return {k: shape_dtype(v) for k, v in x.items()}
    if isinstance(x, str):
        return {"type": "str", "len": len(x), "value": x}
    if isinstance(x, (bool, np.bool_)):
        return {"type": "bool", "value": bool(x)}
    return {"type": type(x).__name__, "repr": repr(x)[:120]}


def main():
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rep = {"stage": "pi05_bootstrap", "task": "official pi0.5 (pi05_droid) inference smoke test",
           "host": platform.node(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "argv": sys.argv, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "openpi_data_home": os.environ.get("OPENPI_DATA_HOME")}
    with open(args.log, "a", encoding="utf-8") as fh:
        log("=" * 78, fh)
        log("pi05 smoke test: prompt=%r runs=%d ckpt=%s" % (args.prompt, args.runs, args.ckpt), fh)
        rep["gpu_before"] = gpu_mem()
        log("gpu before: %s" % rep["gpu_before"], fh)

        t0 = time.time()
        import jax
        import openpi
        from openpi.training import config as _config
        from openpi.policies import policy_config
        from openpi.policies import droid_policy
        from openpi.models import model as _model
        from openpi.shared import download
        rep["versions"] = {"python": sys.version.split()[0], "jax": jax.__version__,
                           "jax_backend": jax.default_backend(),
                           "jax_devices": [str(d) for d in jax.devices()],
                           "openpi_path": openpi.__file__}
        import flax
        rep["versions"]["flax"] = flax.__version__
        rep["versions"]["numpy"] = np.__version__
        log("versions: %s" % rep["versions"], fh)

        # ---------------------------------------------------------------- config
        config = _config.get_config("pi05_droid")
        m = config.model
        rep["config"] = {"name": config.name, "model_type": str(m.model_type),
                         "action_dim": int(m.action_dim), "action_horizon": int(m.action_horizon),
                         "max_token_len": int(m.max_token_len), "dtype": m.dtype,
                         "pi05": bool(m.pi05),
                         "paligemma_variant": str(m.paligemma_variant),
                         "action_expert_variant": str(m.action_expert_variant),
                         "image_resolution": list(_model.IMAGE_RESOLUTION)}
        try:
            grp = config.data.data_transforms(config.model)
            rep["config"]["data_transforms"] = {
                "inputs": [type(t).__name__ for t in grp.inputs],
                "outputs": [type(t).__name__ for t in grp.outputs]}
        except Exception as e:  # noqa: BLE001
            rep["config"]["data_transforms"] = {"error": str(e)}
        log("config: %s" % json.dumps(rep["config"]), fh)

        # ---------------------------------------------------------------- weights
        t = time.time()
        ckpt = download.maybe_download(args.ckpt)
        rep["checkpoint"] = {"uri": args.ckpt, "local_path": str(ckpt),
                             "resolve_s": round(time.time() - t, 3),
                             "was_already_cached": bool(time.time() - t < 2.0)}
        files = [p for p in Path(ckpt).rglob("*") if p.is_file()]
        rep["checkpoint"]["n_files"] = len(files)
        rep["checkpoint"]["bytes"] = sum(p.stat().st_size for p in files)
        rep["checkpoint"]["size_gb"] = round(rep["checkpoint"]["bytes"] / 2 ** 30, 3)
        log("checkpoint resolved: %s (%d files, %.2f GB, %.2fs)"
            % (ckpt, len(files), rep["checkpoint"]["size_gb"], rep["checkpoint"]["resolve_s"]), fh)

        t = time.time()
        policy = policy_config.create_trained_policy(config, ckpt)
        rep["load_s"] = round(time.time() - t, 2)
        rep["gpu_after_load"] = gpu_mem()
        log("policy loaded in %.2fs; gpu: %s" % (rep["load_s"], rep["gpu_after_load"]), fh)

        # ---------------------------------------------------------------- official test input
        example = droid_policy.make_droid_example()
        example["prompt"] = args.prompt
        rep["input_raw"] = shape_dtype(example)
        transformed = droid_policy.DroidInputs(model_type=_model.ModelType.PI05)(dict(example))
        ex_max = transformed
        rep["input_transformed"] = shape_dtype(ex_max)
        rep["input_note"] = ("make_droid_example() produces random uint8 images and random state; "
                             "the prompt is replaced by the caller's instruction. DroidInputs maps "
                             "them to state (8,) = 7 joint + 1 gripper, base_0_rgb / left_wrist_0_rgb "
                             "/ right_wrist_0_rgb images with masks.")
        log("input (raw): %s" % json.dumps(rep["input_raw"]), fh)
        log("input (after official DroidInputs): %s" % json.dumps(rep["input_transformed"]), fh)

        # ---------------------------------------------------------------- inference
        expect_shape = [int(m.action_horizon), 8]
        rep["expected_output_shape"] = expect_shape
        rep["expected_output_note"] = (
            "model action_horizon=%d from config; DroidOutputs returns actions[..., :8] (7 joints + "
            "gripper) out of the model's %d-D action vector" % (int(m.action_horizon), int(m.action_dim)))
        runs = []
        for i in range(int(args.runs)):
            t = time.time()
            # pass the RAW example: Policy.infer applies the official DroidInputs itself, so feeding
            # it the already-transformed dict would double-transform it
            out = policy.infer(example)
            dt = time.time() - t
            actions = np.asarray(out["actions"])
            finite = bool(np.isfinite(actions).all())
            r = {"run": i + 1, "wall_s": round(dt, 3),
                 "infer_ms_reported": round(float(out["policy_timing"]["infer_ms"]), 2),
                 "actions_shape": list(actions.shape), "actions_dtype": str(actions.dtype),
                 "finite": finite, "has_nan": bool(np.isnan(actions).any()),
                 "has_inf": bool(np.isinf(actions).any()),
                 "min": float(actions.min()), "max": float(actions.max()),
                 "mean": float(actions.mean()), "std": float(actions.std()),
                 "per_dim_mean": [round(float(v), 5) for v in actions.mean(0)],
                 "per_dim_min": [round(float(v), 5) for v in actions.min(0)],
                 "per_dim_max": [round(float(v), 5) for v in actions.max(0)],
                 "compiled": i > 0}
            runs.append(r)
            log("run %d: %.3fs (infer_ms=%.1f) shape=%s dtype=%s finite=%s min=%.4f max=%.4f "
                "mean=%.4f std=%.4f" % (i + 1, dt, r["infer_ms_reported"], actions.shape,
                                        actions.dtype, finite, r["min"], r["max"], r["mean"],
                                        r["std"]), fh)
            if i == 0:
                np.save(args.save_npy, actions)
                rep["saved_actions"] = args.save_npy
        rep["runs"] = runs
        rep["timing"] = {"first_s": runs[0]["wall_s"],
                         "mean_after_first_s": round(float(np.mean([r["wall_s"] for r in runs[1:]])),
                                                     3) if len(runs) > 1 else None,
                         "min_after_first_s": round(float(np.min([r["wall_s"] for r in runs[1:]])),
                                                    3) if len(runs) > 1 else None}
        rep["gpu_after_infer"] = gpu_mem()

        # ---------------------------------------------------------------- checks
        shapes_ok = all(r["actions_shape"] == expect_shape for r in runs)
        checks = {
            "model_loaded": True,
            "n_inference_calls": len(runs),
            "at_least_4_calls": len(runs) >= 4,
            "output_shape_matches_config": shapes_ok,
            "no_nan": not any(r["has_nan"] for r in runs),
            "no_inf": not any(r["has_inf"] for r in runs),
            "all_finite": all(r["finite"] for r in runs),
            "nonzero_output": all(abs(r["mean"]) > 0 or r["std"] > 0 for r in runs),
            "gpu_backend": rep["versions"]["jax_backend"] == "gpu",
        }
        rep["checks"] = checks
        rep["PASS"] = bool(all(v for k, v in checks.items() if isinstance(v, bool)))
        log("checks: %s" % json.dumps(checks), fh)
        log("RESULT: %s" % ("PASS" if rep["PASS"] else "FAIL"), fh)
        rep["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        Path(args.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
        log("WROTE %s" % args.out, fh)
    return 0 if rep.get("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
