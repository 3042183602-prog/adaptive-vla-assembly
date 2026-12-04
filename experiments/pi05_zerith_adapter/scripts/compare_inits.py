#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-1 - controlled comparison of the two initialisations on ZERITH data.

Two modes:
  --model base|droid   load ONE checkpoint into the verified ZERITH config, run N inferences on
                       IDENTICAL observations with IDENTICAL flow-matching noise, and record action
                       statistics, timing and GPU memory.  One model per process so the GPU numbers
                       are not polluted by the other checkpoint.
  --merge              compare the parameter trees of both checkpoints (host memory only) and the
                       action outputs collected by the two runs.

Fairness rules enforced here: same ZERITH normalization stats (computed from the training split),
same input transform chain, same prompt, same noise (seeded, identical across models), same
num_steps, no per-model tuning.  Nothing is written to either checkpoint directory.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

W = Path.home() / "experiments/pi05_zerith_workspace"
ADAPTER = Path.home() / "experiments/pi05_zerith_adapter"
REPO = Path.home() / "experiments/pi05_bootstrap/repos/openpi"
DROID = Path.home() / "experiments/pi05_bootstrap/model_cache/openpi-assets/checkpoints/pi05_droid"
BASE = W / "checkpoints/openpi-assets/checkpoints/pi05_base"
DS = W / "datasets/zerith/m3_11_0_peg_in_hole_full"
IDX = W / "datasets/zerith/m3_11_0_peg_in_hole_full_source_index.json"
NS_DIR = W / "assets/pi05_zerith/zerith_m3_11_0"
PROMPT = "insert the peg into the hole"
CKPTS = {"base": BASE, "droid": DROID}

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=("base", "droid"))
ap.add_argument("--merge", action="store_true")
ap.add_argument("--n-obs", type=int, default=8)
ap.add_argument("--num-steps", type=int, default=10)
ap.add_argument("--seed", type=int, default=12345)
a = ap.parse_args()

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "packages/openpi-client/src"))
sys.path.insert(0, str(ADAPTER / "configs"))

import numpy as np  # noqa: E402


def gpu_mem():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    rows = [r.split(",") for r in out.strip().splitlines()]
    return [{"index": int(r[0]), "used_MiB": int(r[1]), "util_pct": int(r[2])} for r in rows]


def zerith_cfg():
    import pi05_zerith as Z
    cfg = Z.build_train_config(repo_id="zerith/m3_11_0_peg_in_hole_full")
    return dataclasses.replace(cfg, assets_base_dir=str(W / "assets"))


def build_obs(n_obs):
    """Fixed set of real ZERITH observations, spread over the dataset."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset("zerith/m3_11_0_peg_in_hole_full", root=str(DS))
    idx = json.loads(IDX.read_text())
    epis = idx["episodes"]
    picks = []
    for i in range(n_obs):
        e = epis[(i * len(epis)) // n_obs]
        frame_in_ep = int(round((i * 37) % e["steps"]))
        g = None  # resolve through episode offsets
        picks.append((e, frame_in_ep))
    # global frame index for each pick
    off = {}
    acc = 0
    for e in epis:
        off[e["lerobot_episode_index"]] = acc
        acc += e["steps"]
    obs_list, meta = [], []
    for e, f in picks:
        gi = off[e["lerobot_episode_index"]] + f
        it = ds[gi]
        img = {c: np.asarray(it[f"observation.images.{c}"]) for c in ("cam_a", "cam_b")}
        obs_list.append({
            "observation/state": np.asarray(it["observation.state"], dtype=np.float32),
            "observation/images/cam_a": (np.moveaxis(img["cam_a"], 0, -1) * 255.0).astype(np.uint8),
            "observation/images/cam_b": (np.moveaxis(img["cam_b"], 0, -1) * 255.0).astype(np.uint8),
            "prompt": PROMPT,
        })
        meta.append({"dataset_index": int(gi), "source_episode": e["source_episode"],
                     "split": e.get("split"), "block": e["block"], "band": e["band"],
                     "frame_in_episode": int(f),
                     "expert_action": np.asarray(it["action"], dtype=np.float64).tolist()})
    return obs_list, meta


def run_model(which):
    import jax
    import pi05_zerith as Z
    from openpi.policies import policy_config as _pc
    from openpi.shared import normalize as _normalize

    cfg = zerith_cfg()
    ns = _normalize.load(NS_DIR)
    rep = {"model": which, "checkpoint": str(CKPTS[which]), "prompt": PROMPT,
           "num_steps": a.num_steps, "noise_seed": a.seed, "n_obs": a.n_obs,
           "norm_stats_dir": str(NS_DIR), "gpu_before": gpu_mem()}
    obs_list, meta = build_obs(a.n_obs)
    rep["observations"] = meta

    t0 = time.time()
    policy = _pc.create_trained_policy(cfg, CKPTS[which], norm_stats=ns)
    rep["load_s"] = round(time.time() - t0, 2)
    rep["gpu_after_load"] = gpu_mem()

    # identical noise for every model and every observation index
    noises = [np.asarray(jax.random.normal(jax.random.key(a.seed + i), (cfg.model.action_horizon,
                                                                      cfg.model.action_dim)))
              for i in range(len(obs_list))]
    outs, times = [], []
    for i, ob in enumerate(obs_list):
        t0 = time.time()
        out = policy.infer(ob, noise=noises[i])
        dt = time.time() - t0
        acts = np.asarray(out["actions"], dtype=np.float64)      # (15, 6) already unnormalised
        outs.append(acts)
        times.append({"i": i, "wall_s": round(dt, 3),
                      "infer_ms": round(float(out["policy_timing"]["infer_ms"]), 2)})
    rep["gpu_after_infer"] = gpu_mem()
    rep["times"] = times
    rep["first_call_s"] = times[0]["wall_s"]
    steady = [t["wall_s"] for t in times[1:]]
    rep["steady_call_s_mean"] = round(float(np.mean(steady)), 4) if steady else None
    rep["steady_infer_ms_mean"] = round(float(np.mean([t["infer_ms"] for t in times[1:]])), 2) if steady else None

    # ---------------------------------------------------------------- action statistics
    A = np.stack(outs)                                    # (n_obs, 15, 6)
    rep["action_stats"] = {
        "shape": list(A.shape),
        "finite": bool(np.isfinite(A).all()),
        "min": float(A.min()), "max": float(A.max()), "mean": float(A.mean()), "std": float(A.std()),
        "per_dim_mean": [round(float(v), 4) for v in A.mean((0, 1))],
        "per_dim_std": [round(float(v), 4) for v in A.std((0, 1))],
        "per_dim_min": [round(float(v), 4) for v in A.min((0, 1))],
        "per_dim_max": [round(float(v), 4) for v in A.max((0, 1))],
        # temporal smoothness inside a predicted chunk
        "mean_abs_step_diff": round(float(np.mean(np.abs(np.diff(A, axis=1)))), 4),
        "max_abs_step_diff": round(float(np.max(np.abs(np.diff(A, axis=1)))), 4),
        # outliers in normalised units (the data lives in [-1,1] by construction)
        "n_abs_gt_1": int(np.sum(np.abs(A) > 1.0)),
        "frac_abs_gt_1": round(float(np.mean(np.abs(A) > 1.0)), 4),
        "n_abs_gt_1.5": int(np.sum(np.abs(A) > 1.5)),
    }
    # distance to the expert action at the same frame (normalised units)
    E = np.stack([np.asarray(m["expert_action"], dtype=np.float64) for m in meta])   # (n_obs, 6)
    first_step = A[:, 0, :]
    rep["expert_agreement"] = {
        "mean_abs_diff_first_step": [round(float(v), 4) for v in np.abs(first_step - E).mean(0)],
        "rmse_first_step": round(float(np.sqrt(np.mean((first_step - E) ** 2))), 4),
        "note": "diagnostic only: the weights were not trained on ZERITH, so this measures how far "
                "the predicted first action sits from the recorded expert action in normalised units",
    }
    # coverage against the training quantiles
    q01 = np.asarray(ns["actions"].q01, dtype=np.float64)
    q99 = np.asarray(ns["actions"].q99, dtype=np.float64)
    outside = ((A < q01 - 1e-9) | (A > q99 + 1e-9))
    rep["quantile_coverage"] = {
        "frac_outside_train_q01_q99": round(float(outside.mean()), 4),
        "per_dim_frac_outside": [round(float(v), 4) for v in outside.mean((0, 1))],
        "action_q01": [round(float(v), 3) for v in q01],
        "action_q99": [round(float(v), 3) for v in q99],
    }
    rep["actions"] = [[[round(float(v), 5) for v in step] for step in seq] for seq in A]
    out_dir = W / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ("cmp_%s.json" % which)).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("model", "load_s", "first_call_s", "steady_call_s_mean",
                                          "gpu_after_load", "gpu_after_infer")}, indent=1))
    print("action_stats:", json.dumps(rep["action_stats"]))
    print("expert_agreement:", json.dumps(rep["expert_agreement"]))
    print("quantile_coverage:", json.dumps(rep["quantile_coverage"]))
    del policy
    gc.collect()
    return 0


def run_merge():
    import jax.numpy as jnp
    import flax.traverse_util as tu
    from openpi.models import model as _model
    from openpi.shared import normalize as _normalize

    cfg = zerith_cfg()
    rep = {"config": {"name": cfg.name, "action_dim": cfg.model.action_dim,
                      "action_horizon": cfg.model.action_horizon, "pi05": cfg.model.pi05,
                      "dtype": cfg.model.dtype}}

    def flat(p):
        return tu.flatten_dict(_model.restore_params(Path(p) / "params", dtype=jnp.bfloat16), sep="/")

    pb, pd = flat(BASE), flat(DROID)
    nb, nd = set(pb), set(pd)
    tree = {"n_tensors_base": len(nb), "n_tensors_droid": len(nd),
            "identical_names": nb == nd,
            "only_in_base": sorted(nb - nd)[:10], "only_in_droid": sorted(nd - nb)[:10],
            "shape_mismatches": [k for k in (nb & nd) if np.shape(pb[k]) != np.shape(pd[k])][:10],
            "n_params_base": int(sum(np.size(v) for v in pb.values())),
            "n_params_droid": int(sum(np.size(v) for v in pd.values())),
            "dtypes": sorted({str(v.dtype) for v in pb.values()})}
    tree["identical"] = bool(tree["identical_names"] and not tree["shape_mismatches"])
    rep["param_tree"] = tree

    def block_of(k):
        if "action_expert" in k or "time_mlp" in k or "action_in" in k or "action_out" in k:
            return "action_expert"
        if "llm" in k or "img" in k or "embedder" in k:
            return "paligemma"
        return "other"

    agg, per_tensor = {}, []
    for k in sorted(nb & nd):
        xb = np.asarray(pb[k], dtype=np.float32).ravel()
        xd = np.asarray(pd[k], dtype=np.float32).ravel()
        b = block_of(k)
        d = agg.setdefault(b, {"n_tensors": 0, "n_changed": 0, "sum_sq_diff": 0.0,
                               "sum_sq_base": 0.0, "n_values": 0, "max_rel": 0.0})
        diff = float(np.sum((xb - xd) ** 2))
        base = float(np.sum(xb ** 2))
        d["n_tensors"] += 1
        d["n_values"] += int(xb.size)
        d["sum_sq_diff"] += diff
        d["sum_sq_base"] += base
        rel = diff / (base + 1e-12)
        d["max_rel"] = max(d["max_rel"], rel)
        if rel > 1e-8:
            d["n_changed"] += 1
        per_tensor.append({"tensor": k, "block": b, "numel": int(xb.size),
                           "rel_l2": float(np.sqrt(rel)), "abs_mean_abs_diff": float(np.mean(np.abs(xb - xd)))})
    for b, d in agg.items():
        d["rel_l2_difference"] = float(np.sqrt(d["sum_sq_diff"] / (d["sum_sq_base"] + 1e-12)))
        d["mean_abs_diff"] = float(np.sqrt(d["sum_sq_diff"] / max(1, d["n_values"])))
        d.pop("sum_sq_diff"), d.pop("sum_sq_base")
    rep["param_diff_by_block"] = agg
    rep["param_diff_top_changed"] = sorted(per_tensor, key=lambda r: -r["rel_l2"])[:20]
    rep["param_diff_most_identical"] = sorted(per_tensor, key=lambda r: r["rel_l2"])[:10]
    del pb, pd
    gc.collect()

    # cross-model action comparison on identical inputs
    fb = json.loads((W / "results/cmp_base.json").read_text())
    fd = json.loads((W / "results/cmp_droid.json").read_text())
    Ab = np.asarray(fb["actions"], dtype=np.float64)
    Ad = np.asarray(fd["actions"], dtype=np.float64)
    same_obs = [o["dataset_index"] for o in fb["observations"]] == [o["dataset_index"] for o in fd["observations"]]
    rep["cross_model"] = {
        "same_observations": bool(same_obs),
        "same_noise_seed": fb["noise_seed"] == fd["noise_seed"],
        "same_num_steps": fb["num_steps"] == fd["num_steps"],
        "rmse_overall": round(float(np.sqrt(np.mean((Ab - Ad) ** 2))), 4),
        "rmse_first_step": round(float(np.sqrt(np.mean((Ab[:, 0] - Ad[:, 0]) ** 2))), 4),
        "per_dim_rmse": [round(float(v), 4) for v in np.sqrt(np.mean((Ab - Ad) ** 2, (0, 1)))],
        "corr_first_step": round(float(np.corrcoef(Ab[:, 0].ravel(), Ad[:, 0].ravel())[0, 1]), 4),
        "per_obs_rmse": [round(float(v), 4) for v in np.sqrt(np.mean((Ab - Ad) ** 2, (1, 2)))],
    }
    keys = ("checkpoint", "load_s", "first_call_s", "steady_call_s_mean", "steady_infer_ms_mean",
            "action_stats", "expert_agreement", "quantile_coverage", "gpu_after_load", "gpu_after_infer")
    rep["per_model"] = {"base": {k: fb.get(k) for k in keys},
                        "droid": {k: fd.get(k) for k in keys}}
    out = W / "results/init_comparison.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("param_tree", "param_diff_by_block", "cross_model")}, indent=1)[:3000])
    print("WROTE", out)
    return 0


if __name__ == "__main__":
    if a.merge:
        sys.exit(run_merge())
    if not a.model:
        sys.exit("pass --model base|droid or --merge")
    sys.exit(run_model(a.model))
