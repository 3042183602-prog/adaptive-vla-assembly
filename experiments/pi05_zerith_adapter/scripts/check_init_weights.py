#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-1 / Task 4-5 - verify pi05_base and compare the two initialisations.

Both checkpoints are loaded with the official restore path into the ZERITH model config, so this
answers, with real tensors rather than by assumption:
  * is the parameter tree identical (names/shapes/dtypes)?
  * how much do the values differ, globally and per module block (paligemma vs action expert)?
  * does each checkpoint actually produce a valid action chunk on a real ZERITH observation?
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
W = Path.home() / "experiments/pi05_zerith_workspace"
ADAPTER = Path.home() / "experiments/pi05_zerith_adapter"
REPO = Path.home() / "experiments/pi05_bootstrap/repos/openpi"

ap = argparse.ArgumentParser()
ap.add_argument("--base", default=str(W / "checkpoints/openpi-assets/checkpoints/pi05_base"))
ap.add_argument("--droid", default=str(Path.home() / "experiments/pi05_bootstrap/model_cache/"
                                      "openpi-assets/checkpoints/pi05_droid"))
ap.add_argument("--dataset-root", default=str(W / "datasets/zerith/m3_11_0_peg_in_hole_full"))
ap.add_argument("--source-index", default=str(W / "datasets/zerith/m3_11_0_peg_in_hole_full_source_index.json"))
ap.add_argument("--assets-root", default=str(ADAPTER / "assets"))
ap.add_argument("--out", default=str(W / "results/init_weights_compare.json"))
ap.add_argument("--skip-inference", action="store_true")
a = ap.parse_args()

import numpy as np  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "packages/openpi-client/src"))
sys.path.insert(0, str(ADAPTER / "configs"))
import jax.numpy as jnp  # noqa: E402
import pi05_zerith as Z  # noqa: E402
from openpi.models import model as _model  # noqa: E402
from openpi.shared import normalize as _normalize  # noqa: E402


def flatten(tree):
    import flax.traverse_util as tu
    return tu.flatten_dict(tree, sep="/")


def main():
    rep = {"base": a.base, "droid": a.droid, "checks": {}}
    cfg = Z.build_train_config(repo_id="zerith/m3_11_0_peg_in_hole_full")

    pb = flatten(_model.restore_params(Path(a.base) / "params", dtype=jnp.bfloat16))
    pd = flatten(_model.restore_params(Path(a.droid) / "params", dtype=jnp.bfloat16))
    names_b, names_d = set(pb.keys()), set(pd.keys())
    rep["param_tree"] = {
        "n_tensors_base": len(pb), "n_tensors_droid": len(pd),
        "identical_names": names_b == names_d,
        "only_in_base": sorted(names_b - names_d)[:5],
        "only_in_droid": sorted(names_d - names_b)[:5],
        "shape_mismatches": [k for k in (names_b & names_d)
                             if np.shape(pb[k]) != np.shape(pd[k])][:5],
        "dtype_base": str(pb[sorted(names_b)[0]].dtype),
        "dtype_droid": str(pd[sorted(names_d)[0]].dtype),
        "n_params_base": int(sum(np.size(v) for v in pb.values())),
    }
    rep["param_tree"]["identical"] = bool(rep["param_tree"]["identical_names"]
                                          and not rep["param_tree"]["shape_mismatches"])

    # per-block value differences
    def block_of(k):
        if "llm" in k or "img" in k:
            return "paligemma"
        if "action_expert" in k or "action_in" in k or "action_out" in k or "time_mlp" in k:
            return "action_expert"
        return "other"

    agg = {}
    for k in sorted(names_b & names_d):
        xb = np.asarray(pb[k], dtype=np.float32).ravel()
        xd = np.asarray(pd[k], dtype=np.float32).ravel()
        b = block_of(k)
        d = agg.setdefault(b, {"sum_sq_diff": 0.0, "sum_sq_base": 0.0, "n_tensors": 0,
                               "max_rel": 0.0, "n_tensors_changed": 0})
        diff = float(np.sum((xb - xd) ** 2))
        base = float(np.sum(xb ** 2))
        d["sum_sq_diff"] += diff
        d["sum_sq_base"] += base
        d["n_tensors"] += 1
        rel = diff / (base + 1e-12)
        d["max_rel"] = max(d["max_rel"], rel)
        if rel > 1e-6:
            d["n_tensors_changed"] += 1
    for b, d in agg.items():
        d["rel_l2_difference"] = float(np.sqrt(d["sum_sq_diff"] / (d["sum_sq_base"] + 1e-12)))
        d.pop("sum_sq_diff"), d.pop("sum_sq_base")
    rep["value_difference_by_block"] = agg

    if not a.skip_inference:
        from openpi.policies import policy_config as _pc
        ns = _normalize.load(Path(a.assets_root) / cfg.name / "zerith_m3_11_0")
        idx = json.loads(Path(a.source_index).read_text())
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        ds = LeRobotDataset(idx["repo_id"], root=a.dataset_root)
        item = ds[0]
        img = {k: np.asarray(item[f"observation.images.{k}"]) for k in ("cam_a", "cam_b")}
        obs = {"observation/state": np.asarray(item["observation.state"], dtype=np.float32),
               "observation/images/cam_a": (np.moveaxis(img["cam_a"], 0, -1) * 255).astype(np.uint8),
               "observation/images/cam_b": (np.moveaxis(img["cam_b"], 0, -1) * 255).astype(np.uint8),
               "prompt": idx["prompt"]}
        import time
        for label in ("base", "droid"):
            ckpt = Path(a.base if label == "base" else a.droid)
            t0 = time.time()
            pol = _pc.create_trained_policy(cfg, ckpt, norm_stats=ns)
            load_s = time.time() - t0
            t0 = time.time()
            out = pol.infer(obs)
            first_s = time.time() - t0
            acts = np.asarray(out["actions"])
            t0 = time.time()
            out2 = pol.infer(obs)
            second_s = time.time() - t0
            rep[f"inference_{label}"] = {
                "load_s": round(load_s, 2), "first_infer_s": round(first_s, 3),
                "second_infer_s": round(second_s, 3),
                "shape": list(acts.shape),
                "finite": bool(np.isfinite(acts).all()),
                "min": float(acts.min()), "max": float(acts.max()), "mean": float(acts.mean()),
                "first_action": [round(float(v), 4) for v in acts[0]],
                "second_call_finite": bool(np.isfinite(np.asarray(out2["actions"])).all()),
            }
            print("%s: load %.2fs first %.2fs second %.3fs shape %s finite %s"
                  % (label, load_s, first_s, second_s, acts.shape,
                     rep[f"inference_{label}"]["finite"]), flush=True)
            del pol
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1,
                                      default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                           encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("param_tree", "value_difference_by_block")}, indent=1)[:2000])
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
