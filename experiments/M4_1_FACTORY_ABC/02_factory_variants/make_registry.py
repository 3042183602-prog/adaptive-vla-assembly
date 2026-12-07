#!/usr/bin/env python3
"""M4.1 Stage 2 / T3 - build the friction-variant registry (no Isaac import required).

Environments are derived from the ORIGINAL factory hole asset by changing ONLY
``cfg.task.fixed_asset_cfg.friction``.  Geometry, peg, robot, control cfg, reward and the
official success criterion are untouched.

Identity rule (geometry fixed):  env identity = (original asset SHA256, friction, instance index).
Splits are assigned by FRICTION LEVEL, never by episode: every environment of a friction level
lives in exactly one split, so no test friction value ever appears in train/val.

Usage:
  python make_registry.py --out-dir <results/M4_1/factory_variants>
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import variant_common as V

# --- variant design -----------------------------------------------------------------------
# 6 friction levels. Instance counts differ per level so that the total is exactly 18/6/6 while
# TWO extreme levels (0.15, 1.25) stay fully out of train/val.
LEVELS = [
    {"friction": 0.15, "split": "test",  "n_envs": 3,
     "role": "held-out very low friction"},
    {"friction": 0.30, "split": "train", "n_envs": 6,
     "role": "low friction (in-distribution)"},
    {"friction": 0.50, "split": "train", "n_envs": 6,
     "role": "medium friction (in-distribution)"},
    {"friction": 0.75, "split": "train", "n_envs": 6,
     "role": "ORIGINAL factory friction (nominal / frozen-PPO baseline)"},
    {"friction": 1.00, "split": "val",   "n_envs": 6,
     "role": "high friction (validation)"},
    {"friction": 1.25, "split": "test",  "n_envs": 3,
     "role": "held-out very high friction"},
]
BASE_SEED = 20270601
SEED_STRIDE_LEVEL = 1000
SEED_STRIDE_INSTANCE = 17


def env_id(friction, index):
    return "FR%04d_E%02d" % (int(round(friction * 1000)), index)


def phys_id(asset_sha, friction, index):
    import hashlib
    raw = ("%s|%.6f|%d" % (asset_sha, friction, index)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-copy-asset", action="store_true")
    args = ap.parse_args()

    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)
    paths = V.design_paths()
    src_asset = paths["original_usd"]
    if not os.path.isfile(src_asset):
        raise SystemExit("original asset not found: " + src_asset)
    src_sha = V.sha256_file(src_asset)
    src_bytes = os.path.getsize(src_asset)

    # Freeze a read-only copy of the ORIGINAL asset so the variant set is self-contained.
    asset_dir = os.path.join(out, "assets")
    os.makedirs(asset_dir, exist_ok=True)
    asset_copy = os.path.join(asset_dir, "factory_hole_8mm_ORIGINAL.usd")
    if args.no_copy_asset and os.path.isfile(asset_copy):
        pass
    else:
        if os.path.exists(asset_copy):
            if V.sha256_file(asset_copy) != src_sha:
                raise SystemExit("existing frozen asset copy differs from the source asset")
        else:
            shutil.copy2(src_asset, asset_copy)
    copy_sha = V.sha256_file(asset_copy)
    if copy_sha != src_sha:
        raise SystemExit("asset copy SHA mismatch: %s vs %s" % (copy_sha, src_sha))

    envs = []
    for li, lv in enumerate(LEVELS):
        for i in range(lv["n_envs"]):
            eid = env_id(lv["friction"], i)
            seed = BASE_SEED + SEED_STRIDE_LEVEL * li + SEED_STRIDE_INSTANCE * i
            envs.append({
                "env_id": eid,
                "friction": float(lv["friction"]),
                "instance_index": i,
                "split": lv["split"],
                "role": lv["role"],
                "seed": int(seed),
                "asset_usd": asset_copy,
                "asset_usd_source": src_asset,
                "asset_sha256": copy_sha,
                "asset_bytes": src_bytes,
                "physical_id": phys_id(copy_sha, lv["friction"], i),
                "derived_by": "cfg.task.fixed_asset_cfg.friction",
                "geometry_unchanged": True,
                "config_overrides": {
                    "task.fixed_asset_cfg.usd_path": copy_sha,
                    "task.fixed_asset_cfg.friction": float(lv["friction"]),
                },
            })

    counts = {}
    level_table = []
    for lv in LEVELS:
        ids = [e["env_id"] for e in envs if e["friction"] == lv["friction"]]
        n = len(ids)
        counts[lv["split"]] = counts.get(lv["split"], 0) + n
        level_table.append({"friction": lv["friction"], "split": lv["split"],
                            "role": lv["role"], "n_envs": n, "env_ids": ids})
    assert counts.get("train") == 18 and counts.get("val") == 6 and counts.get("test") == 6, counts

    registry = {
        "schema": "m4_1.factory_variants.registry.v1",
        "stage": "M4.1 Stage 2 - friction-only derived Factory environments",
        "generated_unix": time.time(),
        "task": V.TASK,
        "baseline": {
            "asset_usd": asset_copy,
            "asset_usd_source": src_asset,
            "asset_sha256": copy_sha,
            "asset_bytes": src_bytes,
            "geometry": V.GEOMETRY_FINGERPRINT,
            "note": ("Original factory hole asset, byte-identical copy. No geometry, peg, robot, "
                     "control, reward or success-criterion change."),
        },
        "variant_axis": {
            "name": "fixed_asset_friction",
            "cfg_field": "cfg.task.fixed_asset_cfg.friction",
            "applied_by": "factory_utils.set_friction at scene construction",
            "levels": [lv["friction"] for lv in LEVELS],
            "unchanged": ["hole geometry", "peg geometry", "robot", "control cfg",
                          "reward", "official success criterion", "action contract"],
        },
        "identity_rule": ("geometry is fixed, so an environment is uniquely identified by "
                          "(asset_sha256, friction, instance_index); physical_id is the SHA-derived tag"),
        "split_policy": ("splits are assigned per friction LEVEL, not per episode; "
                         "no test friction value appears in train or val"),
        "splits": counts,
        "levels": level_table,
        "env_count": len(envs),
        "environments": envs,
    }
    reg_path = os.path.join(out, "registry.json")
    V.write_json(reg_path, registry)
    reg_sha = V.sha256_file(reg_path)

    manifest = {
        "schema": "m4_1.factory_variants.manifest.v1",
        "generated_unix": time.time(),
        "generator": os.path.abspath(__file__),
        "generator_sha256": V.sha256_file(os.path.abspath(__file__)),
        "common_module_sha256": V.sha256_file(os.path.join(V.HERE, "variant_common.py")),
        "registry": {"path": reg_path, "sha256": reg_sha},
        "asset": {"path": asset_copy, "sha256": copy_sha, "bytes": src_bytes,
                  "source_path": src_asset},
        "counts": {"total": len(envs), **counts},
        "friction_levels": [lv["friction"] for lv in LEVELS],
        "split_assignment": {lv["split"]: [lv["friction"]] for lv in LEVELS},
        "env_ids": [e["env_id"] for e in envs],
        "frozen_ppo": {
            "ckpt": paths["ppo_ckpt"],
            "ckpt_sha256": V.sha256_file(paths["ppo_ckpt"]) if os.path.isfile(paths["ppo_ckpt"]) else None,
            "cfg": paths["ppo_cfg"],
            "cfg_sha256": V.sha256_file(paths["ppo_cfg"]) if os.path.isfile(paths["ppo_cfg"]) else None,
        },
        "design_record": paths["design_json"],
    }
    man_path = os.path.join(out, "manifest.json")
    V.write_json(man_path, manifest)
    print("REGISTRY " + json.dumps({"registry": reg_path, "registry_sha256": reg_sha,
                                    "manifest": man_path, "counts": manifest["counts"],
                                    "asset_sha256": copy_sha}, indent=1))


if __name__ == "__main__":
    main()
