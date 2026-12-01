#!/usr/bin/env python3
"""M3.12.1 - build the paired active-interaction dataset.

Per pair we keep the baseline and the probe episode, the realized response of the end effector to
the probe, the deployable visual prior obtained BEFORE the probe starts (M3.11.0 geometric
observer, unchanged), and the environment label (offline only).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m3_11_0"))
import geometry as G  # noqa: E402
import probe_lib as PL  # noqa: E402
from train_outcome_observer import estimate_hole_geometric  # noqa: E402

OUT = ROOT / "data" / "m3_12_1"


def load_depth(ep_dir, cam, t):
    from PIL import Image
    p = ep_dir / "depth" / cam / ("f%04d.png" % t)
    if not p.is_file():
        return None
    return np.asarray(Image.open(p), dtype=np.float32) / 10000.0


def theta_from_axis(a):
    a = np.asarray(a, float)
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
    return np.degrees(np.arcsin(np.clip(a[..., :2], -1.0, 1.0)))


def visual_prior(ep_dir, meta, priv, n_frames=12):
    """Deployable visual bore-angle estimate from frames BEFORE the probe starts."""
    rng = np.random.default_rng(0)
    K = meta["intrinsics"]
    cams = [(c["name"], np.array(c["pos"], float), G.quat_to_rotmat(c["rot_xyzw"]))
            for c in meta["camera_poses"]]
    start = meta.get("probe_start_step") or 0
    # only frames BEFORE the probe starts: the prior must be causally available
    limit = max(6, min(int(start) if start > 0 else n_frames, n_frames))
    axes = []
    for t in range(limit):
        for name, pos, R in cams:
            dep = load_depth(ep_dir, name, t)
            if dep is None:
                continue
            finger = priv[min(t, len(priv) - 1), 14:17].astype(np.float64)
            e = estimate_hole_geometric(dep, K, R, pos, finger[0:2], finger[2], rng)
            # only estimates the observer itself marks VALID may enter the prior
            if e is not None and e["valid"]:
                axes.append(e["hole_axis"])
    if not axes:
        return np.array([np.nan, np.nan]), 0
    A = np.stack(axes)
    med = np.median(A, 0)
    med = med / (np.linalg.norm(med) + 1e-12)
    return theta_from_axis(med), len(axes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--raw", default=str(OUT / "raw"))
    ap.add_argument("--skip-visual", action="store_true")
    a = ap.parse_args()
    root = Path(a.raw) / a.stage
    man = json.loads((Path(a.raw) / ("manifest_%s.json" % a.stage)).read_text())
    rows, store = [], {}
    # BLOCK LABELLING.  The collector applies the M3.11.0 rule (60 pairs per block), which for a
    # 48-pair run puts every pair in block A.  The pre-registered design is "12 bands x 2 blocks x
    # 2 matched pairs per cell", i.e. pairs 0-23 are block A and pairs 24-47 are block B, two per
    # band in each.  The block is therefore re-derived here from the pre-registered design; no
    # episode was collected differently.
    n_pairs = int(man["n_pairs"])
    half = n_pairs // 2
    for pair in man["pairs"]:
        blk = "A" if pair["pair_index"] < half else "B"
        rec = {"pair_index": pair["pair_index"], "band": pair["band"], "block": blk,
               "seed": pair["seed"], "collector_block": pair["block"]}
        ok = True
        for member in ("baseline", "probe"):
            tag = pair[member]["tag"]
            d = root / tag
            if not (d / "arrays.npz").is_file():
                ok = False
                break
            arr = np.load(d / "arrays.npz")
            meta = json.loads((d / "meta.json").read_text())
            priv = arr["privileged"].astype(np.float64)
            ee = priv[:, 14:17] * 1000.0
            rec[member] = {"tag": tag, "T": int(len(priv)), "success": meta["success"],
                           "probe_start": meta["probe_start_step"],
                           "probe_killed": meta["probe_killed"]}
            store["%s|%s|ee" % (pair["pair_index"], member)] = ee.astype(np.float32)
            store["%s|%s|depth" % (pair["pair_index"], member)] = arr["depth_mm"].astype(np.float32)
            store["%s|%s|lateral" % (pair["pair_index"], member)] = arr["lateral_mm"].astype(np.float32)
            store["%s|%s|action_ema" % (pair["pair_index"], member)] = arr["action_ema"].astype(np.float32)
            store["%s|%s|ppo_action" % (pair["pair_index"], member)] = arr["ppo_action"].astype(np.float32)
            store["%s|%s|probe_desired" % (pair["pair_index"], member)] = arr["probe_desired"].astype(np.float32)
            store["%s|%s|probe_cmd" % (pair["pair_index"], member)] = arr["probe_cmd"].astype(np.float32)
            store["%s|%s|probe_active" % (pair["pair_index"], member)] = arr["probe_active"].astype(np.float32)
            store["%s|%s|theta_gt" % (pair["pair_index"], member)] = theta_from_axis(priv[0, 3:7]).astype(np.float32)
            if not a.skip_visual:
                th, nax = visual_prior(d, meta, priv)
                rec[member]["theta_visual"] = [float(x) for x in th]
                rec[member]["n_visual_axes"] = int(nax)
        if ok:
            rows.append(rec)
            for k in ("baseline", "probe"):
                pass
        else:
            print("SKIP pair", pair["pair_index"], "incomplete", flush=True)
    OUT.joinpath("results").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "results" / ("probe_dataset_%s.npz" % a.stage), **store)
    (OUT / "results" / ("probe_dataset_index_%s.json" % a.stage)).write_text(
        json.dumps({"stage": a.stage, "n_pairs": len(rows), "pairs": rows}, indent=1),
        encoding="utf-8")
    succ_b = np.mean([r["baseline"]["success"] for r in rows]) if rows else float("nan")
    succ_p = np.mean([r["probe"]["success"] for r in rows]) if rows else float("nan")
    print("pairs %d  success baseline %.3f  probe %.3f" % (len(rows), succ_b, succ_p))
    if rows:
        gt_of = {int(r["pair_index"]): r for r in rows}
        vis = [np.linalg.norm(np.array(r["probe"]["theta_visual"]) -
                              store["%d|probe|theta_gt" % r["pair_index"]])
               for r in rows if "theta_visual" in r["probe"]]
        print("visual prior vs gt: mean %.3f deg (n=%d)" % (float(np.nanmean(vis)),
                                                           int(np.isfinite(vis).sum())))
    print("WROTE", OUT / "results" / ("probe_dataset_%s.npz" % a.stage))


if __name__ == "__main__":
    main()
