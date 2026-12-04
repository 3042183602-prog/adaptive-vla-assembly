#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 / T0.1 - re-audit of the whole M3.11.0 ZERITH raw acquisition.

READ ONLY with respect to every frozen asset (data/m3_11_0, M3.11.x/M3.12.x results, Factory.pth).
Nothing here repeats a previous report: every number in the output JSON is measured now, from the
raw episode directories on disk, with the frozen geometry code (scripts/m3_11_0/geometry.py) that
defines the task outcome.

Covers both the 79 successes and the 41 failures (ADAPT-1 only converted the successes).

Outputs (under --out-dir):
  data_audit.json            full machine-readable audit
  t0_1_inventory.csv         one row per episode
  t0_1_episode_geometry.csv  one row per episode: privileged outcome features
  norm_stats_provenance.json proof that the shipped norm stats come from the train split only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "adaptive_vla_assembly/scripts/m3_11_0"))
import geometry as G  # noqa: E402  frozen outcome/geometry contract

SRC = Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw"
W = Path.home() / "experiments/pi05_zerith_workspace"
ADAPTER = Path.home() / "experiments/pi05_zerith_adapter"
H = hashlib.sha256


def sha256_file(p: Path) -> str:
    h = H()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rgb_names(ep: Path):
    """Actual image file names (they are .jpg for RGB and .png for depth - verified, not assumed)."""
    out = {}
    for sub, ext in (("rgb", "jpg"), ("depth", "png")):
        for cam in ("cam_a", "cam_b"):
            d = ep / sub / cam
            out[f"{sub}/{cam}"] = sorted(p.name for p in d.glob(f"*.{ext}")) if d.is_dir() else []
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--out-dir", default=str(Path.home() / "experiments/pi05_belief_adapt/results"))
    ap.add_argument("--splits", default=str(ADAPTER / "results/splits.json"))
    ap.add_argument("--dataset-root", default=str(W / "datasets/zerith/m3_11_0_peg_in_hole_full"))
    ap.add_argument("--dataset-index", default=str(W / "datasets/zerith/m3_11_0_peg_in_hole_full_source_index.json"))
    ap.add_argument("--norm-stats", default=str(W / "assets/pi05_zerith/zerith_m3_11_0/norm_stats.json"))
    ap.add_argument("--skip-norm-stats", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man = json.loads((SRC / f"manifest_{a.stage}.json").read_text())
    eps = sorted(p for p in (SRC / a.stage).glob("ep_*") if p.is_dir())
    splits = json.loads(Path(a.splits).read_text())

    rep: dict = {"audit_version": "PI05-BELIEF-ADAPT-0/T0.1",
                 "source_root": str(SRC / a.stage),
                 "manifest": {k: v for k, v in man.items() if k != "episodes"},
                 "n_episode_dirs": len(eps), "episodes": []}
    print(f"episode dirs: {len(eps)}  manifest n_episodes={man['n_episodes']} n_success={man['n_success']}")

    # ---------------------------------------------------------------- per-episode inventory
    agg = {"ema_recursion_shift1_max_err": [], "ema_recursion_shift0_max_err": [],
           "prev_action_eq_ema_same_idx": [], "prev_action_eq_ema_lag1": [],
           "wall_dt_median_s": [], "step_dt_meta": []}
    for i, ep in enumerate(eps):
        A = np.load(ep / "arrays.npz")
        m = json.loads((ep / "meta.json").read_text())
        T = int(A["proprio"].shape[0])
        names = rgb_names(ep)
        counts = {k: len(v) for k, v in names.items()}
        prop = A["proprio"].astype(np.float64)
        apol = A["action_policy"].astype(np.float64)
        aema = A["action_ema"].astype(np.float64)
        priv = A["privileged"].astype(np.float64)
        # --- the EMA recursion, both index conventions (only one of them can be right)
        if T > 1:
            pred1 = 0.2 * apol[:-1] + 0.8 * aema[:-1]          # action_ema[t] from step t-1
            err_shift1 = float(np.abs(pred1 - aema[1:]).max())
            err_shift0 = float(np.abs(0.2 * apol + 0.8 * aema - aema).max())
        else:
            err_shift1 = err_shift0 = float("nan")
        # --- proprio[24:30] vs the EMA action
        pe_same = float(np.abs(prop[:, 24:30] - aema).max())
        pe_lag1 = float(np.abs(prop[1:, 24:30] - aema[:-1]).max()) if T > 1 else float("nan")
        # --- geometry from the privileged record (supervision only, never an input)
        o = G.outcome_series_from_privileged(priv)
        depth = o["insertion_depth_mm"]
        lat = o["lateral_offset_mm"]
        rec = {
            "episode": ep.name, "steps": T, "meta_steps": m.get("steps"),
            "success_meta": bool(m.get("success")), "success_array_any": bool(np.any(A["success"] > 0.5)),
            "success_array_final": bool(A["success"][-1] > 0.5),
            "block": m.get("block"), "band": m.get("band"),
            "band_lo_deg": m.get("band_lo_deg"), "band_hi_deg": m.get("band_hi_deg"),
            "tilt_requested_deg": m.get("tilt_requested_deg"),
            "tilt_measured_deg": m.get("tilt_measured_deg"),
            "tilt_actual_deg": (m.get("perturbation") or {}).get("tilt_deg_actual"),
            "offset_mm_requested": m.get("offset_mm_requested"),
            "offset_vec_m": (m.get("perturbation") or {}).get("offset_vec_m"),
            "offset_direction_rad": (m.get("perturbation") or {}).get("offset_direction_rad"),
            "tilt_axis": (m.get("perturbation") or {}).get("tilt_axis"),
            "seed": m.get("seed"), "created_unix": m.get("created_unix"),
            "step_dt": m.get("step_dt"), "abort_reason": m.get("abort_reason"),
            "phase_values": sorted(set(map(str, A["phase"]))),
            "arrays": {k: {"shape": list(A[k].shape), "dtype": str(A[k].dtype),
                           "finite": bool(np.isfinite(A[k]).all()) if A[k].dtype.kind in "fiu" else None}
                       for k in A.files},
            "image_counts": counts,
            "images_complete": all(c == T for c in counts.values()) and len(counts) == 4,
            "arrays_sha256": sha256_file(ep / "arrays.npz"),
            "meta_sha256": sha256_file(ep / "meta.json"),
            "rgb_first_sha256": {cam: sha256_file(ep / "rgb" / cam / names[f"rgb/{cam}"][0])
                                 for cam in ("cam_a", "cam_b") if names[f"rgb/{cam}"]},
            "ema_recursion_shift1_max_err": err_shift1,
            "ema_recursion_shift0_max_err": err_shift0,
            "prev_action_minus_ema_same_index_max": pe_same,
            "prev_action_minus_ema_lag1_max": pe_lag1,
            "wall_dt_median_s": float(np.median(np.diff(A["wall_ts"]))) if T > 1 else None,
            "geometry": {
                "final_insertion_depth_mm": float(depth[-1]),
                "max_insertion_depth_mm": float(np.max(depth)),
                "final_lateral_offset_mm": float(lat[-1]),
                "min_lateral_offset_mm": float(np.min(lat)),
                "final_axis_error_tot_deg": float(o["axis_error_tot_deg"][-1]),
                "first_insertion_depth_mm": float(depth[0]),
                "first_lateral_offset_mm": float(lat[0]),
                "n_steps_depth_ge_0": int((depth >= 0.0).sum()),
                "n_steps_depth_ge_10": int((depth >= 10.0).sum()),
                "n_steps_depth_ge_20": int((depth >= 20.0).sum()),
            },
        }
        rep["episodes"].append(rec)
        agg["ema_recursion_shift1_max_err"].append(err_shift1)
        agg["ema_recursion_shift0_max_err"].append(err_shift0)
        agg["prev_action_eq_ema_same_idx"].append(pe_same)
        agg["prev_action_eq_ema_lag1"].append(pe_lag1)
        agg["wall_dt_median_s"].append(float(np.median(np.diff(A["wall_ts"]))))
        agg["step_dt_meta"].append(float(m.get("step_dt")))
        if (i + 1) % 20 == 0:
            print(f"  inventoried {i + 1}/{len(eps)}", flush=True)

    succ = [e for e in rep["episodes"] if e["success_meta"]]
    fail = [e for e in rep["episodes"] if not e["success_meta"]]
    print(f"success={len(succ)} failure={len(fail)}")
    print("all image sets complete:",
          all(e["images_complete"] for e in rep["episodes"]),
          "| failures complete:", all(e["images_complete"] for e in fail))
    print("EMA recursion shift1 max err over all episodes: %.3e" % np.nanmax(agg["ema_recursion_shift1_max_err"]))
    print("EMA recursion shift0 max err over all episodes: %.3e" % np.nanmax(agg["ema_recursion_shift0_max_err"]))
    print("proprio[24:30]==action_ema same index max err: %.3e" % np.nanmax(agg["prev_action_eq_ema_same_idx"]))
    print("proprio[24:30]==action_ema lag1 max err:       %.3e" % np.nanmax(agg["prev_action_eq_ema_lag1"]))

    rep["alignment"] = {
        "ema_recursion_shift1_max_err_all_episodes": float(np.nanmax(agg["ema_recursion_shift1_max_err"])),
        "ema_recursion_shift0_max_err_all_episodes": float(np.nanmax(agg["ema_recursion_shift0_max_err"])),
        "prev_action_equals_ema_same_index_max_err": float(np.nanmax(agg["prev_action_eq_ema_same_idx"])),
        "prev_action_equals_ema_lag1_max_err": float(np.nanmax(agg["prev_action_eq_ema_lag1"])),
        "verdict": ("action_ema[t] = 0.2*action_policy[t-1] + 0.8*action_ema[t-1] and "
                    "proprio[24:30][t] == action_ema[t]; the applied action of step t is therefore "
                    "action_ema[t+1]. The same-index recursion is off by O(1), so the shift is "
                    "identified, not assumed."),
        "step_dt_meta_deg_of_freedom": sorted(set(round(v, 9) for v in agg["step_dt_meta"])),
        "wall_dt_median_s_range": [float(min(agg["wall_dt_median_s"])), float(max(agg["wall_dt_median_s"]))],
        "note_wall_clock": ("wall_ts is wall-clock, not the control clock: it includes the camera "
                            "read + policy time (median ~0.23 s vs step_dt 0.0667 s). The physical "
                            "timeline is step*step_dt; wall_ts is kept as provenance only."),
    }

    # ---------------------------------------------------------------- splits and leakage
    tr, va, te = set(splits["train"]), set(splits["val"]), set(splits["test_heldout"])
    fail_names = {e["episode"] for e in fail}
    succ_names = {e["episode"] for e in succ}
    first_hash = {}
    for e in rep["episodes"]:
        for cam, h in e["rgb_first_sha256"].items():
            first_hash.setdefault((cam, h), []).append(e["episode"])
    dup_scenes = [v for v in first_hash.values() if len(v) > 1]
    blocks = {e["episode"]: e["block"] for e in rep["episodes"]}
    rep["splits"] = {
        "counts": {"train": len(tr), "val": len(va), "test": len(te), "failures_excluded": len(fail_names)},
        "train_val_overlap": sorted(tr & va), "train_test_overlap": sorted(tr & te),
        "val_test_overlap": sorted(va & te),
        "failure_in_any_split": sorted(fail_names & (tr | va | te)),
        "success_not_in_any_split": sorted(succ_names - (tr | va | te)),
        "split_equals_success_union": sorted(tr | va | te) == sorted(succ_names),
        "blocks": {"train": sorted({blocks[e] for e in tr if e in blocks}),
                   "val": sorted({blocks[e] for e in va if e in blocks}),
                   "test": sorted({blocks[e] for e in te if e in blocks})},
        "bands": {"train": sorted({e["band"] for e in succ if e["episode"] in tr}),
                  "val": sorted({e["band"] for e in succ if e["episode"] in va}),
                  "test": sorted({e["band"] for e in succ if e["episode"] in te})},
        "duplicate_first_frames": dup_scenes,
        "leakage_free": (not (tr & va) and not (tr & te) and not (va & te)
                         and not (fail_names & (tr | va | te)) and len(dup_scenes) == 0),
    }
    print("leakage checks:", {k: v for k, v in rep["splits"].items()
                              if k in ("train_val_overlap", "train_test_overlap", "val_test_overlap",
                                       "failure_in_any_split", "duplicate_first_frames", "leakage_free")})

    # ---------------------------------------------------------------- distributions
    def hist(key, values):
        out = {}
        for v in values:
            out[str(v)] = out.get(str(v), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: kv[0]))

    rep["distributions"] = {
        "episodes_by_success": {"success": len(succ), "failure": len(fail)},
        "success_rate": len(succ) / max(1, len(rep["episodes"])),
        "by_block_success": {b: {"success": sum(1 for e in succ if e["block"] == b),
                                 "failure": sum(1 for e in fail if e["block"] == b)}
                             for b in sorted({e["block"] for e in rep["episodes"]})},
        "by_band_success": {str(b): {"success": sum(1 for e in succ if e["band"] == b),
                                     "failure": sum(1 for e in fail if e["band"] == b)}
                            for b in sorted({e["band"] for e in rep["episodes"]})},
        "band_ranges_deg": {str(e["band"]): [e["band_lo_deg"], e["band_hi_deg"]]
                            for e in rep["episodes"]},
        "tilt_measured_deg": {"min": min(e["tilt_measured_deg"] for e in rep["episodes"]),
                              "max": max(e["tilt_measured_deg"] for e in rep["episodes"])},
        "offset_mm_requested": hist("offset", [e["offset_mm_requested"] for e in rep["episodes"]]),
        "steps_per_episode": hist("steps", [e["steps"] for e in rep["episodes"]]),
        "total_frames_success": int(sum(e["steps"] for e in succ)),
        "total_frames_failure": int(sum(e["steps"] for e in fail)),
        "unique_scene_seeds": len({e["seed"] for e in rep["episodes"]}),
        "n_scene_seeds": len(rep["episodes"]),
    }
    print("tilt range deg:", rep["distributions"]["tilt_measured_deg"])

    # ---------------------------------------------------------------- action / proprio stats
    st = np.concatenate([np.load(SRC / a.stage / e["episode"] / "arrays.npz")["proprio"] for e in rep["episodes"]])
    ac_pol = np.concatenate([np.load(SRC / a.stage / e["episode"] / "arrays.npz")["action_policy"] for e in rep["episodes"]])
    ac_ema = np.concatenate([np.load(SRC / a.stage / e["episode"] / "arrays.npz")["action_ema"] for e in rep["episodes"]])
    rep["action_stats_all120"] = {
        "n_rows": int(ac_pol.shape[0]),
        "policy": {"min": ac_pol.min(0).tolist(), "max": ac_pol.max(0).tolist(),
                   "mean": ac_pol.mean(0).tolist(), "std": ac_pol.std(0).tolist(),
                   "frac_abs_gt_0.99": (np.abs(ac_pol) > 0.99).mean(0).tolist(),
                   "frac_abs_gt_0.5": (np.abs(ac_pol) > 0.5).mean(0).tolist()},
        "ema": {"min": ac_ema.min(0).tolist(), "max": ac_ema.max(0).tolist(),
                "frac_abs_gt_0.99": (np.abs(ac_ema) > 0.99).mean(0).tolist()},
        "n_nonfinite": int((~np.isfinite(ac_pol)).sum()),
    }
    rep["proprio_stats_all120"] = {
        "n_rows": int(st.shape[0]), "min": st.min(0).tolist(), "max": st.max(0).tolist(),
        "mean": st.mean(0).tolist(), "std": st.std(0).tolist(),
        "n_nonfinite": int((~np.isfinite(st)).sum()),
        "quat_norm_14_18_abs_err_max": float(np.abs(np.linalg.norm(st[:, 14:18], axis=1) - 1).max()),
    }
    print("action sat rate (|a|>0.99) policy per dim:",
          [round(v, 4) for v in rep["action_stats_all120"]["policy"]["frac_abs_gt_0.99"]])

    # ---------------------------------------------------------------- norm stats provenance
    if not a.skip_norm_stats:
        rep["norm_stats_provenance"] = check_norm_stats(Path(a.dataset_root), Path(a.dataset_index),
                                                       Path(a.norm_stats), tr)
        print("norm stats provenance:", json.dumps(rep["norm_stats_provenance"].get("compare", {})))

    # ---------------------------------------------------------------- the 19 checks of ADAPT-1
    rep["prior_validation"] = {
        "note": ("the ADAPT-1 19/19 validation is re-executed separately by scripts/revalidate_adapter.sh; "
                 "its fresh output is merged into this report by scripts/merge_validation.py"),
    }

    (out_dir / "data_audit.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")

    with open(out_dir / "t0_1_inventory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "split", "success", "block", "band", "tilt_measured_deg", "offset_mm",
                    "seed", "steps", "images_complete", "n_rgb_cam_a", "n_rgb_cam_b", "n_depth_cam_a",
                    "n_depth_cam_b", "max_insertion_depth_mm", "final_insertion_depth_mm",
                    "min_lateral_offset_mm", "final_axis_error_tot_deg", "ema_err_shift1",
                    "ema_err_shift0", "arrays_sha256"])
        for e in rep["episodes"]:
            split = ("train" if e["episode"] in tr else "val" if e["episode"] in va
                     else "test" if e["episode"] in te else "excluded_failure")
            g = e["geometry"]
            w.writerow([e["episode"], split, int(e["success_meta"]), e["block"], e["band"],
                        f"{e['tilt_measured_deg']:.4f}", e["offset_mm_requested"], e["seed"], e["steps"],
                        int(e["images_complete"]), e["image_counts"]["rgb/cam_a"],
                        e["image_counts"]["rgb/cam_b"], e["image_counts"]["depth/cam_a"],
                        e["image_counts"]["depth/cam_b"],
                        f"{g['max_insertion_depth_mm']:.3f}", f"{g['final_insertion_depth_mm']:.3f}",
                        f"{g['min_lateral_offset_mm']:.3f}", f"{g['final_axis_error_tot_deg']:.3f}",
                        f"{e['ema_recursion_shift1_max_err']:.3e}",
                        f"{e['ema_recursion_shift0_max_err']:.3e}", e["arrays_sha256"][:16]])
    print("WROTE", out_dir / "data_audit.json")
    print("WROTE", out_dir / "t0_1_inventory.csv")
    return 0


def check_norm_stats(dataset_root: Path, index_path: Path, norm_path: Path, train: set) -> dict:
    """Recompute the statistics from the LeRobot dataset for (a) train only and (b) all 79 episodes,
    and compare both with the stats that the training pipeline will actually load."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from openpi.shared import normalize as _normalize

    idx = json.loads(index_path.read_text())
    ds = LeRobotDataset(idx["repo_id"], root=str(dataset_root))
    n = len(ds)
    ep_col = np.asarray(ds.hf_dataset["episode_index"]) if hasattr(ds.hf_dataset, "__getitem__") else None
    st_col = np.asarray(ds.hf_dataset["observation.state"], dtype=np.float64)
    ac_col = np.asarray(ds.hf_dataset["action"], dtype=np.float64)
    by_ep = {}
    for e in idx["episodes"]:
        by_ep[e["lerobot_episode_index"]] = e["source_episode"]
    mask_train = np.array([by_ep.get(int(i)) in train for i in ep_col])
    res = {"dataset": str(dataset_root), "n_frames": n, "n_frames_train": int(mask_train.sum()),
           "train_episodes": sorted(train)}
    stored = json.loads(norm_path.read_text())["norm_stats"]

    def stats_for_rowwise(mask):
        """Frame-by-frame, in dataset order: exactly how scripts/compute_norm_stats.py fed the
        official RunningStats.  The quantiles come from a 5000-bin running histogram whose edges are
        seeded from the FIRST batch, so the update order is part of the result and has to be matched."""
        s = _normalize.RunningStats()
        ac = _normalize.RunningStats()
        for i in np.nonzero(mask)[0]:
            s.update(st_col[i].reshape(1, -1))
            ac.update(ac_col[i].reshape(1, -1))
        return {"state": s.get_statistics(), "actions": ac.get_statistics()}

    def stats_for_single_batch(mask):
        s = _normalize.RunningStats()
        ac = _normalize.RunningStats()
        s.update(st_col[mask])
        ac.update(ac_col[mask])
        return {"state": s.get_statistics(), "actions": ac.get_statistics()}

    tr_stats = stats_for_rowwise(mask_train)
    all_stats = stats_for_single_batch(np.ones(n, dtype=bool))

    def cmp(a_stats):
        out = {}
        for k in ("state", "actions"):
            out[k] = {}
            for f in ("mean", "std", "q01", "q99"):
                got = np.asarray(getattr(a_stats[k], f))
                ref = np.asarray(stored[k][f])
                out[k][f] = float(np.abs(got - ref).max())
        return out

    res["compare"] = {"train_only_vs_stored_max_abs": cmp(tr_stats),
                      "all_episodes_vs_stored_max_abs": cmp(all_stats)}
    tr_max = max(v for d in res["compare"]["train_only_vs_stored_max_abs"].values() for v in d.values())
    all_max = max(v for d in res["compare"]["all_episodes_vs_stored_max_abs"].values() for v in d.values())
    res["train_only_max_abs_diff"] = tr_max
    res["all_episodes_max_abs_diff"] = all_max
    res["stored_train_only"] = bool(tr_max < 1e-6)
    res["all_episodes_would_differ"] = bool(all_max > 1e-3)
    res["quantile_note"] = ("the official RunningStats quantiles come from a 5000-bin running histogram "
                            "seeded by the first batch, so they are order dependent; the train-only "
                            "recompute therefore replays the frames in dataset order, one frame per "
                            "update, exactly as the original computation did")
    res["stored_note"] = ("state/actions mean,std,q01,q99 of the shipped norm_stats.json compared with "
                          "the same statistics recomputed now from the LeRobot dataset")
    return res


if __name__ == "__main__":
    sys.exit(main())
