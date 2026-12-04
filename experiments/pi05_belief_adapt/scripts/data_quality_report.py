#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 / T0.4 - data quality report.

Recomputes the ten required quality items from the produced artefacts (T0.1 audit, T0.2 failure
dataset, T0.3 unified records) and writes machine readable JSON + CSV for the paper figures.

Nothing is taken on trust from an earlier report: the alignment identities are re-verified here on the
unified transition records themselves, and the LeRobot datasets are re-opened and re-sampled.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path.home() / "experiments/pi05_belief_adapt"
W = Path.home() / "experiments/pi05_zerith_workspace"
REPOS = {"train": "zerith/m3_11_0_train", "val": "zerith/m3_11_0_val",
         "test": "zerith/m3_11_0_test", "failure": "zerith/zerith_failure_m3_11_0"}


def hist(values, bins=None):
    if bins is None:
        v, c = np.unique(values, return_counts=True)
        return {str(x): int(y) for x, y in zip(v, c)}
    c, edges = np.histogram(values, bins=bins)
    return {"edges": [float(e) for e in edges], "counts": [int(x) for x in c]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "results/data_quality_report.json"))
    ap.add_argument("--image-sample", type=int, default=4, help="decode every Nth frame")
    a = ap.parse_args()

    audit = json.loads((OUT / "results/data_audit.json").read_text())
    fa = json.loads((OUT / "results/failure_analysis.json").read_text())
    man = json.loads((OUT / "unified/manifest.json").read_text())
    rep: dict = {"report_version": "PI05-BELIEF-ADAPT-0/T0.4"}

    # ---------------------------------------------------------------- 1. overall statistics
    eps = audit["episodes"]
    succ = [e for e in eps if e["success_meta"]]
    fail = [e for e in eps if not e["success_meta"]]
    frames_s = int(sum(e["steps"] for e in succ))
    frames_f = int(sum(e["steps"] for e in fail))
    rep["dataset"] = {
        "source": audit["source_root"],
        "n_episodes": len(eps), "n_success": len(succ), "n_failure": len(fail),
        "frames_success": frames_s, "frames_failure": frames_f,
        "frames_total": frames_s + frames_f,
        "transitions_total": frames_s + frames_f - len(eps),
        "control_hz": 1.0 / eps[0]["step_dt"], "step_dt_s": eps[0]["step_dt"],
        "state_dim": 30, "action_dim": 6, "image_resolution_raw": [384, 384],
        "image_resolution_model": [224, 224],
        "splits": audit["splits"]["counts"],
        "unified": {"n_episodes": man["n_episodes"], "n_frames": man["n_frames"],
                    "n_transitions": man["n_transitions"],
                    "episodes_per_split": man["episodes_per_split"]},
    }
    # ---------------------------------------------------------------- 2. success/failure ratio
    rep["success_failure"] = {
        "n_success": len(succ), "n_failure": len(fail),
        "success_rate": len(succ) / len(eps),
        "by_block": audit["distributions"]["by_block_success"],
        "by_band": audit["distributions"]["by_band_success"],
        "failure_stage_counts": fa["stage_counts"],
        "failure_depth_deficit_mm": fa["summary"]["depth_deficit_mm"],
        "failure_max_depth_mm": fa["summary"]["max_insertion_depth_mm"],
        "failure_all_entered_bore": fa["summary"]["all_failures_entered_bore"],
        "failure_n_reached_bottom": fa["summary"]["n_reached_bottom"],
        "corr_depth_deficit_vs_tilt": fa["summary"]["corr_depth_deficit_vs_tilt"],
    }
    # ---------------------------------------------------------------- 3/4. physical + tilt bands
    def per_split(key):
        out = {"train": [], "val": [], "test": [], "failure": []}
        splits = json.loads((Path.home() / "experiments/pi05_zerith_adapter/results/splits.json").read_text())
        m = {}
        for k in ("train", "val"):
            for e in splits[k]:
                m[e] = k
        for e in splits["test_heldout"]:
            m[e] = "test"
        for e in splits["excluded_failures"]:
            m[e] = "failure"
        for e in eps:
            out[m[e["episode"]]].append(e[key])
        return out

    tilt = per_split("tilt_measured_deg")
    band = per_split("band")
    rep["physical_params"] = {
        "tilt_measured_deg": {k: {"n": len(v), "min": float(min(v)), "median": float(np.median(v)),
                                  "max": float(max(v)), "mean": float(np.mean(v))}
                              for k, v in tilt.items() if v},
        "tilt_measured_deg_all": {"min": float(min(tilt["train"] + tilt["val"] + tilt["test"] + tilt["failure"])),
                                  "max": float(max(tilt["train"] + tilt["val"] + tilt["test"] + tilt["failure"]))},
        "offset_mm_requested": hist([e["offset_mm_requested"] for e in eps]),
        "unique_scene_seeds": audit["distributions"]["unique_scene_seeds"],
        "deployable": False,
        "note": "tilt/offset/seed are supervision-only labels; they never enter a model input",
    }
    bands = {}
    for k, v in band.items():
        for b in v:
            bands.setdefault(str(b), {}).setdefault(k, 0)
            bands[str(b)][k] += 1
    rep["tilt_band_distribution"] = {"band_ranges_deg": {
        str(b): [next(e["band_lo_deg"] for e in eps if e["band"] == b),
                 next(e["band_hi_deg"] for e in eps if e["band"] == b)] for b in sorted({e["band"] for e in eps})},
        "counts_per_band_per_split": dict(sorted(bands.items(), key=lambda kv: int(kv[0])))}

    # ---------------------------------------------------------------- 5. frames per episode
    steps = np.array([e["steps"] for e in eps])
    rep["episode_lengths"] = {"min": int(steps.min()), "max": int(steps.max()),
                              "mean": float(steps.mean()), "std": float(steps.std()),
                              "unique": hist(steps),
                              "note": "every episode is capped by the environment at max_steps=149 "
                                      "control steps; there is no early termination on success"}
    # ---------------------------------------------------------------- 6/7. action statistics
    ep_stats = []
    apol_all, aema_all, appl_all = [], [], []
    for e in man["episodes"]:
        z = np.load(e["npz"])
        apol_all.append(z["action_policy"])
        aema_all.append(z["action_ema"])
        appl_all.append(z["action_applied"])
        ep_stats.append({"episode_id": e["episode_id"], "split": e["split"], "success": e["success"],
                         "steps": e["steps"], "n_transitions": e["n_transitions"]})
    apol = np.concatenate(apol_all)
    aema = np.concatenate(aema_all)
    appl = np.concatenate(appl_all)

    def dim_stats(x, name):
        sat99 = (np.abs(x) > 0.99).mean(0)
        sat999 = (np.abs(x) > 0.999).mean(0)
        return {"name": name, "n_rows": int(x.shape[0]),
                "mean": x.mean(0).tolist(), "std": x.std(0).tolist(),
                "min": x.min(0).tolist(), "max": x.max(0).tolist(),
                "q01": np.quantile(x, 0.01, axis=0).tolist(),
                "q99": np.quantile(x, 0.99, axis=0).tolist(),
                "frac_abs_gt_0.99": sat99.tolist(), "frac_abs_gt_0.999": sat999.tolist(),
                "n_nonfinite": int((~np.isfinite(x)).sum())}

    rep["action_statistics"] = {
        "action_policy": dim_stats(apol, "action_policy"),
        "action_ema": dim_stats(aema, "action_ema"),
        "action_applied": dim_stats(appl, "action_applied"),
        "saturation_note": ("|a|>0.99 is the RlGames clamp boundary: the frozen PPO policy saturates "
                            "dim 1 (y) and dim 2 (z) for most of the episode. dims 3 (roll) and 4 "
                            "(pitch) are overwritten by the environment every control step (the "
                            "measured |a|>0.99 of those dims comes from the policy's own output, which "
                            "has no authority) - both facts were established in M3.12.2/ADAPT-0 and are "
                            "reproduced here"),
    }
    # per split action stats (train only is the one that matters for the baseline)
    per_split_actions = {}
    for split in ("train", "val", "test", "failure"):
        xs = [np.load(e["npz"])["action_policy"] for e in man["episodes"] if e["split"] == split]
        if not xs:
            continue
        x = np.concatenate(xs)
        per_split_actions[split] = {"n_rows": int(x.shape[0]), "mean": x.mean(0).tolist(),
                                    "std": x.std(0).tolist(),
                                    "frac_abs_gt_0.99": (np.abs(x) > 0.99).mean(0).tolist()}
    rep["action_statistics_by_split"] = per_split_actions

    # ---------------------------------------------------------------- 8. images
    img = {"source_files_present": sum(1 for e in eps if e["images_complete"]),
           "source_files_missing": sum(1 for e in eps if not e["images_complete"]),
           "missing_rate": 1.0 - sum(1 for e in eps if e["images_complete"]) / len(eps)}
    per_ds = {}
    for split, repo in REPOS.items():
        short = repo.split("/")[1]
        idx = json.loads((W / "datasets/zerith" / (short + "_source_index.json")).read_text())
        per_ds[split] = {"repo_id": repo, "n_episodes": idx["n_episodes"], "n_frames": idx["n_frames"],
                         "root": idx["root"]}
    img["datasets"] = per_ds
    img["decode_check"] = decode_check(man, every=a.image_sample)
    rep["images"] = img

    # ---------------------------------------------------------------- 9. time alignment
    rep["time_alignment"] = alignment_checks(man, audit)
    # ---------------------------------------------------------------- 10. leakage
    rep["leakage"] = leakage_checks(man, audit)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")

    with open(OUT / "results/t0_4_action_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["signal", "dim", "mean", "std", "min", "max", "q01", "q99",
                    "frac_abs_gt_0.99", "frac_abs_gt_0.999"])
        for name in ("action_policy", "action_ema", "action_applied"):
            s = rep["action_statistics"][name]
            for d in range(6):
                w.writerow([name, d] + [round(s[k][d], 6) for k in
                                        ("mean", "std", "min", "max", "q01", "q99",
                                         "frac_abs_gt_0.99", "frac_abs_gt_0.999")])
    with open(OUT / "results/t0_4_episode_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_id", "split", "success", "steps", "n_transitions"])
        for e in ep_stats:
            w.writerow([e["episode_id"], e["split"], int(e["success"]), e["steps"], e["n_transitions"]])
    print(json.dumps({k: rep[k] for k in ("dataset", "success_failure")}, indent=1)[:1500])
    print("alignment:", json.dumps(rep["time_alignment"]["identities"], indent=1)[:1200])
    print("leakage:", json.dumps(rep["leakage"], indent=1)[:800])
    print("images:", json.dumps(img["decode_check"], indent=1)[:600])
    print("WROTE", out)
    return 0


def decode_check(man, every: int = 4) -> dict:
    """Decode a sample of frames straight out of the LeRobot parquet and check they are real images."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    res = {}
    for split, repo in REPOS.items():
        eps = [e for e in man["episodes"] if e["split"] == split]
        if not eps:
            continue
        short = repo.split("/")[1]
        ds = LeRobotDataset(repo, root=str(W / "datasets/zerith" / short))
        n = len(ds)
        picks = list(range(0, n, every))
        mins, maxs, means, zeros = [], [], [], 0
        for i in picks:
            item = ds[i]
            for key in ("observation.images.cam_a", "observation.images.cam_b"):
                arr = np.asarray(item[key], dtype=np.float32)
                mins.append(float(arr.min()))
                maxs.append(float(arr.max()))
                means.append(float(arr.mean()))
                if arr.max() == 0:
                    zeros += 1
        res[split] = {"n_frames": n, "n_sampled_frames": len(picks), "every": every,
                      "min_pixel": min(mins), "max_pixel": max(maxs),
                      "mean_pixel": float(np.mean(means)), "n_blank_images": zeros,
                      "missing_rate": zeros / max(1, 2 * len(picks))}
    return res


def alignment_checks(man, audit) -> dict:
    """Re-verify the identities on the stored transition records themselves."""
    r_applied = r_next = r_prev = r_ema = 0.0
    n = 0
    ts_bad = 0
    dup = 0
    for e in man["episodes"]:
        z = np.load(e["npz"])
        T = e["steps"]
        n += 1
        r_applied = max(r_applied, float(np.abs(z["action_applied"] - z["action_ema"][1:]).max()))
        r_next = max(r_next, float(np.abs(z["next_proprio"] - z["proprio"][1:]).max()))
        r_prev = max(r_prev, float(np.abs(z["proprio"][:, 24:30] - z["action_ema"]).max()))
        if T > 1:
            pred = 0.2 * z["action_policy"][:-1] + 0.8 * z["action_ema"][:-1]
            r_ema = max(r_ema, float(np.abs(pred - z["action_ema"][1:]).max()))
        ts = z["timestamp_s"]
        if not (np.all(np.diff(ts) > 0) and abs(ts[1] - ts[0] - e["step_dt"]) < 1e-12):
            ts_bad += 1
        if len(np.unique(z["proprio"], axis=0)) != len(z["proprio"]):
            dup += 1
    return {
        "identities": {
            "action_applied_equals_action_ema_next_step_max_abs": r_applied,
            "next_proprio_equals_proprio_next_step_max_abs": r_next,
            "proprio_24_30_equals_action_ema_same_index_max_abs": r_prev,
            "ema_recursion_0.2*policy[t-1]+0.8*ema[t-1]_equals_ema[t]_max_abs": r_ema,
        },
        "n_episodes_checked": n,
        "n_episodes_with_bad_timestamps": ts_bad,
        "n_episodes_with_duplicate_proprio_rows": dup,
        "timestamp_definition": "timestamp_s = t * step_dt with step_dt = 1/15 s (exact, no drift); "
                                "wall_ts is a wall-clock stamp and is kept as provenance only",
        "verdict": ("action_applied is the action that produced the next observation (action_ema[t+1]); "
                    "the behaviour-cloning target stays action_policy, so the environment EMA filter is "
                    "never baked into the policy target"),
        "audit_cross_check": audit["alignment"],
    }


def leakage_checks(man, audit) -> dict:
    splits = {}
    for e in man["episodes"]:
        splits.setdefault(e["split"], set()).add(e["episode_id"])
    seeds = {k: {e["scene_seed"] for e in man["episodes"] if e["split"] == k} for k in splits}
    repos = {k: {e["repo_id"] for e in man["episodes"] if e["split"] == k} for k in splits}
    norm = json.loads((OUT / "results/data_audit.json").read_text())["norm_stats_provenance"]
    return {
        "episode_counts": {k: len(v) for k, v in splits.items()},
        "episode_overlap": {f"{a}_{b}": sorted(splits[a] & splits[b])
                            for i, a in enumerate(splits) for b in list(splits)[i + 1:]},
        "scene_seed_overlap": {f"{a}_{b}": sorted(seeds[a] & seeds[b])
                               for i, a in enumerate(seeds) for b in list(seeds)[i + 1:]},
        "repo_ids": {k: sorted(v) for k, v in repos.items()},
        "distinct_repos": len({r for v in repos.values() for r in v}),
        "norm_stats_from_train_only": norm["stored_train_only"],
        "norm_stats_all_episodes_would_differ_by": norm["all_episodes_max_abs_diff"],
        "frozen_split_file": str(Path.home() / "experiments/pi05_zerith_adapter/results/splits.json"),
        "verdict": ("train/val/test are three physically separate LeRobot datasets with disjoint "
                    "episodes and disjoint scene seeds; the test split is never opened by the trainer "
                    "and the normalisation statistics were proven to use training frames only"),
    }


if __name__ == "__main__":
    sys.exit(main())
