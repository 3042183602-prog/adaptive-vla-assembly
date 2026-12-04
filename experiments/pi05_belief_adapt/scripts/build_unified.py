#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 / T0.3 - the unified interaction/transition data structure.

Builds, for every one of the 120 M3.11.0 episodes (79 success + 41 failure), one compact transition
record that a later history encoder / physical-belief learner can read without touching the images,
plus a machine-readable contract and a history index.

Design decisions, with the reason they are unavoidable:

* Images are REFERENCED, not copied.  They already exist, losslessly, inside the per-frame parquet of
  the LeRobot datasets (validated pixel-identical in ADAPT-1 and re-checked in T0.4).  Every record
  carries (repo_id, lerobot_episode_index, frame_index) so a frame is retrievable exactly.
* action_policy / action_ema / action_applied are three DIFFERENT arrays and all three are stored.
    action_policy  = the frozen PPO policy output at step t      -> the behaviour-cloning target
    action_ema     = the environment-filtered action at step t    -> identical to proprio[24:30]
    action_applied = action_ema[t+1]                              -> the action the environment really
                     consumed when it produced the transition t -> t+1, i.e. the transition label
  The audit measured action_ema[t] = 0.2*action_policy[t-1] + 0.8*action_ema[t-1] to 7e-8 and
  proprio[24:30][t] == action_ema[t] exactly, so the shift is measured, not assumed.
* physical_params (tilt, offset vector, tilt axis, band, scene seed) are stored with
  deployable = false.  They are supervision-only: they must never reach a model input.
* contact_mode is NOT provided.  The record contains no contact force/torque channel, so any value
  would be an invention; the field is null with an explicit reason.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / "adaptive_vla_assembly/scripts/m3_11_0"))
import geometry as G  # noqa: E402

SRC = Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw"
W = Path.home() / "experiments/pi05_zerith_workspace"
OUT = Path.home() / "experiments/pi05_belief_adapt"
ADAPTER = Path.home() / "experiments/pi05_zerith_adapter"

SPLIT_REPO = {"train": "zerith/m3_11_0_train", "val": "zerith/m3_11_0_val",
              "test": "zerith/m3_11_0_test", "failure": "zerith/zerith_failure_m3_11_0"}

CONTRACT = {
    "version": "zerith_unified_interaction/v1",
    "unit": "per-episode npz + per-step rows",
    "arrays": {
        "t": {"shape": "T", "dtype": "int64", "semantics": "control step index inside the episode"},
        "timestamp_s": {"shape": "T", "dtype": "float64",
                        "semantics": "physical time = t * step_dt (step_dt = 1/15 s, 15 Hz control)"},
        "wall_ts": {"shape": "T", "dtype": "float64",
                    "semantics": "wall clock of the collection host; provenance only, NOT the control clock"},
        "proprio": {"shape": "T,30", "dtype": "float32",
                    "semantics": "deployable 30-D proprio: joint_pos(7) joint_vel(7) fingertip_quat(4) "
                                 "ee_linvel(3) ee_angvel(3) prev_action_ema(6)"},
        "obs_policy": {"shape": "T,19", "dtype": "float32",
                       "semantics": "the frozen PPO policy's own 19-D observation (privileged relative "
                                    "pose included): stored for provenance, NOT deployable"},
        "privileged": {"shape": "T,24", "dtype": "float32",
                       "semantics": "simulator ground truth: hole pos(3) quat(4), peg pos(3) quat(4), "
                                    "fingertip pos(3) quat(4), fingertip-relative-to-hole(3) - "
                                    "supervision only, never an input"},
        "action_policy": {"shape": "T,6", "dtype": "float32",
                          "semantics": "expert PPO output at step t = the BEHAVIOUR CLONING TARGET"},
        "action_ema": {"shape": "T,6", "dtype": "float32",
                       "semantics": "environment EMA filter state at step t (alpha=0.2); equals "
                                    "proprio[24:30][t]; NOT a training target"},
        "action_applied": {"shape": "T-1,6", "dtype": "float32",
                           "semantics": "action_ema[t+1]: the action the environment consumed to move "
                                        "from observation t to observation t+1 - the TRANSITION label"},
        "next_proprio": {"shape": "T-1,30", "dtype": "float32", "semantics": "proprio[t+1]"},
        "delta_proprio": {"shape": "T-1,30", "dtype": "float32", "semantics": "proprio[t+1]-proprio[t]"},
        "insertion_depth_mm": {"shape": "T", "dtype": "float32",
                               "semantics": "privileged-derived outcome: peg tip past the bore entrance "
                                            "(25 mm = bore bottom = environment success criterion)"},
        "lateral_offset_mm": {"shape": "T", "dtype": "float32", "semantics": "|perpendicular offset| of "
                                                                           "the peg tip from the bore axis"},
        "axis_error_tot_deg": {"shape": "T", "dtype": "float32", "semantics": "angle between peg and hole axes"},
        "transition_valid": {"shape": "T-1", "dtype": "bool",
                             "semantics": "False for rows whose next observation does not exist"},
    },
    "scalars": {
        "episode_id": "source episode directory name (ep_XXX) - the frozen identifier",
        "split": "train | val | test | failure",
        "success": "the episode's own success flag from meta.json",
        "failure_stage": "failure_stage/v1 label for failures, null for successes",
        "scene_seed": "the environment seed of the scene (provenance / pairing study only)",
        "step_dt": "control period in seconds",
        "repo_id": "LeRobot dataset that holds the images of this episode",
        "lerobot_episode_index": "episode index inside that LeRobot dataset",
        "physical_params": "tilt_measured_deg, tilt_requested_deg, offset_mm_requested, offset_vec_m, "
                           "tilt_axis, band - SUPERVISION ONLY (deployable=false)",
        "contact_mode": "always null: the record has no contact force/torque channel",
    },
    "prohibited": ["physical_params as a model input", "obs_policy / privileged as a model input",
                   "action_applied as a behaviour-cloning target", "any failure episode as an expert "
                   "behaviour-cloning target", "fitting the EMA filter into the BC target"],
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--out", default=str(OUT / "unified"))
    ap.add_argument("--window-lengths", default="1,4,8")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)

    splits = json.loads((ADAPTER / "results/splits.json").read_text())
    split_of = {}
    for k in ("train", "val"):
        for e in splits[k]:
            split_of[e] = k
    for e in splits["test_heldout"]:
        split_of[e] = "test"
    for e in splits["excluded_failures"]:
        split_of[e] = "failure"

    # lerobot episode index per source episode, per dataset
    lerobot_index = {}
    for split, repo in SPLIT_REPO.items():
        short = repo.split("/")[1]
        idx_path = W / "datasets/zerith" / (short + "_source_index.json")
        idx = json.loads(idx_path.read_text())
        for e in idx["episodes"]:
            lerobot_index[e["source_episode"]] = {"repo_id": repo,
                                                 "lerobot_episode_index": int(e["lerobot_episode_index"]),
                                                 "steps": int(e["steps"])}

    eps = sorted(p for p in (SRC / a.stage).glob("ep_*") if p.is_dir())
    manifest = {"contract": CONTRACT, "source_root": str(SRC / a.stage), "episodes": []}
    by_created = []
    Ks = [int(x) for x in a.window_lengths.split(",")]

    for ep in eps:
        A = np.load(ep / "arrays.npz")
        m = json.loads((ep / "meta.json").read_text())
        T = int(A["proprio"].shape[0])
        step_dt = float(m.get("step_dt") or 1 / 15.0)
        priv = A["privileged"].astype(np.float64)
        o = G.outcome_series_from_privileged(priv)
        prop = A["proprio"].astype(np.float32)
        a_pol = A["action_policy"].astype(np.float32)
        a_ema = A["action_ema"].astype(np.float32)
        split = split_of.get(ep.name, "failure" if not m.get("success") else "unknown")
        rec = {
            "t": np.arange(T, dtype=np.int64),
            "timestamp_s": np.arange(T, dtype=np.float64) * step_dt,
            "wall_ts": A["wall_ts"].astype(np.float64),
            "proprio": prop,
            "obs_policy": A["obs_policy"].astype(np.float32),
            "privileged": priv.astype(np.float32),
            "action_policy": a_pol,
            "action_ema": a_ema,
            "action_applied": a_ema[1:].copy(),
            "next_proprio": prop[1:].copy(),
            "delta_proprio": (prop[1:] - prop[:-1]).astype(np.float32),
            "insertion_depth_mm": o["insertion_depth_mm"].astype(np.float32),
            "lateral_offset_mm": o["lateral_offset_mm"].astype(np.float32),
            "axis_error_tot_deg": o["axis_error_tot_deg"].astype(np.float32),
            "transition_valid": np.ones(max(0, T - 1), dtype=bool),
        }
        path = out / "episodes" / (ep.name + ".npz")
        np.savez_compressed(path, **rec)
        li = lerobot_index[ep.name]
        entry = {
            "episode_id": ep.name, "split": split, "success": bool(m.get("success")),
            "steps": T, "step_dt": step_dt,
            "repo_id": li["repo_id"], "lerobot_episode_index": li["lerobot_episode_index"],
            "images": {"available_in_lerobot": True,
                       "frame_index_range": [0, T - 1],
                       "note": "images are NOT duplicated here; (repo_id, lerobot_episode_index, "
                               "frame_index) retrieves frame t exactly"},
            "physical_params": {
                "deployable": False,
                "band": m.get("band"), "band_lo_deg": m.get("band_lo_deg"),
                "band_hi_deg": m.get("band_hi_deg"),
                "tilt_requested_deg": m.get("tilt_requested_deg"),
                "tilt_measured_deg": m.get("tilt_measured_deg"),
                "offset_mm_requested": m.get("offset_mm_requested"),
                "offset_vec_m": (m.get("perturbation") or {}).get("offset_vec_m"),
                "tilt_axis": (m.get("perturbation") or {}).get("tilt_axis"),
            },
            "scene_seed": m.get("seed"), "created_unix": m.get("created_unix"),
            "failure_stage": None if m.get("success") else None,
            "contact_mode": None,
            "contact_mode_status": "UNAVAILABLE - no contact force/torque channel in the record",
            "arrays": {k: {"shape": list(np.asarray(v).shape), "dtype": str(np.asarray(v).dtype)}
                       for k, v in rec.items()},
            "npz": str(path), "npz_sha256": sha256_file(path),
            "source_arrays_sha256": sha256_file(ep / "arrays.npz"),
            "n_transitions": max(0, T - 1),
            "outcome_summary": {
                "max_insertion_depth_mm": float(np.max(o["insertion_depth_mm"])),
                "final_insertion_depth_mm": float(o["insertion_depth_mm"][-1]),
                "min_lateral_offset_mm": float(np.min(o["lateral_offset_mm"])),
                "final_axis_error_tot_deg": float(o["axis_error_tot_deg"][-1]),
            },
        }
        manifest["episodes"].append(entry)
        by_created.append((float(m.get("created_unix") or 0.0), ep.name))

    # failure labels from the T0.2 analysis
    fa = json.loads((OUT / "results/failure_analysis.json").read_text())
    stage = {r["episode"]: {"id": r["failure_stage_id"], "name": r["failure_stage"],
                            "evidence": r["failure_evidence"]} for r in fa["episodes"]}
    for e in manifest["episodes"]:
        if not e["success"]:
            e["failure_stage"] = stage.get(e["episode_id"])

    # history index: previous episodes in collection order (the robot's own past)
    by_created.sort()
    order = [n for _, n in by_created]
    pos = {n: i for i, n in enumerate(order)}
    hist = {"definition": ("history = the episodes this robot collected BEFORE the current one, "
                          "ordered by the collection timestamp (created_unix), plus the in-episode "
                          "window. No success/failure filtering is applied: the past contains both."),
            "window_lengths": Ks, "n_episodes": len(order), "episodes": []}
    for e in manifest["episodes"]:
        T = e["steps"]
        hist["episodes"].append({
            "episode_id": e["episode_id"], "order_index": pos[e["episode_id"]],
            "success": e["success"], "split": e["split"],
            "prev_episodes": order[:pos[e["episode_id"]]],
            "n_prev_episodes": pos[e["episode_id"]],
            "window_start_range": {str(k): [0, max(0, T - k)] for k in Ks},
            "n_windows": {str(k): max(0, T - k + 1) for k in Ks},
        })
    manifest["n_episodes"] = len(manifest["episodes"])
    manifest["n_frames"] = int(sum(e["steps"] for e in manifest["episodes"]))
    manifest["n_transitions"] = int(sum(e["n_transitions"] for e in manifest["episodes"]))
    manifest["episodes_per_split"] = {}
    for e in manifest["episodes"]:
        manifest["episodes_per_split"][e["split"]] = manifest["episodes_per_split"].get(e["split"], 0) + 1

    (out / "UNIFIED_INTERACTION_CONTRACT.json").write_text(json.dumps(CONTRACT, indent=1), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str), encoding="utf-8")
    (out / "history_index.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")

    with open(out / "episodes_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_id", "split", "success", "steps", "n_transitions", "band",
                    "tilt_measured_deg", "offset_mm", "scene_seed", "repo_id", "lerobot_episode_index",
                    "max_insertion_depth_mm", "failure_stage", "npz_sha256"])
        for e in manifest["episodes"]:
            w.writerow([e["episode_id"], e["split"], int(e["success"]), e["steps"], e["n_transitions"],
                        e["physical_params"]["band"], e["physical_params"]["tilt_measured_deg"],
                        e["physical_params"]["offset_mm_requested"], e["scene_seed"], e["repo_id"],
                        e["lerobot_episode_index"], round(e["outcome_summary"]["max_insertion_depth_mm"], 3),
                        (e["failure_stage"] or {}).get("name") if e["failure_stage"] else "",
                        e["npz_sha256"][:16]])
    print("episodes:", manifest["n_episodes"], "frames:", manifest["n_frames"],
          "transitions:", manifest["n_transitions"])
    print("per split:", manifest["episodes_per_split"])
    print("WROTE", out / "manifest.json")
    print("WROTE", out / "history_index.json")
    print("WROTE", out / "UNIFIED_INTERACTION_CONTRACT.json")
    print("WROTE", out / "episodes_index.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
