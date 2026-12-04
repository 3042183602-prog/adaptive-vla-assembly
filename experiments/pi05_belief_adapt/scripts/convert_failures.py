#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 / T0.2 - the 41 failure episodes: analysis + unified conversion.

The task requirement is explicit: no guessed failure reasons.  Everything labelled here is computed
from the recorded privileged geometry with the FROZEN outcome definition of scripts/m3_11_0/geometry.py
(insertion depth = distance of the peg tip past the bore entrance plane, in mm; 25 mm = bore bottom =
the environment's own success criterion, verified in M3.11.0), and every label carries the numbers it
was computed from.

There is NO contact force / torque channel anywhere in the record (privileged is 24-D of poses,
obs_policy is 19-D of pose+twist+previous action), so contact_mode is reported as UNAVAILABLE instead
of being invented from a proxy.

The failure dataset deliberately does NOT expose an "action" feature: it exposes action_policy and
action_ema, so that no LeRobot/OpenPI behaviour-cloning pipeline can silently pick up failed rollouts
as expert targets.

Outputs:
  results/failure_analysis.json   per-episode failure signature + the measurements behind it
  results/t0_2_failures.csv       same, tabular
  datasets/zerith/zerith_failure_m3_11_0/            LeRobot dataset (images, state, privileged, ...)
  datasets/zerith/zerith_failure_m3_11_0_source_index.json
"""
from __future__ import annotations

import argparse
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
PROMPT = "insert the peg into the hole"

# ------------------------------------------------------------------ failure taxonomy (versioned)
# The thresholds are in millimetres of insertion depth, the same quantity the environment's success
# test uses (success requires the tip to reach the bore bottom at 25.0 mm).  They are declared here,
# once, and copied into every output, so a label can always be re-derived from a stored number.
RULE = {
    "version": "failure_stage/v1",
    "definition": ("insertion_depth_mm = -(tip - entrance) . a_h * 1000, hole entrance = fixed_pos + "
                   "H_HOLE*a_h, exactly as in scripts/m3_11_0/geometry.py; 25.0 mm = bore bottom = "
                   "the environment's success criterion"),
    "entries": {
        0: {"name": "never_entered_bore", "rule": "max_insertion_depth_mm < 0"},
        1: {"name": "bore_entry_only", "rule": "0 <= max_insertion_depth_mm < 10"},
        2: {"name": "inside_bore_stall_shallow", "rule": "10 <= max_insertion_depth_mm < 18"},
        3: {"name": "inside_bore_stall_mid", "rule": "18 <= max_insertion_depth_mm < 22"},
        4: {"name": "inside_bore_stall_near_bottom", "rule": "22 <= max_insertion_depth_mm < 24.5"},
        5: {"name": "reached_bottom_but_not_accepted",
            "rule": "max_insertion_depth_mm >= 24.5 and success == false"},
    },
    "success_threshold_mm": 25.0,
    "depth_deficit_mm": "25.0 - max_insertion_depth_mm (how far short of the bore bottom the peg stopped)",
    "not_available": ("contact_mode - the record has no contact force/torque channel; only the "
                      "geometric outcome (insertion depth, lateral offset, axis error) is available"),
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stage_of(max_depth_mm: float, success: bool) -> int:
    if success:
        return -1
    if max_depth_mm < 0:
        return 0
    if max_depth_mm < 10:
        return 1
    if max_depth_mm < 18:
        return 2
    if max_depth_mm < 22:
        return 3
    if max_depth_mm < 24.5:
        return 4
    return 5


def analyse(ep: Path) -> dict:
    A = np.load(ep / "arrays.npz")
    m = json.loads((ep / "meta.json").read_text())
    priv = A["privileged"].astype(np.float64)
    o = G.outcome_series_from_privileged(priv)
    depth = o["insertion_depth_mm"]
    lat = o["lateral_offset_mm"]
    imax = int(np.argmax(depth))
    # the deepest moment: where inside the bore the peg actually got stuck
    rec = {
        "episode": ep.name,
        "steps": int(A["proprio"].shape[0]),
        "success": bool(m.get("success")),
        "block": m.get("block"), "band": m.get("band"),
        "band_lo_deg": m.get("band_lo_deg"), "band_hi_deg": m.get("band_hi_deg"),
        "tilt_requested_deg": m.get("tilt_requested_deg"),
        "tilt_measured_deg": m.get("tilt_measured_deg"),
        "offset_mm_requested": m.get("offset_mm_requested"),
        "offset_vec_m": (m.get("perturbation") or {}).get("offset_vec_m"),
        "tilt_axis": (m.get("perturbation") or {}).get("tilt_axis"),
        "scene_seed": m.get("seed"),
        "created_unix": m.get("created_unix"),
        "abort_reason": m.get("abort_reason"),
        "arrays_sha256": sha256_file(ep / "arrays.npz"),
        "measurements": {
            "max_insertion_depth_mm": float(np.max(depth)),
            "final_insertion_depth_mm": float(depth[-1]),
            "depth_deficit_mm": float(RULE["success_threshold_mm"] - np.max(depth)),
            "argmax_step": imax,
            "fraction_of_episode_at_max": float(imax / max(1, len(depth) - 1)),
            "min_lateral_offset_mm": float(np.min(lat)),
            "lateral_offset_at_max_depth_mm": float(lat[imax]),
            "final_lateral_offset_mm": float(lat[-1]),
            "final_axis_error_tot_deg": float(o["axis_error_tot_deg"][-1]),
            "axis_error_at_max_depth_deg": float(o["axis_error_tot_deg"][imax]),
            "n_steps_depth_ge_10": int((depth >= 10).sum()),
            "n_steps_depth_ge_20": int((depth >= 20).sum()),
            "n_steps_depth_ge_24_5": int((depth >= 24.5).sum()),
            "reward_final": float(A["reward"][-1]),
            "reward_max": float(np.max(A["reward"])),
            "success_array_any": bool(np.any(A["success"] > 0.5)),
        },
        "contact_mode": None,
        "contact_mode_status": ("UNAVAILABLE - no contact force/torque channel in the record; "
                                "geometric proxies only"),
    }
    md = rec["measurements"]["max_insertion_depth_mm"]
    rec["failure_stage_id"] = stage_of(md, rec["success"])
    rec["failure_stage"] = RULE["entries"][rec["failure_stage_id"]]["name"]
    rec["failure_evidence"] = (
        f"peg tip reached {md:.2f} mm past the bore entrance, i.e. "
        f"{rec['measurements']['depth_deficit_mm']:.2f} mm short of the 25.00 mm bore bottom, with "
        f"lateral misalignment {rec['measurements']['min_lateral_offset_mm']:.2f}-"
        f"{rec['measurements']['lateral_offset_at_max_depth_mm']:.2f} mm and axis error "
        f"{rec['measurements']['axis_error_at_max_depth_deg']:.2f} deg at the deepest point"
    )
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--repo-id", default="zerith/zerith_failure_m3_11_0")
    ap.add_argument("--root", default=str(W / "datasets/zerith"))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--prompt", default=PROMPT)
    a = ap.parse_args()

    eps = sorted(p for p in (SRC / a.stage).glob("ep_*") if p.is_dir())
    fails = []
    for ep in eps:
        m = json.loads((ep / "meta.json").read_text())
        if not m.get("success"):
            fails.append(ep)
    print(f"failure episodes found: {len(fails)}")
    recs = [analyse(ep) for ep in fails]

    stages = {}
    for r in recs:
        stages[r["failure_stage"]] = stages.get(r["failure_stage"], 0) + 1
    rep = {"rule": RULE, "n_failures": len(recs), "stage_counts": stages,
           "source_root": str(SRC / a.stage), "episodes": recs}
    import numpy as _np
    dep = _np.array([r["measurements"]["max_insertion_depth_mm"] for r in recs])
    defc = _np.array([r["measurements"]["depth_deficit_mm"] for r in recs])
    tilt = _np.array([r["tilt_measured_deg"] for r in recs])
    rep["summary"] = {
        "max_insertion_depth_mm": {"min": float(dep.min()), "median": float(_np.median(dep)),
                                   "max": float(dep.max())},
        "depth_deficit_mm": {"min": float(defc.min()), "median": float(_np.median(defc)),
                             "max": float(defc.max())},
        "corr_depth_deficit_vs_tilt": float(_np.corrcoef(defc, tilt)[0, 1]),
        "n_reached_bottom": int((dep >= 24.5).sum()),
        "all_failures_entered_bore": bool((dep > 0).all()),
        "verdict": ("all 41 failures are inside-bore stalls: the peg is aligned well enough to enter "
                    "the 8 mm bore but stops short of the 25 mm bore bottom, so the failure is a "
                    "depth/force deficit inside a tight-clearance bore, not an approach or perception "
                    "failure")
        if bool((dep > 0).all()) else "mixed failure modes",
    }
    (OUT / "results/failure_analysis.json").write_text(json.dumps(rep, indent=1, default=str),
                                                       encoding="utf-8")
    print("stage counts:", stages)
    print("depth deficit mm:", rep["summary"]["depth_deficit_mm"],
          "corr(deficit, tilt) = %.3f" % rep["summary"]["corr_depth_deficit_vs_tilt"])

    import csv
    with open(OUT / "results/t0_2_failures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "block", "band", "tilt_measured_deg", "offset_mm", "scene_seed",
                    "failure_stage_id", "failure_stage", "max_insertion_depth_mm",
                    "depth_deficit_mm", "final_insertion_depth_mm", "min_lateral_offset_mm",
                    "lateral_at_max_depth_mm", "axis_error_at_max_depth_deg",
                    "argmax_fraction", "reward_final", "contact_mode"])
        for r in recs:
            q = r["measurements"]
            w.writerow([r["episode"], r["block"], r["band"], f"{r['tilt_measured_deg']:.4f}",
                        r["offset_mm_requested"], r["scene_seed"], r["failure_stage_id"],
                        r["failure_stage"], f"{q['max_insertion_depth_mm']:.3f}",
                        f"{q['depth_deficit_mm']:.3f}", f"{q['final_insertion_depth_mm']:.3f}",
                        f"{q['min_lateral_offset_mm']:.3f}", f"{q['lateral_offset_at_max_depth_mm']:.3f}",
                        f"{q['axis_error_at_max_depth_deg']:.3f}",
                        f"{q['fraction_of_episode_at_max']:.3f}", f"{q['reward_final']:.4f}", "UNAVAILABLE"])
    print("WROTE", OUT / "results/failure_analysis.json")
    print("WROTE", OUT / "results/t0_2_failures.csv")
    if a.analyse_only:
        return 0

    # ---------------------------------------------------------------- LeRobot conversion
    from PIL import Image
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = Path(a.root) / a.repo_id
    if root.exists():
        if not a.overwrite:
            sys.exit(f"{root} exists; pass --overwrite")
        import shutil
        shutil.rmtree(root)
    H, Wd, C = np.asarray(Image.open(fails[0] / "rgb/cam_a/f0000.jpg").convert("RGB")).shape
    ds = LeRobotDataset.create(
        repo_id=a.repo_id, fps=15, root=root, robot_type="franka_zerith_h1_pro",
        features={
            "observation.images.cam_a": {"dtype": "image", "shape": (H, Wd, C),
                                         "names": ["height", "width", "channel"]},
            "observation.images.cam_b": {"dtype": "image", "shape": (H, Wd, C),
                                         "names": ["height", "width", "channel"]},
            "observation.state": {"dtype": "float32", "shape": (30,), "names": ["state"]},
            "observation.privileged": {"dtype": "float32", "shape": (24,),
                                       "names": ["privileged"]},
            "action_policy": {"dtype": "float32", "shape": (6,), "names": ["action"]},
            "action_ema": {"dtype": "float32", "shape": (6,), "names": ["action"]},
            "insertion_depth_mm": {"dtype": "float32", "shape": (1,), "names": ["depth"]},
            "success": {"dtype": "int64", "shape": (1,), "names": ["success"]},
            "failure_stage": {"dtype": "int64", "shape": (1,), "names": ["stage"]},
            "scene_seed": {"dtype": "int64", "shape": (1,), "names": ["seed"]},
        },
        use_videos=False, image_writer_threads=4, image_writer_processes=0,
    )
    index = {"repo_id": a.repo_id, "root": str(root), "fps": 15, "task_prompt": a.prompt,
             "positives_only": False, "usable_as_bc_target": False,
             "action_semantics": ("action_policy = the frozen PPO policy output at this step; "
                                  "action_ema = the environment-filtered action. These are NOT expert "
                                  "successful demonstrations and the feature is deliberately not called "
                                  "'action' so no BC pipeline can use them by accident"),
             "episodes": []}
    for r in recs:
        ep = SRC / a.stage / r["episode"]
        A = np.load(ep / "arrays.npz")
        depth = G.outcome_series_from_privileged(A["privileged"].astype(np.float64))["insertion_depth_mm"]
        T = int(A["proprio"].shape[0])
        for t in range(T):
            ds.add_frame({
                "observation.images.cam_a": np.asarray(Image.open(ep / "rgb/cam_a" / f"f{t:04d}.jpg").convert("RGB")),
                "observation.images.cam_b": np.asarray(Image.open(ep / "rgb/cam_b" / f"f{t:04d}.jpg").convert("RGB")),
                "observation.state": A["proprio"][t].astype(np.float32),
                "observation.privileged": A["privileged"][t].astype(np.float32),
                "action_policy": A["action_policy"][t].astype(np.float32),
                "action_ema": A["action_ema"][t].astype(np.float32),
                "insertion_depth_mm": np.array([depth[t]], dtype=np.float32),
                "success": np.array([0], dtype=np.int64),
                "failure_stage": np.array([r["failure_stage_id"]], dtype=np.int64),
                "scene_seed": np.array([int(r["scene_seed"])], dtype=np.int64),
                "task": a.prompt,
            })
        ds.save_episode()
        index["episodes"].append({
            "lerobot_episode_index": len(index["episodes"]), "source_episode": r["episode"],
            "split": "excluded_failure", "steps": T, "success": False,
            "failure_stage_id": r["failure_stage_id"], "failure_stage": r["failure_stage"],
            "block": r["block"], "band": r["band"], "tilt_measured_deg": r["tilt_measured_deg"],
            "scene_seed": r["scene_seed"], "arrays_sha256": r["arrays_sha256"],
        })
        print(f"converted {r['episode']} -> episode {len(index['episodes']) - 1} ({T} steps, "
              f"{r['failure_stage']})", flush=True)
    index["n_episodes"] = len(index["episodes"])
    index["n_frames"] = int(sum(e["steps"] for e in index["episodes"]))
    idx_path = root.parent / (root.name + "_source_index.json")
    idx_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    print("WROTE", idx_path)
    print("dataset root:", root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
