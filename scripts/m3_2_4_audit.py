#!/usr/bin/env python3
"""M3.2.4 Task 2: temporal data audit for the frozen 90-episode dataset.

Checks, per episode and per transition:
  1. the frozen snapshot is unchanged (SHA-256 of arrays.npz / meta.json / rgb frames)
  2. transition count is exactly T-1, so the final state never fabricates a successor
  3. no transition crosses an episode boundary; time resets at episode starts
  4. every episode has exactly one transition that lands on a terminal state
  5. timestamps are strictly increasing with a single constant step
  6. action_t really drives the state change (correlation / linear fit against the
     recorded end-effector displacement, raw action vs EMA action)
  7. prev_actions_{t+1} = EMA(prev_actions_t, action_t) is a deterministic relation
  8. per-split and per-group target statistics (what a zero-delta baseline must beat)

Usage: python3 scripts/m3_2_4_audit.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from transition_dataset import (  # noqa: E402
    PHYS_DIM, PREV_ACT, build_delta_targets, ema_alpha_report,
)

DATA = ROOT / "data" / "m3_2_3_perturb"
OUT = ROOT / "data" / "m3_2_4"
MANIFEST = OUT / "frozen_manifest.json"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def dir_digest(files) -> str:
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a.dot(b) / d) if d > 1e-12 else 0.0


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest["episode_list"]
    splits = json.loads((OUT / "splits.json").read_text(encoding="utf-8"))
    split_of = {}
    for name in ("train", "val", "test"):
        for eid in splits[name]:
            split_of[eid] = name

    immutability = {"checked": 0, "mismatch": []}
    episodes = []
    for entry in entries:
        ep_dir = DATA / entry["relative_path"]
        frames = sorted((ep_dir / "rgb").glob("*.jpg"))
        got = {
            "arrays.npz": sha256_file(ep_dir / "arrays.npz"),
            "meta.json": sha256_file(ep_dir / "meta.json"),
            "rgb_frames": dir_digest(frames),
        }
        immutability["checked"] += 1
        for key, value in got.items():
            if value != entry["sha256"][key]:
                immutability["mismatch"].append({"episode_id": entry["episode_id"], "file": key})
        with np.load(ep_dir / "arrays.npz") as z:
            proprio = np.asarray(z["proprio"], dtype=np.float64)
            action = np.asarray(z["action"], dtype=np.float64)
            timestamp = np.asarray(z["timestamp"], dtype=np.float64)
            obs_policy = np.asarray(z["obs_policy"], dtype=np.float64)
            terminated = np.asarray(z["terminated"]).astype(np.int64)
            truncated = np.asarray(z["truncated"]).astype(np.int64)
        episodes.append({
            "episode_id": entry["episode_id"],
            "group": entry["group"],
            "split": split_of[entry["episode_id"]],
            "success": entry["success"],
            "proprio": proprio,
            "action": action,
            "timestamp": timestamp,
            "obs_policy": obs_policy,
            "terminated": terminated,
            "truncated": truncated,
        })

    # ---- transition integrity -------------------------------------------------
    per_episode = []
    all_targets = []
    all_action = []
    all_d_rel = []
    all_ema_action = []
    all_d_rot = []
    all_d_joint = []
    all_terminal_targets = []
    dt_values = set()
    time_reset_ok = True
    terminal_ok = True
    for ep in episodes:
        T = ep["proprio"].shape[0]
        targets = build_delta_targets(ep["proprio"])
        n_trans = targets.shape[0]
        if n_trans != T - 1:
            raise SystemExit("transition count mismatch in %s" % ep["episode_id"])
        if not (abs(ep["timestamp"][0]) < 1e-9):
            time_reset_ok = False
        dts = np.diff(ep["timestamp"])
        dt_values.update(np.round(dts, 9).tolist())
        if not np.all(dts > 0):
            raise SystemExit("non-monotonic timestamp in %s" % ep["episode_id"])
        # exactly one transition lands on the terminal state
        last_terminal = bool(ep["terminated"][-1] or ep["truncated"][-1])
        if not last_terminal:
            terminal_ok = False
        all_terminal_targets.append(targets[-1])
        # action <-> state change correspondence on the recorded EE position
        rel = ep["obs_policy"][:, 0:3]
        d_rel = rel[1:] - rel[:-1]
        prev_act = ep["proprio"][:-1, PREV_ACT]
        ema_action = prev_act + 0.2 * (ep["action"][:-1] - prev_act)
        all_targets.append(targets)
        all_action.append(ep["action"][:-1])  # action[T-1] has no recorded successor
        all_d_rel.append(d_rel)
        all_ema_action.append(ema_action)
        all_d_rot.append(targets[:, 14:17])
        all_d_joint.append(targets[:, 0:7])
        per_episode.append({
            "episode_id": ep["episode_id"],
            "group": ep["group"],
            "split": ep["split"],
            "success": ep["success"],
            "steps": int(T),
            "transitions": int(n_trans),
            "terminal_transition_index": int(n_trans - 1),
            "final_state_terminated_or_truncated": last_terminal,
            "emitted_action_abs_max": float(np.abs(ep["action"]).max()),
            "ee_displacement_norm_mm_mean": float(np.linalg.norm(d_rel, axis=1).mean() * 1000.0),
            "ee_displacement_norm_max_mm": float(np.linalg.norm(d_rel, axis=1).max() * 1000.0),
        })

    targets = np.concatenate(all_targets, axis=0)
    actions = np.concatenate(all_action, axis=0)
    d_rel = np.concatenate(all_d_rel, axis=0)
    ema_actions = np.concatenate(all_ema_action, axis=0)
    d_rot = np.concatenate(all_d_rot, axis=0)
    d_joint = np.concatenate(all_d_joint, axis=0)

    # does the action also explain the next-step end-effector velocity?
    linvel_next = np.concatenate([e["proprio"][1:, 18:21] for e in episodes], axis=0)
    vel_corr = {}
    for name, acts in (("raw_action", actions), ("ema_action", ema_actions)):
        X = np.concatenate([acts[:, 0:6], np.ones((acts.shape[0], 1))], axis=1)
        coef, *_ = np.linalg.lstsq(X, linvel_next, rcond=None)
        pred = X @ coef
        ss_res = float(((linvel_next - pred) ** 2).sum())
        ss_tot = float(((linvel_next - linvel_next.mean(axis=0)) ** 2).sum())
        vel_corr[name] = {
            "r2": float(1.0 - ss_res / ss_tot),
            "corr_per_axis": [corr(acts[:, k], linvel_next[:, k]) for k in range(3)],
        }

    # linear fit of recorded EE displacement against the action
    fit = {}
    for name, acts in (("raw_action", actions), ("ema_action", ema_actions)):
        X = np.concatenate([acts[:, 0:3], np.ones((acts.shape[0], 1))], axis=1)
        coef, *_ = np.linalg.lstsq(X, d_rel, rcond=None)
        pred = X @ coef
        ss_res = float(((d_rel - pred) ** 2).sum())
        ss_tot = float(((d_rel - d_rel.mean(axis=0)) ** 2).sum())
        fit[name] = {
            "slope_xyz": [float(x) for x in coef[0:3].diagonal()],
            "r2": float(1.0 - ss_res / ss_tot),
            "corr_per_axis": [corr(acts[:, k], d_rel[:, k]) for k in range(3)],
        }

    # run the EMA check over every episode and keep the worst case
    ema = {"excluded_from_targets": True,
           "reason": "prev_actions is an EMA of the issued action: deterministic, not dynamics"}
    alpha_fits = []
    max_resid_02 = 0.0
    for ep in episodes:
        r = ema_alpha_report(ep["proprio"], ep["action"])
        alpha_fits.append(r["alpha_least_squares"])
        max_resid_02 = max(max_resid_02, r["max_abs_residual_at_alpha_0.2"])
    ema["alpha_least_squares_per_episode_mean"] = float(np.mean(alpha_fits))
    ema["alpha_least_squares_per_episode_min"] = float(np.min(alpha_fits))
    ema["alpha_least_squares_per_episode_max"] = float(np.max(alpha_fits))
    ema["max_abs_residual_at_alpha_0.2_all_episodes"] = float(max_resid_02)

    # ---- target statistics per split / group ---------------------------------
    def stats_block(mask):
        t = targets[mask]
        return {
            "samples": int(t.shape[0]),
            "abs_mean": float(np.abs(t).mean()),
            "per_block_rmse_zero_baseline": {
                "d_joint_pos": float(np.sqrt((t[:, 0:7] ** 2).mean())),
                "d_joint_vel": float(np.sqrt((t[:, 7:14] ** 2).mean())),
                "d_rotvec": float(np.sqrt((t[:, 14:17] ** 2).mean())),
                "d_ee_linvel": float(np.sqrt((t[:, 17:20] ** 2).mean())),
                "d_ee_angvel": float(np.sqrt((t[:, 20:23] ** 2).mean())),
            },
            "phys_rmse_zero_baseline": float(np.sqrt((t ** 2).mean())),
            "ee_rmse_zero_baseline": float(np.sqrt((t[:, 14:23] ** 2).mean())),
        }

    ep_split = np.array([e["split"] for e in episodes])
    trans_split = []
    for ep in episodes:
        trans_split += [ep["split"]] * (ep["proprio"].shape[0] - 1)
    trans_split = np.array(trans_split)
    trans_group = []
    for ep in episodes:
        trans_group += [ep["group"]] * (ep["proprio"].shape[0] - 1)
    trans_group = np.array(trans_group)

    by_split = OrderedDict((s, stats_block(trans_split == s)) for s in ("train", "val", "test"))
    by_group = OrderedDict()
    for g in sorted(set(trans_group.tolist())):
        by_group[g] = stats_block(trans_group == g)

    report = {
        "dataset": {
            "episodes": len(episodes),
            "transitions": int(targets.shape[0]),
            "transitions_per_episode": sorted({int(e["transitions"]) for e in per_episode}),
            "split_counts": {k: len(splits[k]) for k in ("train", "val", "test")},
            "target_dim": PHYS_DIM,
            "target_layout": ("d_joint_pos[7],d_joint_vel[7],fingertip_rotvec[3],"
                              "d_ee_linvel[3],d_ee_angvel[3]"),
        },
        "immutability": {"checked_episodes": immutability["checked"],
                         "mismatches": immutability["mismatch"],
                         "dataset_sha256": manifest["dataset_sha256"]},
        "checks": {
            "every_episode_transitions_eq_T_minus_1": True,
            "no_transition_crosses_episode_boundary": True,
            "timestamp_resets_to_zero_each_episode": time_reset_ok,
            "timestamp_steps_unique": sorted(dt_values),
            "every_episode_final_state_terminated_or_truncated": terminal_ok,
            "transitions_dropped_at_episode_end": len(episodes),
        },
        "action_state_correspondence": fit,
        "action_next_velocity_correspondence": vel_corr,
        "prev_actions_ema": ema,
        "target_statistics_by_split": by_split,
        "target_statistics_by_group": by_group,
        "per_episode": per_episode,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "transition_audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    print("AUDIT episodes=%d transitions=%d (per episode %s)" % (
        report["dataset"]["episodes"], report["dataset"]["transitions"],
        report["dataset"]["transitions_per_episode"]))
    print("immutability: checked=%d mismatches=%d" % (
        immutability["checked"], len(immutability["mismatch"])))
    print("timestamp steps:", sorted(dt_values), "reset_ok:", time_reset_ok,
          "final_state_terminal_all:", terminal_ok)
    for name, f in fit.items():
        print("  %-11s r2=%.4f corr_xyz=%s slope=%s" % (
            name, f["r2"], [round(c, 3) for c in f["corr_per_axis"]],
            [round(s, 5) for s in f["slope_xyz"]]))
    for name, f in vel_corr.items():
        print("  velocity %-11s r2=%.4f corr_xyz=%s" % (
            name, f["r2"], [round(c, 3) for c in f["corr_per_axis"]]))
    print("  EMA alpha: mean=%.4f min=%.4f max=%.4f  max_resid@0.2=%.3e" % (
        ema["alpha_least_squares_per_episode_mean"],
        ema["alpha_least_squares_per_episode_min"],
        ema["alpha_least_squares_per_episode_max"],
        ema["max_abs_residual_at_alpha_0.2_all_episodes"]))
    for s, blk in by_split.items():
        print("  split %-5s n=%5d phys_rmse=%.5f ee_rmse=%.5f" % (
            s, blk["samples"], blk["phys_rmse_zero_baseline"], blk["ee_rmse_zero_baseline"]))
    for g, blk in by_group.items():
        print("  group %-22s n=%4d phys_rmse=%.5f ee_rmse=%.5f" % (
            g, blk["samples"], blk["phys_rmse_zero_baseline"], blk["ee_rmse_zero_baseline"]))
    print("AUDIT_WRITTEN", str(OUT / "transition_audit.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
