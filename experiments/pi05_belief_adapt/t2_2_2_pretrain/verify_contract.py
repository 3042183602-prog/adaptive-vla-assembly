#!/usr/bin/env python3
"""T2.2.2 - verify the real-data contract BEFORE any training.

This script is deliberately read-only with respect to the unified dataset.  It prints the residuals
that justify the index semantics used by build_dataset.py, and writes contract_check.json into the
T2.2.2 output directory.  It exits non-zero if any measured identity is violated.
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

UNIFIED = os.path.expanduser("~/experiments/pi05_belief_adapt/unified")
OUTDIR = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain")

# All identities below are exact array identities in the stored float32/int64 data.
# 1e-5 absolute tolerance is far tighter than any quantity the models consume.
TOL = 1e-5


def maxabs(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise AssertionError("shape mismatch: %s vs %s" % (a.shape, b.shape))
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    manifest_path = os.path.join(UNIFIED, "manifest.json")
    man = json.load(open(manifest_path))
    eps = man["episodes"]
    rec = next((e for e in eps if e["episode_id"] == "ep_000"), eps[0])
    ep_path = os.path.join(UNIFIED, "episodes", rec["episode_id"] + ".npz")
    z = np.load(ep_path)
    T = int(rec["steps"])
    n_tr = int(rec["n_transitions"])
    assert T == len(z["t"]) == int(z["proprio"].shape[0]), (T, len(z["t"]), z["proprio"].shape)
    assert n_tr == T - 1 == int(z["next_proprio"].shape[0]), (n_tr, T, z["next_proprio"].shape)

    apol = z["action_policy"].astype(np.float64)
    aema = z["action_ema"].astype(np.float64)
    appl = z["action_applied"].astype(np.float64)
    prop = z["proprio"].astype(np.float64)
    nxt = z["next_proprio"].astype(np.float64)
    dprop = z["delta_proprio"].astype(np.float64)

    residuals = {
        "action_ema_recursion_shift1_max_abs": maxabs(0.2 * apol[:-1] + 0.8 * aema[:-1], aema[1:]),
        "proprio_24_30_eq_action_ema_same_index_max_abs": maxabs(prop[:, 24:30], aema),
        "action_applied_eq_action_ema_t_plus_1_max_abs": maxabs(appl, aema[1:]),
        "action_applied_eq_next_proprio_24_30_max_abs": maxabs(appl, nxt[:, 24:30]),
        "next_proprio_eq_proprio_t_plus_1_max_abs": maxabs(nxt, prop[1:]),
        "delta_proprio_eq_proprio_diff_max_abs": maxabs(dprop, prop[1:] - prop[:-1]),
        "next_proprio_eq_proprio_plus_delta_max_abs": maxabs(nxt, prop[:-1] + dprop),
    }
    residual_ok = {k: bool(v <= TOL) for k, v in residuals.items()}

    # Shape / dtype / length checks for the one episode used for the printed residual table.
    shapes = {k: [list(z[k].shape), str(z[k].dtype)] for k in z.files}
    expected_lengths = {
        "t": T, "timestamp_s": T, "wall_ts": T, "proprio": T, "obs_policy": T, "privileged": T,
        "action_policy": T, "action_ema": T, "action_applied": T - 1, "next_proprio": T - 1,
        "delta_proprio": T - 1, "insertion_depth_mm": T, "lateral_offset_mm": T,
        "axis_error_tot_deg": T, "transition_valid": T - 1,
    }
    shape_length_ok = {k: bool(z[k].shape[0] == v) for k, v in expected_lengths.items()}

    # Environment identity over the full 120-episode manifest.
    ep_ids = [e["episode_id"] for e in eps]
    scene_seeds = [e["scene_seed"] for e in eps]
    phys_hashes = [hashlib.sha256(json.dumps(e.get("physical_params"), sort_keys=True).encode()).hexdigest()
                   for e in eps]
    env_identity = {
        "n_episodes": len(eps),
        "n_distinct_episode_ids": len(set(ep_ids)),
        "n_distinct_scene_seeds": len(set(scene_seeds)),
        "n_distinct_physical_params": len(set(phys_hashes)),
        "one_episode_per_environment": bool(len(set(ep_ids)) == len(eps) == 120),
        "manifest_steps_all_149": bool(all(int(e["steps"]) == 149 for e in eps)),
        "manifest_n_transitions_sum": int(sum(int(e["n_transitions"]) for e in eps)),
        "manifest_n_frames_sum": int(sum(int(e["steps"]) for e in eps)),
    }

    # The source manifest already carries a split; record it for provenance.  T2.2.2 does NOT use
    # this split: it builds its own deterministic 70/10/20 environment-level split (seed 0).
    source_split_counts = {}
    for s in sorted({e["split"] for e in eps}):
        source_split_counts[s] = sum(1 for e in eps if e["split"] == s)

    # All 120 npz files must parse and match the manifest shape contract, and the recorded hash
    # must match the file on disk.  This is cheap (the whole unified set is ~10 MB).
    all_files = []
    for e in eps:
        p = os.path.join(UNIFIED, "episodes", e["episode_id"] + ".npz")
        h = sha256_file(p)
        zz = np.load(p)
        ok = (h == e["npz_sha256"]
              and zz["proprio"].shape == (int(e["steps"]), 30)
              and zz["obs_policy"].shape == (int(e["steps"]), 19)
              and zz["privileged"].shape == (int(e["steps"]), 24)
              and zz["action_policy"].shape == (int(e["steps"]), 6)
              and zz["action_ema"].shape == (int(e["steps"]), 6)
              and zz["action_applied"].shape == (int(e["n_transitions"]), 6)
              and zz["next_proprio"].shape == (int(e["n_transitions"]), 30)
              and zz["delta_proprio"].shape == (int(e["n_transitions"]), 30)
              and zz["transition_valid"].shape == (int(e["n_transitions"]),))
        all_files.append({"episode_id": e["episode_id"], "npz_sha256_matches_manifest": bool(h == e["npz_sha256"]),
                          "shapes_ok": bool(ok)})
    all_files_ok = all(r["npz_sha256_matches_manifest"] and r["shapes_ok"] for r in all_files)

    # transition_valid is expected to be all-True on this dataset; if it were not, masking would
    # matter.  Report the exact count rather than assuming.
    n_invalid = int(sum(int((~np.load(os.path.join(UNIFIED, "episodes", e["episode_id"] + ".npz"))["transition_valid"]).sum())
                        for e in eps))

    report = {
        "source_manifest": manifest_path,
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_manifest_declared": {
            "n_episodes": man.get("n_episodes"),
            "n_frames": man.get("n_frames"),
            "n_transitions": man.get("n_transitions"),
            "episodes_per_split": man.get("episodes_per_split"),
        },
        "episode_checked": rec["episode_id"],
        "steps_T": T,
        "transitions_T_minus_1": n_tr,
        "arrays": shapes,
        "residuals": residuals,
        "residual_tolerance": TOL,
        "residual_ok": residual_ok,
        "shape_length_ok": shape_length_ok,
        "environment_identity": env_identity,
        "source_manifest_split_counts_NOT_USED_BY_T2_2_2": source_split_counts,
        "all_120_npz_files_ok": all_files_ok,
        "n_invalid_transitions_total": n_invalid,
        "checks": {
            "all_residuals_within_tolerance": bool(all(residual_ok.values())),
            "all_expected_lengths_ok": bool(all(shape_length_ok.values())),
            "one_episode_per_environment": bool(env_identity["one_episode_per_environment"]),
            "all_npz_files_ok": bool(all_files_ok),
        },
    }
    report["verdict"] = "PASS" if all(report["checks"].values()) else "FAIL"

    out_json = os.path.join(OUTDIR, "contract_check.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    print("=" * 78)
    print("T2.2.2 CONTRACT VERIFICATION (real unified data, no synthetic fallback)")
    print("=" * 78)
    print("manifest : %s" % manifest_path)
    print("episode  : %s   T=%d steps   T-1=%d transitions" % (rec["episode_id"], T, n_tr))
    print("arrays   : " + ", ".join("%s%s" % (k, tuple(v[0])) for k, v in shapes.items()))
    print("-" * 78)
    print("measured residuals (max abs):")
    for k, v in residuals.items():
        print("  %-58s %.3e  %s" % (k, v, "OK" if residual_ok[k] else "FAIL"))
    print("-" * 78)
    print("environment identity: %d episodes, %d distinct episode_id, %d distinct scene_seed, "
          "%d distinct physical_params" % (env_identity["n_episodes"], env_identity["n_distinct_episode_ids"],
                                           env_identity["n_distinct_scene_seeds"],
                                           env_identity["n_distinct_physical_params"]))
    print("  -> one episode per environment: %s" % env_identity["one_episode_per_environment"])
    print("  -> all 120 npz hashes+shapes ok: %s" % all_files_ok)
    print("  -> invalid transitions in the whole dataset: %d" % n_invalid)
    print("  -> source manifest split counts (NOT used by T2.2.2): %s" % source_split_counts)
    print("-" * 78)
    print("VERDICT: %s" % report["verdict"])
    print("wrote %s" % out_json)
    if report["verdict"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
