#!/usr/bin/env python3
"""T2.2.3 data audit: reuse the T2.2.2 split and verify it before training.

This script does NOT rebuild or re-randomise the split and does NOT change any
normalisation statistic.  It:
  1. re-derives the T2.2.2 70/10/20 split from sorted episode_ids with
     numpy RandomState(0) and asserts it matches the stored split exactly;
  2. re-computes the train-fold-only normalisation statistics directly from the
     raw unified episodes and compares them with the stored values;
  3. checks the stored tensors' shapes and the strict-history construction
     (history length = min(t, 32), rows j < t, no episode crossing);
  4. re-verifies the interaction contract on ep_000; and
  5. writes the T2.2.3 dataset_manifest.json.

No test transition is used for any statistic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

UNIFIED = os.path.expanduser("~/experiments/pi05_belief_adapt/unified")
T22 = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain")
OUTDIR = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_3_state_matched")

CONTEXT_LEN = 32
PROPRIO_DIM = 30
APOL_DIM = 6
AAPPL_DIM = 6
CONTEXT_DIM = 42
TARGET_DIM = 30
SPLIT_SEED = 0
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.10, 0.20


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_split(episode_ids: list[str]) -> dict[str, list[str]]:
    ids = sorted(set(episode_ids))
    n = len(ids)
    n_train = int(round(TRAIN_FRAC * n))
    n_val = int(round(VAL_FRAC * n))
    n_test = n - n_train - n_val
    rng = np.random.RandomState(SPLIT_SEED)
    perm = rng.permutation(n)
    shuffled = [ids[i] for i in perm]
    train = sorted(shuffled[:n_train])
    val = sorted(shuffled[n_train:n_train + n_val])
    test = sorted(shuffled[n_train + n_val:])
    assert len(train) == n_train and len(val) == n_val and len(test) == n_test
    assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
    assert len(set(train) | set(val) | set(test)) == n == len(ids)
    return {"train": train, "val": val, "test": test}


def stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x64 = np.asarray(x, dtype=np.float64)
    return x64.mean(axis=0), x64.std(axis=0, ddof=0)


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def recompute_train_stats(unified: str, train_ids: list[str]) -> dict:
    """Recompute exactly the four normalisation row sets from raw train episodes."""
    prop_parts, apol_parts, appl_parts, target_parts = [], [], [], []
    n_ctx = 0
    n_dec = 0
    for eid in train_ids:
        z = np.load(os.path.join(unified, "episodes", eid + ".npz"))
        prop = np.asarray(z["proprio"], dtype=np.float32)
        apol = np.asarray(z["action_policy"], dtype=np.float32)
        appl = np.asarray(z["action_applied"], dtype=np.float32)
        nxt = np.asarray(z["next_proprio"], dtype=np.float32)
        tv = np.asarray(z["transition_valid"], dtype=bool)
        n_tr = int(prop.shape[0] - 1)
        assert n_tr == int(appl.shape[0]) == int(nxt.shape[0]) == int(tv.shape[0])
        assert bool(tv.all())
        ctx_prop = np.concatenate([prop[max(0, t - CONTEXT_LEN):t] for t in range(n_tr)], axis=0)
        ctx_apol = np.concatenate([apol[max(0, t - CONTEXT_LEN):t] for t in range(n_tr)], axis=0)
        ctx_appl = np.concatenate([appl[max(0, t - CONTEXT_LEN):t] for t in range(n_tr)], axis=0)
        prop_parts.extend([ctx_prop, prop[:n_tr]])
        apol_parts.append(ctx_apol)
        appl_parts.extend([ctx_appl, appl[:n_tr]])
        target_parts.append(nxt[:n_tr])
        n_ctx += int(ctx_prop.shape[0])
        n_dec += n_tr
    prop_rows = np.concatenate(prop_parts, axis=0)
    apol_rows = np.concatenate(apol_parts, axis=0)
    appl_rows = np.concatenate(appl_parts, axis=0)
    target_rows = np.concatenate(target_parts, axis=0)
    out = {}
    for name, rows in (("proprio_input", prop_rows), ("action_policy_context", apol_rows),
                       ("action_applied_input", appl_rows), ("next_proprio_target", target_rows)):
        mu, sd = stats(rows)
        out[name] = {"mean": mu, "std": sd, "n_rows": int(rows.shape[0]), "n_dims": int(rows.shape[1])}
    out["_counts"] = {"n_context_rows": int(n_ctx), "n_decision_rows": int(n_dec)}
    return out


def contract_residuals(unified: str, episode: str = "ep_000") -> dict:
    z = np.load(os.path.join(unified, "episodes", episode + ".npz"))
    p = z["proprio"]
    ae = z["action_ema"]
    a = z["action_applied"]
    nxt = z["next_proprio"]
    d = z["delta_proprio"]
    checks = {
        "action_applied[t] == action_ema[t+1]": max_abs(a, ae[1:]),
        "next_proprio[t] == proprio[t+1]": max_abs(nxt, p[1:]),
        "delta_proprio[t] == proprio[t+1] - proprio[t]": max_abs(d, p[1:] - p[:-1]),
        "proprio[24:30][t] == action_ema[t]": max_abs(p[:, 24:30], ae),
        "action_applied[t] == next_proprio[t][24:30]": max_abs(a, nxt[:, 24:30]),
        "next_proprio[t] == proprio[t] + delta_proprio[t]": max_abs(nxt, p[:-1] + d),
    }
    return {"episode": episode, "tolerance": 1e-5, "checks": checks,
            "passed": bool(all(v <= 1e-5 for v in checks.values()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified", default=UNIFIED)
    ap.add_argument("--t22-dir", default=T22)
    ap.add_argument("--out-dir", default=OUTDIR)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    src_manifest_path = os.path.join(args.t22_dir, "dataset_manifest.json")
    src_data_path = os.path.join(args.t22_dir, "dataset.npz")
    unified_manifest_path = os.path.join(args.unified, "manifest.json")
    src_manifest = json.load(open(src_manifest_path))
    unified_manifest = json.load(open(unified_manifest_path))

    # 1) exact split reuse -------------------------------------------------
    ids = [e["episode_id"] for e in unified_manifest["episodes"]]
    expected = make_split(ids)
    stored = {fold: list(src_manifest["folds"][fold]["episode_ids"]) for fold in ("train", "val", "test")}
    for fold in ("train", "val", "test"):
        assert stored[fold] == expected[fold], "stored split differs from RandomState(0) split for " + fold
    assert not (set(stored["train"]) & set(stored["val"]))
    assert not (set(stored["train"]) & set(stored["test"]))
    assert not (set(stored["val"]) & set(stored["test"]))
    print("[split] exact T2.2.2 split reproduced: train=%d val=%d test=%d" %
          (len(stored["train"]), len(stored["val"]), len(stored["test"])))

    # 2) hashes and shape checks ------------------------------------------
    data_sha = sha256_file(src_data_path)
    assert data_sha == src_manifest["dataset_npz_sha256"], "dataset.npz hash changed"
    src_manifest_sha = sha256_file(src_manifest_path)
    unified_manifest_sha = sha256_file(unified_manifest_path)
    assert unified_manifest_sha == src_manifest["source_manifest_sha256"], "unified manifest hash changed"
    z = np.load(src_data_path)
    shapes = {}
    for fold in ("train", "val", "test"):
        n = len(stored[fold])
        expected_n = int(src_manifest["folds"][fold]["n_transitions"])
        assert int(z[fold + "_decision"].shape[0]) == expected_n
        assert z[fold + "_context"].shape == (expected_n, CONTEXT_LEN, CONTEXT_DIM)
        assert z[fold + "_decision"].shape == (expected_n, PROPRIO_DIM + AAPPL_DIM)
        assert z[fold + "_target"].shape == (expected_n, TARGET_DIM)
        assert z[fold + "_mask"].shape == (expected_n, CONTEXT_LEN)
        assert z[fold + "_valid"].dtype == np.bool_ and bool(z[fold + "_valid"].all())
        assert np.isfinite(z[fold + "_context"]).all()
        assert np.isfinite(z[fold + "_decision"]).all()
        assert np.isfinite(z[fold + "_target"]).all()
        assert np.all(z[fold + "_context"][z[fold + "_mask"] == 0] == 0.0)
        shapes[fold] = {
            "n_episodes": n,
            "n_transitions": expected_n,
            "context": list(z[fold + "_context"].shape),
            "decision": list(z[fold + "_decision"].shape),
            "target": list(z[fold + "_target"].shape),
        }
    print("[data] hashes and shapes OK; test episodes=%d transitions=%d" %
          (len(stored["test"]), int(z["test_decision"].shape[0])))

    # 3) normalisation provenance -----------------------------------------
    recomputed = recompute_train_stats(args.unified, stored["train"])
    stored_stats = src_manifest["normalization"]["stats"]
    comparisons = {}
    for name in ("proprio_input", "action_policy_context", "action_applied_input", "next_proprio_target"):
        r = recomputed[name]
        s = stored_stats[name]
        smu = np.asarray(s["mean"], dtype=np.float64)
        ssd = np.asarray(s["std"], dtype=np.float64)
        assert r["n_rows"] == int(s["n_rows"]), (name, r["n_rows"], s["n_rows"])
        dmu = max_abs(r["mean"], smu)
        dsd = max_abs(r["std"], ssd)
        comparisons[name] = {
            "n_rows_recomputed": r["n_rows"],
            "n_rows_stored": int(s["n_rows"]),
            "max_abs_mean_diff": dmu,
            "max_abs_std_diff": dsd,
            "passed": bool(dmu <= 1e-4 and dsd <= 1e-4),
        }
        print("[norm] %-24s rows=%6d  max|dmean|=%.3e  max|dstd|=%.3e  %s" %
              (name, r["n_rows"], dmu, dsd, "OK" if comparisons[name]["passed"] else "FAIL"))
        assert comparisons[name]["passed"], name
    assert comparisons["proprio_input"]["n_rows_recomputed"] == 365904
    assert comparisons["action_policy_context"]["n_rows_recomputed"] == 353472
    assert comparisons["action_applied_input"]["n_rows_recomputed"] == 365904
    assert comparisons["next_proprio_target"]["n_rows_recomputed"] == 12432

    # 4) strict-history checks ---------------------------------------------
    history_checks = {}
    for fold in ("train", "val", "test"):
        ti = z[fold + "_transition_index"].astype(np.int64)
        mask = z[fold + "_mask"]
        lengths = mask.sum(axis=1).astype(np.int64)
        expected_len = np.minimum(ti, CONTEXT_LEN)
        assert np.array_equal(lengths, expected_len), fold + ": history length != min(t,32)"
        assert bool((mask.sum(axis=0)[:CONTEXT_LEN] >= 0).all())
        history_checks[fold] = {
            "history_length_equals_min_t_32": True,
            "max_history_length": int(lengths.max()),
            "n_empty_histories_t0": int((lengths == 0).sum()),
            "n_samples_t_ge_32": int((ti >= CONTEXT_LEN).sum()),
        }
    # Reconstruct one non-trivial context from raw data per fold.
    recon = {}
    pm = np.asarray(stored_stats["proprio_input"]["mean"], dtype=np.float32)
    ps = np.asarray(stored_stats["proprio_input"]["std"], dtype=np.float32)
    am = np.asarray(stored_stats["action_policy_context"]["mean"], dtype=np.float32)
    as_ = np.asarray(stored_stats["action_policy_context"]["std"], dtype=np.float32)
    aam = np.asarray(stored_stats["action_applied_input"]["mean"], dtype=np.float32)
    aas = np.asarray(stored_stats["action_applied_input"]["std"], dtype=np.float32)
    for fold in ("train", "val", "test"):
        e = 0
        eid = stored[fold][e]
        raw = np.load(os.path.join(args.unified, "episodes", eid + ".npz"))
        sel = np.where((z[fold + "_episode_index"] == e) & (z[fold + "_transition_index"] == 5))[0]
        assert sel.size == 1
        i = int(sel[0])
        rows = raw["proprio"][0:5]
        ap = raw["action_policy"][0:5]
        aa = raw["action_applied"][0:5]
        expected_ctx = np.concatenate([(rows - pm) / ps, (ap - am) / as_, (aa - aam) / aas], axis=1)
        got = z[fold + "_context"][i, :5]
        err = float(np.max(np.abs(expected_ctx - got)))
        dec_expected = np.concatenate([(raw["proprio"][5] - pm) / ps,
                                       (raw["action_applied"][5] - aam) / aas])
        dec_err = float(np.max(np.abs(dec_expected - z[fold + "_decision"][i])))
        assert err < 1e-5 and dec_err < 1e-5, (fold, err, dec_err)
        recon[fold] = {"episode_id": eid, "sample_transition_index": 5,
                       "context_max_abs_diff": err, "decision_max_abs_diff": dec_err,
                       "history_rows_are_j_0_to_4": True}
    print("[history] strict j<t construction verified for all folds; reconstructed sample max diff=%s" %
          json.dumps({k: v["context_max_abs_diff"] for k, v in recon.items()}))

    # 5) contract on one episode -------------------------------------------
    contract = contract_residuals(args.unified, "ep_000")
    print("[contract] %s" % json.dumps(contract["checks"], indent=2))
    assert contract["passed"], "contract residuals exceed tolerance"

    # 6) write the T2.2.3 manifest ----------------------------------------
    normalization = {}
    for name in ("proprio_input", "action_policy_context", "action_applied_input", "next_proprio_target"):
        normalization[name] = {
            "mean": np.asarray(stored_stats[name]["mean"], dtype=float).tolist(),
            "std": np.asarray(stored_stats[name]["std"], dtype=float).tolist(),
            "n_rows": int(stored_stats[name]["n_rows"]),
            "n_dims": int(stored_stats[name]["n_dims"]),
            "recomputed_from_raw_train_fold": True,
            "comparison": comparisons[name],
        }
    manifest = {
        "stage": "T2.2.3_state_matched_dataset",
        "contract": "zerith_unified_interaction/v1",
        "reused_t2_2_2_split": True,
        "reused_t2_2_2_dataset": True,
        "test_policy": ("The T2.2.2 24 test environments are reused unchanged. They are never read by "
                        "train.py and are evaluated exactly once per seed by evaluate.py."),
        "source_dataset_npz": src_data_path,
        "source_dataset_npz_sha256": data_sha,
        "source_dataset_manifest": src_manifest_path,
        "source_dataset_manifest_sha256": src_manifest_sha,
        "source_unified_manifest": unified_manifest_path,
        "source_unified_manifest_sha256": unified_manifest_sha,
        "source_unified_episodes": os.path.join(args.unified, "episodes"),
        "split": {
            "unit": "environment_id (== episode_id; 120 environments, one episode each)",
            "method": "numpy.random.RandomState(0).permutation over sorted episode_ids",
            "seed": SPLIT_SEED,
            "fractions": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
            "counts": {fold: len(stored[fold]) for fold in ("train", "val", "test")},
            "exact_reuse_verified": True,
            "no_episode_in_two_folds": True,
        },
        "folds": {
            fold: {
                "episode_ids": stored[fold],
                "n_episodes": len(stored[fold]),
                "n_transitions": int(z[fold + "_decision"].shape[0]),
                "n_valid_transitions": int(z[fold + "_valid"].sum()),
            }
            for fold in ("train", "val", "test")
        },
        "normalization": {
            "computed_on": "TRAIN FOLD ONLY (84 episodes / 12,432 transitions)",
            "no_validation_or_test_row_used": True,
            "recomputed_from_raw_train_fold_and_compared": True,
            "tolerance": 1e-4,
            "all_comparisons_passed": True,
            "stats": normalization,
        },
        "model_inputs": {
            "state_mlp": "current proprio_t(30) + current action_applied_t(6)",
            "proprio_only": "current proprio_t(30) only",
            "history_gru": "strict history rows j<t (proprio_j, action_policy_j, action_applied_j) "
                           "+ current proprio_t(30) + current action_applied_t(6)",
            "target": "next_proprio_t(30), train-fold normalised",
            "action_applied_t_semantics": ("action_applied[t] == action_ema[t+1] is the action that produces "
                                           "next_proprio_t. It is a conditioning input for this dynamics "
                                           "question; no claim is made that it is observable before the "
                                           "decision."),
        },
        "forbidden_inputs": {
            "never_model_inputs": [
                "privileged", "obs_policy", "physical_params", "clearance", "success",
                "failure_stage", "insertion_depth_mm", "lateral_offset_mm", "axis_error_tot_deg",
                "any future observation (next_proprio is target only)",
                "action_applied[t] as a history row for decision t",
            ],
            "history_rule": "rows j with max(0,t-32) <= j <= t-1 only; never j == t and never across episodes",
        },
        "history_checks": history_checks,
        "history_reconstruction_check": recon,
        "contract_check": contract,
        "array_shapes": shapes,
        "checks": {
            "exact_t2_2_2_split": True,
            "dataset_hash_matches_source_manifest": True,
            "unified_manifest_hash_matches_source_manifest": True,
            "train_only_normalization_recomputed": True,
            "strict_history_length": True,
            "history_rows_reconstructed_from_raw": True,
            "no_nan_or_inf": True,
            "all_transitions_valid": True,
            "contract_passed": True,
        },
    }
    out_path = os.path.join(args.out_dir, "dataset_manifest.json")
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("[write] %s" % out_path)


if __name__ == "__main__":
    main()
