#!/usr/bin/env python3
"""T2.2.2 - build the deployable-only transition dataset.

For every transition t (state s_t, applied action a_t, next state s_{t+1}) this script stores:
  context   : up to 32 chronological rows j < t, each [proprio_j(30), action_policy_j(6), action_applied_j(6)]
  mask      : 1 for real context rows, 0 for right-padding
  boundary  : 1 on a context row that is the final transition of its episode
  decision  : [proprio_t(30), action_applied_t(6)]
  target    : next_proprio_t(30), later normalised with TRAIN-FOLD-ONLY statistics

Hard-forbidden model inputs (privileged, obs_policy, physical_params, clearance, success, failure_stage,
insertion_depth_mm, lateral_offset_mm, axis_error_tot_deg, future observations, action_applied[t] used as
a *history* row for the decision at t) are never read into the model tensors.  action_applied_t is used
only as the current action of the transition, exactly as the contract specifies.

Split: 70/10/20 over environment_id.  Every episode in the unified set is its own environment
(120 distinct episode_ids / 120 distinct scene_seeds), so an episode-level split IS an
environment-level split here.  A deterministic numpy RandomState(0) permutation of the sorted
episode_ids is used; no episode can appear in two folds (asserted).
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

UNIFIED = os.path.expanduser("~/experiments/pi05_belief_adapt/unified")
OUTDIR = os.path.expanduser("~/experiments/pi05_belief_adapt/t2_2_2_pretrain")
CONTEXT_LEN = 32
PROPRIO_DIM = 30
APOL_DIM = 6
AAPPL_DIM = 6
CONTEXT_DIM = PROPRIO_DIM + APOL_DIM + AAPPL_DIM  # 42
DECISION_DIM = PROPRIO_DIM + AAPPL_DIM            # 36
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


def build_fold(records: list[dict], unified: str) -> dict[str, np.ndarray]:
    """Build raw (un-normalised) transition samples for one fold."""
    n_total = int(sum(int(r["n_transitions"]) for r in records))
    ctx = np.empty((n_total, CONTEXT_LEN, CONTEXT_DIM), dtype=np.float32)
    mask = np.zeros((n_total, CONTEXT_LEN), dtype=np.float32)
    boundary = np.zeros((n_total, CONTEXT_LEN), dtype=np.float32)
    dec = np.empty((n_total, DECISION_DIM), dtype=np.float32)
    tgt = np.empty((n_total, TARGET_DIM), dtype=np.float32)
    valid = np.zeros((n_total,), dtype=bool)
    ep_idx = np.empty((n_total,), dtype=np.int32)
    tr_idx = np.empty((n_total,), dtype=np.int32)
    ep_end = np.zeros((n_total,), dtype=np.float32)

    k = 0
    for e_i, rec in enumerate(records):
        p = os.path.join(unified, "episodes", rec["episode_id"] + ".npz")
        z = np.load(p)
        prop = z["proprio"].astype(np.float32)
        apol = z["action_policy"].astype(np.float32)
        appl = z["action_applied"].astype(np.float32)
        nxt = z["next_proprio"].astype(np.float32)
        tv = z["transition_valid"].astype(bool)
        T = int(prop.shape[0])
        n_tr = T - 1
        assert n_tr == int(rec["n_transitions"]) == appl.shape[0] == nxt.shape[0] == tv.shape[0]
        for t in range(n_tr):
            j0 = max(0, t - CONTEXT_LEN)
            js = np.arange(j0, t, dtype=np.int64)
            n = int(js.size)
            ctx[k] = 0.0  # padded rows must be exactly zero
            ctx[k, :n, 0:PROPRIO_DIM] = prop[js]
            ctx[k, :n, PROPRIO_DIM:PROPRIO_DIM + APOL_DIM] = apol[js]
            ctx[k, :n, PROPRIO_DIM + APOL_DIM:] = appl[js]
            mask[k, :n] = 1.0
            # a context row is an episode boundary iff it is the final transition of the episode
            boundary[k, :n] = (js == (n_tr - 1)).astype(np.float32)
            dec[k, 0:PROPRIO_DIM] = prop[t]
            dec[k, PROPRIO_DIM:] = appl[t]
            tgt[k] = nxt[t]
            valid[k] = bool(tv[t])
            ep_idx[k] = e_i
            tr_idx[k] = t
            ep_end[k] = 1.0 if t == n_tr - 1 else 0.0
            k += 1
    assert k == n_total, (k, n_total)
    return {"context": ctx, "mask": mask, "boundary": boundary, "decision": dec,
            "target": tgt, "valid": valid, "episode_index": ep_idx,
            "transition_index": tr_idx, "episode_end": ep_end}


def norm_stats(x: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, dict]:
    x64 = np.asarray(x, dtype=np.float64)
    mean = x64.mean(axis=0)
    std = x64.std(axis=0)
    n_zero = int((std < 1e-8).sum())
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32), {
        "array": name, "n_rows": int(x64.shape[0]), "n_dims": int(x64.shape[1]),
        "n_zero_std_dims_replaced_with_1": n_zero,
        "std_ddof": 0,
    }


def apply_norm(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    manifest_path = os.path.join(UNIFIED, "manifest.json")
    man = json.load(open(manifest_path))
    eps = man["episodes"]
    by_id = {e["episode_id"]: e for e in eps}
    assert len(by_id) == len(eps) == 120

    split_ids = make_split([e["episode_id"] for e in eps])
    folds = {name: [by_id[eid] for eid in ids] for name, ids in split_ids.items()}
    print("[build] split seed=%d  unit=environment_id (=episode_id)" % SPLIT_SEED)
    for name in ("train", "val", "test"):
        print("[build] %-5s %3d episodes  %5d transitions" %
              (name, len(folds[name]), sum(int(r["n_transitions"]) for r in folds[name])))

    raw = {name: build_fold(folds[name], UNIFIED) for name in ("train", "val", "test")}
    print("[build] raw context tensors built: %s" % {k: list(v["context"].shape) for k, v in raw.items()})

    tr = raw["train"]
    # Normalisation statistics are computed ONLY on the train fold, and only from the exact
    # quantities the model consumes/produces.
    prop_rows = np.concatenate([tr["context"][:, :, 0:PROPRIO_DIM][tr["mask"].astype(bool)],
                                tr["decision"][:, 0:PROPRIO_DIM]], axis=0)
    apol_rows = tr["context"][:, :, PROPRIO_DIM:PROPRIO_DIM + APOL_DIM][tr["mask"].astype(bool)]
    appl_rows = np.concatenate([tr["context"][:, :, PROPRIO_DIM + APOL_DIM:][tr["mask"].astype(bool)],
                                tr["decision"][:, PROPRIO_DIM:]], axis=0)
    pm, ps, pprov = norm_stats(prop_rows, "proprio_input")
    am, as_, aprov = norm_stats(apol_rows, "action_policy_context")
    aam, aas, aaprov = norm_stats(appl_rows, "action_applied_input")
    nm, ns, nprov = norm_stats(tr["target"], "next_proprio_target")
    print("[build] train-only normalisation rows: proprio=%d action_policy=%d action_applied=%d target=%d" %
          (pprov["n_rows"], aprov["n_rows"], aaprov["n_rows"], nprov["n_rows"]))

    for name in ("train", "val", "test"):
        d = raw[name]
        n = d["context"].shape[0]
        c = d["context"].reshape(n, CONTEXT_LEN, CONTEXT_DIM).copy()
        # Normalise ONLY real context rows.  Padded rows stay exactly zero, which is what the mask says;
        # the GRU is causal, so trailing padding cannot affect any valid hidden state, and pooling masks it.
        real = d["mask"].astype(bool)
        sub = c[real]
        sub[:, 0:PROPRIO_DIM] = apply_norm(sub[:, 0:PROPRIO_DIM], pm, ps)
        sub[:, PROPRIO_DIM:PROPRIO_DIM + APOL_DIM] = apply_norm(
            sub[:, PROPRIO_DIM:PROPRIO_DIM + APOL_DIM], am, as_)
        sub[:, PROPRIO_DIM + APOL_DIM:] = apply_norm(sub[:, PROPRIO_DIM + APOL_DIM:], aam, aas)
        c[real] = sub
        dec = d["decision"].copy()
        dec[:, 0:PROPRIO_DIM] = apply_norm(dec[:, 0:PROPRIO_DIM], pm, ps)
        dec[:, PROPRIO_DIM:] = apply_norm(dec[:, PROPRIO_DIM:], aam, aas)
        d["context"] = c
        d["decision"] = dec
        d["target"] = apply_norm(d["target"], nm, ns)

    # Leakage / contract assertions on the final tensors.
    for name in ("train", "val", "test"):
        d = raw[name]
        assert d["context"].dtype == np.float32 and d["decision"].dtype == np.float32
        assert d["target"].dtype == np.float32 and d["mask"].dtype == np.float32
        assert np.isfinite(d["context"]).all() and np.isfinite(d["decision"]).all() and np.isfinite(d["target"]).all()
        # padded context rows must be exactly zero and masked out
        pad = d["mask"] == 0
        assert np.all(d["context"][pad] == 0.0), "padded context rows are not zero"
        # no sample may mix episodes: episode_index changes imply transition_index resets
        epi = d["episode_index"]
        ti = d["transition_index"]
        for i in range(1, len(epi)):
            if epi[i] != epi[i - 1]:
                assert ti[i] == 0 and ti[i - 1] == 147, (i, int(epi[i]), int(ti[i - 1]))
            else:
                assert ti[i] == ti[i - 1] + 1, (i, int(ti[i - 1]), int(ti[i]))

    # Cross-fold leakage check on environment identities.
    fold_sets = {name: set(split_ids[name]) for name in ("train", "val", "test")}
    overlaps = {}
    names = ("train", "val", "test")
    for i in range(3):
        for j in range(i + 1, 3):
            overlaps["%s_%s" % (names[i], names[j])] = sorted(fold_sets[names[i]] & fold_sets[names[j]])
    assert all(len(v) == 0 for v in overlaps.values()), overlaps

    out_npz = os.path.join(OUTDIR, "dataset.npz")
    save = {"context_len": np.int32(CONTEXT_LEN), "context_dim": np.int32(CONTEXT_DIM),
            "decision_dim": np.int32(DECISION_DIM), "target_dim": np.int32(TARGET_DIM),
            "proprio_mean": pm, "proprio_std": ps,
            "action_policy_mean": am, "action_policy_std": as_,
            "action_applied_mean": aam, "action_applied_std": aas,
            "target_mean": nm, "target_std": ns}
    for name in ("train", "val", "test"):
        for k, v in raw[name].items():
            save["%s_%s" % (name, k)] = v
    np.savez_compressed(out_npz, **save)
    print("[build] wrote %s (%.1f MB)" % (out_npz, os.path.getsize(out_npz) / 1e6))

    env_identity = {
        "n_episodes": len(eps),
        "n_distinct_episode_id": len({e["episode_id"] for e in eps}),
        "n_distinct_scene_seed": len({e["scene_seed"] for e in eps}),
        "episodes_per_environment": 1,
        "one_episode_per_environment": True,
        "statement": ("Every episode is its own environment (120 distinct episode_ids and 120 distinct "
                      "scene_seeds, one episode each). Therefore the episode-level 70/10/20 split below is "
                      "also an environment-level split, and the models can only learn within-episode causal "
                      "dynamics that generalise across environments; no cross-episode persistent belief can "
                      "be demonstrated with this data."),
    }
    fold_meta = {}
    for name in names:
        fold_meta[name] = {
            "episode_ids": split_ids[name],
            "n_episodes": len(split_ids[name]),
            "n_transitions": int(raw[name]["context"].shape[0]),
            "n_valid_transitions": int(raw[name]["valid"].sum()),
            "episode_index_maps_to": "the sorted episode_ids list above",
            "mean_transitions_per_episode": float(raw[name]["context"].shape[0] / len(split_ids[name])),
        }

    dman = {
        "stage": "T2.2.2_pretrain_dataset",
        "contract": "zerith_unified_interaction/v1",
        "source_manifest": manifest_path,
        "source_manifest_sha256": sha256_file(manifest_path),
        "source_unified_episodes": os.path.join(UNIFIED, "episodes"),
        "n_episodes_total": len(eps),
        "n_transitions_total": int(sum(int(e["n_transitions"]) for e in eps)),
        "split": {
            "unit": "environment_id (== episode_id in this dataset; 120 environments, 1 episode each)",
            "method": "numpy.random.RandomState(0).permutation over sorted episode_ids",
            "seed": SPLIT_SEED,
            "fractions": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
            "counts": {name: fold_meta[name]["n_episodes"] for name in names},
            "no_episode_in_two_folds": True,
            "pairwise_overlaps": overlaps,
        },
        "folds": fold_meta,
        "environment_identity": env_identity,
        "context": {
            "max_len": CONTEXT_LEN,
            "rows": "transitions j with max(0,t-32) <= j <= t-1, chronological, right-padded with zeros",
            "row_features": "[proprio_j(30), action_policy_j(6), action_applied_j(6)] = 42",
            "mask": "1.0 for real rows, 0.0 for right padding",
            "boundary": "1.0 on a context row that is the final transition (j == T-2) of its episode",
            "episode_end": "per-sample 1.0 iff the decision transition t is the final transition of the episode",
        },
        "decision": {
            "features": "[proprio_t(30), action_applied_t(6)] = 36",
            "action_applied_t_semantics": "action_ema[t+1], the action that produces next_proprio_t",
        },
        "target": {"features": "next_proprio_t(30)", "normalised": True,
                   "normalisation": "per-dim (x - train_mean) / train_std"},
        "normalization": {
            "computed_on": "TRAIN FOLD ONLY (84 episodes / 12,432 transitions); no val or test row is used",
            "stats": {
                "proprio_input": {"mean": pm.tolist(), "std": ps.tolist(), **pprov},
                "action_policy_context": {"mean": am.tolist(), "std": as_.tolist(), **aprov},
                "action_applied_input": {"mean": aam.tolist(), "std": aas.tolist(), **aaprov},
                "next_proprio_target": {"mean": nm.tolist(), "std": ns.tolist(), **nprov},
            },
        },
        "forbidden_inputs": {
            "hard_forbidden_never_read_into_model_tensors": [
                "privileged", "obs_policy", "physical_params", "clearance", "success", "failure_stage",
                "insertion_depth_mm", "lateral_offset_mm", "axis_error_tot_deg",
                "any future observation (next_proprio is TARGET ONLY)",
                "action_applied[t] as a history row for the decision at t",
            ],
            "allowed_arrays_read": ["proprio", "action_policy", "action_applied", "next_proprio", "transition_valid"],
        },
        "array_shapes": {
            name: {k: list(v.shape) for k, v in raw[name].items()} for name in names
        },
        "dtypes": {"context": "float32", "mask": "float32", "boundary": "float32", "decision": "float32",
                   "target": "float32", "valid": "bool", "episode_index": "int32", "transition_index": "int32"},
        "checks": {
            "no_episode_in_two_folds": True,
            "padded_rows_zero_and_masked": True,
            "episode_sequences_contiguous": True,
            "all_finite": True,
            "all_transitions_valid": bool(all(raw[n]["valid"].all() for n in names)),
        },
        "dataset_npz": out_npz,
        "dataset_npz_sha256": sha256_file(out_npz),
    }
    out_json = os.path.join(OUTDIR, "dataset_manifest.json")
    with open(out_json, "w") as f:
        json.dump(dman, f, indent=2)
    print("[build] wrote %s" % out_json)
    print("[build] checks: %s" % json.dumps(dman["checks"]))
    print("[build] one episode per environment: %s" % env_identity["one_episode_per_environment"])


if __name__ == "__main__":
    main()
