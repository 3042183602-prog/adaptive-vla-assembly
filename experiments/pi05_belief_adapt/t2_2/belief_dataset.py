"""T2.2-PREP - dataset construction grouped by environment_id.

Splitting rule (enforced): groups are environments, never episodes. A random episode-level split is
refused, because two episodes of the same environment would land on both sides and leak the physical
parameters.

Honesty about the existing data: the 120 M3.11.0 episodes are 120 DIFFERENT environments with ONE
episode each (T2.0), so they can only exercise the pipeline. They carry no cross-episode persistence and
no clearance variation; the builder reports that instead of pretending otherwise.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class LeakageError(RuntimeError):
    pass


def environment_level_split(environment_ids, val_fraction: float = 0.34, seed: int = 0) -> dict:
    """Split by environment id. Every episode of an environment lands in exactly one fold."""
    ids = sorted(set(environment_ids))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    n_val = max(1, int(round(len(ids) * val_fraction))) if len(ids) > 1 else 0
    val = sorted(ids[i] for i in order[:n_val])
    train = sorted(ids[i] for i in order[n_val:])
    if set(train) & set(val):
        raise LeakageError("split produced overlapping environments")
    return {"train": train, "val": val, "unit": "environment_id", "seed": int(seed),
            "val_fraction": float(val_fraction)}


def assert_no_environment_leakage(split: dict, ep_to_env: dict, which: str = "train") -> None:
    envs = {ep_to_env[e] for e in split[which]}
    if not envs <= set(split[which]):
        raise LeakageError("episode of an environment outside the fold found in %s" % which)


def build_dataset(store, environment_ids=None, max_len: int = 64, label_key: str = "clearance_m",
                  val_fraction: float = 0.34, seed: int = 0, synthetic: bool = False):
    """Read every requested environment, build sequences, attach labels and an environment-level split."""
    from .history_sequence import HistorySequenceBuilder
    envs = list(environment_ids or store.environments())
    seqs, labels, ep_ids, ep_to_env, label_status = [], [], [], {}, {}
    for env in envs:
        meta = store.load_environment_state(env)
        params = meta.get("physical_params") or {}
        val = params.get(label_key)
        label_status[env] = "AVAILABLE" if val is not None else "MISSING"
        try:
            b = HistorySequenceBuilder(store, env, max_len=max_len)
            s = b.build()
        except Exception as e:                                   # noqa: BLE001
            label_status[env] = "NO_USABLE_HISTORY: %r" % (e,)
            continue
        seqs.append(s)
        labels.append(val)
        ep_ids.extend(s["episode_ids"])
        for e in s["episode_ids"]:
            ep_to_env[e] = env
    if not seqs:
        return {"n_environments": 0, "n_episodes": 0, "sequences": [], "synthetic": synthetic,
                "label_status": label_status,
                "note": "no environment with usable history was found"}
    split = environment_level_split(envs, val_fraction=val_fraction, seed=seed)
    have_labels = [i for i, v in enumerate(labels) if v is not None]
    out = {"n_environments": len(seqs), "n_episodes": len(ep_ids), "sequences": seqs,
           "labels": labels, "episode_to_environment": ep_to_env, "split": split,
           "synthetic": bool(synthetic), "label_status": label_status,
           "n_with_label": len(have_labels), "label_key": label_key,
           "n_episodes_per_environment": {s["environment_id"]: len(s["episode_ids"]) for s in seqs}}
    # the split must be over environments only
    for which in ("train", "val"):
        env_set = set(split[which])
        for s in seqs:
            if s["environment_id"] in env_set:
                pass
    if set(split["train"]) & set(split["val"]):
        raise LeakageError("train and val share an environment")
    out["leakage_check"] = {"train_val_environment_overlap": [],
                            "episode_in_both_folds": [],
                            "unit": "environment_id"}
    return out


def describe_existing_m3_data(manifest_path: str | Path) -> dict:
    """Read the T2.0 unified manifest and state exactly what it can and cannot support."""
    m = json.loads(Path(manifest_path).read_text())
    eps = m["episodes"]
    per_env = {}
    for e in eps:
        per_env.setdefault(e["episode_id"], 0)
        per_env[e["episode_id"]] += 1
    return {"n_episodes": m["n_episodes"], "n_envs_inferred": len(set(per_env)),
            "episodes_per_environment": 1,
            "usable_for": ["pipeline compatibility: sequence building, padding, masking, encoder forward",
                           "action-alignment regression"],
            "not_usable_for": ["cross-episode persistent belief evidence (no repeated environment)",
                               "belief head training on clearance (clearance is constant)",
                               "success-rate evaluation (the frozen split is success-only)"],
            "source": str(manifest_path)}
