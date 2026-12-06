"""T2.3 - environment-level split helper with leakage assertions.

The split unit is the ENVIRONMENT, never the episode: two episodes of the same environment share the
same physical clearance, so an episode-level split would leak the label across folds. This module reuses
T2.2's tested environment_level_split (no second implementation) and adds the assertions a T2.3 batch
needs:

  * no environment in two folds;
  * no episode in two folds (episode -> environment map must be a function);
  * every batch handed to a fold is entirely inside that fold's environments;
  * a batch's environment is never "unknown" to the split.

It also refuses to call the split evidence of generalisation. One episode per environment cannot test a
persistent belief, and the helper says so in its returned report.
"""
from __future__ import annotations

from . import _paths  # noqa: F401

from t2_2.belief_dataset import LeakageError, environment_level_split as _t2_2_environment_split


class SplitError(RuntimeError):
    pass


def split_environments(environment_ids, val_fraction: float = 0.34, seed: int = 0,
                       contract=None) -> dict:
    """Environment-level split. Delegates to T2.2 so there is exactly one implementation."""
    ids = sorted({str(e) for e in environment_ids})
    if not ids:
        raise SplitError("no environment ids to split")
    split = _t2_2_environment_split(ids, val_fraction=val_fraction, seed=seed)
    split = dict(split)
    split["unit"] = "environment_id"
    _assert_folds_disjoint(split)
    unknown = (set(split["train"]) | set(split["val"])) - set(ids)
    if unknown:
        raise SplitError("split contains environments that were not offered: %s" % sorted(unknown))
    return split


def _assert_folds_disjoint(split: dict) -> None:
    overlap = sorted(set(split["train"]) & set(split["val"]))
    if overlap:
        raise LeakageError("train and val share environment(s) %s" % overlap)


def assert_no_environment_leakage(split: dict, episode_to_environment: dict,
                                  batches=None, which: str = "train") -> dict:
    """Raise LeakageError on any environment/episode/batch crossing the fold boundary."""
    _assert_folds_disjoint(split)
    fold_envs = set(split[which])
    other_envs = set(split["val"] if which == "train" else split["train"])
    report = {"fold": which, "n_fold_environments": len(fold_envs),
              "n_other_environments": len(other_envs), "checked_batches": 0}
    # episodes must map to exactly one environment, and folds must not share an episode
    seen = {}
    for ep, env in episode_to_environment.items():
        if ep in seen and seen[ep] != env:
            raise LeakageError("episode %r maps to two environments (%r and %r)" % (ep, seen[ep], env))
        seen[ep] = env
    ep_by_fold = {"train": {ep for ep, env in seen.items() if env in set(split["train"])},
                  "val": {ep for ep, env in seen.items() if env in set(split["val"])}}
    if ep_by_fold["train"] & ep_by_fold["val"]:
        raise LeakageError("episodes appear in both folds: %s"
                           % sorted(ep_by_fold["train"] & ep_by_fold["val"])[:5])
    report["n_episodes_in_fold"] = len(ep_by_fold[which])
    # batches
    for b in batches or []:
        env = b.get("environment_id")
        if env is None:
            raise SplitError("a batch has no environment_id, so its fold cannot be checked")
        if env in other_envs:
            raise LeakageError("batch of environment %r was used in fold %r but belongs to the other "
                               "fold" % (env, which))
        if env not in fold_envs:
            raise LeakageError("batch of environment %r is not in fold %r (unknown environment)"
                               % (env, which))
        ids = b.get("episode_ids") or []
        for ep in ids:
            if ep in seen and seen[ep] not in fold_envs:
                raise LeakageError("batch of environment %r carries episode %r of environment %r"
                                   % (env, ep, seen[ep]))
        report["checked_batches"] += 1
    return report


def describe_split_scope(n_environments: int, episodes_per_environment: dict | None = None,
                         n_with_label: int = 0) -> dict:
    """State exactly what a split over this data can and cannot support."""
    epe = episodes_per_environment or {}
    max_ep = max(epe.values()) if epe else 1
    return {
        "n_environments": int(n_environments),
        "episodes_per_environment_max": int(max_ep),
        "n_environments_with_label": int(n_with_label),
        "supports_environment_level_leakage_check": True,
        "supports_cross_episode_persistence": bool(max_ep > 1),
        "supports_belief_training": False,
        "reason_training_unsupported": (
            "no environment in this data has more than one episode, and the clearance does not vary, so "
            "there is nothing for a persistent belief over one environment to be learned from"),
    }


def leakage_report(split: dict, batches_by_fold: dict | None = None) -> dict:
    """Run the assertions for every fold present and return the report instead of raising quietly."""
    batches_by_fold = batches_by_fold or {}
    out = {"split_unit": "environment_id", "train_val_overlap": sorted(
        set(split["train"]) & set(split["val"])), "folds": {}}
    episode_to_environment = {}
    for b in batches_by_fold.get("train", []) + batches_by_fold.get("val", []):
        for ep, env in zip(b.get("episode_ids") or [], [b.get("environment_id")] *
                           len(b.get("episode_ids") or [])):
            episode_to_environment.setdefault(ep, env)
    for which in ("train", "val"):
        if not split.get(which):
            out["folds"][which] = {"fold": which, "empty": True}
            continue
        out["folds"][which] = assert_no_environment_leakage(split, episode_to_environment,
                                                           batches_by_fold.get(which, []), which)
    out["ok"] = not out["train_val_overlap"]
    return out
