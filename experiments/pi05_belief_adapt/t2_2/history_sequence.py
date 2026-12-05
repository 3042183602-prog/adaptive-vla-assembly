"""T2.2-PREP - History Sequence Builder.

Order is fixed and enforced here: environment_id -> episode_id -> timestep.

What it guarantees
------------------
* episodes are read in episode_index order and their transitions in timestep order;
* episode boundaries are preserved explicitly (episode_ids, episode_index per step, boundary flags);
* variable length is handled by padding + an attention mask + true lengths;
* the three action arrays keep the measured alignment: action_policy[t], action_ema[t], and
  action_applied[t] = action_ema[t+1] (inherited, never recomputed here);
* histories from different environment_id are never mixed: build() takes exactly one environment_id and
  raises if any record carries another one.

Deployability
-------------
The feature vector is built from an explicit ALLOWLIST of deployment-time fields. Privileged labels
(physical_params, clearance, success, failure_stage) are not readable into the sequence by design.
"""
from __future__ import annotations

import numpy as np

STATE_DIM = 30
ACTION_DIM = 6

# only these may enter a sequence
ALLOWLIST = ("proprio", "action_policy", "action_applied", "interaction_outcome", "episode_boundary")
# anything in the record with these names must never reach a model
FORBIDDEN = ("physical_params", "privileged", "clearance_m", "success", "failure_stage",
             "clearance_level", "environment_seed")

FEATURE_DIM = STATE_DIM + ACTION_DIM + ACTION_DIM + 1 + 1


class HistorySequenceError(RuntimeError):
    pass


class DeployabilityError(HistorySequenceError):
    pass


def transition_features(row: dict) -> np.ndarray:
    """One transition -> FEATURE_DIM vector, using deployable fields only."""
    bad = [k for k in FORBIDDEN if k in row and row[k] not in (None, {}, [])]
    if bad:
        raise DeployabilityError("forbidden field(s) present in a transition record: %s" % bad)
    prop = row.get("proprio")
    if prop is None:
        prop = (row.get("observation") or {}).get("proprio")
    if prop is None:
        raise HistorySequenceError("transition has no proprio")
    apol = row.get("action_policy")
    appl = row.get("action_applied")
    if apol is None or appl is None:
        raise HistorySequenceError("transition lacks action_policy or action_applied")
    out = row.get("interaction_outcome")
    if isinstance(out, dict):
        out = out.get("achieved_over_commanded", 0.0)
    out = 0.0 if out is None else float(out)
    return np.concatenate([np.asarray(prop, dtype=np.float32),
                           np.asarray(apol, dtype=np.float32),
                           np.asarray(appl, dtype=np.float32),
                           np.array([out, 0.0], dtype=np.float32)]).astype(np.float32)


class HistorySequenceBuilder:
    """Turns one environment's stored history into padded, masked tensors."""

    def __init__(self, store, environment_id: str, max_len: int = 64, min_len: int = 1):
        self.store = store
        self.environment_id = environment_id
        self.max_len = int(max_len)
        self.min_len = int(min_len)

    def _episodes(self):
        h = self.store.get_history(self.environment_id)          # privileged fields are stripped here
        eps = list(h["episodes"])
        for e in eps:
            for t in e["transitions"]:
                if t.get("environment_id", self.environment_id) != self.environment_id:
                    raise HistorySequenceError(
                        "cross-environment record in %r: %r" % (self.environment_id,
                                                               t.get("environment_id")))
        eps.sort(key=lambda e: e["episode_index"])
        return eps

    def episode_arrays(self):
        """[(episode_id, (T,F) features, T timesteps)] in order, variable length."""
        out = []
        for e in self._episodes():
            rows = sorted(e["transitions"], key=lambda r: r["timestep"])
            if len(rows) < self.min_len:
                continue
            feats = np.stack([transition_features(r) for r in rows], 0)
            feats[-1, -1] = 1.0                                # episode boundary flag on the last step
            out.append((e["episode_id"], feats, [int(r["timestep"]) for r in rows]))
        return out

    def build(self, max_len: int | None = None):
        """Padded tensors for the whole environment.

        returns dict with
          features (N, T, F), mask (N, T) bool, lengths (N,), episode_ids (N,), episode_index (N,),
          step_index (N, T) int (-1 where padded), truncated (N,) - True when the episode was cut
        """
        T = int(max_len or self.max_len)
        eps = self.episode_arrays()
        if not eps:
            raise HistorySequenceError("environment %r has no usable history" % self.environment_id)
        N = len(eps)
        F = FEATURE_DIM
        feats = np.zeros((N, T, F), dtype=np.float32)
        mask = np.zeros((N, T), dtype=bool)
        lens = np.zeros(N, dtype=np.int64)
        steps = np.full((N, T), -1, dtype=np.int64)
        truncated = np.zeros(N, dtype=bool)
        for i, (_eid, arr, tlist) in enumerate(eps):
            n = min(len(arr), T)
            feats[i, :n] = arr[:n]
            mask[i, :n] = True
            lens[i] = n
            steps[i, :n] = tlist[:n]
            truncated[i] = len(arr) > T
        return {"features": feats, "mask": mask, "lengths": lens,
                "episode_ids": [e[0] for e in eps],
                "episode_index": np.array([i for i in range(N)], dtype=np.int64),
                "step_index": steps, "truncated": truncated,
                "environment_id": self.environment_id, "feature_dim": F,
                "allowlist": list(ALLOWLIST), "forbidden": list(FORBIDDEN)}
