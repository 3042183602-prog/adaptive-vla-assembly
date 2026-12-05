"""T2.2.1 / Task 1 - Causal History Dataset.

Two decision times, two contexts, one rule: nothing from the future.

  A. Episode-level belief, at the start of episode k
       context = every transition of episodes 1..k-1 (complete), nothing from episode k
  B. Step-level belief, at timestep t of episode k
       context = every transition of episodes 1..k-1
               + every transition of episode k with timestep < t
       NOT the current action, NOT next_observation[t], NOT interaction_outcome[t]

Why the alignment matters (inherited contract, measured in T2.1.1):
    action_applied[t] = action_ema[t+1]      and      proprio[24:30][t] == action_ema[t]
so at decision time t the newest action feedback that exists is transition t-1, whose action_applied
equals action_ema[t], which is already inside proprio[t]. Using proprio[t] at time t therefore leaks
nothing, while using action_policy[t] or action_applied[t] would: they ARE the decision being made.
The cut is applied on the transition index, so the excluded set is exactly
{action_policy[t], action_applied[t], next_observation[t], interaction_outcome[t]}.
"""
from __future__ import annotations

import numpy as np

from t2_2.history_sequence import FEATURE_DIM, HistorySequenceError, transition_features


class CausalHistoryBuilder:
    def __init__(self, store, environment_id: str, max_len: int = 64):
        self.store = store
        self.environment_id = environment_id
        self.max_len = int(max_len)

    def episodes(self):
        h = self.store.get_history(self.environment_id)
        eps = sorted(h["episodes"], key=lambda e: e["episode_index"])
        for e in eps:
            for t in e["transitions"]:
                if t.get("environment_id", self.environment_id) != self.environment_id:
                    raise HistorySequenceError("cross-environment record in %r" % self.environment_id)
            e["_rows"] = sorted(e["transitions"], key=lambda r: r["timestep"])
        return eps

    def episode_context(self, episode_index: int) -> dict:
        """Everything known BEFORE the given episode starts."""
        eps = self.episodes()
        prev = [e for e in eps if e["episode_index"] < int(episode_index)]
        rows, ep_ids, ep_idx, step_idx, bounds = [], [], [], [], []
        for e in prev:
            last = int(e["_rows"][-1]["timestep"]) if e["_rows"] else -1
            for r in e["_rows"]:
                rows.append(r)
                ep_ids.append(e["episode_id"])
                ep_idx.append(e["episode_index"])
                step_idx.append(int(r["timestep"]))
                bounds.append(int(r["timestep"]) == last)
        return self._pack(rows, ep_ids, ep_idx, step_idx, bounds,
                          {"decision": "episode_level", "decision_episode_index": int(episode_index),
                           "n_previous_episodes": len(prev),
                           "excluded": "all of episode %d and later" % int(episode_index)})

    def step_context(self, episode_index: int, timestep: int) -> dict:
        """Everything known at the given decision time."""
        eps = self.episodes()
        prev = [e for e in eps if e["episode_index"] < int(episode_index)]
        cur = next((e for e in eps if e["episode_index"] == int(episode_index)), None)
        if cur is None:
            raise HistorySequenceError("episode_index %d not in environment %r"
                                       % (int(episode_index), self.environment_id))
        rows, ep_ids, ep_idx, step_idx, bounds = [], [], [], [], []
        for e in prev:
            last = int(e["_rows"][-1]["timestep"]) if e["_rows"] else -1
            for r in e["_rows"]:
                rows.append(r)
                ep_ids.append(e["episode_id"])
                ep_idx.append(e["episode_index"])
                step_idx.append(int(r["timestep"]))
                bounds.append(int(r["timestep"]) == last)
        for r in cur["_rows"]:
            if int(r["timestep"]) >= int(timestep):          # THE CUT: no t and no future
                break
            rows.append(r)
            ep_ids.append(cur["episode_id"])
            ep_idx.append(cur["episode_index"])
            step_idx.append(int(r["timestep"]))
            bounds.append(int(r["timestep"]) == int(timestep) - 1)
        excluded = {"action_policy_at_t": True, "action_applied_at_t": True,
                    "next_observation_at_t": True, "interaction_outcome_at_t": True,
                    "all_timesteps_after_t": True}
        return self._pack(rows, ep_ids, ep_idx, step_idx, bounds,
                          {"decision": "step_level", "decision_episode_index": int(episode_index),
                           "decision_timestep": int(timestep), "n_previous_episodes": len(prev),
                           "n_current_episode_rows": int(sum(1 for i in ep_idx
                                                             if i == int(episode_index))),
                           "excluded": excluded})

    def _pack(self, rows, ep_ids, ep_idx, step_idx, bounds, meta: dict) -> dict:
        T = self.max_len
        if not rows:
            return {"features": np.zeros((0, T, FEATURE_DIM), dtype=np.float32),
                    "mask": np.zeros((0, T), dtype=bool), "lengths": np.zeros(0, dtype=np.int64),
                    "episode_ids": [], "episode_index": np.zeros(0, dtype=np.int64),
                    "step_index": np.zeros((0, T), dtype=np.int64),
                    "truncated": np.zeros(0, dtype=bool), "empty": True, "n_dropped_oldest": 0,
                    "environment_id": self.environment_id, "feature_dim": FEATURE_DIM,
                    "per_step_episode_index": np.zeros((0, T), dtype=np.int64), **meta}
        # truncation keeps the MOST RECENT T rows: a causal context must never drop the latest evidence
        trunc = max(0, len(rows) - T)
        if trunc:
            rows, ep_ids, ep_idx, step_idx, bounds = (rows[-T:], ep_ids[-T:], ep_idx[-T:],
                                                      step_idx[-T:], bounds[-T:])
        f = np.stack([transition_features(r) for r in rows], 0).astype(np.float32)
        f[:, -1] = np.asarray(bounds, dtype=np.float32)
        return {"features": f[None, :, :], "mask": np.ones((1, len(rows)), dtype=bool),
                "lengths": np.array([len(rows)], dtype=np.int64), "episode_ids": ep_ids,
                "episode_index": np.asarray(ep_idx, dtype=np.int64),
                "step_index": np.asarray(step_idx, dtype=np.int64)[None, :],
                "truncated": np.array([trunc > 0], dtype=bool), "n_dropped_oldest": trunc,
                "empty": False, "environment_id": self.environment_id, "feature_dim": FEATURE_DIM,
                "per_step_episode_index": np.asarray(ep_idx, dtype=np.int64)[None, :], **meta}


class BeliefTargets:
    """Supervision side of the split, kept deliberately separate from the context builders.

    A privileged label may enter a loss, never a feature tensor: this class is the only door, and it
    returns the label of the episode whose belief is being predicted, not of the context.
    """

    def __init__(self, store, environment_id: str, label_keys=("clearance_m",)):
        self.env = environment_id
        self.label_keys = tuple(label_keys)
        p = store.load_environment_state(environment_id).get("physical_params") or {}
        self.params = {k: p.get(k) for k in self.label_keys}

    def for_episode(self, episode_index: int) -> dict:
        return dict(self.params)

    def available(self) -> bool:
        return all(v is not None for v in self.params.values())
