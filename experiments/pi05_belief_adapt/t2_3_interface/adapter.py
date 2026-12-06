"""T2.3 - dataset adapter: PersistentHistoryStore -> causal, variable-length, environment-grouped batches.

Two builders, two input classes (configs/t2_3/physical_belief_contract.yaml):

    build_decision_time_batch(store, environment_id, up_to_episode, up_to_timestep)
        class (1). current proprio + completed history + episode boundaries (+ optional vision).
        NOT the current action, NOT the current next_observation / interaction_outcome, NOT a label.

    build_dynamics_batch(store, environment_id, up_to_episode, up_to_timestep)
        class (2). exactly class (1) PLUS action_applied_t, which exists only after the action.

Everything causal comes from T2.2.1's CausalHistoryBuilder (episode_context / step_context) and every
feature row is built by T2.2's transition_features, so the 45-D layout, the action alignment and the
deployable allowlist are inherited, not re-invented. The batch is shaped for the unmodified T2.2
HistoryEncoder ("features" (N,T,45) + "mask" (N,T)) and the unmodified T2.2 BeliefHead.

Privileged labels never enter the model-input object: they are placed in the batch's
not_model_input container, built from the T2.2.1 BeliefTargets supervision side.
"""
from __future__ import annotations

import hashlib

import numpy as np

from . import _paths  # noqa: F401  (import side effect: sys.path for t2_1 / t2_2 / t2_2_1)

from .allowlist import (NON_INPUT_CONTAINER, assert_action_not_in_decision_time, assert_row_is_completed,
                        check_model_input, check_transition_row, model_input_view)
from .contract import (DEFAULT_MAX_LEN, MODEL_VERSION, STEP_DT_S, PhysicalBeliefContract,
                       measure_status_from_t2_1)

from t2_2.history_sequence import FEATURE_DIM                     # 45 = 30 + 6 + 6 + 1 + 1
from t2_2_1.causal_history import BeliefTargets, CausalHistoryBuilder

NOMINAL_CLEARANCE_UM = 57.0      # t2_1 frozen nominal (D_hole - D_peg)/2 = 57 um; a config value


class DecisionTimeError(RuntimeError):
    pass


class _HistoryReadStore:
    """Read-only wrapper that makes the missing terminal action explicit instead of invisible.

    A completed episode's LAST transition has no executed action: action_applied[t] = action_ema[t+1]
    and there is no t+1, so the t2_1 recorder and the real unified npz both store None there. T2.2's
    transition_features() needs six numbers for every row, so this wrapper substitutes an explicit
    placeholder and marks the row. The placeholder is NEVER presented as an action: the batch carries
    history_row_has_action (N, T) and the boundary flag already marks the same rows, so a consumer
    cannot quietly read the zeros as "the robot commanded nothing".

    Everything else is delegated unchanged, which is why the features are still built by T2.2's
    transition_features and the context by T2.2.1's CausalHistoryBuilder - no second layout exists.
    """

    MARKER = "action_applied_missing"
    PLACEHOLDER = (0.0,) * 6

    def __init__(self, store):
        self._store = store

    @property
    def root(self):
        return getattr(self._store, "root", None)

    def get_history(self, environment_id, include_privileged: bool = False):
        h = self._store.get_history(environment_id, include_privileged=include_privileged)
        for ep in h.get("episodes", []):
            for r in ep.get("transitions", []):
                missing = r.get("action_applied") is None
                if missing:
                    r["action_applied"] = list(self.PLACEHOLDER)
                r[self.MARKER] = bool(missing)
        return h

    def load_environment_state(self, environment_id):
        return self._store.load_environment_state(environment_id)

    def environments(self):
        return self._store.environments()


def model_input_digest(batch: dict, exclude=("decision_kind",)) -> str:
    """Stable digest of the model-input arrays, so two batches can be compared without a diff."""
    h = hashlib.sha256()
    view = model_input_view(batch)
    for k in sorted(view):
        if k in exclude:
            continue
        v = view[k]
        h.update(k.encode())
        if isinstance(v, np.ndarray):
            h.update(str(v.dtype).encode())
            h.update(np.ascontiguousarray(v).tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


class DecisionTimeAdapter:
    """One environment at a time. Never mixes environments, never reads the future."""

    def __init__(self, store, environment_id: str, max_len: int = DEFAULT_MAX_LEN,
                 contract: PhysicalBeliefContract | None = None, vision_provider=None,
                 model_version: str = MODEL_VERSION, label_keys=("clearance_m",),
                 data_origin: str = "unspecified"):
        self.store = store
        self.environment_id = str(environment_id)
        self.max_len = int(max_len)
        self.contract = contract or PhysicalBeliefContract()
        self.vision_provider = vision_provider
        self.model_version = model_version
        self.label_keys = tuple(label_keys)
        self.data_origin = data_origin
        self._read_store = _HistoryReadStore(store)
        self.builder = CausalHistoryBuilder(self._read_store, self.environment_id, max_len=self.max_len)
        self._episodes = None

    # ------------------------------------------------------------------ store access
    def episodes(self) -> list:
        if self._episodes is None:
            eps = self.builder.episodes()                 # raises on a cross-environment record
            for e in eps:
                e["_by_t"] = {int(r["timestep"]): r for r in e["_rows"]}
            self._episodes = eps
        return self._episodes

    def episode(self, episode_index: int) -> dict:
        ep = next((e for e in self.episodes() if int(e["episode_index"]) == int(episode_index)), None)
        if ep is None:
            raise DecisionTimeError("episode_index %d does not exist in environment %r (have %s)"
                                    % (int(episode_index), self.environment_id,
                                       [int(e["episode_index"]) for e in self.episodes()]))
        return ep

    def decision_points(self, up_to_episode: int, up_to_timestep: int | None = None) -> list:
        """(episode_index, timestep) decisions. up_to_timestep=None -> every timestep of the episode."""
        ep = self.episode(up_to_episode)
        k = int(up_to_episode)
        n = len(ep["_rows"])
        if n == 0:
            raise DecisionTimeError("episode %d of %r has no transitions, so there is no decision time"
                                    % (k, self.environment_id))
        if up_to_timestep is None:
            return [(k, t) for t in range(n)]             # t = 0 .. T-1, the last observation included
        t = int(up_to_timestep)
        if not (0 <= t < n):
            raise DecisionTimeError("timestep %d is outside episode %d of %r (0..%d)"
                                    % (t, k, self.environment_id, n - 1))
        return [(k, t)]

    # ------------------------------------------------------------------ class (1)
    def build_decision_time_batch(self, up_to_episode: int, up_to_timestep: int | None = None) -> dict:
        points = self.decision_points(up_to_episode, up_to_timestep)
        n = len(points)
        ctxs = [self.builder.step_context(k, t) for (k, t) in points]

        lengths = np.array([int(c["lengths"][0]) if not c["empty"] else 0 for c in ctxs], dtype=np.int64)
        T = max(1, int(lengths.max())) if n else 1
        features = np.zeros((n, T, FEATURE_DIM), dtype=np.float32)
        mask = np.zeros((n, T), dtype=bool)
        step_index = np.full((n, T), -1, dtype=np.int64)
        per_step_episode_index = np.full((n, T), -1, dtype=np.int64)
        history_episode_ids: list = []
        for i, ctx in enumerate(ctxs):
            L = int(lengths[i])
            if L:
                features[i, :L] = ctx["features"][0][:L]
                mask[i, :L] = True
                step_index[i, :L] = ctx["step_index"][0][:L]
                per_step_episode_index[i, :L] = ctx["per_step_episode_index"][0][:L]
                history_episode_ids.append(list(ctx["episode_ids"]))
            else:
                history_episode_ids.append([])

        # the inherited boundary flag is column 44 of the T2.2 feature vector; it is never recomputed
        episode_boundary = mask & (features[:, :, -1] != 0.0)
        # an explicit, stricter view of the same information, derived from the store, not from the flag
        episode_last_completed_row = np.zeros((n, T), dtype=bool)
        episode_index_change = np.zeros((n, T), dtype=bool)
        history_row_has_action = np.zeros((n, T), dtype=bool)
        for i, (k, t) in enumerate(points):
            L = int(lengths[i])
            for j in range(L):
                ep_j = int(per_step_episode_index[i, j])
                step_j = int(step_index[i, j])
                last_step = max(int(r["timestep"]) for r in self.episode(ep_j)["_rows"])
                episode_last_completed_row[i, j] = (ep_j < k) and (step_j == last_step)
                row = self.episode(ep_j)["_by_t"][step_j]
                history_row_has_action[i, j] = not bool(row.get(_HistoryReadStore.MARKER, False))
                if j + 1 < L:
                    episode_index_change[i, j] = int(per_step_episode_index[i, j + 1]) != ep_j

        current_proprio = np.zeros((n, 30), dtype=np.float32)
        current_timestamp_s = np.zeros(n, dtype=np.float64)
        for i, (k, t) in enumerate(points):
            row = self.episode(k)["_by_t"][t]
            check_transition_row(row, self.contract, where="decision row %d (episode %d, timestep %d)"
                                 % (i, k, t))
            current_proprio[i] = np.asarray(row["proprio"], dtype=np.float32)
            current_timestamp_s[i] = float(row.get("timestamp_s", t * STEP_DT_S))

        # every history row must be strictly older than its own decision
        for i, (k, t) in enumerate(points):
            for j in range(int(lengths[i])):
                assert_row_is_completed(int(per_step_episode_index[i, j]),
                                        int(step_index[i, j]), k, t,
                                        where="decision %d history row %d" % (i, j))

        vision_features = None
        if self.vision_provider is not None:
            vision_features = np.asarray(self.vision_provider(self, points, features, mask),
                                         dtype=np.float32)
            if vision_features.shape[:2] != (n, T):
                raise DecisionTimeError("vision provider returned %s, expected (N, T, D) with N=%d, T=%d"
                                        % (list(vision_features.shape), n, T))

        batch = {
            "decision_kind": "decision_time",
            "contract_version": self.contract.version,
            "model_version": self.model_version,
            "environment_id": self.environment_id,
            "feature_dim": FEATURE_DIM,
            "n_decisions": int(n),
            "max_len": int(T),
            # ---- current observables (class 1)
            "current_proprio": current_proprio,
            "current_timestamp_s": current_timestamp_s,
            "current_timestep": np.array([t for (_k, t) in points], dtype=np.int64),
            "current_episode_index": np.array([k for (k, _t) in points], dtype=np.int64),
            # ---- completed history (class 1)
            "features": features,
            "mask": mask,
            "lengths": lengths,
            "episode_ids": [self.episode(k)["episode_id"] for (k, _t) in points],
            "step_index": step_index,
            "per_step_episode_index": per_step_episode_index,
            "episode_boundary": episode_boundary,
            "episode_last_completed_row": episode_last_completed_row,
            "episode_index_change": episode_index_change,
            "history_row_has_action": history_row_has_action,
            "history_episode_ids": history_episode_ids,
            # ---- optional vision
            "vision_features": vision_features,
            "vision_free": vision_features is None,
            "empty_history": lengths == 0,
            "truncated": np.array([bool(c["truncated"][0]) if not c["empty"] else False for c in ctxs],
                                  dtype=bool),
            "n_dropped_oldest": np.array([int(c.get("n_dropped_oldest", 0)) for c in ctxs],
                                         dtype=np.int64),
        }
        batch[NON_INPUT_CONTAINER] = {
            "supervision": self._supervision(),
            "provenance": self._provenance(points),
        }
        check_model_input(batch, "decision_time", self.contract)
        assert_action_not_in_decision_time(batch)
        self._assert_boundary_consistency(batch, points)
        return batch

    # ------------------------------------------------------------------ class (2)
    def build_dynamics_batch(self, up_to_episode: int, up_to_timestep: int | None = None) -> dict:
        dec = self.build_decision_time_batch(up_to_episode, up_to_timestep)
        points = list(zip([int(x) for x in dec["current_episode_index"]],
                          [int(x) for x in dec["current_timestep"]]))
        n = dec["n_decisions"]
        action_applied_t = np.zeros((n, 6), dtype=np.float32)
        action_valid = np.zeros(n, dtype=bool)
        next_proprio = np.full((n, 30), np.nan, dtype=np.float32)
        target_valid = np.zeros(n, dtype=bool)
        action_ema_reference = np.full((n, 6), np.nan, dtype=np.float32)
        align_err = np.full(n, np.nan, dtype=np.float64)
        for i, (k, t) in enumerate(points):
            row = self.episode(k)["_by_t"][t]
            aa = row.get("action_applied")
            nxt = row.get("next_observation")
            if isinstance(nxt, dict) and nxt.get("proprio") is not None:
                next_proprio[i] = np.asarray(nxt["proprio"], dtype=np.float32)
                target_valid[i] = True
            # an executed action exists only if the environment produced the next observation
            if aa is not None and target_valid[i] and row.get("transition_valid") is not False:
                action_applied_t[i] = np.asarray(aa, dtype=np.float32)
                action_valid[i] = True
            if action_valid[i] and target_valid[i]:
                # measured alignment: action_applied[t] == action_ema[t+1] == proprio[24:30][t+1]
                action_ema_reference[i] = next_proprio[i, 24:30]
                align_err[i] = float(np.abs(action_applied_t[i] - action_ema_reference[i]).max())

        batch = {k: v for k, v in dec.items() if k != NON_INPUT_CONTAINER}
        batch["decision_kind"] = "dynamics_prediction"
        batch["action_applied_t"] = action_applied_t
        batch["action_valid"] = action_valid
        batch[NON_INPUT_CONTAINER] = {
            "supervision": dec[NON_INPUT_CONTAINER]["supervision"],
            "targets": {
                "next_proprio": next_proprio,
                "valid": target_valid,
                "note": "proprio[t+1] - the dynamics prediction TARGET, never an input",
                "action_ema_reference_t_plus_1": action_ema_reference,
                "alignment_max_abs_err": align_err,
                "alignment_rule": "action_applied[t] == action_ema[t+1] == proprio[24:30][t+1]",
            },
            "provenance": {**dec[NON_INPUT_CONTAINER]["provenance"],
                           "extends": "decision_time_belief_input",
                           "source_decision_time_digest": model_input_digest(dec)},
        }
        check_model_input(batch, "dynamics", self.contract)
        return batch

    # ------------------------------------------------------------------ helpers
    def _supervision(self) -> dict:
        tg = BeliefTargets(self.store, self.environment_id, label_keys=self.label_keys)
        params = self.store.load_environment_state(self.environment_id).get("physical_params") or {}
        t21_status = params.get("measurement_status")
        return {
            "privileged": True,
            "deployable": False,
            "label_keys": list(self.label_keys),
            "labels": dict(tg.params),
            "available_for_supervision": bool(tg.available()),
            "measured": measure_status_from_t2_1(t21_status) == "MEASURED",
            "measurement_status": measure_status_from_t2_1(t21_status),
            "t2_1_clearance_status": t21_status,
            "nominal_config_value_um": NOMINAL_CLEARANCE_UM,
            "nominal_is_not_a_measurement": True,
            "source": "PersistentHistoryStore manifest physical_params (deployable=false)",
            "note": "supervision only: this object is never merged into the model input",
        }

    def _provenance(self, points) -> dict:
        return {
            "environment_id": self.environment_id,
            "store_root": str(getattr(self.store, "root", "")),
            "contract_version": self.contract.version,
            "contract_path": self.contract.path,
            "feature_dim": FEATURE_DIM,
            "causal_builder": "t2_2_1.causal_history.CausalHistoryBuilder.step_context",
            "feature_builder": "t2_2.history_sequence.transition_features",
            "max_len": self.max_len,
            "decisions": [{"episode_index": int(k), "timestep": int(t)} for (k, t) in points],
            "data_origin": self.data_origin,
            "time_alignment": "action_applied[t] == action_ema[t+1] == proprio[24:30][t+1]",
            "step_dt_s": STEP_DT_S,
        }

    def _assert_boundary_consistency(self, batch: dict, points) -> None:
        """The inherited flag must be exactly the T2.2.1 rule; the derived views must agree with it."""
        for i, (k, t) in enumerate(points):
            L = int(batch["lengths"][i])
            for j in range(L):
                ep_j = int(batch["per_step_episode_index"][i, j])
                step_j = int(batch["step_index"][i, j])
                if ep_j < k:
                    # a completed episode: flagged on its own true last timestep
                    last_step = max(int(r["timestep"]) for r in self.episode(ep_j)["_rows"])
                    expected = step_j == last_step
                else:
                    # the current episode's partial block: flagged on its newest included row
                    expected = step_j == t - 1
                if bool(batch["episode_boundary"][i, j]) != bool(expected):
                    raise DecisionTimeError(
                        "episode-boundary flag mismatch at decision %d row %d (expected %s)"
                        % (i, j, expected))
                if batch["episode_last_completed_row"][i, j] and ep_j >= k:
                    raise DecisionTimeError("a completed-episode boundary points at the current episode")


# ----------------------------------------------------------------- module-level interface
def build_decision_time_batch(store, environment_id: str, up_to_episode: int,
                              up_to_timestep: int | None = None, **kwargs) -> dict:
    """Class (1): what a belief model may see at decision time (episode k, timestep t)."""
    return DecisionTimeAdapter(store, environment_id, **kwargs).build_decision_time_batch(
        up_to_episode, up_to_timestep)


def build_dynamics_batch(store, environment_id: str, up_to_episode: int,
                         up_to_timestep: int | None = None, **kwargs) -> dict:
    """Class (2): class (1) plus action_applied_t, which exists only after the action."""
    return DecisionTimeAdapter(store, environment_id, **kwargs).build_dynamics_batch(
        up_to_episode, up_to_timestep)
