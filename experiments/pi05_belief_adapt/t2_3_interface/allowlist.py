"""T2.3 - field allowlist, enforced in code.

Two jobs, both of them guards against a future edit:

1. The MODEL-INPUT object handed to an encoder/head may contain only the keys in the contract's
   allowlist, and none of the forbidden key names. An unknown key is rejected too: a whitelist, so a
   new field cannot reach a model before somebody writes it into the contract.

2. A stored TRANSITION ROW read on the model-input path may contain only the read-allowlist keys
   (proprio, action_policy, action_ema, action_applied, interaction_outcome, timestep, timestamp_s,
   episode_id, environment_id, transition_valid). Privileged rows (physical_params / privileged /
   success / failure_stage) are rejected even if a caller passed include_privileged=True.

Defence in depth: the sets are read from the contract AND unioned with a hard-coded minimal copy, so
deleting a line from the YAML cannot silently widen the interface.
"""
from __future__ import annotations

import numpy as np

from .contract import ContractError, PhysicalBeliefContract

# hard-coded floor. Deliberately a duplicate of the most dangerous part of the contract.
_HARD_FORBIDDEN_DECISION = frozenset({
    "action_policy_t", "action_applied_t", "action_ema_t_plus_1", "next_observation_t",
    "next_proprio_t", "interaction_outcome_t", "transition_valid_t", "privileged",
    "physical_params", "clearance_m", "clearance_level", "measured_clearance_m", "environment_seed",
    "scene_seed", "success", "failure_stage", "insertion_depth_mm", "lateral_offset_mm",
    "axis_error_tot_deg", "obs_policy",
})
_HARD_FORBIDDEN_DYNAMICS = _HARD_FORBIDDEN_DECISION - {"action_applied_t"}

# keys the adapter may read from one stored transition row. next_observation / observation are
# readable but are never decision-time model input: they only feed the dynamics TARGET and the
# action-alignment reference, which are stored in the batch's non-input container.
_HARD_READ = frozenset({"proprio", "action_policy", "action_ema", "action_applied",
                        "interaction_outcome", "next_observation", "observation", "timestep",
                        "timestamp_s", "episode_id", "environment_id", "transition_valid",
                        "image_refs", "contact_mode", "contact_mode_status", "wall_unix", "kind",
                        "action_applied_missing"})

# keys the model-input object may carry
_HARD_ALLOW_DECISION = frozenset({
    "features", "mask", "lengths", "episode_ids", "step_index", "episode_boundary",
    "episode_last_completed_row", "episode_index_change", "history_row_has_action",
    "per_step_episode_index", "history_episode_ids", "current_proprio", "current_timestamp_s", "current_timestep",
    "current_episode_index", "decision_kind", "vision_features", "vision_free", "environment_id",
    "feature_dim", "model_version", "contract_version", "n_decisions", "max_len",
    "empty_history", "truncated", "n_dropped_oldest",
})
_HARD_ALLOW_DYNAMICS = _HARD_ALLOW_DECISION | {"action_applied_t", "action_valid"}

# containers that are by construction NOT model input; excluded from the input view
NON_INPUT_CONTAINER = "not_model_input"


class ForbiddenFieldError(RuntimeError):
    """A forbidden (or unknown) field reached a model-input path."""


class ModelInputAllowlistError(ForbiddenFieldError):
    pass


def _contract(contract=None) -> PhysicalBeliefContract:
    if contract is None:
        return PhysicalBeliefContract()
    if isinstance(contract, PhysicalBeliefContract):
        return contract
    if isinstance(contract, dict):
        return PhysicalBeliefContract(contract.get("_path"))
    raise ContractError("contract must be a PhysicalBeliefContract, a dict with _path, or None")


def allowlist(mode: str = "decision_time", contract=None) -> set:
    c = _contract(contract)
    hard = _HARD_ALLOW_DYNAMICS if mode == "dynamics" else _HARD_ALLOW_DECISION
    return c.allowlist(mode) | set(hard)


def forbidden_keys(mode: str = "decision_time", contract=None) -> set:
    c = _contract(contract)
    hard = _HARD_FORBIDDEN_DYNAMICS if mode == "dynamics" else _HARD_FORBIDDEN_DECISION
    return c.forbidden(mode) | set(hard)


def read_allowlist(contract=None) -> set:
    return _contract(contract).read_allowlist() | set(_HARD_READ)


def forbidden_reason(key: str, mode: str = "decision_time", contract=None) -> str:
    reasons = _contract(contract).forbidden_reasons(mode)
    default = {
        "action_applied_t": "the current executed action; it does not exist before the action",
        "action_policy_t": "the not-yet-executed current action - it IS the decision",
        "next_observation_t": "the observation the current action produces; the future",
        "interaction_outcome_t": "outcome of the current transition; only measurable afterwards",
        "physical_params": "supervision only (deployable=false)",
        "privileged": "simulator ground truth; supervision only",
    }
    return reasons.get(key) or default.get(key) or ("not in the %s allowlist" % mode)


def _walk(obj, path="<batch>"):
    """Yield (path, key) for every mapping key, recursing through containers."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k
            if isinstance(v, (dict, list, tuple)):
                yield from _walk(v, "%s[%r]" % (path, k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            if isinstance(v, (dict, list, tuple)):
                yield from _walk(v, "%s[%d]" % (path, i))


def model_input_view(batch: dict, include_non_input: bool = False) -> dict:
    """The part of a batch that counts as model input (everything except the explicit container)."""
    if include_non_input:
        return dict(batch)
    return {k: v for k, v in batch.items() if k != NON_INPUT_CONTAINER}


def check_model_input(payload: dict, mode: str = "decision_time", contract=None,
                      path: str = "<batch>") -> None:
    """Whitelist + blacklist check of the model-input object. Raises ForbiddenFieldError."""
    allow = allowlist(mode, contract)
    forb = forbidden_keys(mode, contract)
    hits, unknown = [], []
    for p, k in _walk(model_input_view(payload), path):
        if k in forb:
            hits.append((p, k))
        elif k not in allow:
            unknown.append((p, k))
    if hits:
        p, k = hits[0]
        raise ForbiddenFieldError(
            "forbidden field %r at %s on the %s model-input path: %s. Offending keys: %s"
            % (k, p, mode, forbidden_reason(k, mode, contract), sorted({h[1] for h in hits})))
    if unknown:
        p, k = unknown[0]
        raise ModelInputAllowlistError(
            "field %r at %s is not in the %s allowlist (configs/t2_3/physical_belief_contract.yaml). "
            "Add it to the contract before it may reach a model. Unknown keys: %s"
            % (k, p, mode, sorted({u[1] for u in unknown})))


def _carries(row: dict, k: str) -> bool:
    """A key whose value is null / empty carries nothing (the t2_1 recorder leaves success=None)."""
    return k in row and row[k] not in (None, {}, [], ())


def check_transition_row(row: dict, contract=None, where: str = "transition") -> None:
    """Reject a stored row that carries something a model must not see."""
    allow = read_allowlist(contract)
    forb = forbidden_keys("decision_time", contract)
    bad_forbidden = sorted(k for k in row if k in forb and _carries(row, k))
    unknown = sorted(k for k in row if k not in allow and _carries(row, k))
    if bad_forbidden:
        raise ForbiddenFieldError(
            "transition row %s carries privileged/forbidden field(s) %s; a model-input read may only "
            "use %s (this usually means include_privileged=True was passed to get_history)"
            % (where, bad_forbidden, sorted(_HARD_READ)))
    if unknown:
        raise ModelInputAllowlistError(
            "transition row %s carries field(s) %s that are not on the model-input read allowlist %s"
            % (where, unknown, sorted(_HARD_READ)))


def assert_row_is_completed(row_episode_index: int, row_timestep: int, decision_episode_index: int,
                            decision_timestep: int, where: str = "history row") -> None:
    """The causal cut, checked on the transition index."""
    if row_episode_index < decision_episode_index:
        return
    if row_episode_index == decision_episode_index and row_timestep < decision_timestep:
        return
    raise ForbiddenFieldError(
        "%s (episode %d, timestep %d) is not strictly before the decision (episode %d, timestep %d): "
        "the T2.2.1 causal cut is violated" % (where, row_episode_index, row_timestep,
                                               decision_episode_index, decision_timestep))


def assert_action_not_in_decision_time(batch: dict) -> None:
    """A decision-time batch must not carry the current executed action anywhere."""
    view = model_input_view(batch)
    for key in ("action_applied_t", "action_policy_t", "action_ema_t_plus_1"):
        if key in view:
            raise ForbiddenFieldError("decision-time batch carries %r: %s"
                                      % (key, forbidden_reason(key, "decision_time")))
    # the T2.2 history matrix legitimately contains completed action columns; nothing ELSE may be a
    # (N, 6) float array, which is the shape of a per-decision action
    for k, v in view.items():
        if (isinstance(v, np.ndarray) and v.dtype.kind == "f" and v.ndim == 2 and v.shape[-1] == 6
                and k not in ("features", "vision_features")):
            raise ForbiddenFieldError(
                "decision-time batch carries a 6-D action-like array under key %r; the current executed "
                "action may only appear in a dynamics batch" % k)
