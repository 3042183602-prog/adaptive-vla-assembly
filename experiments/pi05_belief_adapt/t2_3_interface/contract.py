"""T2.3 - loader and validator for configs/t2_3/physical_belief_contract.yaml.

The contract is the single written source of truth. This module does not re-state it: it loads it,
checks that the parts the code depends on exist and are consistent, and exposes them. If the file is
missing or malformed the loader RAISES - there is no built-in fallback contract, because a silent
default would be a second, invisible contract.

Nothing here trains anything.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

CONTRACT_VERSION = "t2_3/physical_belief/v1"
MILESTONE = "T2.3"
MODEL_VERSION = "t2_3_interface/v1"

# the four statuses the belief output may carry; a nominal config value is NOT one of them
MEASUREMENT_STATUSES = ("MEASURED", "PREDICTED", "BLOCKED", "UNAVAILABLE")
# t2_1 statuses -> t2_3 measurement status. NOMINAL_ONLY is deliberately mapped to UNAVAILABLE:
# a nominal config number is not a measurement (t2_1 contract, gap_randomizer docstring).
T2_1_STATUS_MAP = {"MEASURED": "MEASURED", "BLOCKED": "BLOCKED", "NOMINAL_ONLY": "UNAVAILABLE",
                   "UNAVAILABLE": "UNAVAILABLE", None: "UNAVAILABLE"}

# inherited measured alignment (M3.11.0 / ADAPT-0 / T2.1.1); used only to CHECK, never to overwrite
STEP_DT_S = 1.0 / 15.0
CONTROL_RATE_HZ = 15
DEFAULT_MAX_LEN = 64


class ContractError(RuntimeError):
    pass


def repo_root() -> Path:
    """Repository root, derived from this file: <root>/experiments/pi05_belief_adapt/t2_3_interface/."""
    return Path(__file__).resolve().parents[3]


def contract_path(override: str | os.PathLike | None = None) -> Path:
    if override is not None:
        return Path(override)
    env = os.environ.get("T2_3_CONTRACT")
    if env:
        return Path(env)
    return repo_root() / "configs" / "t2_3" / "physical_belief_contract.yaml"


def validate_contract(c: dict) -> list:
    """Structural checks the code relies on. Returns a list of problems (empty = valid)."""
    bad = []
    if not isinstance(c, dict):
        return ["contract is not a mapping"]
    for k in ("meta", "input_contract", "belief_output_contract", "dataset_contract",
              "split_contract", "time_alignment"):
        if k not in c:
            bad.append("missing top-level section %r" % k)
    if bad:
        return bad
    if c["meta"].get("version") != CONTRACT_VERSION:
        bad.append("meta.version is %r, code expects %r" % (c["meta"].get("version"),
                                                            CONTRACT_VERSION))
    ic = c["input_contract"]
    for side in ("decision_time_belief_input", "dynamics_prediction_input"):
        if side not in ic:
            bad.append("input_contract is missing %r" % side)
            continue
        s = ic[side]
        for k in ("model_input_allowlist", "forbidden_key_names"):
            if not isinstance(s.get(k), list) or not s[k]:
                bad.append("%s.%s must be a non-empty list" % (side, k))
        allow, forb = set(s.get("model_input_allowlist") or []), set(s.get("forbidden_key_names") or [])
        overlap = allow & forb
        if overlap:
            bad.append("%s: keys both allowed and forbidden: %s" % (side, sorted(overlap)))
    # every named forbidden key must carry a written reason
    for side in ("decision_time_belief_input", "dynamics_prediction_input"):
        s = ic.get(side) or {}
        named = {f.get("key") for f in s.get("forbidden") or [] if isinstance(f, dict)}
        missing = set(s.get("forbidden_key_names") or []) - named
        if missing:
            bad.append("%s: forbidden keys without a written reason: %s" % (side, sorted(missing)))
    # class 2 must contain class 1
    d1 = set(ic["decision_time_belief_input"]["model_input_allowlist"])
    d2 = set(ic["dynamics_prediction_input"]["model_input_allowlist"])
    if not d1 <= d2:
        bad.append("dynamics allowlist does not contain the decision-time allowlist: missing %s"
                   % sorted(d1 - d2))
    if "action_applied_t" not in d2 or "action_applied_t" in d1:
        bad.append("action_applied_t must be allowed for dynamics and forbidden for decision time")
    bo = c["belief_output_contract"]
    allowed = bo.get("measurement_status", {}).get("allowed")
    if sorted(allowed or []) != sorted(MEASUREMENT_STATUSES):
        bad.append("belief_output_contract.measurement_status.allowed must be %s, got %s"
                   % (list(MEASUREMENT_STATUSES), allowed))
    req = set(bo.get("required_fields") or [])
    for f in ("radial_clearance_um.mean", "radial_clearance_um.std",
              "radial_clearance_um.confidence", "contact_state", "measurement_status",
              "history_length", "timestamp", "model_version"):
        if f not in req:
            bad.append("belief_output_contract.required_fields is missing %r" % f)
    return bad


def load_contract(path: str | os.PathLike | None = None) -> dict:
    p = contract_path(path)
    if not p.exists():
        raise ContractError("physical belief contract not found at %s" % p)
    try:
        c = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ContractError("cannot parse %s: %s" % (p, e)) from e
    problems = validate_contract(c)
    if problems:
        raise ContractError("contract %s is invalid: %s" % (p, "; ".join(problems)))
    c["_path"] = str(p)
    return c


class PhysicalBeliefContract:
    """Convenience wrapper with the pieces the adapter and the checker need."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.raw = load_contract(path)
        self.version = self.raw["meta"]["version"]
        self.path = self.raw["_path"]

    # ------------------------------------------------------------------ input classes
    @property
    def decision_time(self) -> dict:
        return self.raw["input_contract"]["decision_time_belief_input"]

    @property
    def dynamics(self) -> dict:
        return self.raw["input_contract"]["dynamics_prediction_input"]

    def allowlist(self, mode: str) -> set:
        return set(self._side(mode)["model_input_allowlist"])

    def forbidden(self, mode: str) -> set:
        return set(self._side(mode)["forbidden_key_names"])

    def forbidden_reasons(self, mode: str) -> dict:
        return {f["key"]: f["reason"] for f in self._side(mode).get("forbidden") or []}

    def read_allowlist(self) -> set:
        return set(self.decision_time["history_row_read_allowlist"])

    def _side(self, mode: str) -> dict:
        if mode in ("decision_time", "decision_time_belief_input", "1"):
            return self.decision_time
        if mode in ("dynamics", "dynamics_prediction_input", "2"):
            return self.dynamics
        raise ContractError("unknown input mode %r (use 'decision_time' or 'dynamics')" % mode)

    # ------------------------------------------------------------------ belief output
    @property
    def belief(self) -> dict:
        return self.raw["belief_output_contract"]

    @property
    def required_output_fields(self) -> list:
        return list(self.belief["required_fields"])

    @property
    def measurement_statuses(self) -> tuple:
        return tuple(self.belief["measurement_status"]["allowed"])

    # ------------------------------------------------------------------ dataset / split
    @property
    def dataset(self) -> dict:
        return self.raw["dataset_contract"]

    @property
    def split(self) -> dict:
        return self.raw["split_contract"]

    @property
    def hardness(self) -> dict:
        return {"honesty": self.raw.get("honesty", {}), "integrity_checks":
                self.raw.get("integrity_checks", [])}


def measure_status_from_t2_1(status: str | None) -> str:
    """Map the t2_1 clearance status onto the four t2_3 measurement statuses."""
    if status not in T2_1_STATUS_MAP:
        raise ContractError("unknown t2_1 clearance status %r" % (status,))
    return T2_1_STATUS_MAP[status]
