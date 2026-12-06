"""T2.3 - integrity checker: does this store satisfy the physical belief contract?

The checker is deliberately read-only and refuses to "fix" anything. It reports VIOLATIONS (a breach of
the contract) separately from WARNINGS (an honesty note, e.g. "a clearance value exists but was never
measured"), because those two are not the same problem.

Checks (configs/t2_3/physical_belief_contract.yaml, integrity_checks):
  schema / environment id agree, episode files exist with a matching SHA256,
  no cross-environment row, timesteps 0..T-1 strictly increasing, timestamp_s == t * step_dt,
  dimension checks, proprio[24:30][t] == action_ema[t],
  action_applied[t] == action_ema[t+1] == proprio[24:30][t+1],
  transition_valid False exactly where there is no next observation,
  default reads strip physical_params / privileged,
  physical_params.deployable is false, a clearance that is not MEASURED is flagged and never promoted,
  contact_mode is null with an explicit UNAVAILABLE status.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import _paths  # noqa: F401

from .contract import PhysicalBeliefContract, STEP_DT_S, measure_status_from_t2_1

PROPRIO_DIM = 30
ACTION_DIM = 6
ALIGN_TOL = 1e-6


class IntegrityError(RuntimeError):
    pass


def check_store(store_or_root, contract: PhysicalBeliefContract | None = None,
                max_environments: int | None = None, max_transitions_per_environment: int | None = None
                ) -> dict:
    c = contract or PhysicalBeliefContract()
    store = store_or_root
    if not hasattr(store, "environments"):
        from pe_lib.persistent_history_store import PersistentHistoryStore
        store = PersistentHistoryStore(Path(store_or_root))
    envs = store.environments()
    if max_environments:
        envs = envs[:int(max_environments)]
    out = {
        "store_root": str(store.root),
        "contract_version": c.version,
        "n_environments": len(envs),
        "n_episodes": 0,
        "n_transitions": 0,
        "violations": [],
        "warnings": [],
        "environments": [],
        "checks": {},
    }
    for env in envs:
        rec = check_environment(store, env, c,
                                max_transitions_per_environment=max_transitions_per_environment)
        out["environments"].append(rec)
        out["n_episodes"] += rec["n_episodes"]
        out["n_transitions"] += rec["n_transitions"]
        out["violations"].extend(rec["violations"])
        out["warnings"].extend(rec["warnings"])
    for code in _codes():
        n = sum(1 for v in out["violations"] if v["code"] == code)
        out["checks"][code] = {"n_violations": n, "pass": n == 0}
    out["ok"] = not out["violations"] and out["n_environments"] > 0
    out["checks"]["has_environments"] = {"n_environments": out["n_environments"],
                                         "pass": out["n_environments"] > 0}
    return out


def _codes() -> list:
    return ["MANIFEST_MISSING", "MANIFEST_SCHEMA", "ENV_ID_MISMATCH", "EPISODE_FILE_MISSING",
            "SHA_MISMATCH", "CROSS_ENVIRONMENT_ROW", "TIMESTEP_ORDER", "TIMESTAMP_MISMATCH",
            "PROPRIO_DIM", "ACTION_DIM", "EMA_PROPRIO_MISMATCH", "ACTION_ALIGNMENT",
            "TRANSITION_VALID", "PRIVILEGED_IN_DEFAULT_READ", "DEPLOYABLE_FLAG",
            "CLEARANCE_STATUS", "CONTACT_MODE", "EPISODES_REGISTERED"]


def _v(out, code, detail, environment_id=None, episode_id=None, timestep=None):
    out["violations"].append({"code": code, "environment_id": environment_id,
                              "episode_id": episode_id, "timestep": timestep, "detail": detail})


def _w(out, code, detail, environment_id=None, episode_id=None):
    out["warnings"].append({"code": code, "environment_id": environment_id,
                            "episode_id": episode_id, "detail": detail})


def check_environment(store, environment_id: str, contract: PhysicalBeliefContract | None = None,
                      max_transitions_per_environment: int | None = None) -> dict:
    c = contract or PhysicalBeliefContract()
    out = {"environment_id": environment_id, "n_episodes": 0, "n_transitions": 0,
           "violations": [], "warnings": [], "clearance": None}
    man_path = Path(store.root) / environment_id / "manifest.json"
    if not man_path.exists():
        _v(out, "MANIFEST_MISSING", {"path": str(man_path)}, environment_id)
        return out
    meta = json.loads(man_path.read_text(encoding="utf-8"))
    if meta.get("environment_id") != environment_id:
        _v(out, "ENV_ID_MISMATCH", {"manifest": meta.get("environment_id"),
                                    "directory": environment_id}, environment_id)
    if meta.get("schema") is None:
        _v(out, "MANIFEST_SCHEMA", {"manifest_keys": sorted(meta)}, environment_id)

    # ---- privileged side: the environment record
    pp = meta.get("physical_params") or {}
    status = pp.get("measurement_status")
    mapped = None
    try:
        mapped = measure_status_from_t2_1(status)
    except Exception as e:                                          # noqa: BLE001
        _v(out, "CLEARANCE_STATUS", {"reason": "unknown clearance status %r: %s" % (status, e)},
           environment_id)
    clearance_m = pp.get("clearance_m")
    out["clearance"] = {"clearance_m": clearance_m, "t2_1_status": status,
                        "measurement_status": mapped,
                        "is_a_measurement": mapped == "MEASURED"}
    if pp.get("deployable") is not False:
        _v(out, "DEPLOYABLE_FLAG", {"physical_params.deployable": pp.get("deployable"),
                                    "rule": "physical_params is supervision-only (deployable=false)"},
           environment_id)
    if clearance_m is not None and mapped != "MEASURED":
        _w(out, "CLEARANCE_PRESENT_BUT_NOT_MEASURED",
           {"clearance_m": clearance_m, "t2_1_status": status,
            "rule": "a clearance that is not MEASURED must never be promoted to a measurement"},
           environment_id)
    if clearance_m is None and mapped is None:
        _w(out, "CLEARANCE_ABSENT",
           {"note": "no clearance recorded for this environment; a belief label is unavailable"},
           environment_id)
    if meta.get("contact_mode") is not None:
        _v(out, "CONTACT_MODE", {"contact_mode": meta.get("contact_mode"),
                                 "rule": "contact_mode must be null - no force/torque channel exists"},
           environment_id)
    elif not meta.get("contact_mode_status"):
        _v(out, "CONTACT_MODE", {"contact_mode_status": None,
                                 "rule": "a null contact_mode needs an explicit UNAVAILABLE status"},
           environment_id)

    # ---- history: default read must strip the privileged fields
    h = store.get_history(environment_id)                       # include_privileged defaults to False
    for ep in h["episodes"]:
        out["n_episodes"] += 1
        for r in ep["transitions"]:
            for k in ("physical_params", "privileged"):
                if r.get(k):
                    _v(out, "PRIVILEGED_IN_DEFAULT_READ", {"field": k},
                       environment_id, ep["episode_id"], r.get("timestep"))
            if r.get("environment_id") != environment_id:
                _v(out, "CROSS_ENVIRONMENT_ROW", {"row_environment_id": r.get("environment_id")},
                   environment_id, ep["episode_id"], r.get("timestep"))
        rows = sorted(ep["transitions"], key=lambda r: r["timestep"])
        if max_transitions_per_environment:
            rows = rows[:int(max_transitions_per_environment)]
        out["n_transitions"] += len(rows)
        if not rows:
            _v(out, "EPISODES_REGISTERED", {"reason": "episode has no transitions"},
               environment_id, ep["episode_id"])
            continue
        steps = [int(r["timestep"]) for r in rows]
        if steps != list(range(len(steps))):
            _v(out, "TIMESTEP_ORDER", {"first_20": steps[:20], "n": len(steps)},
               environment_id, ep["episode_id"])
        for i, r in enumerate(rows):
            t = int(r["timestep"])
            prop = r.get("proprio")
            aema = r.get("action_ema")
            aap = r.get("action_applied")
            nxt = r.get("next_observation")
            if not prop or len(prop) != PROPRIO_DIM:
                _v(out, "PROPRIO_DIM", {"len": None if prop is None else len(prop)},
                   environment_id, ep["episode_id"], t)
                continue
            for name, arr in (("action_policy", r.get("action_policy")), ("action_ema", aema)):
                if not arr or len(arr) != ACTION_DIM:
                    _v(out, "ACTION_DIM", {"field": name, "len": None if arr is None else len(arr)},
                       environment_id, ep["episode_id"], t)
            ts = r.get("timestamp_s")
            if ts is None or abs(float(ts) - t * STEP_DT_S) > 1e-9:
                _v(out, "TIMESTAMP_MISMATCH", {"timestamp_s": ts, "expected": t * STEP_DT_S},
                   environment_id, ep["episode_id"], t)
            if aema:
                d = float(np.abs(np.asarray(prop[24:30], dtype=np.float64) -
                                 np.asarray(aema, dtype=np.float64)).max())
                if d > ALIGN_TOL:
                    _v(out, "EMA_PROPRIO_MISMATCH", {"max_abs_diff": d},
                       environment_id, ep["episode_id"], t)
            has_next = isinstance(nxt, dict) and nxt.get("proprio") is not None
            if has_next:
                npro = np.asarray(nxt["proprio"], dtype=np.float64)
                if aap is not None:
                    d = float(np.abs(np.asarray(aap, dtype=np.float64) - npro[24:30]).max())
                    if d > ALIGN_TOL:
                        _v(out, "ACTION_ALIGNMENT", {"max_abs_diff": d,
                                                     "rule": "action_applied[t] == proprio[24:30][t+1]"},
                           environment_id, ep["episode_id"], t)
                elif aap is None:
                    _v(out, "ACTION_ALIGNMENT", {"reason": "transition_valid row without action_applied"},
                       environment_id, ep["episode_id"], t)
            else:
                if aap is not None:
                    # harmless placeholder on a terminal row (some legacy fixtures store one), but it
                    # must never be used: the adapter refuses it because there is no next observation
                    _w(out, "ACTION_ON_TERMINAL_ROW",
                       {"reason": "a terminal row carries action_applied although nothing was executed; "
                                  "the adapter treats this row as action_valid=False"},
                       environment_id, ep["episode_id"])
            if bool(r.get("transition_valid")) != bool(has_next):
                _v(out, "TRANSITION_VALID",
                   {"transition_valid": r.get("transition_valid"), "has_next_observation": has_next},
                   environment_id, ep["episode_id"], t)

    # ---- SHA256 of the episode files
    ver = store.verify(environment_id)
    for name in ver.get("mismatched", []):
        _v(out, "SHA_MISMATCH", {"file": name}, environment_id)
    for f in meta.get("episode_files") or []:
        if not (Path(store.root) / environment_id / "episodes" / f["name"]).exists():
            _v(out, "EPISODE_FILE_MISSING", {"file": f["name"]}, environment_id)
    out["ok"] = not out["violations"]
    return out


def check_store_label_status(store, contract: PhysicalBeliefContract | None = None) -> dict:
    """Report whether any environment carries a USABLE belief label (a measured clearance)."""
    c = contract or PhysicalBeliefContract()
    rows = []
    for env in store.environments():
        pp = (store.load_environment_state(env) or {}).get("physical_params") or {}
        mapped = measure_status_from_t2_1(pp.get("measurement_status"))
        rows.append({"environment_id": env, "clearance_m": pp.get("clearance_m"),
                     "t2_1_status": pp.get("measurement_status"), "measurement_status": mapped,
                     "usable_belief_label": bool(pp.get("clearance_m") is not None and mapped == "MEASURED")})
    return {"n_environments": len(rows), "n_usable_belief_labels": sum(
        1 for r in rows if r["usable_belief_label"]), "environments": rows,
        "note": "a belief label requires a MEASURED clearance; a nominal config value is not one"}
