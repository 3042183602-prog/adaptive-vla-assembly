"""T2.3 - ingestion of the REAL unified interaction dataset into a real PersistentHistoryStore.

The unified dataset (experiments/pi05_belief_adapt/unified/) is npz per episode following
UNIFIED_INTERACTION_CONTRACT.json. The belief interface needs a PersistentHistoryStore, so this module
materialises one WITHOUT inventing anything:

  * environment_id  : one environment per episode, because in this acquisition every episode really is a
                      different scene (120 episodes = 120 distinct scene_seed values). The environment
                      factorisation is therefore NOT a modelling choice - it is what the data is.
  * episode_id      : <environment_id>_ep001 (one attempt per environment)
  * arrays          : copied value for value from the npz; action_applied[t] = action_ema[t+1] is taken
                      from the file, never recomputed
  * interaction_outcome: derived from deployable arrays only (proprio + action_applied). The unified
                      contract's insertion_depth_mm / lateral_offset_mm / axis_error_tot_deg are
                      privileged-derived and are NOT used for it.
  * privileged data : stays where the unified contract puts it - the manifest's
                      physical_params (deployable=false) and the env-level record. It is never written
                      into a transition row, which also removes a whole class of leakage paths.

Clearance is NOT varied in this acquisition and was never measured, so the environment record carries
clearance_m = null with measurement_status UNAVAILABLE plus the frozen nominal config value 57 um,
explicitly marked as a configuration number and not a measurement.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import _paths  # noqa: F401

from .contract import CONTRACT_VERSION, STEP_DT_S
from pe_lib.persistent_history_store import PersistentHistoryStore

NOMINAL_CLEARANCE_UM = 57.0
NOMINAL_CLEARANCE_M = 5.7e-05


class IngestError(RuntimeError):
    pass


def load_manifest(unified_root: str | Path) -> dict:
    root = Path(unified_root)
    man = root / "manifest.json"
    if not man.exists():
        raise IngestError("unified manifest not found at %s" % man)
    m = json.loads(man.read_text(encoding="utf-8"))
    if "episodes" not in m or not m["episodes"]:
        raise IngestError("unified manifest at %s has no episodes" % man)
    return m


def _outcome(proprio_t: np.ndarray, proprio_next: np.ndarray, action_applied: np.ndarray) -> dict:
    """Deployable execution-fidelity signal: how much joint motion the applied action produced.

    Both inputs are deployable (proprio and action_applied). It is a coarse dimensionless ratio, not a
    contact measurement and not a physical label.
    """
    dq = np.asarray(proprio_next, dtype=np.float64)[0:7] - np.asarray(proprio_t, dtype=np.float64)[0:7]
    cmd = np.asarray(action_applied, dtype=np.float64)
    dq_norm = float(np.linalg.norm(dq))
    cmd_norm = float(np.linalg.norm(cmd))
    return {"achieved_over_commanded": dq_norm / (cmd_norm + 1e-9),
            "delta_joint_norm": dq_norm, "command_norm": cmd_norm,
            "source": "proprio + action_applied (deployable)"}


def ingest_unified(unified_root: str | Path, store_root: str | Path, environment_prefix: str = "m3110",
                   max_episodes: int | None = None, episode_ids=None,
                   timestep_limit: int | None = None) -> dict:
    """Materialise a PersistentHistoryStore from the real unified npz episodes. Returns a report.

    timestep_limit keeps only timesteps t < limit. It exists so a test can DELETE the future of a real
    episode and prove that a decision-time batch does not move - the strongest available causality check
    on real data. Rows of a truncated episode keep their real next_observation (it exists in the file).
    """
    root = Path(unified_root)
    m = load_manifest(root)
    store = PersistentHistoryStore(store_root)
    eps = m["episodes"]
    if episode_ids is not None:
        keep = set(episode_ids)
        eps = [e for e in eps if e["episode_id"] in keep]
    eps = eps[:int(max_episodes)] if max_episodes else eps

    report = {"unified_root": str(root), "store_root": str(store.root),
              "contract_version": CONTRACT_VERSION, "n_episodes_offered": len(eps),
              "n_ingested": 0, "n_transitions": 0, "episodes": [], "errors": [],
              "clearance": {"clearance_m": None, "measurement_status": "UNAVAILABLE",
                            "nominal_config_value_um": NOMINAL_CLEARANCE_UM,
                            "note": "clearance was not varied and was never measured in this acquisition;"
                                    " the nominal 57 um is a configuration value, not a measurement"},
              "environment_factoring": "one environment per episode (120 distinct scene_seed values)",
              "interaction_outcome_source": "proprio + action_applied (deployable only)"}
    for ep in eps:
        env_id = "%s_%s" % (environment_prefix, ep["episode_id"])
        ep_id = "%s_ep001" % env_id
        p = root / "episodes" / (ep["episode_id"] + ".npz")
        if not p.exists():
            report["errors"].append({"episode_id": ep["episode_id"], "error": "npz missing"})
            continue
        d = np.load(p, allow_pickle=False)
        prop = np.asarray(d["proprio"], dtype=np.float32)
        aa = np.asarray(d["action_applied"], dtype=np.float32)
        apol = np.asarray(d["action_policy"], dtype=np.float32)
        aema = np.asarray(d["action_ema"], dtype=np.float32)
        ts = np.asarray(d["timestamp_s"], dtype=np.float64)
        T = int(prop.shape[0])
        if aa.shape[0] != T - 1:
            report["errors"].append({"episode_id": ep["episode_id"],
                                     "error": "action_applied has %d rows for %d observations"
                                              % (aa.shape[0], T)})
            continue
        try:
            store.load_environment_state(env_id)
        except Exception:                                            # noqa: BLE001
            pp = dict(ep.get("physical_params") or {})
            store.create_environment(env_id, {
                "deployable": False,
                # the clearance of THIS acquisition was never varied and never measured
                "clearance_m": None,
                "measurement_status": "UNAVAILABLE",
                "nominal_clearance_m": NOMINAL_CLEARANCE_M,
                "nominal_clearance_um": NOMINAL_CLEARANCE_UM,
                "nominal_is_not_a_measurement": True,
                # the perturbation that WAS varied, kept as supervision-only provenance
                "perturbation": pp,
                "scene_seed": int(ep.get("scene_seed")) if ep.get("scene_seed") is not None else None,
                "source_episode_id": ep["episode_id"],
                "source": "M3.11.0 unified interaction dataset",
                "contact_mode": None,
                "contact_mode_status": "UNAVAILABLE - no force/torque channel in the record",
            }, ep.get("scene_seed") or 0)
        store.begin_episode(env_id, ep_id, 1, {
            "robot_reset_seed": None,
            "episode_seed": ep.get("lerobot_episode_index"),
            "scene_seed": ep.get("scene_seed"),
            "split": ep.get("split"),
            "source_episode_id": ep["episode_id"],
            "repo_id": ep.get("repo_id"),
            "lerobot_episode_index": ep.get("lerobot_episode_index"),
            "step_dt": ep.get("step_dt", STEP_DT_S),
            "ingested_by": "t2_3_interface.unified_ingest",
        })
        records = []
        T_keep = T if timestep_limit is None else min(T, int(timestep_limit))
        for t in range(T_keep):
            last = (t == T_keep - 1) and (T_keep == T)
            rec = {
                "episode_id": ep_id,
                "timestep": int(t),
                "timestamp_s": float(ts[t]),
                "wall_unix": None,
                "proprio": [float(x) for x in prop[t]],
                "action_policy": [float(x) for x in apol[t]],
                "action_ema": [float(x) for x in aema[t]],
                "action_applied": None if last else [float(x) for x in aa[t]],
                "next_observation": None if last else {"proprio": [float(x) for x in prop[t + 1]]},
                "interaction_outcome": None if last else _outcome(prop[t], prop[t + 1], aa[t]),
                "transition_valid": (not last),
                "contact_mode": None,
                "contact_mode_status": "UNAVAILABLE - no force/torque channel in the record",
            }
            store.append_transition(env_id, rec)
            records.append(rec)
        store.end_episode(env_id, ep_id, {"success": bool(ep.get("success")),
                                         "failure_stage": ep.get("failure_stage")})
        report["n_ingested"] += 1
        report["n_transitions"] += len(records)
        report["episodes"].append({"environment_id": env_id, "episode_id": ep_id,
                                   "n_transitions": len(records),
                                   "source_episode_id": ep["episode_id"],
                                   "success": ep.get("success"), "split": ep.get("split")})
    report["ok"] = not report["errors"] and report["n_ingested"] > 0
    return report


def verify_fidelity(store, unified_root: str | Path, environment_prefix: str = "m3110",
                    episode_ids=None, tol: float = 0.0) -> dict:
    """Compare what the store holds with the npz arrays. tol=0 means bit-exact float32 equality."""
    root = Path(unified_root)
    m = load_manifest(root)
    eps = [e for e in m["episodes"] if episode_ids is None or e["episode_id"] in set(episode_ids)]
    out = {"checked": 0, "max_abs_diff": {"proprio": 0.0, "action_policy": 0.0, "action_ema": 0.0,
                                         "action_applied": 0.0, "next_proprio": 0.0},
           "mismatched": []}
    for ep in eps:
        env_id = "%s_%s" % (environment_prefix, ep["episode_id"])
        try:
            h = store.get_history(env_id)
        except Exception:                                            # noqa: BLE001
            continue
        d = np.load(root / "episodes" / (ep["episode_id"] + ".npz"), allow_pickle=False)
        rows = sorted(h["episodes"][0]["transitions"], key=lambda r: r["timestep"])
        st_prop = np.asarray([r["proprio"] for r in rows], dtype=np.float32)
        st_apol = np.asarray([r["action_policy"] for r in rows], dtype=np.float32)
        st_aema = np.asarray([r["action_ema"] for r in rows], dtype=np.float32)
        st_aa = np.asarray([r["action_applied"] for r in rows[:-1]], dtype=np.float32)
        st_nxt = np.asarray([r["next_observation"]["proprio"] for r in rows[:-1]], dtype=np.float32)
        for key, a, b in (("proprio", d["proprio"], st_prop),
                          ("action_policy", d["action_policy"], st_apol),
                          ("action_ema", d["action_ema"], st_aema),
                          ("action_applied", d["action_applied"], st_aa),
                          ("next_proprio", d["next_proprio"], st_nxt)):
            if a.shape != b.shape:
                out["mismatched"].append({"episode_id": ep["episode_id"], "array": key,
                                          "reason": "shape %s vs %s" % (a.shape, b.shape)})
                continue
            diff = float(np.abs(np.asarray(a, dtype=np.float32) - b).max()) if a.size else 0.0
            out["max_abs_diff"][key] = max(out["max_abs_diff"][key], diff)
            if diff > tol:
                out["mismatched"].append({"episode_id": ep["episode_id"], "array": key,
                                          "max_abs_diff": diff})
        out["checked"] += 1
    out["tol"] = tol
    out["ok"] = not out["mismatched"] and out["checked"] > 0
    return out
