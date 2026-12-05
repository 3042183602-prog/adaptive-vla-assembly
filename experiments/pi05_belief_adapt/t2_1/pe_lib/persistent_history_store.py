"""T2.1 / Task 3 - PersistentHistoryStore.

One directory per environment_id; a robot reset NEVER touches it; readers can only see their own
environment.  On disk (JSONL per episode + a manifest with SHA256), not only in memory.

The record layout inherits the unified interaction contract of T2.0
(experiments/pi05_belief_adapt/unified/UNIFIED_INTERACTION_CONTRACT.json): the same three action arrays
keep their different meanings and their measured time alignment
    action_policy[t]   expert target, NOT to be confused with what was applied
    action_ema[t]      environment filter state, equals proprio[24:30][t]
    action_applied[t]  = action_ema[t+1], the action that produced transition t -> t+1
physical_params is supervision-only (deployable: false) and is never handed to a model input; the
store simply carries it next to the record, and get_history() has include_privileged=False by default.
contact_mode does not exist in this acquisition and is stored as null with an explicit status.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

SCHEMA = "t2_1/persistent_history/v1"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class HistoryIsolationError(RuntimeError):
    pass


class PersistentHistoryStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._envs: dict[str, dict] = {}

    # ---------------------------------------------------------------- environment lifecycle
    def _dir(self, environment_id: str) -> Path:
        if not environment_id or "/" in environment_id or ".." in environment_id:
            raise HistoryIsolationError("invalid environment_id %r" % environment_id)
        return self.root / environment_id

    def create_environment(self, environment_id: str, physical_params: dict, env_seed: int) -> dict:
        d = self._dir(environment_id)
        man = d / "manifest.json"
        if man.exists():
            return self.load_environment_state(environment_id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "episodes").mkdir(exist_ok=True)
        meta = {"schema": SCHEMA, "environment_id": environment_id, "environment_seed": int(env_seed),
                "created_unix": time.time(),
                "physical_params": {**physical_params, "deployable": False},
                "contact_mode": None,
                "contact_mode_status": "UNAVAILABLE - no force/torque channel in this acquisition",
                "episodes": []}
        man.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        self._envs[environment_id] = meta
        return meta

    def load_environment_state(self, environment_id: str) -> dict:
        man = self._dir(environment_id) / "manifest.json"
        if not man.exists():
            raise HistoryIsolationError("environment %r does not exist" % environment_id)
        meta = json.loads(man.read_text())
        self._envs[environment_id] = meta
        return meta

    def save_environment_state(self, environment_id: str) -> dict:
        meta = self._envs[environment_id]
        man = self._dir(environment_id) / "manifest.json"
        files = sorted((self._dir(environment_id) / "episodes").glob("*.jsonl"))
        meta["episode_files"] = [{"name": f.name, "sha256": _sha(f), "bytes": f.stat().st_size}
                                 for f in files]
        meta["integrity_sha256"] = hashlib.sha256(
            json.dumps(meta["episode_files"], sort_keys=True).encode()).hexdigest()
        man.write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return meta

    def clear_environment(self, environment_id: str) -> None:
        """Only clears THIS environment. It is the environment switch, not a robot reset."""
        d = self._dir(environment_id)
        if d.exists():
            for f in sorted(d.rglob("*"), reverse=True):
                f.unlink() if f.is_file() else f.rmdir()
            d.rmdir()
        self._envs.pop(environment_id, None)

    # ---------------------------------------------------------------- episodes and transitions
    def begin_episode(self, environment_id: str, episode_id: str, episode_index: int,
                      episode_meta: dict) -> Path:
        # always refresh from disk: the on-disk manifest is the single source of truth, so a restart or a
        # second reader can never act on a stale in-memory view
        self.load_environment_state(environment_id)
        p = self._dir(environment_id) / "episodes" / ("%04d_%s.jsonl" % (episode_index, episode_id))
        header = {"kind": "episode_header", "environment_id": environment_id, "episode_id": episode_id,
                  "episode_index": int(episode_index), "unix": time.time(), **episode_meta}
        p.write_text(json.dumps(header) + "\n", encoding="utf-8")
        meta = self._envs[environment_id]
        meta["episodes"] = [e for e in meta.get("episodes", []) if e["episode_id"] != episode_id]
        meta["episodes"].append({"episode_id": episode_id, "episode_index": int(episode_index),
                                 "file": p.name, "started_unix": header["unix"],
                                 "robot_reset_seed": episode_meta.get("robot_reset_seed"),
                                 "n_transitions": 0, "success": None})
        self._envs[environment_id] = meta
        # the episode registration must be durable immediately: the manifest is the truth
        self.save_environment_state(environment_id)
        return p

    def append_transition(self, environment_id: str, transition: dict) -> None:
        d = self._domain(environment_id, transition.get("episode_id"))
        meta = self._envs[environment_id]
        ep = next(e for e in meta["episodes"] if e["episode_id"] == transition["episode_id"])
        p = self._dir(environment_id) / "episodes" / ep["file"]
        rec = {"kind": "transition", "environment_id": environment_id, **transition}
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        ep["n_transitions"] += 1

    def end_episode(self, environment_id: str, episode_id: str, outcome: dict) -> None:
        meta = self._envs[environment_id]
        ep = next(e for e in meta["episodes"] if e["episode_id"] == episode_id)
        ep.update({"success": outcome.get("success"), "failure_stage": outcome.get("failure_stage"),
                   "ended_unix": time.time(), "episode_outcome": outcome})
        p = self._dir(environment_id) / "episodes" / ep["file"]
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": "episode_footer", "environment_id": environment_id,
                                "episode_id": episode_id, **outcome}) + "\n")
        self.save_environment_state(environment_id)

    def _domain(self, environment_id: str, episode_id: str):
        """Refuse to write a record whose episode is not registered for THAT environment."""
        if not any(e["episode_id"] == episode_id for e in self._envs[environment_id].get("episodes", [])):
            self.load_environment_state(environment_id)
        meta = self._envs[environment_id]
        if not any(e["episode_id"] == episode_id for e in meta["episodes"]):
            raise HistoryIsolationError(
                "episode %r is not registered in environment %r" % (episode_id, environment_id))
        return environment_id

    # ---------------------------------------------------------------- reads
    def get_history(self, environment_id: str, include_privileged: bool = False) -> dict:
        meta = self.load_environment_state(environment_id)
        eps = []
        for e in meta["episodes"]:
            p = self._dir(environment_id) / "episodes" / e["file"]
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            trans = [r for r in rows if r["kind"] == "transition"]
            for r in trans:
                if not include_privileged:
                    for k in ("physical_params", "privileged"):
                        r.pop(k, None)
            eps.append({"episode_id": e["episode_id"], "episode_index": e["episode_index"],
                        "robot_reset_seed": e["robot_reset_seed"], "n_transitions": len(trans),
                        "success": e.get("success"), "transitions": trans})
        return {"environment_id": environment_id, "environment_seed": meta["environment_seed"],
                "physical_params": meta["physical_params"] if include_privileged else {
                    "deployable": False, "note": "training-time supervision only"},
                "episodes": eps}

    def get_recent_history(self, environment_id: str, window: int) -> list:
        h = self.get_history(environment_id)
        flat = [t for ep in h["episodes"] for t in ep["transitions"]]
        return flat[-int(window):]

    def environments(self) -> list:
        return sorted(p.name for p in self.root.iterdir() if (p / "manifest.json").exists())

    def verify(self, environment_id: str) -> dict:
        meta = self.load_environment_state(environment_id)
        bad = []
        for f in meta.get("episode_files", []):
            p = self._dir(environment_id) / "episodes" / f["name"]
            if not p.exists() or _sha(p) != f["sha256"]:
                bad.append(f["name"])
        return {"environment_id": environment_id, "files": len(meta.get("episode_files", [])),
                "mismatched": bad, "ok": not bad,
                "integrity_sha256": meta.get("integrity_sha256")}
