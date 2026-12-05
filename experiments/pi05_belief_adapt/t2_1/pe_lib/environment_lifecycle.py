"""T2.1 / Task 2+4 - lifecycle orchestration and the interaction recorder.

EnvironmentLifecycle ties the three pieces together and is the single place that knows the rule:
an environment is created once, a robot reset is cheap and history survives it, and the history
namespace follows the CURRENT environment only.

InteractionRecorder turns raw steps into transitions that obey the measured time alignment of
M3.11.0/ADAPT-0: action_applied[t] = action_ema[t+1].  The recorder never invents a value: if the next
observation is not available yet, the last row is emitted with next_observation = None and
interaction_outcome = None, and transition_valid = False.
"""
from __future__ import annotations

import time
from pathlib import Path

from .persistent_environment import PersistentEnvironment
from .persistent_history_store import PersistentHistoryStore


class EnvironmentLifecycle:
    def __init__(self, store_root: str | Path, backend=None):
        self.store = PersistentHistoryStore(store_root)
        self.backend = backend
        self.current: PersistentEnvironment | None = None

    def create(self, environment_id: str, environment_seed: int) -> PersistentEnvironment:
        env = PersistentEnvironment.create(environment_id, environment_seed, backend=self.backend)
        self.store.create_environment(environment_id, env.physical_params(), environment_seed)
        return env

    def switch_environment(self, environment_id: str) -> PersistentEnvironment:
        """Explicit switch: the history namespace changes with the environment."""
        meta = self.store.load_environment_state(environment_id)
        p = meta["physical_params"]
        from .gap_randomizer import spec_from_clearance
        spec = spec_from_clearance(p["clearance_m"], p["clearance_level"])
        env = PersistentEnvironment(environment_id=environment_id,
                                   environment_seed=meta["environment_seed"], clearance=spec)
        env.measured = {"status": p.get("measurement_status"), "measured_clearance_m": p.get("measured_clearance_m"),
                        "collision_mesh_hash": p.get("collision_mesh_hash"),
                        "visual_mesh_hash": p.get("visual_mesh_hash"), "reason": None}
        env.gap_verification = {"verified": p.get("measurement_status") == "MEASURED",
                                "status": p.get("measurement_status")}
        self.current = env
        return env

    def start_episode(self, robot_reset_seed: int, episode_seed: int | None = None) -> dict:
        if self.current is None:
            raise RuntimeError("no environment selected")
        ep = self.current.next_episode(robot_reset_seed, episode_seed)
        self.store.begin_episode(self.current.environment_id, ep["episode_id"], ep["episode_index"],
                                 {**{k: v for k, v in ep.items()
                                     if k not in ("episode_id", "episode_index")}})
        return ep

    def finish_episode(self, episode_id: str, outcome: dict) -> None:
        self.store.end_episode(self.current.environment_id, episode_id, outcome)


class InteractionRecorder:
    """Records one episode's transitions into the persistent store."""

    def __init__(self, store: PersistentHistoryStore, environment_id: str, episode_id: str,
                 physical_params: dict):
        self.store = store
        self.environment_id = environment_id
        self.episode_id = episode_id
        self.physical_params = physical_params
        self.buffer: list[dict] = []
        self.t0 = time.time()

    def add(self, timestep: int, timestamp_s: float, observation: dict, action_policy,
            action_ema, action_applied, next_observation, interaction_outcome, success=None,
            failure_stage=None, image_refs=None) -> dict:
        rec = {
            "episode_id": self.episode_id, "timestep": int(timestep),
            "timestamp_s": float(timestamp_s), "wall_unix": time.time(),
            "observation": observation, "proprio": observation.get("proprio"),
            "image_refs": image_refs or [],
            "action_policy": action_policy, "action_ema": action_ema,
            "action_applied": action_applied,
            "next_observation": next_observation,
            "interaction_outcome": interaction_outcome,
            "success": success, "failure_stage": failure_stage,
            "physical_params": self.physical_params,
            "transition_valid": next_observation is not None,
            "contact_mode": None,
            "contact_mode_status": "UNAVAILABLE - no force/torque channel in this acquisition",
        }
        self.store.append_transition(self.environment_id, rec)
        self.buffer.append(rec)
        return rec

    def transitions(self) -> list[dict]:
        return list(self.buffer)
