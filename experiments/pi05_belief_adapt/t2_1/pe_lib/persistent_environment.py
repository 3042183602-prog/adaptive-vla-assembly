"""T2.1 / Task 2 - PersistentEnvironment and its lifecycle.

The contract, in one paragraph:

    environment_id  ->  ONE fixed physical environment, created once from environment_seed
    episode_id      ->  one robot attempt inside it, reset with robot_reset_seed

The three random sources are SEPARATE and each has exactly one job:
    environment_seed  : chooses the clearance (physical identity).  Read once, at creation.
    robot_reset_seed  : chooses the robot's initial state.  Fresh for every episode.
    episode_seed      : everything else that is allowed to vary (dither, camera noise).  Fresh per episode.

A plain episode reset may NEVER re-randomise a physical parameter; reset_robot() only touches robot
state, and the environment's clearance is frozen at construction and asserted before and after.
Swap to another environment is an explicit switch_environment(), which changes the history namespace.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

from .gap_randomizer import ClearanceSpec, measure_clearance, spec_from_seed, verify_gap


class EnvironmentError_(RuntimeError):
    pass


def _derive(seed: int, tag: str) -> int:
    return int(hashlib.sha256(("%s|%d" % (tag, int(seed))).encode()).hexdigest()[:12], 16)


@dataclass
class PersistentEnvironment:
    environment_id: str
    environment_seed: int
    clearance: ClearanceSpec
    robot_pose_ranges: dict = field(default_factory=lambda: {
        "joint_pos_sigma": 0.02, "target_xy_sigma_m": 0.0005})
    episodes_started: int = 0
    _frozen: bool = True

    @classmethod
    def create(cls, environment_id: str, environment_seed: int, backend=None) -> "PersistentEnvironment":
        spec = spec_from_seed(environment_seed)
        env = cls(environment_id=environment_id, environment_seed=int(environment_seed),
                  clearance=spec)
        env.measured = measure_clearance(spec, backend)
        env.gap_verification = verify_gap(spec, env.measured)
        return env

    # ---------------------------------------------------------------- physical parameters (frozen)
    def physical_params(self) -> dict:
        return {"clearance_m": self.clearance.target_clearance_m,
                "clearance_level": self.clearance.level,
                "hole_diameter_effective_m": self.clearance.hole_diameter_effective_m,
                "peg_diameter_m": self.clearance.peg_diameter_m,
                "inner_radius_delta_m": self.clearance.inner_radius_delta_m,
                "visual_scale": self.clearance.visual_scale,
                "apply_to": self.clearance.apply_to,
                "spec_hash": self.clearance.spec_hash(),
                "measured_clearance_m": self.measured.get("measured_clearance_m"),
                "measurement_status": self.measured.get("status"),
                "collision_mesh_hash": self.measured.get("collision_mesh_hash"),
                "visual_mesh_hash": self.measured.get("visual_mesh_hash"),
                "environment_seed": self.environment_seed,
                "deployable": False}

    def params_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.physical_params(), sort_keys=True).encode()).hexdigest()

    # ---------------------------------------------------------------- episodes
    def next_episode(self, robot_reset_seed: int, episode_seed: int | None = None) -> dict:
        """Start an episode. Only robot-side randomness is drawn here."""
        before = self.params_hash()
        self.episodes_started += 1
        episode_id = "%s_ep%03d" % (self.environment_id, self.episodes_started)
        ep_seed = _derive(robot_reset_seed, "episode") if episode_seed is None else int(episode_seed)
        rec = {"environment_id": self.environment_id, "episode_id": episode_id,
               "episode_index": self.episodes_started,
               "environment_seed": self.environment_seed, "robot_reset_seed": int(robot_reset_seed),
               "episode_seed": ep_seed,
               "initial_robot_state": self._initial_state(int(robot_reset_seed)),
               "clearance_m": self.clearance.target_clearance_m,
               "physical_params_hash_before_reset": before}
        if self.params_hash() != before:
            raise EnvironmentError_("physical parameters changed during robot reset")
        return rec

    def _initial_state(self, robot_reset_seed: int) -> dict:
        """Deterministic function of robot_reset_seed ONLY (a stand-in with the right independence
        structure while the simulator is unavailable: 7 joint offsets + a lateral placement offset)."""
        h = hashlib.sha256(("robot|%d" % robot_reset_seed).encode()).digest()
        u = [(h[i] / 255.0) * 2.0 - 1.0 for i in range(8)]
        s = self.robot_pose_ranges
        return {"joint_pos_offset_rad": [round(u[i] * s["joint_pos_sigma"], 6) for i in range(7)],
                "target_xy_offset_m": [round(u[7] * s["target_xy_sigma_m"], 9), 0.0],
                "source": "derived from robot_reset_seed only"}

    def factory(self) -> dict:
        return {"environment_id": self.environment_id, "environment_seed": self.environment_seed,
                "clearance": asdict(self.clearance), "physical_params": self.physical_params(),
                "gap_verification": self.gap_verification}
