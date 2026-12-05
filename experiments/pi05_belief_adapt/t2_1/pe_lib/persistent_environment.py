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

import numpy as np

from .gap_randomizer import ClearanceSpec, measure_clearance, spec_from_seed, verify_gap

# Domain-separation tags. Each random stream is keyed by (its own seed, ITS OWN tag) only.
# A stream therefore never depends on any other seed: that is what makes the three sources independent
# (T2.1.1 requirement D), and it is why changing environment_seed cannot move the robot reset stream.
_TAG_ENV = 0x5EED1E
_TAG_ROBOT = 0x5EED2E
_TAG_EPISODE = 0x5EED3E


class EnvironmentError_(RuntimeError):
    pass


def streams(environment_seed: int, robot_reset_seed: int, episode_seed: int) -> dict:
    """The three independent SeedSequence sub-streams of one episode.

    environment : physical environment (clearance etc.). Keyed by environment_seed + its own tag.
    robot_reset : the robot's initial state. Keyed by robot_reset_seed + its own tag.
    episode     : every other allowed per-episode randomness (dither, camera noise). Keyed by
                  episode_seed + its own tag.

    No stream is derived from another stream, and none of them mixes two seeds.
    """
    return {"environment": np.random.SeedSequence([int(environment_seed), _TAG_ENV]),
            "robot_reset": np.random.SeedSequence([int(robot_reset_seed), _TAG_ROBOT]),
            "episode": np.random.SeedSequence([int(episode_seed), _TAG_EPISODE])}


def generators(environment_seed: int, robot_reset_seed: int, episode_seed: int):
    s = streams(environment_seed, robot_reset_seed, episode_seed)
    return {k: np.random.default_rng(v) for k, v in s.items()}


def episode_random_factors(environment_seed: int, robot_reset_seed: int, episode_seed: int) -> dict:
    """Everything an episode is allowed to randomise BESIDES the environment and the robot reset.

    Drawn from the episode stream ONLY, so these values change when episode_seed changes and are
    unchanged when robot_reset_seed or environment_seed changes.
    """
    g = generators(environment_seed, robot_reset_seed, episode_seed)
    r = g["episode"]
    return {"action_dither_sigma": round(float(r.uniform(0.0, 0.01)), 9),
            "camera_noise_sigma": round(float(r.uniform(0.0, 0.02)), 9),
            "target_yaw_dither_rad": round(float(r.normal(0.0, 0.002)), 9),
            "stream": "episode"}


def episode_seed_from_index(episode_index: int) -> int:
    """Fallback episode seed that depends on NOTHING but the episode index.

    It is independent of environment_seed and robot_reset_seed, so the three streams stay disjoint even
    when the caller does not supply an explicit episode_seed.
    """
    import hashlib as _h
    return int(_h.sha256(("episode_index|%d" % int(episode_index)).encode()).hexdigest()[:12], 16)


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
        """Start an episode.

        T2.1.1: episode_seed is NO LONGER derived from robot_reset_seed.  If the caller does not supply
        one it falls back to a value that depends only on the episode index, so the three random streams
        stay disjoint in every case.
        """
        before = self.params_hash()
        self.episodes_started += 1
        episode_id = "%s_ep%03d" % (self.environment_id, self.episodes_started)
        ep_seed = (episode_seed_from_index(self.episodes_started) if episode_seed is None
                   else int(episode_seed))
        s = streams(self.environment_seed, int(robot_reset_seed), ep_seed)
        rec = {"environment_id": self.environment_id, "episode_id": episode_id,
               "episode_index": self.episodes_started,
               "environment_seed": self.environment_seed, "robot_reset_seed": int(robot_reset_seed),
               "episode_seed": ep_seed,
               "seed_streams": {k: {"entropy": [int(x) for x in v.entropy],
                                    "spawn_key": [int(x) for x in v.spawn_key],
                                    "pool_size": int(len(v.pool))} for k, v in s.items()},
               "initial_robot_state": self.initial_robot_state(int(robot_reset_seed)),
               "episode_random_factors": episode_random_factors(self.environment_seed,
                                                               int(robot_reset_seed), ep_seed),
               "clearance_m": self.clearance.target_clearance_m,
               "physical_params_hash_before_reset": before}
        if self.params_hash() != before:
            raise EnvironmentError_("physical parameters changed during robot reset")
        return rec

    def initial_robot_state(self, robot_reset_seed: int) -> dict:
        """Robot initial state: a function of robot_reset_seed ONLY.

        It is drawn from the robot_reset stream, which is keyed by (robot_reset_seed, robot tag) and by
        nothing else - in particular not by environment_seed, so moving to another environment leaves
        the robot-reset mechanism untouched (T2.1.1 requirement D).
        """
        ss = streams(0, int(robot_reset_seed), 0)["robot_reset"]
        r = np.random.default_rng(ss)
        s = self.robot_pose_ranges
        joints = r.normal(0.0, s["joint_pos_sigma"], 7)
        target = r.normal(0.0, s["target_xy_sigma_m"], 2)
        return {"joint_pos_offset_rad": [round(float(x), 9) for x in joints],
                "target_xy_offset_m": [round(float(x), 12) for x in target],
                "source": "robot_reset stream = SeedSequence([robot_reset_seed, TAG_ROBOT]), no other seed"}

    # back-compatible alias (T2.1 called it _initial_state)
    def _initial_state(self, robot_reset_seed: int) -> dict:
        return self.initial_robot_state(robot_reset_seed)

    def factory(self) -> dict:
        return {"environment_id": self.environment_id, "environment_seed": self.environment_seed,
                "clearance": asdict(self.clearance), "physical_params": self.physical_params(),
                "gap_verification": self.gap_verification}
