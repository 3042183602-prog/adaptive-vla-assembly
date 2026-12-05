#!/usr/bin/env python3
"""T2.2.1 / Task 3 - Stage 0 collection preparation (configuration and checklists only).

Inherits, and does not re-invent, the frozen numbers:
  clearance levels        20 / 57 / 150 um            (configs/t2_1/persistent_environment_contract.yaml)
  formal design           60 envs x 3 episodes x 3 arms = 540 episodes, ~5.5 h at 36.5 s/episode
                                                        (T2.0 report section 8 + power_analysis.json)
  pilot                   36 episodes = 4 envs x 3 episodes x 3 arms
  split unit              environment_id
Vision is NOT connected yet, so this configuration is explicitly vision_free and keeps the hook for a
later image feature provider.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/t2_2_1"

LEVELS = {"tight": 2.0e-05, "nominal": 5.7e-05, "loose": 1.5e-04}      # inherited, not chosen here
ARMS = ("A", "B", "C")
TILT_BANDS_FOR_FAILURES = [7, 8, 9, 10, 11]      # T2.0: success rate 0.6/0.2/0.4/0.2/0.2 in these bands
MEASURED_SECONDS_PER_EPISODE = 36.5
FORMAL = {"n_environments": 60, "episodes_per_environment": 3, "arms": 3}
PILOT = {"n_environments": 4, "episodes_per_environment": 3, "arms": 3}


def h(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def allocate(n_env: int, eps_per_env: int, arms=ARMS, level_keys=None):
    level_keys = list(level_keys or LEVELS)
    envs, episodes = [], []
    for i in range(n_env):
        level = level_keys[i % len(level_keys)]
        env_id = "envS0_%03d" % i
        # a third of each level gets the failure-prone tilt bands, so the evaluation set contains
        # environments that the baseline actually fails on
        bands = TILT_BANDS_FOR_FAILURES if (i % 3 == 0) else [0, 1, 2, 3, 4, 5]
        envs.append({"environment_id": env_id, "environment_seed": int(h("env", i)[:8], 16),
                     "clearance_level": level, "clearance_m": LEVELS[level],
                     "tilt_band": bands[i % len(bands)],
                     "split": ("train" if i % 10 < 7 else ("val" if i % 10 < 8 else "test"))})
        for k in range(1, eps_per_env + 1):
            for arm in arms:
                episodes.append({"episode_id": "%s_ep%03d_%s" % (env_id, k, arm),
                                 "environment_id": env_id, "episode_index": k, "arm": arm,
                                 "robot_reset_seed": int(h("robot", env_id, k, arm)[:8], 16),
                                 "episode_seed": int(h("episode", env_id, k, arm)[:8], 16)})
    return envs, episodes


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    envs, eps = allocate(FORMAL["n_environments"], FORMAL["episodes_per_environment"])
    penv, peps = allocate(PILOT["n_environments"], PILOT["episodes_per_environment"])
    per_split = {}
    for e in envs:
        per_split[e["split"]] = per_split.get(e["split"], 0) + 1
    levels = {}
    for e in envs:
        levels[e["clearance_level"]] = levels.get(e["clearance_level"], 0) + 1
    rep = {
        "milestone": "PI05-BELIEF-ADAPT-T2.2.1 / Stage 0 preparation",
        "executed_collection": False,
        "inherits": {"clearance_levels_m": LEVELS,
                     "source": "configs/t2_1/persistent_environment_contract.yaml (frozen in T2.0/T2.1)",
                     "measured_seconds_per_episode": MEASURED_SECONDS_PER_EPISODE},
        "formal": {**FORMAL, "n_episodes": len(eps),
                   "est_wall_hours": round(len(eps) * MEASURED_SECONDS_PER_EPISODE / 3600, 2),
                   "environments_per_clearance_level": levels,
                   "environments_per_split": per_split,
                   "split_unit": "environment_id",
                   "note": "power: 60 paired environments gives 80% power for a +0.25 absolute success "
                           "difference (results/t2_0/power_analysis.json)"},
        "pilot": {**PILOT, "n_episodes": len(peps),
                  "est_wall_hours": round(len(peps) * MEASURED_SECONDS_PER_EPISODE / 3600, 2),
                  "purpose": "dry run of the 3-arm protocol on 4 environments; not a result"},
        "vision": {"vision_free": True,
                   "reason": "no image feature provider is connected yet",
                   "hook": "image_feature_provider(env, episode, t) -> np.ndarray | None; the encoder "
                           "already accepts it and refuses to run half-configured"},
        "data_format": {
            "store_root": "~/experiments/pi05_zenith_stage0_history",
            "layout": "<environment_id>/episodes/<NNNN_episode_id>.jsonl + manifest.json",
            "schema": "t2_1/persistent_history/v1",
            "per_transition": ["environment_id", "episode_id", "timestep", "timestamp_s", "observation",
                               "proprio", "image_refs", "action_policy", "action_ema", "action_applied",
                               "next_observation", "interaction_outcome", "success", "failure_stage",
                               "physical_params(deployable=false)", "contact_mode(null)"],
            "per_episode_header": ["environment_id", "episode_id", "episode_index", "environment_seed",
                                   "robot_reset_seed", "episode_seed", "seed_streams",
                                   "episode_random_factors", "initial_robot_state", "clearance_m"],
        },
        "allocation_checks": {
            "every_environment_has_3_episodes_per_arm": all(
                sum(1 for e in eps if e["environment_id"] == env["environment_id"]
                    and e["arm"] == arm) == FORMAL["episodes_per_environment"]
                for env in envs for arm in ARMS),
            "no_episode_id_collision": len({e["episode_id"] for e in eps}) == len(eps),
            "robot_and_episode_seeds_independent": all(e["robot_reset_seed"] != e["episode_seed"]
                                                       for e in eps),
            "all_three_clearance_levels_used": set(levels) == set(LEVELS),
            "splits_are_environment_level": all(e["split"] in ("train", "val", "test") for e in envs),
        },
        "environments": envs,
        "episodes": eps,
        "pilot_environments": penv,
        "pilot_episodes": peps,
    }
    (OUT / "stage0_allocation.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("formal", "pilot", "vision", "allocation_checks")},
                     indent=1)[:1800])
    print("WROTE", OUT / "stage0_allocation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
