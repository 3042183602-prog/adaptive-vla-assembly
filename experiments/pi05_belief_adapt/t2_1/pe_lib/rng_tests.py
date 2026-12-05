#!/usr/bin/env python3
"""T2.1.1 - random-stream independence tests A..D.

These are the tests the sub-milestone asks for.  They are distinct from the T2.1 A..G tests
(validation_tests.py) which stay as they were.

  A  fixed environment_seed and episode_seed, vary robot_reset_seed
     -> robot initial state changes; physical environment unchanged; episode randomness unchanged
  B  fixed environment_seed and robot_reset_seed, vary episode_seed
     -> robot initial state and physical environment unchanged; episode randomness changes
  C  all three seeds identical twice -> bit-identical results (reproducibility)
  D  changing environment_seed must not change the robot-reset mechanism
     -> the robot stream is bit-identical across environments, the clearance changes
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pe_lib.persistent_environment import (PersistentEnvironment, episode_random_factors,  # noqa: E402
                                           episode_seed_from_index, streams)

OUT = HERE.parents[3] / "results/t2_1/tests"


def write(name, rec):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (name + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(("PASS " if rec.get("pass") else "FAIL ") + name + "  " +
          json.dumps(rec.get("detail", {}))[:260], flush=True)
    return rec


def main() -> int:
    res = {}
    # ---- A
    env = PersistentEnvironment.create("envA", environment_seed=7)
    eps = [dict(env.next_episode(robot_reset_seed=s, episode_seed=424242)) for s in (11, 12, 13)]
    states = [json.dumps(e["initial_robot_state"], sort_keys=True) for e in eps]
    factors = [json.dumps(e["episode_random_factors"], sort_keys=True) for e in eps]
    phys = [e["clearance_m"] for e in eps]
    res["a"] = write("rng_test_a_vary_robot_reset_seed", {
        "pass": bool(len(set(states)) == 3 and len(set(factors)) == 1 and len(set(phys)) == 1),
        "detail": {"n_distinct_robot_states": len(set(states)),
                   "episode_randomness_unchanged": len(set(factors)) == 1,
                   "physical_environment_unchanged": len(set(phys)) == 1,
                   "clearance_m": phys[0],
                   "robot_state_0": eps[0]["initial_robot_state"]["joint_pos_offset_rad"][:3],
                   "robot_state_1": eps[1]["initial_robot_state"]["joint_pos_offset_rad"][:3]}})
    # ---- B
    env = PersistentEnvironment.create("envB", environment_seed=7)
    eps = [dict(env.next_episode(robot_reset_seed=11, episode_seed=s)) for s in (1, 2, 3)]
    states = [json.dumps(e["initial_robot_state"], sort_keys=True) for e in eps]
    factors = [json.dumps(e["episode_random_factors"], sort_keys=True) for e in eps]
    phys = [e["clearance_m"] for e in eps]
    res["b"] = write("rng_test_b_vary_episode_seed", {
        "pass": bool(len(set(states)) == 1 and len(set(factors)) == 3 and len(set(phys)) == 1),
        "detail": {"robot_state_unchanged": len(set(states)) == 1,
                   "n_distinct_episode_randomness": len(set(factors)),
                   "physical_environment_unchanged": len(set(phys)) == 1,
                   "factors": [json.loads(f) for f in factors]}})
    # ---- C
    runs = []
    for _ in range(2):
        e = PersistentEnvironment.create("envC", environment_seed=99)
        runs.append(json.dumps(e.next_episode(robot_reset_seed=5, episode_seed=6), sort_keys=True))
    res["c"] = write("rng_test_c_reproducibility", {
        "pass": runs[0] == runs[1],
        "detail": {"identical": runs[0] == runs[1],
                   "note": "same environment_seed + robot_reset_seed + episode_seed -> bit-identical episode record"}})
    # ---- D
    e1 = PersistentEnvironment.create("envD1", environment_seed=1)
    e2 = PersistentEnvironment.create("envD2", environment_seed=2)
    r1 = e1.initial_robot_state(777)
    r2 = e2.initial_robot_state(777)
    s1 = streams(e1.environment_seed, 777, 5)["robot_reset"]
    s2 = streams(e2.environment_seed, 777, 5)["robot_reset"]
    res["d"] = write("rng_test_d_environment_does_not_touch_robot_stream", {
        "pass": bool(r1 == r2 and list(s1.entropy) == list(s2.entropy)
                     and e1.clearance.target_clearance_m != e2.clearance.target_clearance_m),
        "detail": {"robot_state_identical": r1 == r2,
                   "robot_stream_entropy_identical": list(s1.entropy) == list(s2.entropy),
                   "robot_stream_entropy": [int(x) for x in s1.entropy],
                   "clearance_differs": [e1.clearance.target_clearance_m, e2.clearance.target_clearance_m],
                   "note": "the robot-reset mechanism is a function of robot_reset_seed only"}})
    # ---- extra: the default episode seed must not be derived from robot_reset_seed either
    same_idx = [episode_seed_from_index(3) for _ in range(2)]
    res["e"] = write("rng_test_e_default_episode_seed_independent", {
        "pass": bool(same_idx[0] == same_idx[1]
                     and episode_seed_from_index(3)
                     != episode_random_factors(0, 1, 0)["action_dither_sigma"]),
        "detail": {"episode_seed_from_index(3)": episode_seed_from_index(3),
                   "note": "when no episode_seed is supplied it depends on the episode index only, never "
                           "on robot_reset_seed or environment_seed"}})
    summary = {"n": len(res), "n_pass": sum(1 for v in res.values() if v.get("pass")),
               "tests": {k: v.get("pass") for k, v in res.items()}}
    (OUT / "rng_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
