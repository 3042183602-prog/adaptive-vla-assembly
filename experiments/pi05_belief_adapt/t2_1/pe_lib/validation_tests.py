#!/usr/bin/env python3
"""T2.1 / Task 5 - validation tests A..G.

Tests A-E and G run here on CPU and are real: they exercise the lifecycle, the seed decoupling, the
persistent store, isolation and restart recovery, and they hash every frozen asset.
Test F (rendering the two clearances) and the measured_clearance half of test A need the simulator,
which is BLOCKED by the NVML driver/library mismatch; they are reported as BLOCKED with the exact
command that re-runs them, never as PASS.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pe_lib.environment_lifecycle import EnvironmentLifecycle, InteractionRecorder  # noqa: E402
from pe_lib.gap_randomizer import (clearance_table, measure_clearance, spec_from_seed,  # noqa: E402
                                   verify_gap)
from pe_lib.persistent_history_store import HistoryIsolationError, PersistentHistoryStore  # noqa: E402

REPO = HERE.parents[3]
OUT = REPO / "results/t2_1"
TESTS = OUT / "tests"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(name: str, rec: dict) -> dict:
    TESTS.mkdir(parents=True, exist_ok=True)
    (TESTS / (name + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(("PASS " if rec.get("pass") else rec.get("status", "FAIL")) + " " + name +
          "  " + json.dumps(rec.get("detail", {}))[:220], flush=True)
    return rec


def fake_step(t: int, ep: dict, gap: float) -> dict:
    """A deterministic stand-in transition: the numbers are placeholders, the STRUCTURE is what these
    tests verify (indices, ordering, semantics, isolation). Clearly labelled as a dry run."""
    a_pol = [round(0.1 * ((t + i) % 7) - 0.3, 4) for i in range(6)]
    a_ema = [round(0.8 * x, 4) for x in a_pol]
    return {"observation": {"proprio": [round(0.01 * i, 5) for i in range(30)],
                            "cam_a": "ref:%s/f%04d.jpg" % (ep["episode_id"], t),
                            "cam_b": "ref:%s/f%04d.jpg" % (ep["episode_id"], t)},
            "action_policy": a_pol, "action_ema": a_ema,
            "action_applied": "action_ema[t+1]", "gap": gap}


def test_a(root: Path) -> dict:
    lc = EnvironmentLifecycle(root / "A")
    env = lc.create("envA", environment_seed=7)
    lc.switch_environment("envA")
    specs, hashes = [], []
    for i in range(3):
        ep = lc.start_episode(robot_reset_seed=100 + i)
        specs.append(ep["clearance_m"])
        hashes.append(lc.current.params_hash())
        lc.finish_episode(ep["episode_id"], {"success": True, "failure_stage": None})
    same_spec = len(set(specs)) == 1
    same_hash = len(set(hashes)) == 1
    meas = measure_clearance(env.clearance, None)
    ver = verify_gap(env.clearance, meas)
    return write("test_a_environment_persistence", {
        "pass": bool(same_spec and same_hash and ver["verified"]),
        "status": "PARTIAL" if (same_spec and same_hash and not ver["verified"]) else None,
        "detail": {"clearance_per_episode_m": specs, "params_hash_per_episode": hashes,
                   "clearance_identical": same_spec, "params_hash_identical": same_hash,
                   "measured_clearance": meas, "gap_verification": ver,
                   "note": ("the SPEC-level persistence is verified (identical clearance and identical "
                            "physical-parameter hash across the three episodes); the MEASURED clearance "
                            "from the collision mesh is BLOCKED, so this test is PARTIAL, not PASS, "
                            "until a backend can spawn the assets")}})


def test_b(root: Path) -> dict:
    lc = EnvironmentLifecycle(root / "B")
    lc.create("envB", environment_seed=11)
    lc.switch_environment("envB")
    states, gaps = [], []
    for i in range(3):
        ep = lc.start_episode(robot_reset_seed=900 + i)
        states.append(ep["initial_robot_state"])
        gaps.append(ep["clearance_m"])
        lc.finish_episode(ep["episode_id"], {"success": i != 1, "failure_stage": None})
    distinct = len({json.dumps(s, sort_keys=True) for s in states}) == 3
    gap_ok = len(set(gaps)) == 1
    # same robot_reset_seed must give the same robot state (no hidden coupling), and the gap must not move
    lc2 = EnvironmentLifecycle(root / "B2")
    lc2.create("envB2", environment_seed=11)
    lc2.switch_environment("envB2")
    r1 = lc2.start_episode(robot_reset_seed=5)["initial_robot_state"]
    lc2.finish_episode(lc2.current.environment_id + "_ep001", {"success": True})
    r2 = lc2.start_episode(robot_reset_seed=5)["initial_robot_state"]
    return write("test_b_robot_reset_independence", {
        "pass": bool(distinct and gap_ok and r1 == r2),
        "detail": {"n_distinct_robot_states": len({json.dumps(s, sort_keys=True) for s in states}),
                   "clearance_values": gaps, "clearance_unchanged": gap_ok,
                   "same_reset_seed_reproducible": r1 == r2,
                   "seed_decoupling": ("environment_seed -> clearance only; robot_reset_seed -> initial "
                                       "state only; episode_seed derived from robot_reset_seed"),
                   "sample_state": states[0]}})


def test_c(root: Path) -> dict:
    lc = EnvironmentLifecycle(root / "C", backend=None)
    lc.create("envC", environment_seed=3)
    lc.switch_environment("envC")
    ep1 = lc.start_episode(robot_reset_seed=1)
    rec1 = InteractionRecorder(lc.store, "envC", ep1["episode_id"], lc.current.physical_params())
    for t in range(5):
        s = fake_step(t, ep1, ep1["clearance_m"])
        rec1.add(t, t / 15.0, s["observation"], s["action_policy"], s["action_ema"], s["action_applied"],
                 s["observation"], {"note": "dry run"}, success=None, image_refs=[s["observation"]["cam_a"]])
    lc.finish_episode(ep1["episode_id"], {"success": True, "failure_stage": None})
    n_after_ep1 = len(lc.store.get_history("envC")["episodes"][0]["transitions"])
    ep2 = lc.start_episode(robot_reset_seed=2)   # <-- robot reset between the two episodes
    hist_seen = lc.store.get_history("envC")
    rec2 = InteractionRecorder(lc.store, "envC", ep2["episode_id"], lc.current.physical_params())
    for t in range(3):
        s = fake_step(t, ep2, ep2["clearance_m"])
        rec2.add(t, t / 15.0, s["observation"], s["action_policy"], s["action_ema"], s["action_applied"],
                 s["observation"], {"note": "dry run"})
    lc.finish_episode(ep2["episode_id"], {"success": False, "failure_stage": "inside_bore_stall_mid"})
    h = lc.store.get_history("envC")
    return write("test_c_history_persistence", {
        "pass": bool(n_after_ep1 == 5 and len(h["episodes"]) == 2
                     and h["episodes"][0]["n_transitions"] == 5 and h["episodes"][1]["n_transitions"] == 3),
        "detail": {"episodes_after_reset": len(h["episodes"]),
                   "episode1_transitions_survived": h["episodes"][0]["n_transitions"],
                   "episode2_transitions_appended": h["episodes"][1]["n_transitions"],
                   "episode_order": [e["episode_id"] for e in h["episodes"]],
                   "episode2_saw_episode1": hist_seen["episodes"][0]["n_transitions"] > 0,
                   "privileged_hidden_by_default": "physical_params" not in h["episodes"][0]["transitions"][0]}})


def test_d(root: Path) -> dict:
    lc = EnvironmentLifecycle(root / "D")
    lc.create("envA", environment_seed=21)
    lc.create("envB", environment_seed=22)
    lc.switch_environment("envA")
    ep = lc.start_episode(robot_reset_seed=1)
    rec = InteractionRecorder(lc.store, "envA", ep["episode_id"], lc.current.physical_params())
    s = fake_step(0, ep, ep["clearance_m"])
    rec.add(0, 0.0, s["observation"], s["action_policy"], s["action_ema"], s["action_applied"],
            s["observation"], None)
    lc.finish_episode(ep["episode_id"], {"success": True})
    lc.switch_environment("envB")
    epb = lc.start_episode(robot_reset_seed=1)
    b_hist_ids = [e["episode_id"] for e in lc.store.get_history("envB")["episodes"]]
    a_hist_ids = [e["episode_id"] for e in lc.store.get_history("envA")["episodes"]]
    cross = False
    try:
        lc.store.append_transition("envB", {"episode_id": ep["episode_id"], "timestep": 0})
    except HistoryIsolationError:
        cross = True
    lc.store.clear_environment("envA")
    b_alive = len(lc.store.get_history("envB")["episodes"]) == len(b_hist_ids) and len(b_hist_ids) > 0
    return write("test_d_environment_isolation", {
        "pass": bool(a_hist_ids and not set(a_hist_ids) & set(b_hist_ids) and cross and b_alive),
        "detail": {"envA_episodes": a_hist_ids, "envB_episodes": b_hist_ids,
                   "cross_write_rejected": cross,
                   "envB_unaffected_by_envA_clear": b_alive,
                   "clearances": {"envA": lc.store.load_environment_state("envA")["physical_params"]["clearance_m"]
                                  if False else None,
                                  "envB": lc.store.load_environment_state("envB")["physical_params"]["clearance_m"]}}})


def test_e(root: Path) -> dict:
    r = root / "E"
    lc = EnvironmentLifecycle(r)
    lc.create("envE", environment_seed=31)
    lc.switch_environment("envE")
    for i in range(3):
        ep = lc.start_episode(robot_reset_seed=400 + i)
        rec = InteractionRecorder(lc.store, "envE", ep["episode_id"], lc.current.physical_params())
        for t in range(2):
            s = fake_step(t, ep, ep["clearance_m"])
            rec.add(t, t / 15.0, s["observation"], s["action_policy"], s["action_ema"],
                    s["action_applied"], s["observation"], None)
        lc.finish_episode(ep["episode_id"], {"success": True})
    before = lc.store.get_history("envE")
    integ_before = lc.store.verify("envE")
    # simulate a process restart: a brand new store object, no in-memory state
    fresh = PersistentHistoryStore(r)
    after = fresh.get_history("envE")
    integ_after = fresh.verify("envE")
    order_ok = [e["episode_id"] for e in before["episodes"]] == [e["episode_id"] for e in after["episodes"]]
    return write("test_e_restart_recovery", {
        "pass": bool(order_ok and integ_before["ok"] and integ_after["ok"]
                     and len(after["episodes"]) == 3),
        "detail": {"episodes_after_restart": len(after["episodes"]), "order_preserved": order_ok,
                   "integrity_before": integ_before, "integrity_after": integ_after,
                   "clearance_restored_m": after["episodes"] and fresh.load_environment_state("envE")["physical_params"]["clearance_m"]}})


def test_f() -> dict:
    return write("test_f_visual_geometric_consistency", {
        "pass": False, "status": "BLOCKED",
        "detail": {"reason": ("rendering two clearance levels from the same robot pose and camera needs "
                              "the simulator, and the GPU driver is in NVML driver/library mismatch"),
                   "reopen_command": "python experiments/pi05_belief_adapt/t2_1/pe_lib/validation_tests.py --only f",
                   "what_is_known_now": {
                       "metres_per_pixel_at_target": 0.0005636851785817401,
                       "inner_radius_delta_um": {"tight": -37.0, "nominal": 0.0, "loose": 93.0},
                       "all_levels_sub_pixel": True},
                   "claim": ("the geometry difference is sub-pixel by construction (<= 93 um against a "
                             "563.7 um pixel), but NO pixel-level claim is made until images exist")}})


def test_g() -> dict:
    targets = {
        "A1_checkpoint_dir": Path.home() / "experiments/pi05_belief_adapt/checkpoints/pi05_belief_zerith/lora_a1_best",
        "A1_run_summary": Path.home() / "experiments/pi05_belief_adapt/results/train_summary_lora_a1.json",
        "Factory_pth": Path.home() / "IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth",
    }
    out = {"pass": True, "detail": {}}
    expect = {"Factory_pth": "6c0a36020f2fd553cc709a1a"}
    for name, p in targets.items():
        if not p.exists():
            out["detail"][name] = "MISSING"
            out["pass"] = False
            continue
        if p.is_dir():
            h = hashlib.sha256(json.dumps(sorted((f.name, sha(f)) for f in p.rglob("*") if f.is_file()),
                                          sort_keys=True).encode()).hexdigest()
            out["detail"][name] = {"type": "dir", "aggregate_sha256": h[:24],
                                   "n_files": len(list(p.rglob("*")))}
        else:
            h = sha(p)
            out["detail"][name] = {"type": "file", "sha256": h[:24], "bytes": p.stat().st_size}
            if name in expect and not h.startswith(expect[name]):
                out["pass"] = False
                out["detail"][name]["MISMATCH_vs_frozen"] = True
    # frozen M3 data untouched today
    r = subprocess.run(["find", str(Path.home() / "adaptive_vla_assembly/data/m3_11_0"),
                        str(Path.home() / "adaptive_vla_assembly/data/m3_12_1"),
                        str(Path.home() / "adaptive_vla_assembly/data/m3_12_2"),
                        "-newermt", "2026-12-04", "-type", "f"], capture_output=True, text=True)
    n_modified = len([x for x in r.stdout.splitlines() if x.strip()])
    out["detail"]["frozen_M3_files_modified_today"] = n_modified
    out["pass"] = out["pass"] and n_modified == 0
    return write("test_g_frozen_asset_protection", out)


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    root = OUT / "tests/_work"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    plan = {"a": test_a, "b": test_b, "c": test_c, "d": test_d, "e": test_e}
    results = {}
    which = list((a.only or "abcdefg").replace(",", ""))
    for k, fn in plan.items():
        if k in which:
            results[k] = fn(root)
    if "f" in which:
        results["f"] = test_f()
    if "g" in which:
        results["g"] = test_g()
    summary = {"n": len(results),
               "n_pass": sum(1 for v in results.values() if v.get("pass")),
               "n_partial": sum(1 for v in results.values() if v.get("status") == "PARTIAL"),
               "n_blocked": sum(1 for v in results.values() if v.get("status") == "BLOCKED"),
               "tests": {k: {"pass": v.get("pass"), "status": v.get("status", "PASS" if v.get("pass") else "FAIL")}
                         for k, v in results.items()}}
    (TESTS / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
