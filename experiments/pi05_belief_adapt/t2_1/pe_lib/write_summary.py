#!/usr/bin/env python3
"""T2.1 - results/t2_1/summary.json + SHA256SUMS.txt."""
import hashlib, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
R = REPO / "results/t2_1"
sys.path.insert(0, str(REPO / "experiments/pi05_belief_adapt/t2_1"))
from pe_lib.gap_randomizer import clearance_table, measure_clearance, spec_from_seed, verify_gap
from pe_lib.validation_tests import OUT

def main():
    tests = {}
    for p in sorted((R / "tests").glob("test_*.json")):
        tests[p.stem] = json.loads(p.read_text())
    tsum = json.loads((R / "tests/summary.json").read_text())
    spec = spec_from_seed(7)
    meas = measure_clearance(spec, None)
    rep = {
        "milestone": "PI05-BELIEF-ADAPT-T2.1",
        "title": "Persistent Environment - engineering implementation and dry run",
        "gpu_status": {"nvidia_smi": "Failed to initialize NVML: Driver/library version mismatch",
                       "blocked": ["measured clearance from the spawned collision mesh",
                                   "test F visual/geometric consistency",
                                   "any simulator-backed dry run"],
                       "not_attempted": ["restart", "driver change", "GPU 1", "killing other processes"]},
        "clearance": {"nominal_m": 5.7e-05, "levels": clearance_table(),
                      "measured": meas, "verification": verify_gap(spec, meas)},
        "tests": tsum,
        "test_records": {k: {"pass": v.get("pass"), "status": v.get("status", "PASS" if v.get("pass") else "FAIL")}
                         for k, v in tests.items()},
        "acceptance": {},
        "deliverables": {
            "code": ["pe_lib/gap_randomizer.py", "pe_lib/persistent_environment.py",
                     "pe_lib/persistent_history_store.py", "pe_lib/environment_lifecycle.py",
                     "pe_lib/interaction_recorder (inside environment_lifecycle.py)",
                     "pe_lib/validation_tests.py"],
            "configs": ["configs/t2_1/persistent_environment_contract.yaml", "configs/t2_1/dry_run.yaml"],
            "report": "docs/T2.1_PERSISTENT_ENVIRONMENT_REPORT.md"},
    }
    # ---------------------------------------------------------------- T2.1.1 accounting fix
    # The T2.1 report mixed two different things: the eight ACCEPTANCE CRITERIA of the T2.1 spec and the
    # seven A..G TESTS.  They are separated here and counted separately.  A criterion is PASS only when
    # it is fully met; PARTIAL and BLOCKED are never counted as PASS.
    acc = rep["acceptance"]
    rng = {}
    if (R / "tests/rng_summary.json").exists():
        rng = json.loads((R / "tests/rng_summary.json").read_text())
    align = {}
    if (R / "tests/action_alignment_check.json").exists():
        align = json.loads((R / "tests/action_alignment_check.json").read_text())
    ta = tests["test_a_environment_persistence"]
    acc["1_clearance_levels_generatable"] = {
        "status": "PASS", "met": True,
        "evidence": "three levels 20/57/150 um, deterministic from environment_seed, spec hashes recorded"}
    acc["2_measured_clearance_verified"] = {
        "status": "BLOCKED", "met": False, "evidence": meas["reason"]}
    acc["3_multi_episode_per_environment"] = {
        "status": "PARTIAL", "met": False,
        "evidence": ("test A: clearance and physical-parameter hash identical across 3 episodes "
                     "(spec level verified); the MEASURED clearance half is BLOCKED, and until it runs "
                     "the criterion is not fully met")}
    acc["4_reset_does_not_change_physics"] = {
        "status": "PASS" if tests["test_b_robot_reset_independence"]["pass"] else "FAIL",
        "met": tests["test_b_robot_reset_independence"]["pass"]}
    acc["5_history_persists_across_episodes"] = {
        "status": "PASS" if tests["test_c_history_persistence"]["pass"] else "FAIL",
        "met": tests["test_c_history_persistence"]["pass"]}
    acc["6_history_isolated_between_environments"] = {
        "status": "PASS" if tests["test_d_environment_isolation"]["pass"] else "FAIL",
        "met": tests["test_d_environment_isolation"]["pass"]}
    acc["7_history_recoverable_after_restart"] = {
        "status": "PASS" if tests["test_e_restart_recovery"]["pass"] else "FAIL",
        "met": tests["test_e_restart_recovery"]["pass"]}
    acc["8_frozen_assets_unchanged"] = {
        "status": "PASS" if tests["test_g_frozen_asset_protection"]["pass"] else "FAIL",
        "met": tests["test_g_frozen_asset_protection"]["pass"]}
    rep["acceptance_counts"] = {
        "n_criteria_total": len(acc),
        "n_pass": sum(1 for v in acc.values() if v["status"] == "PASS"),
        "n_partial": sum(1 for v in acc.values() if v["status"] == "PARTIAL"),
        "n_blocked": sum(1 for v in acc.values() if v["status"] == "BLOCKED"),
        "n_fail": sum(1 for v in acc.values() if v["status"] == "FAIL"),
        "rule": "PASS only when fully met; PARTIAL and BLOCKED are not counted as PASS",
    }
    rep["test_counts"] = {
        "t2_1_tests_A_to_G": {"n_total": len(tsum["tests"]),
                              "n_pass": sum(1 for v in tsum["tests"].values() if v["status"] == "PASS"),
                              "n_partial": sum(1 for v in tsum["tests"].values() if v["status"] == "PARTIAL"),
                              "n_blocked": sum(1 for v in tsum["tests"].values() if v["status"] == "BLOCKED")},
        "t2_1_1_rng_tests": {"n_total": rng.get("n"), "n_pass": rng.get("n_pass"),
                             "label": "A..E of T2.1.1 (vary robot seed / vary episode seed / "
                                      "reproducibility / environment does not touch the robot stream / "
                                      "default episode seed independence)"},
        "t2_1_1_action_alignment": {"n_total": 1 if align else 0,
                                    "n_pass": 1 if align.get("pass") else 0,
                                    "verdict": align.get("verdict")},
        "note": "test F (visual/geometric consistency) belongs to the tests, NOT to the acceptance criteria",
    }
    rep["n_met"] = rep["acceptance_counts"]["n_pass"]
    rep["n_blocked"] = rep["acceptance_counts"]["n_blocked"]
    (R / "summary.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    lines = []
    for p in [REPO / "docs/T2.1_PERSISTENT_ENVIRONMENT_REPORT.md",
              REPO / "configs/t2_1/persistent_environment_contract.yaml",
              REPO / "configs/t2_1/dry_run.yaml"] + \
             sorted((REPO / "experiments/pi05_belief_adapt/t2_1").rglob("*.py")) + \
             sorted(p for p in R.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        if p.exists():
            lines.append("%s  %s" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(REPO)))
    (R / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"n_met": rep["n_met"], "n_blocked": rep["n_blocked"], "tests": tsum}, indent=1)[:900])
    print("WROTE", R / "summary.json", "and SHA256SUMS.txt (%d files)" % len(lines))

if __name__ == "__main__":
    raise SystemExit(main())
