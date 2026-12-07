#!/usr/bin/env python3
"""Assemble M4.0-R summary.json from the raw result files (no new experiment)."""
import hashlib
import json
from pathlib import Path

R = Path("/srv/drone/Desktop/零次方/adaptive_vla_assembly")
OUT = R / "results/M4_0_R"
OUT.mkdir(parents=True, exist_ok=True)


def load(p):
    return json.load(open(R / p, encoding="utf-8"))


hist3 = load("results/M4_0_R/03_historical_reproduction/historical_eval3/eval.json")
hist10 = load("results/M4_0_R/03_historical_reproduction/historical_eval10/eval.json")
orig = load("results/M4_0_R/03_historical_reproduction/steps_original/FACTORY_NATIVE_ep000.json")["summary"]
l700 = load("results/M4_0_R/03_historical_reproduction/steps_L700_S0/index.json")["episodes"]
B = load("results/M4_0_R/08_cross_validation/B_diag_native/index.json")["episodes"]
C = load("results/M4_0_R/08_cross_validation/C_pi05_native/index.json")["episodes"]
force = load("results/M4_0_R/06_contact_force_diagnosis/force_root_cause.json")
kin = load("results/M4_0_R/04_kinematic_reachability/kinematics_fd.json")
act = load("results/M4_0_R/07_action_chain_audit/action_chain_audit.json")["summary"]
geo = load("results/M4_0_R/05_geometric_reachability/geometry_feasibility.json")
agg = load("results/M4_0/trackA/a3_baseline/aggregate_a3.json")

summary = {
 "audit": "M4.0-R Simulation Regression Audit",
 "generated_utc": "2026-12-07T09:10:00Z",
 "branch": "m4-sim-regression-audit",
 "base_commit": "024f9fe",
 "head_at_start": "2deda09",
 "gates": {
  "G1": "PASS", "G2": "PASS", "G3": "PASS",
  "G4": "PASS (reachability) / FAIL (roll-pitch authority)",
  "G5": "FAIL", "G6": "PASS (original) / FAIL (Stage0)",
  "G7": "PASS (root cause) / BLOCKED (exact contact primitive)",
  "G8": "PASS (execution) / FAIL (tracking+authority)",
  "G9": "PASS (descriptive)", "G10": "FAIL / BLOCKED"
 },
 "historical": {
  "checkpoint_sha256": "6c0a36020f2fd553cc709a1ab69312f786e0d377c34b13e9d3e6038add61b124",
  "checkpoint_bytes": 212885999,
  "original_20ep": {"episodes": 20, "successes": 19, "success_rate": 0.95,
                     "mean_reward": 368.587, "mean_steps": 149.0},
  "requested_episodes": {"1": 389.9599, "2": 377.3955, "3": 393.9707,
                          "source": "/home/student4/eps.txt"},
  "repro_3ep": {"success": "3/3", "mean_reward": hist3["mean_reward"]},
  "repro_10ep": {"success": "10/10", "mean_reward": hist10["mean_reward"]},
  "seed": "historical script has no cfg.seed; exact per-episode replay not claimed"
 },
 "A_ppo_original": {"success": "10/10", "mean_reward": hist10["mean_reward"],
                     "instrumented_1ep": orig},
 "A_ppo_L700": {"success": "0/3", "episodes": l700},
 "B_diagnostic_original": {"success": "3/3", "episodes": B},
 "B_diagnostic_L700": {"success": "0/1", "max_depth_mm": 0.4852,
                       "min_lateral_mm": 0.0182, "tilt_deg": 0.131,
                       "note": "hard stop at the mouth despite perfect lateral alignment"},
 "C_pi05_original": {"success": "0/3", "episodes": C},
 "D_pi05_stage0": {"success": "0/28", "n_episodes": len(agg["episodes"]),
                    "n_steps": 4172, "peak_force_n": 109.7867,
                    "n_steps_depth_gt_25mm": 163,
                    "min_lateral_at_depth_gt_25mm": 49.2971},
 "kinematics": {
  "rank": kin["jacobian_report"]["full_6x7"]["rank"],
  "condition_number": kin["jacobian_report"]["full_6x7"]["condition_number"],
  "singular_values": kin["jacobian_report"]["full_6x7"]["singular_values"],
  "min_joint_limit_margin_rad": min(v["margin_lower"] for v in kin["joint_limit_margins"].values()),
  "get_jacobians": kin["physx_get_jacobians"],
  "finite_difference_relative_frobenius": kin["finite_difference_jacobian"].get("relative_frobenius"),
  "effective_rotational_authority": "yaw only; env forces roll=pi, pitch=0"
 },
 "geometry": geo,
 "force_109_79": force,
 "action_chain": act,
 "answers": {
  "Q1_historical_reproduced": "YES: 19/20 original log; 3/3 and 10/10 in this audit",
  "Q2_diff_table": "21 items; H1 true; two independent causes (asset + pi0.5 precision)",
  "Q3_current_reachable": "original YES (diagnostic 24.52 mm, PPO 24.92 mm); Stage0 L700 NO (0.485 mm hard stop)",
  "Q4_force": "off-bore contact + 993.6 mm position demand; 109.79 N real; exact penetration BLOCKED",
  "Q5_pi05_failure": "0/3 even on original (best 0.4866 mm lateral); no tilt authority; Stage0 mouth blocks even perfect lateral",
  "Q6_oracle": "lateral-only residual cannot fix sharp mouth or tilt authority",
  "Q7_restart": "NO under original success criterion; needs asset mouth fix + success/depth runner fix + tilt/contact authority"
 },
 "artifacts": {
  "report": "docs/M4.0_R_Simulation_Regression_Report.md",
  "diff": "experiments/M4_0_R/02_environment_diff/HISTORICAL_VS_CURRENT_ENV_DIFF.md",
  "historical_manifest": "experiments/M4_0_R/manifests/historical_evidence.json"
 }
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps({k: summary[k] for k in ("gates", "A_ppo_original", "A_ppo_L700",
                                         "B_diagnostic_original", "B_diagnostic_L700",
                                         "C_pi05_original", "D_pi05_stage0")}, indent=1)[:5000])
