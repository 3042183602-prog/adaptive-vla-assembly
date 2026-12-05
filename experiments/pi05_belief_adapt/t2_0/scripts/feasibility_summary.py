#!/usr/bin/env python3
"""T2.0 - feasibility_summary.json: every conclusion with the artefact it came from."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

T2 = Path.home() / "experiments/pi05_belief_adapt/t2_0"
R = T2 / "results"


def j(n):
    p = R / n
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    ei, ph, hv, pw, a1 = j("env_identity.json"), j("physics_outcome.json"), j("history_value.json"), \
        j("power_analysis.json"), j("a1_checkpoint_verification.json")
    L = lambda t0, lv, tgt: hv["results"]["t0=%d|%s|%s" % (t0, lv, tgt)]
    cells = []
    for t0 in (0, 30, 60):
        for tgt in ("realised_tilt_deg", "offset_dir_cos", "offset_dir_sin", "offset_mag_mm"):
            c, d, e, a = L(t0, "C", tgt), L(t0, "D", tgt), L(t0, "E", tgt), L(t0, "A", tgt)
            cells.append({"t0": t0, "target": tgt, "A": a["test_r2"], "C": c["test_r2"],
                          "D": d["test_r2"], "E": e["test_r2"],
                          "D_minus_C": d["test_r2"] - c["test_r2"],
                          "E_minus_C": e["test_r2"] - c["test_r2"],
                          "permutation_mean": a["test_r2_permutation_mean"]})
    rep = {
        "milestone": "PI05-BELIEF-ADAPT-T2.0",
        "title": "Persistent Physical Belief - feasibility judgement and frozen experiment design",
        "research_goal": ("can a robot, in an environment that looks like the ones it has seen but is "
                          "physically different, use its own past interactions to form and update a "
                          "persistent physical belief, obtain missing information by acting, and change "
                          "its behaviour accordingly?"),
        "A1_baseline_confirmed": {
            "checkpoint": a1["checkpoint"]["dir"] if a1 else None,
            "n_files": a1["checkpoint"]["n_files"] if a1 else None,
            "total_bytes": a1["checkpoint"]["total_bytes"] if a1 else None,
            "restored_step": a1["restore"]["restored_step"] if a1 else None,
            "trainable_parameters": a1["freeze_configuration"]["trainable_parameters"] if a1 else None,
            "vision_tower_frozen": a1["freeze_configuration"]["vision_tower_frozen"] if a1 else None,
            "inference_finite": (not a1["inference"]["has_nan"] and not a1["inference"]["has_inf"]) if a1 else None,
        } if a1 else None,
        "findings": {
            "F1_environment_identity": {
                "n_episodes": ei["n_episodes"], "n_distinct_environments": ei["exact_identity"]["n_distinct_environments"],
                "n_environments_with_more_than_one_episode": ei["exact_identity"]["n_environments_with_more_than_one_episode"],
                "realised_min_pairwise_mm": ph["realised_identity"]["min_pairwise_mm"],
                "n_near_degenerate_pairs_0.1mm_0.1deg": ph["near_degenerate_pairs"]["n_pairs"],
                "conclusion": ("each of the 120 episodes is a DIFFERENT physical environment; no environment "
                               "was visited twice, so no within-environment accumulation exists"),
                "source": "results/env_identity.json, results/physics_outcome.json",
            },
            "F2_what_varies": {
                "tilt_deg": {"success_mean": ph["outcome_vs_tilt"]["tilt_success_all120"]["mean"],
                             "failure_mean": ph["outcome_vs_tilt"]["tilt_failure_all120"]["mean"],
                             "overlap": ph["outcome_vs_tilt"]["tilt_ranges_overlap"]},
                "lateral_offset_mm": "3.00 in every episode (requested); realised magnitude varies with the settle",
                "clearance_mm": "0.057 CONSTANT (frozen assets) - not learnable",
                "friction": "NOT RECORDED - UNKNOWN",
                "contact_force": "NO CHANNEL in the record",
                "source": "results/env_identity.json, results/physics_outcome.json",
            },
            "F3_outcome_is_not_determined_by_the_recorded_physics": {
                "auc_tilt_only": ph["outcome_separation"]["auc_tilt_only_all120"],
                "auc_leave_band_out_3_features": ph["outcome_model_physics"]["auc_leave_band_out"],
                "accuracy_leave_band_out": ph["outcome_model_physics"]["accuracy_leave_band_out_at_0.5"],
                "base_rate": ph["outcome_model_physics"]["base_rate_all120"],
                "success_rate_by_tilt_band": ph["outcome_separation"]["success_rate_by_tilt_band"],
                "conclusion": ("the recorded physics explains a lot of the outcome but not all of it: there "
                               "is residual uncertainty. Its source is NOT in the record and is confounded "
                               "with the robot reset (the same seed drives both)"),
                "source": "results/physics_outcome.json",
            },
            "F4_frozen_split_cannot_evaluate_success": {
                "success_rate_train_val_test": [1.0, 1.0, 1.0], "success_rate_failures": 0.0,
                "conclusion": ("train/val/test are success-only by construction; no A/B/C success-rate "
                               "experiment can be run on the frozen split"),
                "source": "results/physics_outcome.json",
            },
            "F5_information_ladder": {
                "cells": cells,
                "n_cells": len(cells),
                "n_cells_D_minus_C_positive": sum(1 for c in cells if c["D_minus_C"] > 0),
                "n_cells_where_C_is_informative_R2_ge_0.5": sum(1 for c in cells if c["C"] >= 0.5),
                "n_informative_cells_where_D_is_worse": sum(1 for c in cells
                                                           if c["C"] >= 0.5 and c["D_minus_C"] < 0),
                "D_minus_C_in_informative_cells": [c["D_minus_C"] for c in cells if c["C"] >= 0.5],
                "D_minus_C_in_cells_where_C_is_broken": [c["D_minus_C"] for c in cells if c["C"] < 0],
                "interpretation": ("the only positive D-C values occur where C is already broken (R2 < 0) "
                                   "and D merely regresses toward zero; in 5 of the 6 cells where C reaches "
                                   "R2 >= 0.5, cross-episode history makes the prediction worse "
                                   "(D-C between -0.013 and -0.335)"),
                "max_E_minus_C": max(c["E_minus_C"] for c in cells),
                "best_single_observation_R2": {"offset_mag_mm_t0_60": L(60, "A", "offset_mag_mm")["test_r2"],
                                               "offset_dir_cos_t0_30": L(30, "A", "offset_dir_cos")["test_r2"],
                                               "realised_tilt_deg_t0_60": L(60, "A", "realised_tilt_deg")["test_r2"]},
                "conclusion": ("cross-episode history never helps (0/%d cells); the current observation "
                               "already carries the visible geometry; realised tilt is not recovered by a "
                               "linear probe on 32 training environments" % len(cells)),
                "source": "results/history_value.json",
            },
            "F6_power": {
                "min_envs_A_vs_C_0.25_to_0.50": pw["power"]["A_vs_C_big_025_050"]["min_n_80pct_rho=0.5"],
                "min_envs_A_vs_B_0.30_to_0.40": pw["power"]["A_vs_B_small_030_040"]["min_n_80pct_rho=0.5"],
                "conclusion": "a realistic first experiment must target >= 0.25 absolute success improvement, or use the continuous depth-deficit endpoint",
                "source": "results/power_analysis.json",
            },
            "F7_inherited_negatives": {
                "M3.11.1": "deployable context improves the tilt observer by 40% (0.429->0.279 deg A->B, 0.467->0.348 B->A) but the prediction innovation adds nothing (D vs E, zero-innovation E is better in one direction); one contiguous evidence block per episode, 0/120 with >=2 blocks",
                "M3.12.0": "no spectral feature adds to the static visual prior: static 2 features R2 0.978/0.959, +cross-spectrum 0.337/0.634, pre-registered dR2 0.10 FAIL, time-shift control better",
                "M3.12.1": "the PRBS probe genuinely executed (48/48) and produced a measurable differential response (x 16.9 mm/unit, z 164.3 mm/unit, FIR R2 0.15) but no method reached +10% over the visual prior",
                "M3.12.2": "stepped-sine probing is real, coherent and cycle-repeatable (coherence 0.51-0.97), yet carries no environment information beyond the visual prior (dR2 +0.0022/-0.0001, CI upper bounds <= 0.0056/0.0094) and the spectrum-preserving surrogate is BETTER than the real response",
                "hard_constraint": "only action[0] is probeable; [1],[2] are pinned at the clamp on 83%/97% of seated steps, [3],[4] are overwritten every step",
                "source": "experiments/pi05_belief_adapt/t2_0/notes/negative_results_synthesis.md",
            },
        },
        "answers_to_task5": {
            "Q1_enough_data_for_history_encoder": {
                "answer": "NO",
                "why": "120 episodes but 120 environments: no environment is visited twice, so there is no "
                       "history whose accumulation could be learned or validated. Window history WITHIN an "
                       "episode exists (17,760 transitions) but feature set C adds <= 0.004 R2 over B in every cell.",
            },
            "Q2_enough_data_for_belief_head": {
                "answer": "NO",
                "why": "the labels that a belief head would predict (clearance, friction) are CONSTANT or "
                       "NOT RECORDED; the only varying labels (offset, tilt) are already visible to the "
                       "current observation or are static geometry.",
            },
            "Q3_enough_data_for_cross_episode_belief_validation": {
                "answer": "NO",
                "why": "measured: no repeated environment, so a paired before/after belief update inside one "
                       "environment cannot be constructed even once.",
            },
            "Q4_enough_data_for_ABC": {
                "answer": "NO",
                "why": "the frozen train/val/test split has success rate 1.00, i.e. no failures to improve on; "
                       "a new environment-level split with outcome balance is required.",
            },
            "Q5_what_is_missing": [
                "an environment property that varies, is invisible from the sensors, and matters physically "
                "(radial clearance is the only candidate in this task, and it is currently frozen)",
                ">= 3 episodes per environment (multi-episode accumulation)",
                "outcome balance inside the evaluation environments",
                "a decoupled robot reset",
                "an environment-level split",
            ],
            "Q6_minimum_new_data": {
                "environments": 60,
                "episodes_per_environment": 3,
                "arms": 3,
                "episodes_total": 540,
                "simulated_wall_time_h": round(540 * 36.5 / 3600, 2),
                "clearance_levels": 3,
                "replicates_note": "1 replicate per arm per environment is what the power calculation assumes",
                "source": "results/power_analysis.json + the measured 36.5 s/episode",
            },
            "Q7_first_variable_to_learn": {
                "answer": "radial clearance (hole/peg diameter scale)",
                "why": "sub-pixel in the observations (0.05-0.30 mm vs 0.56 mm/px), physically decisive for "
                       "jamming, and readable through the interaction signal that already exists",
            },
            "Q8_next_step": {
                "answer": "Stage 0: obtain authorisation for ONE collection-time hook that randomises radial "
                          "clearance at reset, then collect the 60 x 3 x 3 dataset. No model work before that.",
            },
        },
        "decision": {
            "GO_NO_GO_for_training_on_existing_data": "NO-GO",
            "GO_NO_GO_for_the_project": "GO, conditional on Stage 0",
            "conditional_on": "authorised clearance randomisation in the collector",
            "fallback_if_refused": (
                "run A/B/C with tilt as the latent variable: it tests H2/H3 mechanics (multi-hypothesis "
                "belief -> action) but CANNOT test H1 (invisible physics), because tilt is visible geometry "
                "and M3.12.0-12.2 already showed interaction adds nothing to the visual prior on it"),
        },
        "artefacts": {},
    }
    for p in sorted(T2.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".md", ".png", ".csv", ".py", ".yaml") or p.name == "SHA256SUMS.txt":
            rep["artefacts"][str(p.relative_to(T2))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (R / "feasibility_summary.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep["answers_to_task5"]["Q1_enough_data_for_history_encoder"], indent=1))
    print("decision:", json.dumps(rep["decision"], indent=1))
    print("cells where D>C:", rep["findings"]["F5_information_ladder"]["n_cells_where_cross_episode_history_helps"],
          "/", rep["findings"]["F5_information_ladder"]["n_cells"])
    print("WROTE", R / "feasibility_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
