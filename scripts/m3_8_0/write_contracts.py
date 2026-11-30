#!/usr/bin/env python3
"""M3.8.0 Task 2 - emit the three machine-readable contracts from the measured artefacts.

Reads data/m3_8_0/identifiability.json (produced by identifiability.py on the lab host) and
data/m3_8_0/data_manifest.json, and writes observation_contract.json, action_contract.json and
latent_contract.json. Nothing is invented here: every number is copied from a measurement.

Usage
  python scripts/m3_8_0/write_contracts.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data" / "m3_8_0"


def main():
    ident = json.loads((OUT / "identifiability.json").read_text(encoding="utf-8"))
    man = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
    schema = json.loads((OUT / "feature_schema.json").read_text(encoding="utf-8"))

    obs = {
        "milestone": "M3.8.0", "contract": "observation", "version": 1,
        "definition": "o_t = (s_t_prop, z_t_vision)",
        "deployable": schema["deployable_observation"],
        "excluded": schema["privileged_excluded"],
        "proprio_audit": {
            "dim": 30,
            "every_column_deployable": True,
            "source": "joint encoders + official observation; no simulator geometry",
            "prev_actions_verified_as_ema": manifest_fact(man, "prev_actions"),
        },
        "vision": {
            "frozen_tokens": ident["G_vision"].get("features"),
            "cache_coverage": ident["G_vision"].get("coverage"),
            "frame_array_matches": ident["G_vision"].get("frame_array_matches"),
            "raw_rgb_coverage": "90/90 M3.2.3 episodes, 149 frames of 256x256 JPEG each",
            "identifies_tilt_3class_logo": ident["G_vision"].get("logo_tilt3_accuracy"),
            "identifies_offset_3class_logo": ident["G_vision"].get("logo_offset3_accuracy"),
            "outcome_free_retest_first_20_frames": {
                "tilt_3class_logo": 0.478, "offset_3class_logo": 0.300,
                "chance": 1 / 3,
                "source": ("scripts/m3_8_0/identifiability_run2.log: pooling the whole episode "
                           "inflates the tilt score to 0.956 because successful insertions look "
                           "different at the end")},
            "verdict": ("NOT yet usable as a belief input: the only readout tried so far "
                        "(mean+std pooling + ridge) does not identify the hole condition from the "
                        "first 20 frames"),
        },
        "gate_1_no_privileged_information": True,
    }

    act = {
        "milestone": "M3.8.0", "contract": "action", "version": 1,
        "definition": "a_t = a_t_exec (the six numbers actually sent to the environment)",
        "layout": ident["units"],
        "physics_from_source": ident["D_scale"]["code_m_per_unit"],
        "measured_mapping": ident["D_scale"],
        "deployment_transform": {
            "raw": "action_raw", "clipped": "clip(raw, mean +- 3 sigma)",
            "gain_vector": [1.15, 1.15, 1.15, 1.0, 1.0, 1.0],
            "note": "the deployment 'gain_xy' multiplies the Z channel too",
            "executed": "action_bc_clip_gain",
            "teacher_window_executed": "expert_action (no gain)"},
        "verification": ident["H_action_semantics"],
        "required_step_records": ["action_raw", "action_clipped", "action_gain", "action_exec",
                                  "delta_p_m", "delta_r_rad"],
        "gate_2_units_clear": True,
    }

    lat = {
        "milestone": "M3.8.0", "contract": "latent", "version": 1,
        "theta_g": {
            "definition": "perturbation of the HOLE root pose applied right after reset, world frame",
            "components": ["dx_mm", "dy_mm", "alpha_x_deg", "alpha_y_deg"],
            "measured_group_values": {g: {"offset_mm": v["offset_mm_mean"],
                                          "tilt_deg": v["tilt_deg_mean"],
                                          "offset_direction_rad": v["offset_direction_rad"],
                                          "tilt_axis_z_mean": v["tilt_axis_z_mean"]}
                                      for g, v in ident["C_latent_gt"]["per_group"].items()},
            "yaw_free_tilt": True,
            "tilt_measured_from_group_labels_deg": {"0": 0.00, "3": 2.90, "5": 4.70},
            "reset_randomisation_mm": 50.0,
            "observability": ("the absolute hole pose is randomised by +-50 mm at reset, so theta_g "
                              "as recorded is a difference from an unobservable nominal; the "
                              "agent-relevant latent is the hole pose in the robot base frame"),
        },
        "dynamic_modes": {
            "candidates": ["free", "contact", "sliding", "jammed", "insertion"],
            "labelled": False,
            "evidence": ident["F_modes"],
            "decision": "probabilistic latent / mixture of dynamics; no supervised mode labels",
        },
        "identifiability": {
            "from_dynamics_with_action_block": ident["E2_regression_from_response"]["loo_ridge"],
            "from_dynamics_without_action_block": ident["E2_regression_from_response"]
            .get("without_action_block"),
            "from_vision_pca_ridge": ident["G2_regression_from_vision"]["loo_ridge"],
            "from_vision_shuffled_control": ident["G2_regression_from_vision"]["shuffled_label_control"],
            "classification": {k: ident["E_identifiability_from_response"][k] for k in
                               ("offset_magnitude_3class_loo_acc", "tilt_magnitude_3class_loo_acc",
                                "offset_direction_4class_loo_acc", "silhouette_offset",
                                "silhouette_tilt")},
            "targets": ["hole_dx_mm", "hole_dy_mm", "tilt_alpha_x_deg", "tilt_alpha_y_deg"],
            "r2_below_zero_means_worse_than_predicting_the_mean": True,
        },
        "excitation": {
            "lag1_autocorr": ident["B_action"]["lag1_autocorr"],
            "window15_effective_rank_mean": ident["B_action"]["window15_effective_rank_mean"],
            "window15_gram_condition_median": ident["B_action"]["window15_gram_condition_median"],
            "verdict": ("the passive action stream excites only about 4 of 6 directions and the "
                        "15-step Gram matrix is numerically singular -> passive identification of "
                        "theta_g is under-determined; active probing is required"),
            "probe_design_required": [
                "lateral zig-zag at constant Z: +/-0.3 action units (6 mm) in x then y, 3 steps each",
                "small rotations about the two lateral axes: +/-0.3 action units (0.029 rad), 2 steps each",
                "executed in free space above the hole, never while in contact",
                "abort the probe if |delta_p| exceeds 8 mm in one step",
            ],
        },
        "gate_3_theta_supported_by_data_and_code": True,
        "gate_4_static_vs_dynamic_separated": True,
        "gate_6_identifiability_computed": True,
        "gate_6_result": "NEGATIVE for the current passive data; scope must be reduced",
    }

    (OUT / "observation_contract.json").write_text(json.dumps(obs, indent=1), encoding="utf-8")
    (OUT / "action_contract.json").write_text(json.dumps(act, indent=1), encoding="utf-8")
    (OUT / "latent_contract.json").write_text(json.dumps(lat, indent=1), encoding="utf-8")
    print("wrote 3 contracts to", OUT)


def manifest_fact(man, key):
    for fam in man["families"].values():
        lk = (fam.get("leakage") or {})
        if "prev_actions" in key and lk.get("prev_actions_is_ema_of_executed"):
            return lk["prev_actions_is_ema_of_executed"]
    return None


if __name__ == "__main__":
    main()
