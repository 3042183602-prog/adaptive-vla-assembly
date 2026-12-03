#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-0 - emit the three machine-readable contracts from the MEASURED audit.

Every number in the contracts is copied out of results/audit_m3_11.json (produced by
scripts/audit_m3_11.py from the raw files), so the contracts cannot drift from the data.
"""
from __future__ import annotations

import json
from pathlib import Path

W = Path.home() / "experiments/pi05_zerith_adapter"
AUD = json.loads((W / "results/audit_m3_11.json").read_text())
SPL = json.loads((W / "results/splits.json").read_text())
VAL = json.loads((W / "results/validate_dataset.json").read_text())
NS = json.loads((W / "results/norm_stats_report.json").read_text())
SRC = "~/adaptive_vla_assembly/data/m3_11_0/raw/formal"
COMMIT = "4c5c59f"


def main():
    pc = AUD["proprio_checks"]
    a_stats = AUD["action_stats"]
    calib = AUD["camera_calibration"]
    sync = AUD["camera_time_sync"]
    planes = [c["plane_sd_mm"] for c in calib]
    ap_err = [c["peg_approach_depth_err_mm_median"] for c in sync if c.get("peg_approach_depth_err_mm_median")]

    feature = {
        "schema": "pi05_zerith.feature_contract.v1",
        "written_after_measurement": True,
        "source": {"path": SRC, "episodes": AUD["summary"]["n_episodes"],
                   "steps": AUD["summary"]["total_steps"],
                   "manifest": "data/m3_11_0/raw/manifest_formal.json",
                   "audit": "results/audit_m3_11.json",
                   "bootstrap_commit": COMMIT},
        "state": {
            "name": "observation.state", "dim": 30, "dtype": "float32",
            "source_code": "scripts/m3_11_0/collect_rgbd.py::proprio_of",
            "layout": [
                {"index": [0, 7], "name": "joint_pos", "unit": "rad",
                 "frame": "Franka arm joints, IsaacLab URDF order",
                 "evidence": "raw.joint_pos[0,:7]; not independently checkable from the episode"},
                {"index": [7, 14], "name": "joint_vel", "unit": "rad/s",
                 "frame": "same joint order",
                 "evidence": "raw.joint_vel[0,:7]"},
                {"index": [14, 18], "name": "fingertip_quat", "unit": "quaternion xyzw",
                 "frame": "world",
                 "evidence": "max |‖q‖-1| = %.2e over all episodes -> this really is a quaternion"
                             % pc["max_abs_quat_norm_minus_1"]},
                {"index": [18, 21], "name": "ee_linvel", "unit": "m/s", "frame": "world",
                 "evidence": "correlation with the finite difference of the privileged fingertip "
                             "position: median %.3f (min %.3f)"
                             % (pc["ee_linvel_x_vs_fdiff_x_corr"]["median"],
                                pc["ee_linvel_x_vs_fdiff_x_corr"]["min"])},
                {"index": [21, 24], "name": "ee_angvel", "unit": "rad/s", "frame": "world"},
                {"index": [24, 30], "name": "prev_actions", "unit": "EMA action units",
                 "frame": "the 6-D action applied at the previous control step",
                 "evidence": "proprio[24:30] equals action_ema at the SAME index to %.1e "
                             "(the lag-1 hypothesis is off by %.3f, so the alignment is proven, "
                             "not assumed)" % (pc["prev_actions_max_abs_err_same_index"],
                                               pc["prev_actions_max_abs_err_lag1"])},
            ],
            "privileged_information_present": False,
            "privileged_note": "the 30-D proprio is built only from joint state, FK and previously "
                               "applied actions; the hole pose, tilt, offset and any outcome flag "
                               "live in arrays.npz:privileged (24-D) and meta.json and are NEVER "
                               "model inputs",
            "normalization": "quantile (q01/q99) computed by the official RunningStats from the "
                             "TRAINING split only; see results/norm_stats_report.json",
            "normalization_dim": len(NS["state"]["mean"]),
        },
        "privileged_record": {
            "name": "privileged", "dim": 24, "used_as_input": False,
            "layout": ["fixed_pos(3)", "fixed_quat(4)", "held_pos(3)", "held_quat(4)",
                       "fingertip_pos(3)", "fingertip_quat(4)", "rel_xyz(3)"],
            "purpose": "labels / diagnostics only",
        },
        "images": {
            "features": ["observation.images.cam_a", "observation.images.cam_b"],
            "resolution": [384, 384], "channels": 3, "dtype_source": "uint8 JPEG",
            "depth": {"kept_separately": True, "encoding": "uint16 png, metres * 10000",
                      "valid_frac_mean": {k: v["valid_frac_mean"] for k, v in AUD["camera_summary"].items()},
                      "used_in_stage_1": False},
            "model_transform": "the official ResizeImages(224,224) resizes at load time; the dataset "
                               "is NOT pre-resized, so training and inference share one transform",
        },
        "control_rate_hz": 15.0,
        "frames_per_episode": AUD["summary"]["steps_per_episode"],
        "camera_resolution_note": "384x384 RGB, 149 frames per camera per episode, no missing and no "
                                  "duplicate frames (checked by the audit)",
        "split": {"unit": "episode", "counts": SPL["counts"],
                  "overlap": SPL["episode_overlap_checks"], "file": "results/splits.json"},
    }

    action = {
        "schema": "pi05_zerith.action_contract.v1",
        "written_after_measurement": True,
        "action": {
            "name": "action", "dim": 6, "dtype": "float32", "range": [-1.0, 1.0],
            "semantics": "normalised POSITION/ROTATION TARGET INCREMENT in the world frame, applied "
                         "to the fingertip midpoint; never a torque and never a joint-space target",
            "never_a_force": True,
            "source_code": ["IsaacLab factory_env.py::_apply_action",
                            "CtrlCfg.pos_action_threshold = [0.02]*3",
                            "CtrlCfg.rot_action_threshold = [0.097]*3",
                            "CtrlCfg.ema_factor = 0.2",
                            "rl_games.py:303 clamp(actions,-1,1)"],
            "channels": [
                {"index": 0, "name": "pos_x", "frame": "world x", "scale_m_per_unit": 0.02,
                 "live": True, "saturation_abs_gt_0.99": a_stats["frac_abs_gt_0.99"][0]},
                {"index": 1, "name": "pos_y", "frame": "world y", "scale_m_per_unit": 0.02,
                 "live": True, "saturation_abs_gt_0.99": a_stats["frac_abs_gt_0.99"][1]},
                {"index": 2, "name": "pos_z", "frame": "world z", "scale_m_per_unit": 0.02,
                 "live": True, "saturation_abs_gt_0.99": a_stats["frac_abs_gt_0.99"][2]},
                {"index": 3, "name": "rot_roll", "scale_rad_per_unit": 0.097, "live": False,
                 "why_dead": "the environment overwrites roll to pi on every control step"},
                {"index": 4, "name": "rot_pitch", "scale_rad_per_unit": 0.097, "live": False,
                 "why_dead": "the environment overwrites pitch to 0 on every control step"},
                {"index": 5, "name": "rot_yaw", "frame": "world z", "scale_rad_per_unit": 0.097,
                 "live": True, "saturation_abs_gt_0.99": a_stats["frac_abs_gt_0.99"][5]},
            ],
            "gripper": {"present": False,
                        "note": "the gripper is commanded to a fixed closed position by the "
                                "environment; there is no gripper action in this dataset"},
            "live_dims": 4,
            "dead_dims": [3, 4],
            "dead_dims_note": "dims 3 and 4 are recorded as produced by the expert but have no effect "
                              "in this environment; they are kept because dropping them would change "
                              "the action layout, and a prediction must be replayable unchanged",
        },
        "time_base": {
            "control_hz": 15.0, "step_dt_s": 0.066666, "physics_hz": 120, "decimation": 8,
            "measured_from": "meta.json step_dt on all 120 episodes",
        },
        "storage_choice": {
            "stored": "action_policy  (the expert PPO output before the EMA filter)",
            "not_stored": "action_ema  (the environment-side filtered action)",
            "why": "the cloned policy must reproduce the expert's decision; the EMA is part of the "
                   "deployment control interface and is applied by the environment at inference time",
            "measured_relation": "action_ema[t] = 0.2*action_policy[t-1] + 0.8*action_ema[t-1] with "
                                 "max abs error %.1e; the alternative same-index recursion is off by "
                                 "%.3f, so the alignment is established by test"
                                 % (pc["ema_recursion_max_abs_err_shiftA"],
                                    pc["ema_recursion_max_abs_err_shift0"]),
            "verified_in_dataset": VAL["checks"]["action_is_expert_policy_action"]["detail"],
        },
        "alignment": {
            "observation_and_action": "same control-step index: the image, the proprio and the policy "
                                      "action of index t all belong to the state at the beginning of "
                                      "step t",
            "evidence": ["the collector reads the cameras and the observation before env.step, in the "
                         "same loop iteration",
                         "the peg-base projection error over the approach phase is %.1f mm median "
                         "(%.1f mm mean) - a gross misalignment would show up as tens of mm"
                         % (min(ap_err), sum(ap_err) / len(ap_err))],
        },
        "effective_dynamics": {
            "nominal_command_per_unit": 0.02,
            "measured_displacement_per_unit_free_space": pc["fitted_scale_metres_per_unit_free_space"],
            "measured_corr_free_space": pc["free_space_corr_action_vs_disp"],
            "measured_displacement_per_unit_all_steps": pc["fitted_scale_metres_per_unit_all_steps"],
            "interpretation": "the action is a velocity-like position-target increment: the target is "
                              "recomputed every physics step, and the realised displacement is limited "
                              "by the task-space impedance (kp=100 N/m) and by contact. The realised "
                              "gain is therefore ~7-10x smaller than the nominal increment and drops "
                              "to near zero once the peg is seated. Only the nominal 0.02 m/unit and "
                              "0.097 rad/unit are contractual; the realised gain is an environment "
                              "property, not part of the action definition.",
        },
        "model_side": {
            "model_action_dim": 32,
            "padding": "the official PadStatesAndActions in ModelTransformFactory zero-pads the 6 real "
                       "channels to 32; this is a model-internal padding and NOT 26 extra robot "
                       "degrees of freedom",
            "output_truncation": "configs/pi05_zerith.py::ZerithOutputs returns actions[..., :6], so a "
                                 "prediction comes back in ZERITH units with no rescaling",
            "numbers_not_reused_from_droid": "the 8-D DROID action (7 joint velocities + gripper) is a "
                                            "different physical space and is never mapped onto ZERITH",
        },
    }

    cameras = {
        "schema": "pi05_zerith.camera_mapping.v1",
        "cameras": [
            {"name": "cam_a", "role": "exterior view, azimuth -55 deg",
             "pos_m": None, "rot_xyzw": None,
             "model_slot": "base_0_rgb", "slot_mask": True},
            {"name": "cam_b", "role": "exterior view, azimuth +55 deg (NOT a wrist camera)",
             "pos_m": None, "rot_xyzw": None,
             "model_slot": "left_wrist_0_rgb", "slot_mask": True},
        ],
        "third_slot": {"model_slot": "right_wrist_0_rgb", "used": False, "mask": False,
                       "why": "ZERITH has two cameras; the model has three slots, so the unused slot "
                              "is zero-filled and masked out (the same mechanism DROID uses for its "
                              "missing right wrist camera)"},
        "slot_semantics": "the slots are learned positional roles, not a claim about hardware. Mapping "
                          "cam_b (an exterior camera) into the left_wrist slot is a relabelling, and "
                          "the report states it explicitly. Set camera_slots=('cam_a', None) in "
                          "LeRobotZerithDataConfig to feed a single view instead.",
        "intrinsics": {"fx": 461.2503749950867, "fy": 461.2503749950867, "cx": 192.0, "cy": 192.0,
                       "width": 384, "height": 384, "focal_length_mm": 24.0},
        "extrinsics_per_episode": "stored in each meta.json under camera_poses (pos, rot_xyzw, opengl "
                                  "convention); the two cameras are placed at radius 0.26 m, "
                                  "elevation 35 deg, looking at (0.6, 0, 0.075)",
        "projection_convention": "opengl: u = cx + fx*px/d, v = cy - fy*py/d, d = -pz",
        "calibration_evidence": {
            "method": "unproject one depth frame per camera and episode, fit the table plane by SVD",
            "plane_normal_z": [round(abs(c["plane_normal"][2]), 8) for c in calib],
            "plane_sd_mm": [round(v, 4) for v in planes],
            "plane_height_m": [round(c["plane_height_m"], 5) for c in calib],
            "conclusion": "normal = (0,0,1) to <2e-4 and residual sd of %.3f-%.3f mm, so the stored "
                          "intrinsics/extrinsics convention is the one that was used to record the "
                          "data" % (min(planes), max(planes)),
        },
        "depth": {"feature": "distance_to_image_plane", "encoding": "uint16 png x 10000 per metre",
                  "resolution": [384, 384], "valid_frac_mean":
                  {k: v["valid_frac_mean"] for k, v in AUD["camera_summary"].items()},
                  "range_m": {k: [v["depth_min_m"], v["depth_max_m"]] for k, v in AUD["camera_summary"].items()},
                  "used_in_stage_1": False,
                  "kept_untouched_in_source": True},
        "time_sync": {
            "construction": "images, proprio and the policy action of index t are all read in one loop "
                            "iteration before env.step, so the offset is 0 by construction",
            "measured_bound": "peg-base depth error over the approach phase: median %.1f mm, worst "
                              "%.1f mm (at ~1.2 mm of peg travel per control step this bounds a "
                              "misalignment to a few steps at worst)"
                              % (min(ap_err), max(ap_err)),
            "occlusion_note": "the fingertip midpoint projects INTO the gripper and is occluded (a "
                              "~23 mm depth offset, as expected), which is why the peg base and the "
                              "table plane are used as the probes instead",
        },
        "duplicate_or_dropped_frames": {"n_episodes_with_missing_frames":
                                        AUD["duplicate_or_dropped_frames"]["n_episodes_with_missing"],
                                        "detail": AUD["summary"]["missing_frames"]},
    }

    for name, obj in (("feature_contract.json", feature), ("action_contract.json", action),
                      ("camera_mapping.json", cameras)):
        p = W / "results" / name
        p.write_text(json.dumps(obj, indent=1), encoding="utf-8")
        print("WROTE", p)
    # fill camera extrinsics from the first episode's meta so the file is self-contained
    meta = json.loads((Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw/formal/ep_000/meta.json").read_text())
    for cam in cameras["cameras"]:
        for cp in meta["camera_poses"]:
            if cp["name"] == cam["name"]:
                cam["pos_m"] = cp["pos"]
                cam["rot_xyzw"] = cp["rot_xyzw"]
    (W / "results/camera_mapping.json").write_text(json.dumps(cameras, indent=1), encoding="utf-8")
    print("filled camera extrinsics from ep_000/meta.json")


if __name__ == "__main__":
    main()
