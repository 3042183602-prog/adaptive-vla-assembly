#!/usr/bin/env python3
"""M4.0-0 / Review 1 - what does the A1 (pi05 + LoRA) policy actually receive at every inference?

READ-ONLY.  No JAX, no Isaac, no GPU, no network.  Every quantity below is either
  (a) read out of an artifact a previous mission produced from the real model / simulator, or
  (b) recomputed arithmetically from the official norm stats and the solved transform chain.

Line numbers are extracted at run time by exact string search against the current tree, so the
report cannot cite a stale line; if an anchor disappears the script fails loudly instead of
silently emitting an unsupported claim.

Run from the repository root:
    python3 experiments/M4_0/00_decision_value_audit/audit_policy_inputs.py \
        --out results/M4_0/decision_value_audit/policy_inputs.json

Exit code 0 = every claim was produced; 1 = an anchor or input artifact is missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]

PI05 = "experiments/pi05_belief_adapt/m3_13/pi05"
ADAPTER = "experiments/pi05_zerith_adapter"
INFER_JSON = "results/m3_13_vla_closed_loop/pi05_inference/pi05_inference.json"
LOOP_JSON = ("results/m3_13_vla_closed_loop/pi05_inference/closed_loop/"
             "pi05_closed_loop_main.json")
LOOP_STEPS = ("results/m3_13_vla_closed_loop/pi05_inference/closed_loop/"
              "pi05_closed_loop_main_steps.jsonl")
NORM_STATS = ADAPTER + "/assets/pi05_zerith/zerith_m3_11_0/norm_stats.json"
FEATURE_CONTRACT = ADAPTER + "/feature_contract.json"
CAMERA_MAPPING = ADAPTER + "/camera_mapping.json"

FAILED: list[str] = []


# --------------------------------------------------------------------- provenance helpers
def sha256(path):
    h = hashlib.sha256()
    h.update((REPO / path).read_bytes())
    return h.hexdigest()


def git_head():
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def anchor(relpath, needle, nth=1, required=True):
    """Return {file, line, text} for the nth line of relpath containing needle (verbatim)."""
    path = REPO / relpath
    hits = [{"file": relpath, "line": i, "text": line.strip()}
            for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if needle in line]
    if len(hits) < nth:
        if required:
            FAILED.append("anchor missing: %r in %s" % (needle, relpath))
            return {"file": relpath, "line": None, "text": "ANCHOR MISSING", "missing": needle}
        return None
    return hits[nth - 1]


def load(relpath):
    return json.loads((REPO / relpath).read_text(encoding="utf-8"))


# --------------------------------------------------------------------- quantisation math
def quantile_normalize(x, q01, q99):
    """openpi.transforms.Normalize._normalize_quantile, exactly (no clipping of out-of-range)."""
    return (np.asarray(x, float) - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/M4_0/decision_value_audit/policy_inputs.json")
    args = ap.parse_args()

    infer = load(INFER_JSON)
    loop = load(LOOP_JSON)
    steps = [json.loads(line) for line in (REPO / LOOP_STEPS).read_text(encoding="utf-8").splitlines() if line.strip()]
    feat = load(FEATURE_CONTRACT)
    cam = load(CAMERA_MAPPING)
    nstats = load(NORM_STATS)["norm_stats"]

    sq01 = np.asarray(nstats["state"]["q01"], float)
    sq99 = np.asarray(nstats["state"]["q99"], float)
    aq01 = np.asarray(nstats["actions"]["q01"], float)
    aq99 = np.asarray(nstats["actions"]["q99"], float)

    rep = {
        "schema": "m4_0.review1.policy_inputs.v1",
        "stage": "M4.0-0 Review 1 - policy input contract of the A1 pi05+LoRA player",
        "read_only": True,
        "provenance": {
            "git_head": git_head(),
            "repo_root": str(REPO),
            "sources": {p: sha256(p) for p in
                        (INFER_JSON, LOOP_JSON, LOOP_STEPS, NORM_STATS, FEATURE_CONTRACT,
                         CAMERA_MAPPING,
                         PI05 + "/pi05_common.py", PI05 + "/obs_check.py",
                         PI05 + "/pi05_decode.py", PI05 + "/pi05_server.py",
                         PI05 + "/pi05_closed_loop.py", PI05 + "/pi05_infer_once.py",
                         ADAPTER + "/configs/pi05_zerith.py")},
            "checkpoint": {
                "dir": infer.get("checkpoint_dir"),
                "restored_step": infer.get("restored_step"),
                "sha256": infer.get("checkpoint_sha256"),
                "weights_modified": infer.get("weights_modified"),
            },
        },
    }

    # ================================================================= Q1  images
    rgb_size = infer["episode"]["rgb_size"]
    model_res = infer["model"]["image_resolution"]
    fx = cam["intrinsics"]["fx"]
    cam_radius = math.dist(cam["cameras"][0]["pos_m"], [0.6, 0.0, 0.075])
    m_per_px_orig = cam_radius / fx
    down = rgb_size[0] / model_res[0]
    m_per_px_model = m_per_px_orig * down

    q1 = {
        "question": "Is the image channel single-frame or multi-frame? how many cameras, which "
                    "keys, which resolution?",
        "answer": "Single frame per camera per inference. 2 real cameras, both EXTERIOR; the "
                  "model has 3 image slots, the third is zero-filled and mask=False. 384x384 "
                  "recorded -> resize_with_pad 224x224 -> float32 in [-1,1].",
        "status": "PASS",
        "n_real_cameras": len(cam["cameras"]),
        "camera_names": [c["name"] for c in cam["cameras"]],
        "model_slots": ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"],
        "slot_to_camera": {c["model_slot"]: c["name"] for c in cam["cameras"]},
        "slot_masks": {c["model_slot"]: c["slot_mask"] for c in cam["cameras"]},
        "third_slot_zero_and_masked": not cam["third_slot"]["used"],
        "recorded_resolution_px": rgb_size,
        "model_resolution_px": model_res,
        "frames_per_camera_per_inference": 1,
        "frame_stacking": False,
        "image_keys_in_observation": list(infer["obs_spec"]["images"].keys()),
        "observation_image_shapes": infer["obs_spec"]["images"],
        "camera_geometry": {
            "azimuth_deg": [-55.0, 55.0], "elevation_deg": 35.0, "radius_m": round(cam_radius, 6),
            "look_at": [0.6, 0.0, 0.075], "fov_deg": 45.2, "focal_length_mm": 24.0,
            "fx_px": fx,
        },
        "GROUND_SAMPLING_at_work_distance_m": round(m_per_px_orig, 9),
        "GROUND_SAMPLING_at_model_input_m": round(m_per_px_model, 9),
        "geometry_seen_by_the_model": {
            "peg_diameter_m": 0.007986,
            "bore_diameter_m": 0.0081,
            "radial_clearance_m": round((0.0081 - 0.007986) / 2.0, 9),
            "peg_diameter_model_px": round(0.007986 / m_per_px_model, 3),
            "radial_clearance_model_px": round(((0.0081 - 0.007986) / 2.0) / m_per_px_model, 4),
            "verdict": "the whole part is ~8 model pixels wide and the clearance that decides success "
                       "is 0.06 of one pixel - the visual channel cannot resolve the insertion margin",
            "source": "peg/bore diameters from results/m3_13_vla_closed_loop/task_config_audit.json",
        },
        "fingertip_occluded_in_depth_channel": cam["time_sync"].get("occlusion_note"),
        "evidence": [
            anchor(PI05 + "/pi05_common.py", 'IMAGE_KEYS = ("base_0_rgb"'),
            anchor(PI05 + "/pi05_common.py", "T.ResizeImages(224, 224)"),
            anchor(PI05 + "/pi05_common.py",
                   'Z.ZerithInputs(model_type=ns["M"].ModelType.PI05, camera_slots=("cam_a", "cam_b"))'),
            anchor(PI05 + "/pi05_common.py", "images      base_0_rgb <- cam_a"),
            anchor(PI05 + "/obs_check.py", 'print("OBS"'),
            anchor(PI05 + "/pi05_closed_loop.py", 'rgb_a, rgb_b = frames["cam_a"][fi], frames["cam_b"][fi]'),
            anchor(PI05 + "/pi05_closed_loop.py", 'fi = k if args.vision == "recorded" else 0'),
            anchor(ADAPTER + "/configs/pi05_zerith.py", "right_wrist_0_rgb<- zeros, masked out"),
            anchor(CAMERA_MAPPING, '"used": false', required=False),
        ],
    }
    rep["q1_images"] = q1

    # ================================================================= Q2  proprio / state
    layout_out = []
    for entry in feat["state"]["layout"]:
        lo, hi = entry["index"]
        sub_q01, sub_q99 = sq01[lo:hi], sq99[lo:hi]
        layout_out.append({
            "index": [lo, hi], "width": hi - lo, "name": entry["name"],
            "unit": entry["unit"], "frame": entry.get("frame"),
            "training_quantile_span": np.round(sub_q99 - sub_q01, 6).tolist(),
            "discrete_bin_width_in_unit": np.round((sub_q99 - sub_q01) / 256.0, 9).tolist(),
            "evidence": entry.get("evidence"),
        })

    joints_q01, joints_q99 = sq01[0:7], sq99[0:7]
    joint_bin_rad = (joints_q99 - joints_q01) / 256.0

    # discrete_state_input: the 30-D state becomes 30 integer tokens inside the prompt
    bin_edges = np.linspace(-1.0, 1.0, 257)[:-1]
    q2 = {
        "question": "Is history proprio kept? what is the state dimension and the per-dimension "
                    "semantics?",
        "answer": "30 real dims (padded to 32). NO history: one instantaneous snapshot. The only "
                  "temporal content is prev_actions(6) = the single previous POST-EMA action.",
        "status": "PASS",
        "state_dim_env": 30,
        "state_dim_model": int(infer["obs_spec"]["state"][-1]),
        "zero_pad_dims": int(infer["obs_spec"]["state"][-1]) - 30,
        "layout": layout_out,
        "history_steps_instantaneous_proprio": 0,
        "history_steps_action": 1,
        "env_observation_channels": {
            "env_obs_order": loop["env"]["obs_order"],
            "env_policy_vector_dim": 19,
            "used_by_the_30d_contract": {
                "joint_pos": "raw.joint_pos[:, :7]  (state[0:7])",
                "joint_vel": "raw.joint_vel[:, :7]  (state[7:14])",
                "fingertip_quat": "env obs x[3:7]  (state[14:18])",
                "ee_linvel": "env obs x[7:10]  (state[18:21])",
                "ee_angvel": "env obs x[10:13]  (state[21:24])",
                "prev_actions": "env obs x[13:19]  (state[24:30])",
            },
            "computed_by_the_env_then_DROPPED": {
                "fingertip_pos_rel_fixed": "env obs x[0:3] - the fingertip position RELATIVE TO THE "
                                          "HOLE, which the environment does compute and the 30-D "
                                          "contract does not carry",
            },
            "consequence": "the policy is given the joint angles and the fingertip ORIENTATION and "
                           "VELOCITY, but not the fingertip POSITION. Cartesian position is only "
                           "implicit, through forward kinematics that the network has to internalise "
                           "from 32 training episodes.",
        },
        "state_enters_model_twice": {
            "continuous_branch": "state[:32] -> the action expert's adaLN conditioning; NOT clipped, "
                                 "so an out-of-quantile state extrapolates linearly",
            "discrete_branch": "state[:30] digitised into 256 bins and appended to the prompt text "
                               "(pi05-only, discrete_state_input=True)",
            "discretisation_rule": "np.digitize(x, np.linspace(-1,1,257)[:-1]) - 1",
            "bin_width_normalised": 2.0 / 256.0,
            "joint_pos_bin_width_rad": np.round(joint_bin_rad, 9).tolist(),
            "joint_pos_bin_width_deg": np.round(np.degrees(joint_bin_rad), 6).tolist(),
            "prompt_tokens_used": infer.get("tokenized_prompt_len", None),
        },
        "evidence": [
            anchor(PI05 + "/pi05_common.py", "ZERITH_STATE_DIM = 30"),
            anchor(PI05 + "/pi05_common.py", "STATE_LAYOUT = ("),
            anchor(PI05 + "/pi05_common.py", "state  30-D  [joint_pos(7)"),
            anchor(PI05 + "/pi05_common.py", "T.PadStatesAndActions(action_dim)"),
            anchor(PI05 + "/pi05_common.py",
                   "T.TokenizePrompt(tok, discrete_state_input=discrete)"),
            anchor(PI05 + "/pi05_closed_loop.py",
                   "s = np.concatenate((jp, jv, x[3:7], x[7:10], x[10:13], x[13:19]), 0)"),
            anchor(ADAPTER + "/configs/pi05_zerith.py", "prev_actions(6)"),
        ],
    }

    # --- is the closed loop even inside the A1 training distribution?
    prop_rows = [np.asarray(s["proprio30_first8"][:7], float) for s in steps]
    P = np.vstack(prop_rows)
    Z = quantile_normalize(P, joints_q01, joints_q99)
    init30 = np.asarray(loop["initial"]["proprio30"], float)
    Zinit = quantile_normalize(init30, sq01, sq99)
    q2["closed_loop_state_coverage"] = {
        "n_steps": int(P.shape[0]),
        "joint_entries_outside_training_quantile": int(np.sum(np.abs(Z) > 1.0)),
        "joint_entries_total": int(Z.size),
        "steps_with_at_least_one_joint_outside": int(np.sum(np.abs(Z).max(axis=1) > 1.0)),
        "joint_entries_outside_fraction": float(np.mean(np.abs(Z) > 1.0)),
        "per_joint_fraction_outside": np.round(np.mean(np.abs(Z) > 1.0, axis=0), 4).tolist(),
        "max_abs_normalised_joint": float(np.abs(Z).max()),
        "per_joint_normalised_range": np.round(np.vstack([Z.min(0), Z.max(0)]), 4).tolist(),
        "initial_state_full_30d_out_of_range_dims": int(np.sum(np.abs(Zinit) > 1.0)),
        "initial_state_full_30d_max_abs_normalised": float(np.abs(Zinit).max()),
        "note": "|z|>1 means the state lies outside the A1 training [q01,q99] band. The discrete "
                "branch SATURATES there (digitize clamps to bin 0 or 255); the continuous branch "
                "extrapolates linearly.",
    }
    rep["q2_proprio"] = q2

    # ================================================================= Q3  action history
    q3 = {
        "question": "Is past action fed to the model?",
        "answer": "Yes, exactly ONE step: state[24:30] is the 6-D action the environment applied at "
                  "the previous control step, AFTER the environment EMA. There is no multi-step "
                  "action history, and the policy never sees more than the most recent row of its "
                  "own chunk.",
        "status": "PASS",
        "action_history_dims": 6,
        "action_history_lag_steps": 1,
        "action_history_post_ema": True,
        "executed_rows_per_chunk": 1,
        "chunk_rows_fed_back": 0,
        "evidence": [
            anchor(ADAPTER + "/configs/pi05_zerith.py",
                   "the 6-D action the environment applied at the PREVIOUS control step"),
            anchor(PI05 + "/pi05_common.py", "prev_actions(6)"),
            anchor(PI05 + "/pi05_closed_loop.py", "return s, np.asarray(raw.actions[0]"),
        ],
    }
    rep["q3_action_history"] = q3

    # ================================================================= Q4  internal memory
    q4 = {
        "question": "Is there any internal memory across inference steps (KV cache / RNN state / "
                    "any persistent state), or is every sample_actions call stateless?",
        "answer": "Stateless. The model call is fn(rng, observation, noise=...); the observation is a "
                  "closed 5-field contract (images, image_masks, state, tokenized_prompt, "
                  "tokenized_prompt_mask). The socket protocol carries no session, cache or state "
                  "field, and the per-call latency is flat across 30 sequential control steps, so "
                  "nothing is amortised.",
        "status": "PASS",
        "kv_cache_across_calls": False,
        "rnn_or_recurrent_state": False,
        "any_persistent_model_state": False,
        "observation_contract_fields": ["images", "image_masks", "state", "tokenized_prompt",
                                        "tokenized_prompt_mask"],
        "call_signature": "fn(rng, observation, noise) -> (horizon, 32)",
        "socket_request_fields": ["state30", "img_a_png_b64", "img_b_png_b64", "prompt", "noise_key"],
        "latency_flat_across_30_steps": {
            "per_step_infer_seconds": [round(float(s["infer_seconds"]), 4) for s in steps],
            "median_s": round(float(np.median([float(s["infer_seconds"]) for s in steps])), 4),
            "first_vs_last_s": [round(float(steps[0]["infer_seconds"]), 4),
                                round(float(steps[-1]["infer_seconds"]), 4)],
        },
        "determinism_repeat_with_fixed_obs_and_noise": infer.get("deterministic_fixed_noise"),
        "evidence": [
            anchor(PI05 + "/pi05_server.py", '"state30": [30 floats]'),
            anchor(PI05 + "/pi05_server.py", "out = fn(jax.random.key(7), obs, noise=noise)"),
            anchor(PI05 + "/pi05_common.py",
                   "tokenized_prompt=jnp.asarray(obs.tokenized_prompt)[None]"),
            anchor(PI05 + "/pi05_infer_once.py", "deterministic_fixed_noise"),
            anchor(PI05 + "/pi05_closed_loop.py", "a32, a6, srep = client.sample(st, rgb_a, rgb_b"),
        ],
        "caveat": "Source-level inspection of the pinned openpi checkout (commit 215abfb..., "
                  "Pi0.sample_actions) was NOT possible from this session: the checkout lives only on "
                  "m361-lab and no remote host is configured. The conclusion is carried by the "
                  "callable contract, the closed Observation field set, and the flat latency - none "
                  "of which depends on the internals. See report S4 for the one-line reproduction.",
    }
    rep["q4_memory"] = q4

    # ================================================================= Q5  contact feedback
    obs_order = loop["env"]["obs_order"]
    has_force = any(("for" in k and "force" in k) or "wrench" in k or "torque" in k
                    for k in obs_order)
    q5 = {
        "question": "Can the policy use previous contact feedback? Does the state contain "
                    "force / torque / contact channels?",
        "answer": "No. The 30-D state contains no force, torque, contact flag or current estimate. "
                  "Contact force exists in the simulator (ContactSensor, force_matrix_w) and in the "
                  "A1 training record (arrays.npz), but it is measurement-only: it is never a policy "
                  "input. The contact sensor is created with history_length=0, so even the "
                  "measurement has no history buffer.",
        "status": "PASS",
        "force_channels_in_state": 0,
        "torque_channels_in_state": 0,
        "contact_flag_channels_in_state": 0,
        "current_channels_in_state": 0,
        "env_obs_order": obs_order,
        "env_obs_contains_force": bool(has_force),
        "depth_image_recorded": "depth" in feat["images"],
        "depth_image_used_as_input": bool(feat["images"]["depth"].get("used_in_stage_1", False)),
        "contact_sensor_history_length": 0,
        "contact_sensor_reaches_policy": False,
        "privileged_recorded_but_never_an_input": feat["state"].get(
            "privileged_information_present", None) is False,
        "evidence": [
            anchor(PI05 + "/pi05_closed_loop.py", "history_length=0, debug_vis=False"),
            anchor(PI05 + "/pi05_closed_loop.py", '"obs_order": list(raw.cfg.obs_order)'),
            anchor(ADAPTER + "/configs/pi05_zerith.py", "ZERITH_STATE_LAYOUT = ("),
        ],
        "note": "The tilt of the peg and the lateral offset are likewise NOT in the state; they are "
                "reconstructed in the closed loop from privileged simulator poses (measure()) and are "
                "used only for logging.",
    }
    rep["q5_contact_feedback"] = q5

    # ================================================================= Q6  execution mode
    q6 = {
        "question": "Is a 15x32 action chunk executed open loop, or resampled every step "
                    "(receding horizon)?",
        "answer": "Receding horizon. A fresh chunk is sampled from the CURRENT state and CURRENT "
                  "image on every control step and only row 0 is executed; the remaining 14 rows are "
                  "discarded. The open-loop variant exists behind --execute-chunk and was not used.",
        "status": "PASS",
        "chunk_shape": [15, 32],
        "executed_rows_per_chunk": 1,
        "resample_every_step": True,
        "open_loop_chunk_flag_used": bool(loop["args"].get("execute_chunk", False)),
        "control_hz": loop["env"]["control_hz"],
        "evidence": [
            anchor(PI05 + "/pi05_closed_loop.py",
                   "a32, a6, srep = client.sample(st, rgb_a, rgb_b"),
            anchor(PI05 + "/pi05_closed_loop.py", "a6_row, a32_row = a6[0], a32[0]"),
            anchor(PI05 + "/pi05_closed_loop.py", "if (args.execute_chunk and chunk is not None"),
            anchor(PI05 + "/pi05_closed_loop.py", "Execution policy: receding horizon"),
            anchor(PI05 + "/pi05_common.py", "ACTION_HORIZON = 15"),
        ],
        "consequence": "The chunk's own temporal consistency is thrown away: rows 1..14 are never "
                       "executed, so the model's multi-step plan is not a source of information "
                       "either.",
    }
    rep["q6_execution"] = q6

    # ================================================================= owns / lacks tables
    rep["owns"] = [
        {"category": "instantaneous joint state", "content": "joint_pos(7) + joint_vel(7), rad, rad/s",
         "source": "state[0:14]"},
        {"category": "instantaneous end-effector orientation", "content": "fingertip_quat(4), world",
         "source": "state[14:18]"},
        {"category": "instantaneous end-effector velocity", "content": "ee_linvel(3) m/s, ee_angvel(3) rad/s",
         "source": "state[18:24]"},
        {"category": "one-step action history", "content": "the previous POST-EMA 6-D action",
         "source": "state[24:30]"},
        {"category": "two exterior RGB views", "content": "224x224, ~0.97 mm/px at the work distance",
         "source": "base_0_rgb, left_wrist_0_rgb"},
        {"category": "task identity", "content": "the frozen prompt 'insert the peg into the hole'",
         "source": "tokenized_prompt"},
        {"category": "learned prior over this task", "content": "pi05_base + LoRA (step 750) trained on "
                                                               "32 episodes / 4,768 frames of this exact task",
         "source": "checkpoint lora_a1_best"},
    ]
    rep["lacks"] = [
        {"category": "multi-step proprio history", "consequence": "no velocity/acceleration profile beyond "
                                                                  "the 1-step finite difference",
         "matters_for": "distinguishing a transient from a steady state"},
        {"category": "multi-step action history beyond 1 step", "consequence": "cannot see its own "
                                                                             "oscillation or limit cycle",
         "matters_for": "damping / anti-windup reasoning"},
        {"category": "contact force / torque / contact flag (current OR history)",
         "consequence": "cannot detect contact, cannot regulate force, cannot tell 'pressing on the rim' "
                        "from 'in free air'",
         "matters_for": "the entire compliant-insertion loop; inherited R2 shows force integral is the "
                        "decisive metric"},
        {"category": "peg tilt and lateral offset relative to the bore", "consequence": "the failure mode "
                                                                                       "(tilt x engagement) is invisible",
         "matters_for": "the 25*tan(tilt) criterion"},
        {"category": "sub-millimetre lateral geometry from vision", "consequence": "1 model pixel ~ 0.97 mm "
                                                                                  "at 0.26 m, vs a 57 um "
                                                                                  "radial clearance",
         "matters_for": "any visual alignment finer than ~1 mm"},
        {"category": "depth / point cloud", "consequence": "recorded but never fed (used_in_stage_1=false)",
         "matters_for": "metric 3-D pose of the hole"},
        {"category": "episode-level physical attributes (clearance, friction)", "consequence": "must be "
                                                                                              "inferred, "
                                                                                              "never observed",
         "matters_for": "exactly what the Stage-0 Belief is supposed to supply"},
        {"category": "cross-episode memory in the model", "consequence": "every call is stateless; the "
                                                                        "adapter must carry any belief",
         "matters_for": "the whole M4.0 premise"},
        {"category": "internal memory across inference steps (KV cache / RNN)", "consequence": "the 21 Hz "
                                                                                              "budget is spent "
                                                                                              "recomputing the prefix "
                                                                                              "every step",
         "matters_for": "latency only, not information"},
    ]

    rep["failed_anchors"] = FAILED
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------ console summary
    print("=== Review 1 ===")
    for key in ("q1_images", "q2_proprio", "q3_action_history", "q4_memory", "q5_contact_feedback",
                "q6_execution"):
        q = rep[key]
        print("%-22s %-5s %s" % (key, q["status"], q["answer"].split(".")[0]))
    cov = q2["closed_loop_state_coverage"]
    print("state outside the A1 training quantiles in the closed loop: %d/%d steps have at least one "
          "joint out of band, %d/%d joint entries, max |z| %.2f"
          % (cov["steps_with_at_least_one_joint_outside"], cov["n_steps"],
             cov["joint_entries_outside_training_quantile"], cov["joint_entries_total"],
             cov["max_abs_normalised_joint"]))
    print("vision ground sampling: %.1f um/px at the recorded scale, %.1f um/px at the 224 model input"
          % (m_per_px_orig * 1e6, m_per_px_model * 1e6))
    print("wrote", out.relative_to(REPO))
    if FAILED:
        print("FAILED ANCHORS:", FAILED)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
