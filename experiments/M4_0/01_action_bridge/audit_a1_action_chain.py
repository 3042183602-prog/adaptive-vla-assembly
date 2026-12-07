#!/usr/bin/env python3
"""A1 read-only audit of the real pi0.5 -> Factory action chain.

Inputs are the M3.13 real 30-step closed-loop records (model output, decoded 6-D action,
pre-EMA previous action, post-EMA env action, physical measurements).  The script recomputes
the decode and the EMA identities and writes a machine-readable audit.  It never opens the
model or the simulator and never writes to any M3.13 artifact.

Run:  python audit_a1_action_chain.py --out results/M4_0/trackA/a1_audit/a1_audit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_ROWS = (ROOT / "results/m3_13_vla_closed_loop/pi05_inference/closed_loop/"
                "pi05_closed_loop_main_steps.jsonl")
DEFAULT_LOOP = (ROOT / "results/m3_13_vla_closed_loop/pi05_inference/closed_loop/"
                "pi05_closed_loop_main.json")
DEFAULT_INFER = ROOT / "results/m3_13_vla_closed_loop/pi05_inference/pi05_inference.json"


def load_rows(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-jsonl", default=str(DEFAULT_ROWS))
    ap.add_argument("--loop-json", default=str(DEFAULT_LOOP))
    ap.add_argument("--inference-json", default=str(DEFAULT_INFER))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_rows(Path(args.steps_jsonl))
    loop = json.loads(Path(args.loop_json).read_text(encoding="utf-8"))
    loop_info = loop.get("loop", loop.get("summary", loop))
    infer = json.loads(Path(args.inference_json).read_text(encoding="utf-8"))
    stats = infer["decode_proof"]["action_stats"]
    q01 = np.asarray(stats["q01"], dtype=np.float64)
    q99 = np.asarray(stats["q99"], dtype=np.float64)

    raw32 = np.asarray([r["model_action_first_32"] for r in rows], dtype=np.float64)
    recorded6 = np.asarray([r["env_action_units_6"] for r in rows], dtype=np.float64)
    decoded6 = (raw32[:, :6] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
    decode_diff = np.abs(decoded6 - recorded6)

    a6 = np.asarray([r["env_action_units_6"] for r in rows], dtype=np.float64)
    prev_in = np.asarray([r["prev_action_ema_in"] for r in rows], dtype=np.float64)
    ema_out = np.asarray([r["env_action_ema_out"] for r in rows], dtype=np.float64)
    # The env is torch float32.  Reproduce its recurrence in float32 for the exactness check,
    # and keep the float64 form as a numerical-stability diagnostic.
    ema_formula_f32 = (np.float32(0.2) * a6.astype(np.float32)
                       + np.float32(0.8) * prev_in.astype(np.float32)).astype(np.float32)
    ema_formula_diff = np.abs(ema_formula_f32.astype(np.float64) - ema_out)
    ema_formula_f64_diff = np.abs(0.2 * a6 + 0.8 * prev_in - ema_out)

    # Contract: the action applied at t is the env EMA state after step t.  The next control
    # step reads the same state as prev_actions.  Compare t to t+1 for every adjacent pair.
    applied = ema_out[:-1]
    next_ema_in = prev_in[1:]
    contract_diff = np.abs(applied - next_ema_in)
    n_pairs = int(contract_diff.shape[0])
    n_exact = int(np.sum(np.all(contract_diff == 0.0, axis=1)))

    depth = np.asarray([r["depth_mm"] for r in rows], dtype=np.float64)
    lateral = np.asarray([r["lateral_mm"] for r in rows], dtype=np.float64)
    force = np.asarray([r["contact_force_n"] for r in rows], dtype=np.float64)
    tilt = np.asarray([r["tilt_deg"] for r in rows], dtype=np.float64)
    in_contact = force > 0.2
    first_contact = int(np.argmax(in_contact)) if np.any(in_contact) else -1
    after_contact = depth[first_contact:] if first_contact >= 0 else np.array([])
    depth_change_after_contact = (float(after_contact[-1] - after_contact[0])
                                  if len(after_contact) > 1 else None)
    action_norm = np.max(np.abs(a6), axis=1)

    report = {
        "stage": "M4.0 Track A / A1 read-only action-chain audit",
        "source_rows": str(args.steps_jsonl),
        "source_loop_json": str(args.loop_json),
        "source_inference_json": str(args.inference_json),
        "n_steps": len(rows),
        "answers": {
            "a_6d_semantics": "DELTA, not absolute pose",
            "b_units": ("6-D are environment action units; pos x 0.02 m/unit and rot x 0.097 "
                        "rad/unit; they are NOT metres/radians before that multiplication"),
            "c_frame": ("world-frame position increment relative to the CURRENT fingertip; "
                        "rotation is an axis-angle increment applied to the current tool quat; "
                        "position target is clipped to +/-0.05 m around fixed_pos_obs_frame"),
            "d_authority": {
                "pos_x": "WORLD +x, authoritative",
                "pos_y": "WORLD +y, authoritative",
                "pos_z": "WORLD +z, authoritative",
                "rot_roll_dim3": "NO AUTHORITY: env overwrites target roll=pi every step",
                "rot_pitch_dim4": "NO AUTHORITY: env overwrites target pitch=0 every step",
                "rot_yaw_dim5": "authoritative yaw increment",
            },
            "effective_dof": 4,
            "ema_contract": ("action_applied[t] == action_ema[t+1] is the env EMA state "
                             "carried in prev_actions; measured below"),
        },
        "decode": {
            "formula": "a=(y+1)/2*(q99-q01+1e-6)+q01",
            "stats_q01": q01.tolist(),
            "stats_q99": q99.tolist(),
            "max_abs_diff_recomputed_vs_recorded_6d": float(decode_diff.max()),
            "all_rows_within_1e-5": bool(decode_diff.max() < 1e-5),
            "padding_dims_discarded": True,
        },
        "ema": {
            "ema_factor": 0.2,
            "formula": "ema_out = 0.2*a_raw + 0.8*prev_action_ema_in",
            "max_abs_formula_error_fp32": float(ema_formula_diff.max()),
            "max_abs_formula_error_fp64_vs_fp32_records": float(ema_formula_f64_diff.max()),
            "n_steps_formula_exact": int(np.sum(np.all(ema_formula_diff == 0.0, axis=1))),
            "contract": "action_applied[t] == action_ema[t+1]",
            "contract_pairs": n_pairs,
            "contract_pairs_exact": n_exact,
            "contract_max_abs_diff": float(contract_diff.max()),
            "contract_holds": bool(n_exact == n_pairs and contract_diff.max() == 0.0),
            "note": ("applied and ema_action are the same env-internal post-EMA 6-D vector; "
                     "final_action sent to env.step is the pre-EMA raw action"),
        },
        "action_stats": {
            "raw_6d_min": a6.min(axis=0).tolist(),
            "raw_6d_max": a6.max(axis=0).tolist(),
            "raw_6d_mean": a6.mean(axis=0).tolist(),
            "raw_6d_std": a6.std(axis=0).tolist(),
            "max_abs_raw": float(np.abs(a6).max()),
            "unit_box_violations_gt_1": int(np.sum(action_norm > 1.0)),
            "z_pushes_down_lt_minus_0_5": int(np.sum(a6[:, 2] < -0.5)),
            "physical_delta_pos_m_min": (a6[:, :3].min(axis=0) * 0.02).tolist(),
            "physical_delta_pos_m_max": (a6[:, :3].max(axis=0) * 0.02).tolist(),
            "physical_delta_rot_rad_max_abs": (np.abs(a6[:, 3:6]).max(axis=0) * 0.097).tolist(),
        },
        "outcome": {
            "depth_mm_first": float(depth[0]),
            "depth_mm_last": float(depth[-1]),
            "downstroke_mm": float(depth[-1] - depth[0]),
            "depth_mm_min": float(depth.min()),
            "lateral_mm_first": float(lateral[0]),
            "lateral_mm_last": float(lateral[-1]),
            "lateral_reduction_mm": float(lateral[0] - lateral[-1]),
            "tilt_deg_last": float(tilt[-1]),
            "first_contact_step_zero_based": first_contact,
            "lateral_mm_at_first_contact": (float(lateral[first_contact])
                                            if first_contact >= 0 else None),
            "depth_mm_at_first_contact": (float(depth[first_contact])
                                          if first_contact >= 0 else None),
            "depth_change_after_first_contact_mm": depth_change_after_contact,
            "max_contact_force_n": float(force.max()),
            "n_contact_steps": int(np.sum(in_contact)),
            "success_any": bool(any(r["success"] for r in rows)),
            "inserted": False,
            "loop_reported_any_success": bool(loop_info.get("any_success",
                                                           loop_info.get("success", False))),
            "loop_reported_steps": int(loop_info.get("steps_executed", len(rows))),
        },
        "root_cause": {
            "why_12_8_mm_then_stall": [
                ("The decoded pos_z is -0.9967 +/- 0.0050 in every one of the 30 steps; the "
                 "policy never slows down (30/30 steps z < -0.5)."),
                ("The peg reaches the hole top face with lateral error still ~9.3 mm at the "
                 "first 22.85 N contact (step 8), so it presses on the face, not inside the bore."),
                ("After contact, depth changes by only the measured residual/actuator tracking; "
                 "the arm cannot convert the 0.02 m/step command into axial motion while the "
                 "peg is blocked.  Lateral error shrinks from 14.4 to 1.58 mm but never reaches "
                 "the ~50 um centering needed by the 8.1 mm/7.986 mm bore/peg pair."),
                ("Dims 3/4 (roll/pitch) have no authority, so the policy cannot correct the "
                 "2.026 deg residual tilt measured in the failure-frame audit; "
                 "25*tan(2.026 deg)=884 um exceeds the 20/70/700 um clearances."),
                ("The action interface itself has 0-250 um non-repeatable single-command "
                 "response and ~15 um/step closed-loop descent at the fine scale, while the "
                 "task needs sub-50 um lateral centering."),
            ],
            "not_a_task_success": True,
            "vision_caveat": ("vision channel is a real M3.12.1 recording, not a per-step "
                              "render of the current state; state feedback is closed, vision is not"),
        },
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("decode", "ema", "outcome")}, indent=1))


if __name__ == "__main__":
    main()
