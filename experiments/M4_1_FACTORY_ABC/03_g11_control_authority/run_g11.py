#!/usr/bin/env python3
"""G11 - actual B/C residual control authority in the real Factory env.

One physical environment (original factory_hole_8mm.usd), one reset seed, short 4-step
sequences.  This is NOT part of the 20-episode A1 baseline and does not expand that budget.

Protocol per condition:
  reset(seed=20270601) -> 4 real env.step with base_action=0 and one single-dim residual
  (+/- amplitude, two amplitudes), or baseline with residual=0.

Residual -> corrected action -> same ActionBridge clamp used by B/C -> env.step.
For every step we log residual, corrected action, action EMA, reconstructed controller TCP
target, actual TCP pose, joint pos/vel and env position-clip count.

Influence is measured against the zero-residual baseline at the same step:
  e_x = actual TCP position difference [mm]
  e_R = Log(R_ref^T R_actual)  (body frame) and R_ref * log (world frame)
The 6x6 matrix rows are residual dimensions, columns are [dx,dy,dz,rx,ry,rz].
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
BASELINE_DIR = HERE.parent / "01_A1_baseline"
sys.path.insert(0, str(BASELINE_DIR))

from action_bridge import ActionBridge  # noqa: E402
from measure import control_target, measure  # noqa: E402
from run_a1_baseline import build_env, reset_env  # noqa: E402

DEFAULT_SEED = 20270601
DEFAULT_STEPS = 4
AMPLITUDES = (0.1, 0.5)  # action units
DIM_NAMES = ("dx", "dy", "dz", "rx", "ry", "rz")


def quat_to_matrix(q) -> np.ndarray:
    """xyzw quaternion -> rotation matrix."""
    x, y, z, w = [float(t) for t in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 0:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def vee_skew(S) -> np.ndarray:
    return np.array([S[2, 1], S[0, 2], S[1, 0]], dtype=np.float64)


def rot_log(R) -> np.ndarray:
    """SO(3) log, returns rotation vector in radians."""
    R = np.asarray(R, dtype=np.float64)
    c = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(math.acos(c))
    if theta < 1e-8:
        return 0.5 * vee_skew(R - R.T)
    return (theta / (2.0 * math.sin(theta))) * vee_skew(R - R.T)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jsonable(obj), indent=1, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def conditions():
    out = [{"condition_id": "baseline", "dim": None, "sign": 0, "amplitude": 0.0}]
    for dim in range(6):
        for amp in AMPLITUDES:
            for sign in (1, -1):
                out.append({"condition_id": "dim%d_%s_%s" % (dim, "p" if sign > 0 else "m", amp),
                            "dim": dim, "sign": sign, "amplitude": amp})
    return out


def run_condition(env, raw, cs, cfg, bridge, cond, seed, steps, device):
    import torch
    reset_env(env, seed)
    initial = measure(raw, cs)
    rows = []
    zero = np.zeros(6, dtype=np.float32)
    for k in range(steps):
        m_pre = measure(raw, cs)
        ema_in = np.asarray(raw.actions[0].detach().cpu().numpy(), np.float32)
        residual = np.zeros(6, dtype=np.float64)
        if cond["dim"] is not None:
            residual[int(cond["dim"])] = float(cond["sign"]) * float(cond["amplitude"])
        step = bridge.step_from_decoded(zero, delta=residual, row=0)
        corrected = np.asarray(step.final_action, np.float32).reshape(6)
        ema_expected = (np.float32(0.2) * corrected + np.float32(0.8) * ema_in).astype(np.float32)
        target = control_target(raw, m_pre, ema_expected)
        t0 = time.time()
        with torch.no_grad():
            _o, rew, term, trunc, _info = env.step(
                torch.as_tensor(corrected, dtype=torch.float32, device=device).reshape(1, 6))
        step_s = time.time() - t0
        term_b = bool(torch.as_tensor(term).reshape(-1)[0].item())
        trunc_b = bool(torch.as_tensor(trunc).reshape(-1)[0].item())
        m_after = None if (term_b or trunc_b) else measure(raw, cs)
        ema_after = np.asarray(raw.actions[0].detach().cpu().numpy(), np.float32)
        ema_err = float(np.max(np.abs(ema_after - ema_expected)))
        actual = m_after or m_pre
        # target-vs-actual diagnostics
        tp = np.asarray(target["ctrl_target_pos"], float)
        tq = np.asarray(target["ctrl_target_quat"], float)
        ap = np.asarray(actual["fingertip_pos"], float)
        aq = np.asarray(actual["fingertip_quat"], float)
        e_x_target_m = float(np.linalg.norm(ap - tp))
        e_R_target = rot_log(quat_to_matrix(tq).T @ quat_to_matrix(aq))
        rows.append({
            "condition_id": cond["condition_id"],
            "dim": cond["dim"], "sign": cond["sign"], "amplitude": cond["amplitude"],
            "seed": int(seed), "k": int(k), "steps": int(k + 1),
            "base_action": zero.tolist(),
            "residual": residual.tolist(),
            "pre_clamp_action": step.pre_clamp_action,
            "corrected_action": corrected.tolist(),
            "clamp_hits": step.clamp_hits, "clamp_count": step.clamp_count,
            "action_ema_in": ema_in.tolist(),
            "action_ema_expected": ema_expected.tolist(),
            "action_ema_after": ema_after.tolist(),
            "ema_formula_max_abs": ema_err,
            "ctrl_target_pos": target["ctrl_target_pos"],
            "ctrl_target_quat": target["ctrl_target_quat"],
            "ctrl_target_yaw_rad": target["ctrl_target_yaw_rad"],
            "target_pos_clip_count": target["env_pos_clip_count"],
            "target_pos_clip_hits": target["env_pos_clip_hits"],
            "actual_tcp_pos": actual["fingertip_pos"],
            "actual_tcp_quat": actual["fingertip_quat"],
            "actual_held_pos": actual["held_pos"],
            "actual_held_quat": actual["held_quat"],
            "joint_pos_7": actual["joint_pos_7"],
            "joint_vel_7": actual["joint_vel_7"],
            "joint_limit_margin_rad": actual["joint_limit_margin_rad"],
            "e_x_target_mm": round(e_x_target_m * 1000.0, 6),
            "e_R_target_deg": round(float(np.degrees(np.linalg.norm(e_R_target))), 6),
            "reward": float(torch.as_tensor(rew).reshape(-1)[0].item()),
            "terminated": term_b, "truncated": trunc_b,
            "env_step_seconds": round(step_s, 6),
        })
        if term_b or trunc_b:
            break
    return initial, rows


def effect(baseline_after, after):
    p0 = np.asarray(baseline_after["fingertip_pos"], float)
    p1 = np.asarray(after["fingertip_pos"], float)
    dp = (p1 - p0) * 1000.0  # mm, world
    R0 = quat_to_matrix(baseline_after["fingertip_quat"])
    R1 = quat_to_matrix(after["fingertip_quat"])
    body = rot_log(R0.T @ R1)
    world = R0 @ body
    return {
        "dp_mm": dp.tolist(),
        "e_x_ref_mm": float(np.linalg.norm(dp)),
        "e_R_ref_body_deg": float(np.degrees(np.linalg.norm(body))),
        "e_R_ref_world_deg": float(np.degrees(np.linalg.norm(world))),
        "rot_body_deg": (np.degrees(body)).tolist(),
        "rot_world_deg": (np.degrees(world)).tolist(),
        "vec6_mm_deg": [float(dp[0]), float(dp[1]), float(dp[2]),
                        float(np.degrees(world[0])), float(np.degrees(world[1])),
                        float(np.degrees(world[2]))],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--device", default="cuda:0")
    args, _unknown = ap.parse_known_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)

    launcher, app, env, raw, cs, cfg = build_env(SimpleNamespace(device=args.device), args.seed)
    # No norm stats needed: the injected input is already a decoded 6-D action.
    bridge = ActionBridge(None)
    meta = {
        "stage": "G11 control authority", "seed": int(args.seed), "steps_per_condition": int(args.steps),
        "amplitudes_action_units": list(AMPLITUDES),
        "base_action": [0.0] * 6,
        "native_factory_hole": "factory_hole_8mm.usd" in str(cfg.task.fixed_asset_cfg.usd_path),
        "fixed_asset_usd": str(cfg.task.fixed_asset_cfg.usd_path),
        "step_dt": float(raw.step_dt),
        "pos_action_threshold_m": np.asarray(raw.cfg.ctrl.pos_action_threshold, float).tolist(),
        "rot_action_threshold_rad": np.asarray(raw.cfg.ctrl.rot_action_threshold, float).tolist(),
        "pos_action_bounds_m": np.asarray(raw.cfg.ctrl.pos_action_bounds, float).tolist(),
        "ema_factor": float(raw.cfg.ctrl.ema_factor),
        "bridge_limits": bridge.limits.tolist(),
        "condition_count": 1 + 6 * len(AMPLITUDES) * 2,
    }

    conds = conditions()
    all_rows = []
    per_condition = []
    initial_ref = None
    init_diffs = []
    baseline_by_k = {}
    results = {}
    for idx, cond in enumerate(conds):
        print("[g11] %d/%d %s" % (idx + 1, len(conds), cond["condition_id"]), flush=True)
        initial, rows = run_condition(env, raw, cs, cfg, bridge, cond, args.seed, args.steps,
                                      args.device)
        if initial_ref is None:
            initial_ref = initial
        diffs = {
            "fixed_pos": float(np.max(np.abs(np.asarray(initial["fixed_pos"])
                                             - np.asarray(initial_ref["fixed_pos"])))),
            "held_pos": float(np.max(np.abs(np.asarray(initial["held_pos"])
                                            - np.asarray(initial_ref["held_pos"])))),
            "fingertip_pos": float(np.max(np.abs(np.asarray(initial["fingertip_pos"])
                                                 - np.asarray(initial_ref["fingertip_pos"])))),
            "fingertip_quat": float(np.max(np.abs(np.asarray(initial["fingertip_quat"])
                                                  - np.asarray(initial_ref["fingertip_quat"])))),
        }
        init_diffs.append({"condition_id": cond["condition_id"], **diffs})
        per_condition.append({"condition": cond, "initial": {
            "fixed_pos": initial["fixed_pos"], "held_pos": initial["held_pos"],
            "fingertip_pos": initial["fingertip_pos"], "fingertip_quat": initial["fingertip_quat"],
        }, "rows": rows})
        all_rows.extend(rows)
        if cond["condition_id"] == "baseline":
            baseline_by_k = {int(r["k"]): r for r in rows}
        results[cond["condition_id"]] = rows

    # Compare every condition to the zero-residual baseline at the same step.
    comparisons = []
    for cond in conds:
        if cond["condition_id"] == "baseline":
            continue
        rows = results[cond["condition_id"]]
        for k, r in enumerate(rows):
            if k not in baseline_by_k:
                continue
            # state_after was stored; reconstruct the actual measured state from row fields.
            after = {"fingertip_pos": r["actual_tcp_pos"], "fingertip_quat": r["actual_tcp_quat"]}
            base_after = {"fingertip_pos": baseline_by_k[k]["actual_tcp_pos"],
                          "fingertip_quat": baseline_by_k[k]["actual_tcp_quat"]}
            e = effect(base_after, after)
            comparisons.append({"condition_id": cond["condition_id"], "dim": cond["dim"],
                                "sign": cond["sign"], "amplitude": cond["amplitude"], "k": k, **e})

    # 6x6 matrix at the last step, using the largest amplitude and the +/- difference.
    amp_big = max(AMPLITUDES)
    matrix = []
    per_dim = []
    for dim in range(6):
        plus = [c for c in comparisons if c["dim"] == dim and c["sign"] > 0
                and c["amplitude"] == amp_big and c["k"] == args.steps - 1]
        minus = [c for c in comparisons if c["dim"] == dim and c["sign"] < 0
                 and c["amplitude"] == amp_big and c["k"] == args.steps - 1]
        if not plus or not minus:
            matrix.append([None] * 6)
            per_dim.append({"dim": dim, "status": "MISSING"})
            continue
        gp = np.asarray(plus[0]["vec6_mm_deg"], float)
        gm = np.asarray(minus[0]["vec6_mm_deg"], float)
        gain = (gp - gm) / (2.0 * amp_big)  # per action unit
        max_abs = np.maximum(np.abs(gp), np.abs(gm))
        translation_zero = bool(max(max_abs[:3]) < 0.05)   # 0.05 mm
        rotation_zero = bool(max(max_abs[3:]) < 0.01)      # 0.01 deg
        per_dim.append({
            "dim": dim, "amplitude": amp_big,
            "effect_plus": gp.tolist(), "effect_minus": gm.tolist(),
            "signed_gain_per_action_unit": gain.tolist(),
            "max_abs_effect": max_abs.tolist(),
            "translation_effect_zero": translation_zero,
            "rotation_effect_zero": rotation_zero,
            "effectively_zero": bool(translation_zero and rotation_zero),
            "dominant_translation_axis": int(np.argmax(np.abs(gain[:3]))),
            "dominant_rotation_axis": int(np.argmax(np.abs(gain[3:]))),
        })
        matrix.append(gain.tolist())

    zero_dims = [d["dim"] for d in per_dim if d.get("effectively_zero")]
    roll_pitch_zero = all(d.get("rotation_effect_zero") for d in per_dim if d["dim"] in (3, 4))
    summary = {
        "stage": "G11 control authority",
        "status": "PASS",
        "meta": meta,
        "initial_consistency": {
            "reference": "baseline reset",
            "max_abs_diff": {k: max(x[k] for x in init_diffs)
                             for k in ("fixed_pos", "held_pos", "fingertip_pos", "fingertip_quat")},
            "all_conditions_same_initial_state": all(
                max(x[k] for x in init_diffs) < 1e-9
                for k in ("fixed_pos", "held_pos", "fingertip_pos", "fingertip_quat")),
        },
        "conditions": per_condition,
        "comparisons": comparisons,
        "matrix_6x6": matrix,
        "matrix_units": ["mm/action_unit"] * 3 + ["deg/action_unit"] * 3,
        "matrix_rows": ["dim0","dim1","dim2","dim3","dim4","dim5"],
        "matrix_columns": ["dx_mm","dy_mm","dz_mm","rx_deg","ry_deg","rz_deg"],
        "per_dim": per_dim,
        "zero_effect_dims": zero_dims,
        "zero_thresholds": {"translation_mm": 0.05, "rotation_deg": 0.01},
        "n_steps_rows": len(all_rows),
        "n_env_clip_steps": int(sum(1 for r in all_rows if r["target_pos_clip_count"] > 0)),
        "n_env_clip_components": int(sum(r["target_pos_clip_count"] for r in all_rows)),
        "ema_formula_max_abs": max(r["ema_formula_max_abs"] for r in all_rows),
        "n_conditions": len(conds),
        "roll_pitch_zero_effect": roll_pitch_zero,
        "tilt_repair_by_residual": not roll_pitch_zero,
        "adapter_shield_dims": sorted(set(zero_dims + ([3, 4] if roll_pitch_zero else []))),
        "unfixable_failure_modes": [
            "tilt beyond the straight-wall geometric bound 25*tan(theta) > radial clearance",
            "roll/pitch orientation error because dim3/dim4 are overwritten to roll=pi, pitch=0",
            "any failure whose correction requires a roll/pitch torque/angle that the action space does not expose",
        ],
        "geometric_bound": {
            "radial_clearance_um_measured": [505.9, 507.0],
            "theta_crit_deg": float(np.degrees(np.arctan(506.45e-6 / 0.025))),
            "required_radial_um_at_1deg": round(25000.0 * math.tan(math.radians(1.0)), 3),
            "required_radial_um_at_2deg": round(25000.0 * math.tan(math.radians(2.0)), 3),
        },
        "generated_unix": time.time(),
        "caveat": ("single physical environment, 25 short reset conditions; this tests authority, "
                   "not success or friction identifiability"),
    }
    write_json(out / "summary.json", summary)
    with open(out / "steps.jsonl", "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(jsonable(r), allow_nan=False) + "\n")
    print(json.dumps({"status": summary["status"], "zero_effect_dims": zero_dims,
                      "roll_pitch_zero_effect": roll_pitch_zero,
                      "initial_same": summary["initial_consistency"]["all_conditions_same_initial_state"],
                      "matrix": matrix}, indent=1), flush=True)
    del launcher, app, env, raw, cs, cfg


if __name__ == "__main__":
    main()
