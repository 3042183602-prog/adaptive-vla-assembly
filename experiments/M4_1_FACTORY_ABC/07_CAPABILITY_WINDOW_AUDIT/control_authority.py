#!/usr/bin/env python3
"""M4.1-07 audit 04 (offline part): control authority, command path and runtime chain.

Three independent pieces, all CPU-only:

A. SOURCE  -- locates the roll/pitch overwrite in the *current* Factory env source that the
   M4.1 branch runs (isaaclab_tasks/.../contrib/factory/factory_env.py) and records the exact
   lines, so the claim is reproducible and not remembered from an older branch.

B. COMMAND PATH (exact replica of the env math) -- for each residual dimension and amplitude
   we push a delta through  quat_from_angle_axis -> quat_mul -> euler_xyz_from_quat ->
   (roll:=pi, pitch:=0) -> quat_from_euler_xyz  and report what the *executed* target
   actually becomes.  This yields the 6x3 command-path influence matrix, which is a
   property of the env and holds regardless of dynamics.

C. RUNTIME CHAIN -- reads the real Stage-1 rows (state_before/state_after/target/tracking)
   and reports the raw -> EMA -> target -> actual chain statistics: e_x, e_R, the realised
   roll/pitch, the tracking ratio, the EMA lag, and what the arm actually did per step.

No reward, no geometry, no asset, no checkpoint is touched.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from datetime import datetime, timezone

import numpy as np

POS_T = 0.02      # cfg.ctrl.pos_action_threshold  [m per action unit]
ROT_T = 0.097     # cfg.ctrl.rot_action_threshold   [rad per action unit]
BOUNDS = 0.05     # cfg.ctrl.pos_action_bounds      [m]
EMA_A = 0.2       # cfg.ctrl.ema_factor
DECIM = 8
PHYS_DT = 1.0 / 120.0
CTRL_DT = DECIM * PHYS_DT
KP_LIN, KD_LIN = 100.0, 20.0            # default_task_prop_gains[:3], 2*sqrt(100)
KP_ROT, KD_ROT = 30.0, 2 * math.sqrt(30.0)   # default_task_prop_gains[3:] , rot_deriv_scale=1
KP_NULL, KD_NULL = 10.0, 6.3246
FRICTION_PEG = 0.75
FRICTION_HOLE = 0.75


# ------------------------------------------------------------------ quaternion helpers
def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                     w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def quat_from_angle_axis(angle, axis):
    axis = np.asarray(axis, float)
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = axis / n
    return np.r_[axis * math.sin(angle / 2.0), math.cos(angle / 2.0)]


def euler_from_quat(q):
    x, y, z, w = q
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def quat_from_euler_xyz(roll, pitch, yaw):
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array([cy * sr * cp - sy * cr * sp,
                     cy * cr * sp + sy * sr * cp,
                     sy * cr * cp - cy * sr * sp,
                     cy * cr * cp + sy * sr * sp])


def quat_angle_deg(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a / (np.linalg.norm(a) + 1e-15); b = b / (np.linalg.norm(b) + 1e-15)
    return math.degrees(2.0 * math.acos(max(-1.0, min(1.0, abs(float(np.dot(a, b)))))))


def env_target_quat(cur_quat, rot_action):
    """factory_env._apply_action lines 269-301, verbatim including the overwrite."""
    rot_actions = np.asarray(rot_action, float)[3:6] * ROT_T
    angle = float(np.linalg.norm(rot_actions))
    axis = rot_actions / angle if angle > 0 else np.zeros(3)
    dq = quat_from_angle_axis(angle, axis) if angle > 1e-6 else np.array([0.0, 0.0, 0.0, 1.0])
    qt = qmul(dq, np.asarray(cur_quat, float))
    roll, pitch, yaw = euler_from_quat(qt)
    roll = 3.14159     # <- env overwrite
    pitch = 0.0        # <- env overwrite
    return quat_from_euler_xyz(roll, pitch, yaw), (roll, pitch, yaw)


# ------------------------------------------------------------------ A. source evidence
def scan_source(path):
    out = {"file": path, "found": {}, "sha256": None}
    if not os.path.exists(path):
        out["error"] = "missing"
        return out
    import hashlib
    out["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    lines = open(path, encoding="utf-8").read().splitlines()
    for i, ln in enumerate(lines, 1):
        s = ln.strip()
        if "target_euler_xyz[:, 0] = 3.14159" in s:
            out["found"].setdefault("roll_overwrite", []).append({"line": i, "text": s})
        if "target_euler_xyz[:, 1] = 0.0" in s:
            out["found"].setdefault("pitch_overwrite", []).append({"line": i, "text": s})
        if "self.actions = self.ema_factor * action" in s:
            out["found"].setdefault("ema", []).append({"line": i, "text": s})
        if "delta_pos, -self.cfg.ctrl.pos_action_bounds[0]" in s:
            out["found"].setdefault("pos_clip", []).append({"line": i, "text": s})
        if "if self.cfg_task.unidirectional_rot" in s:
            out["found"].setdefault("unidirectional_rot", []).append({"line": i, "text": s})
        if "def _apply_action" in s or "def _pre_physics_step" in s:
            out["found"].setdefault("def", []).append({"line": i, "text": s})
    return out


def scan_control(path):
    out = {"file": path, "found": {}}
    if not os.path.exists(path):
        out["error"] = "missing"
        return out
    lines = open(path, encoding="utf-8").read().splitlines()
    for i, ln in enumerate(lines, 1):
        s = ln.strip()
        if "task_prop_gains[:, 0:3] * lin_error" in s or "task_wrench[:, 0:3] = " in s:
            out["found"].setdefault("linear_wrench", []).append({"line": i, "text": s})
        if "task_wrench[:, 3:6] = " in s:
            out["found"].setdefault("rot_wrench", []).append({"line": i, "text": s})
        if "dof_torque[:, 0:7] = (jacobian_T @ task_wrench" in s:
            out["found"].setdefault("joint_torque", []).append({"line": i, "text": s})
        if "if dead_zone_thresholds is not None" in s:
            out["found"].setdefault("dead_zone", []).append({"line": i, "text": s})
        if "torque_null" in s:
            out["found"].setdefault("nullspace", []).append({"line": i, "text": s})
    return out


# ------------------------------------------------------------------ B. command path matrix
def command_path_matrix(yaw_deg=0.0, amplitudes=(0.05, 0.2, 0.5)):
    cur = quat_from_euler_xyz(math.pi, 0.0, math.radians(yaw_deg))
    base_target, _ = env_target_quat(cur, np.zeros(6))
    rows = []
    for dim in range(6):
        for amp in amplitudes:
            for sign in (+1.0, -1.0):
                a = np.zeros(6)
                a[dim] = sign * amp
                tq, eul = env_target_quat(cur, a)
                # what the executed target really is, in the same euler decomposition
                r_e, p_e, y_e = euler_from_quat(tq)
                r_b, p_b, y_b = euler_from_quat(base_target)
                # commanded position delta (dims 0..2 only)
                dpos = np.zeros(3)
                if dim < 3:
                    dpos[dim] = sign * amp * POS_T
                def wrap(x):
                    return (x + 180.0) % 360.0 - 180.0
                rows.append({
                    "yaw_deg": yaw_deg, "dim": dim, "amplitude": sign * amp,
                    "commanded_pos_delta_m": dpos.tolist(),
                    "executed_target_roll_deg": math.degrees(r_e),
                    "executed_target_pitch_deg": math.degrees(p_e),
                    "executed_target_yaw_deg": math.degrees(y_e),
                    "delta_roll_deg": math.degrees(r_e) - math.degrees(r_b),
                    "delta_pitch_deg": math.degrees(p_e) - math.degrees(p_b),
                    "delta_yaw_deg": wrap(math.degrees(y_e) - math.degrees(y_b)),
                    "delta_target_quat_deg": quat_angle_deg(tq, base_target),
                })
    return rows


def matrix_summary(rows):
    """6x3 gain matrix: residual dim -> (dx, dy, dz) position and (droll, dpitch, dyaw)."""
    m = {}
    for dim in range(6):
        sub = [r for r in rows if r["dim"] == dim and r["amplitude"] > 0]
        amps = np.array([r["amplitude"] for r in sub])
        gain_pos = np.array([[r["commanded_pos_delta_m"][0] / a, r["commanded_pos_delta_m"][1] / a,
                              r["commanded_pos_delta_m"][2] / a]
                             for r, a in zip(sub, amps)])
        gain_rot = np.array([[r["delta_roll_deg"] / a, r["delta_pitch_deg"] / a,
                              r["delta_yaw_deg"] / a] for r, a in zip(sub, amps)])
        m[dim] = {
            "pos_gain_m_per_action_unit": np.round(gain_pos.mean(0), 9).tolist(),
            "rot_gain_deg_per_action_unit": np.round(gain_rot.mean(0), 9).tolist(),
            "max_abs_delta_target_quat_deg": float(max(abs(r["delta_target_quat_deg"]) for r in sub)),
            "effective": bool(np.max(np.abs(gain_pos)) > 1e-9 or np.max(np.abs(gain_rot)) > 1e-9),
        }
    return m


# ------------------------------------------------------------------ C. runtime chain
def runtime_chain(jsonl_path):
    rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    ex, eR, ratio, roll, pitch, yaw_err = [], [], [], [], [], []
    lat_tip, lat_peg, dep, tilt, force, ema_lag = [], [], [], [], [], []
    cmd_norm, act_norm, step_delta = [], [], []
    for r in rows:
        sb, sa, tg, tr = r.get("state_before"), r.get("state_after"), r.get("target"), r.get("tracking") or {}
        if sb:
            lat_peg.append(sb.get("lateral_mm"))
            dep.append(sb.get("depth_mm"))
            tilt.append(sb.get("tilt_deg"))
            force.append(sb.get("contact_force_n"))
        if tr.get("e_x_mm") is not None:
            ex.append(tr["e_x_mm"]); eR.append(tr["e_R_deg"])
            roll.append(tr.get("roll_after_deg")); pitch.append(tr.get("pitch_after_deg"))
            yaw_err.append(tr.get("yaw_error_deg"))
            if tr.get("tracking_ratio") is not None:
                ratio.append(tr["tracking_ratio"])
        if tg:
            cmd_norm.append(tg.get("applied_target_delta_mm"))
        if sb and sa:
            step_delta.append(float(np.linalg.norm(np.asarray(sa["fingertip_pos"]) -
                                                   np.asarray(sb["fingertip_pos"]))) * 1e3)
        a = r.get("action") or {}
        if isinstance(a, dict) and "ema_lag" in a:
            ema_lag.append(a["ema_lag"])

    def st(v):
        v = [x for x in v if x is not None]
        if not v:
            return None
        v = np.asarray(v, float)
        return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)),
                "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
                "min": float(v.min()), "max": float(v.max())}

    out = {
        "n_steps": len(rows),
        "e_x_mm": st(ex), "e_R_deg": st(eR), "tracking_ratio": st(ratio),
        "tcp_roll_after_deg": st(roll), "tcp_pitch_after_deg": st(pitch),
        "yaw_error_deg": st(yaw_err),
        "peg_lateral_mm": st(lat_peg), "peg_depth_mm": st(dep), "peg_tilt_deg": st(tilt),
        "contact_force_n": st(force),
        "commanded_pos_delta_mm": st(cmd_norm),
        "actual_step_delta_mm": st(step_delta),
    }
    if rows and isinstance(rows[0].get("action"), dict):
        out["action_keys"] = sorted(rows[0]["action"].keys())
    return out, rows


# ------------------------------------------------------------------ D. static authority numbers
def static_authority():
    """What the controller can and cannot do, from the gains themselves."""
    # per substep the reference is re-anchored on the *measured* pose, so the spring is only
    # stretched by the per-substep increment:
    # _apply_action runs every PHYSICS substep and re-anchors the reference on the measured pose,
    # so the reference lead is the full pos_action_threshold (0.02 m) at every substep.
    per_substep = POS_T * 1.0 / DECIM       # nominal per-substep share (for reference only)
    f_cmd = KP_LIN * POS_T                  # newtons per axis at |a| = 1
    v_cmd = POS_T * 1.0 / PHYS_DT           # m/s at |a| = 1
    kd_eff = KD_LIN + KP_LIN * PHYS_DT      # effective damping incl. the per-substep re-anchor
    tau_ema = -CTRL_DT / math.log(1.0 - EMA_A)
    f_cut_ema = 1.0 / (2 * math.pi * tau_ema)
    # a 0.5 mm lateral error can only be removed by commanding motion; at |a|=1 the lateral
    # speed is v_cmd, so the time to move 0.5 mm is
    t_05 = 0.5e-3 / v_cmd
    return {
        "pos_action_threshold_m": POS_T,
        "rot_action_threshold_rad": ROT_T,
        "pos_action_bounds_m": BOUNDS,
        "kp_lin_N_per_m": KP_LIN, "kd_lin_Ns_per_m": KD_LIN,
        "kp_rot_Nm_per_rad": KP_ROT, "kd_rot_Nms_per_rad": round(KD_ROT, 4),
        "kp_null": KP_NULL, "kd_null": KD_NULL,
        "decimation": DECIM, "physics_dt": PHYS_DT, "control_dt": CTRL_DT, "control_hz": 1 / CTRL_DT,
        "reference_lead_per_substep_m_at_action_1": POS_T,
        "nominal_share_if_it_were_spread_over_decimation_m": per_substep,
        "effective_lateral_damping_Ns_per_m": round(kd_eff, 4),
        "max_task_force_per_axis_N_at_action_1": f_cmd,
        "max_lateral_speed_m_s_at_action_1": v_cmd,
        "static_hold_stiffness_N_per_m": 0.0,
        "static_hold_stiffness_note": (
            "the reference is recomputed from the measured fingertip pose every physics substep, "
            "so a *sustained* external force is opposed only by kd*v; there is no position spring "
            "holding the peg against a lateral contact force.  The arm is an admittance device: "
            "it can be pushed, and it cannot push back harder than kp*(0.02*a) = 2*a N as long as "
            "the reference is re-anchored."),
        "ema_time_constant_s": tau_ema,
        "ema_cutoff_hz": f_cut_ema,
        "time_to_move_0p5mm_at_full_action_s": t_05,
        "contact_time_available_s_at_15hz_149steps": 149 * CTRL_DT,
        "friction": {"peg": FRICTION_PEG, "hole": FRICTION_HOLE,
                     "combine": "PhysX default (average) -> 0.75",
                     "source": "factory_tasks_cfg FixedAssetCfg/HeldAssetCfg friction=0.75 set through "
                               "factory_utils.set_friction on root_view material properties"},
        "chamfer_self_centering_requires": {
            "mu_lt_tan_chamfer": math.tan(math.radians(45.0)),
            "mu": 0.75,
            "ok": 0.75 < math.tan(math.radians(45.0)),
            "inward_force_per_unit_normal": round(math.cos(math.radians(45))
                                                  - 0.75 * math.sin(math.radians(45)), 6),
            "lateral_force_needed_to_hold_peg_off_centre_N": "0.177 * N_normal",
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    src = scan_source(os.path.join(args.source_dir, "factory_env.py"))
    ctl = scan_control(os.path.join(args.source_dir, "factory_control.py"))

    rows = []
    for yaw in (0.0, 30.0, 90.0, 180.0, -45.0):
        rows.extend(command_path_matrix(yaw))
    mat = matrix_summary(rows)

    chain, raw_rows = runtime_chain(args.jsonl)
    static = static_authority()

    out = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "A_source_evidence": {"env": src, "control": ctl},
        "B_command_path": {
            "note": ("exact replica of factory_env._apply_action (269-301) in float64; the executed "
                     "target quat is re-decomposed here the same way the env does it"),
            "per_residual_dim": {str(k): v for k, v in mat.items()},
            "rows": rows,
        },
        "C_runtime_chain": chain,
        "D_static_authority": static,
    }
    with open(os.path.join(args.out_dir, "control_authority.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"source": src, "control_lines": ctl["found"],
                      "matrix": {str(k): v for k, v in mat.items()},
                      "chain": chain, "static": static}, indent=1))


if __name__ == "__main__":
    main()
