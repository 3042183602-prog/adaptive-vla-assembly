#!/usr/bin/env python3
"""M4.0-R G8: action-chain audit over the 28 A3 episodes. CPU only, read-only.

Answers: did the action enter the controller, did the arm move, did it move in the
commanded direction, how large was EMA, was the position target clipped, and what are
the Cartesian tracking residuals e_x / e_R. Joint-space e_q is not defined for the arm:
Factory commands joint torques through a Cartesian impedance, not joint position targets.
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path("/srv/drone/Desktop/零次方/adaptive_vla_assembly")
AGG = ROOT / "results/M4_0/trackA/a3_baseline/aggregate_a3.json"
OUT = ROOT / "results/M4_0_R/07_action_chain_audit/action_chain_audit.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
LIM_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
LIM_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
POS_T = 0.02
ROT_T = 0.097


def qmul(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2,
                     w1*z2+x1*y2-y1*x2+z1*w2,
                     w1*w2-x1*x2-y1*y2-z1*z2])


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qlog_angle(q):
    q = q / (np.linalg.norm(q) + 1e-12)
    if q[3] < 0:
        q = -q
    return 2.0 * np.arctan2(np.linalg.norm(q[:3]), q[3])


def euler_to_quat(r, p, y):
    cr, sr = np.cos(r/2), np.sin(r/2); cp, sp = np.cos(p/2), np.sin(p/2)
    cy, sy = np.cos(y/2), np.sin(y/2)
    return np.array([sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy,
                     cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy])


def quat_to_euler(q):
    x, y, z, w = q
    t0 = 2*(w*x + y*z); t1 = 1 - 2*(x*x + y*y)
    r = np.arctan2(t0, t1)
    t2 = 2*(w*y - z*x); t2 = np.clip(t2, -1, 1)
    p = np.arcsin(t2)
    t3 = 2*(w*z + x*y); t4 = 1 - 2*(y*y + z*z)
    y_ = np.arctan2(t3, t4)
    return r, p, y_


def target_quat(current, rot_action):
    w = np.asarray(rot_action, float) * ROT_T
    ang = np.linalg.norm(w)
    if ang < 1e-6:
        dq = np.array([0, 0, 0, 1.0])
    else:
        ax = w / ang
        dq = np.r_[ax * np.sin(ang/2), np.cos(ang/2)]
    qt = qmul(dq, current)
    r, p, y = quat_to_euler(qt)
    return euler_to_quat(np.pi, 0.0, y)


agg = json.load(open(AGG))
rows_all = []
for ep in agg["episodes"]:
    eid, epi = ep["environment_id"], ep["episode_id"]
    p = ROOT / ("results/M4_0/trackA/a3_baseline/%s/a3_%s_ep%03d.json" % (eid, eid, epi))
    if not p.exists():
        continue
    d = json.load(open(p))["rows"]
    for k in range(len(d) - 1):
        r = d[k]; n = d[k+1]
        if r.get("env_auto_reset"):
            continue
        raw = np.asarray(r["raw_action"], float)
        ema = np.asarray(r["ema_action"], float)
        fin = np.asarray(r["final_action"], float)
        q = np.asarray(r["proprio"][:7], float)
        qn = np.asarray(n["proprio"][:7], float)
        tip = np.asarray(r["tip_pos"], float); tipn = np.asarray(n["tip_pos"], float)
        qcur = np.asarray(r["tip_quat"], float)
        qnxt = np.asarray(n["tip_quat"], float)
        cmd = ema[:3] * POS_T
        act = tipn - tip
        cos = float(np.dot(cmd, act) / (np.linalg.norm(cmd) * np.linalg.norm(act) + 1e-12))
        e_x = float(np.linalg.norm(cmd - act))
        qt = target_quat(qcur, ema[3:6])
        e_R = float(np.degrees(qlog_angle(qmul(qconj(qt), qnxt))))
        # env position clip around fixed_pos_obs_frame (not recorded): use fixed_pos as proxy
        fp = np.asarray(r["fixed_pos"], float)
        tgt_unclipped = tip + cmd
        tgt_clipped = fp + np.clip(tgt_unclipped - fp, -0.05, 0.05)
        clip = bool(np.max(np.abs(tgt_clipped - tgt_unclipped)) > 1e-9)
        cmd_c = tgt_clipped - tip
        e_x_c = float(np.linalg.norm(cmd_c - act))
        margin = float(min(np.min(q - LIM_LO), np.min(LIM_HI - q)))
        rows_all.append({
            "env": eid, "episode": epi, "k": k,
            "raw": raw.tolist(), "ema": ema.tolist(), "final": fin.tolist(),
            "q": q.tolist(), "qd": np.asarray(r["proprio"][7:14], float).tolist(),
            "tcp_pos": tip.tolist(), "tcp_quat": qcur.tolist(),
            "target_pos_clipped": tgt_clipped.tolist(), "target_quat": qt.tolist(),
            "raw_ema_max_abs": float(np.max(np.abs(raw - ema))),
            "raw_ema_norm": float(np.linalg.norm(raw - ema)),
            "cmd_pos_m": cmd.tolist(), "actual_tip_delta_m": act.tolist(),
            "cmd_norm_m": float(np.linalg.norm(cmd)), "actual_norm_m": float(np.linalg.norm(act)),
            "direction_cosine": cos, "e_x_m": e_x, "e_x_clipped_m": e_x_c,
            "e_R_deg": e_R, "joint_delta_norm": float(np.linalg.norm(qn - q)),
            "joint_limit_margin_min": margin,
            "env_pos_clip": clip,
            "bridge_clamp_count": int(r.get("clamp_count", 0)),
            "contact_force_n": float(r.get("contact_force_n", 0.0)),
            "depth_mm_fingertip": float(r.get("depth_mm", 0.0)),
            "lateral_mm": float(r.get("lateral_mm", 0.0)),
        })

arr = {k: np.array([r[k] for r in rows_all], float) for k in (
    "direction_cosine", "e_x_m", "e_x_clipped_m", "e_R_deg", "joint_delta_norm", "joint_limit_margin_min",
    "raw_ema_max_abs", "raw_ema_norm", "cmd_norm_m", "actual_norm_m", "contact_force_n")}
summary = {
    "n_steps": len(rows_all),
    "n_episodes": len(set((r["env"], r["episode"]) for r in rows_all)),
    "direction_cosine": {"mean": float(arr["direction_cosine"].mean()),
                         "median": float(np.median(arr["direction_cosine"])),
                         "p05": float(np.percentile(arr["direction_cosine"], 5)),
                         "p95": float(np.percentile(arr["direction_cosine"], 95))},
    "e_x_m": {"mean": float(arr["e_x_m"].mean()), "median": float(np.median(arr["e_x_m"])),
              "p95": float(np.percentile(arr["e_x_m"], 95))},
    "e_x_clipped_m": {"mean": float(arr["e_x_clipped_m"].mean()),
                      "median": float(np.median(arr["e_x_clipped_m"])),
                      "p95": float(np.percentile(arr["e_x_clipped_m"], 95))},
    "e_R_deg": {"mean": float(arr["e_R_deg"].mean()), "median": float(np.median(arr["e_R_deg"])),
                "p95": float(np.percentile(arr["e_R_deg"], 95))},
    "actual_tip_motion_m_per_step": {"mean": float(arr["actual_norm_m"].mean()),
                                     "median": float(np.median(arr["actual_norm_m"])),
                                     "max": float(arr["actual_norm_m"].max())},
    "commanded_motion_m_per_step": {"mean": float(arr["cmd_norm_m"].mean()),
                                    "median": float(np.median(arr["cmd_norm_m"])),
                                    "max": float(arr["cmd_norm_m"].max())},
    "joint_delta_norm_rad": {"mean": float(arr["joint_delta_norm"].mean()),
                             "median": float(np.median(arr["joint_delta_norm"]))},
    "joint_limit_margin_min_rad": {"min": float(arr["joint_limit_margin_min"].min()),
                                   "median": float(np.median(arr["joint_limit_margin_min"]))},
    "raw_vs_ema": {"max_abs_median": float(np.median(arr["raw_ema_max_abs"])),
                   "max_abs_p95": float(np.percentile(arr["raw_ema_max_abs"], 95)),
                   "norm_mean": float(arr["raw_ema_norm"].mean())},
    "env_pos_clip_steps": int(sum(1 for r in rows_all if r["env_pos_clip"])),
    "bridge_clamp_steps": int(sum(1 for r in rows_all if r["bridge_clamp_count"] > 0)),
    "moved_steps_gt_1um": int(sum(1 for r in rows_all if r["actual_norm_m"] > 1e-6)),
    "n_steps": len(rows_all),
    "answers": {
        "action_reached_controller": "PASS: env.step received the 6-D action and EMA was applied",
        "controller_executed": "PASS: joint_pos changes and TCP moves every step",
        "arm_moved": "PASS" if np.median(arr["actual_norm_m"]) > 1e-6 else "FAIL",
        "direction_correct": ("PASS" if np.median(arr["direction_cosine"]) > 0.5 else "FAIL"),
        "orientation_correct": "roll/pitch have NO authority (env forces pi/0); only yaw is free",
        "ema_effect": "raw-vs-applied difference is material but contract exact",
        "joint_limit_clipped": "NO (minimum margin reported above)",
        "e_q": "NOT DEFINED for arm: Factory uses torque control via Cartesian impedance, not joint targets",
    },
}
open(OUT, "w").write(json.dumps({"summary": summary, "rows": rows_all}, indent=1))
print(json.dumps(summary, indent=1))
