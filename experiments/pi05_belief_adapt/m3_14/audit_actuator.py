#!/usr/bin/env python3
"""M3.14 stage 1 - audit the micrometre stage (the T2.1.4 prismatic slider).

Measures, in free travel (peg lifted clear of the bore so nothing touches):
  * degrees of freedom and the physical meaning of the control input
  * command resolution vs ACTUAL motion resolution vs static accuracy vs repeatability
  * step response: settling time and overshoot
  * force-feedback rate and the frame the force is reported in

Units: all lengths are micrometres unless the key says _m.
    python audit_actuator.py --env L130_S1 --out /home/student4/results/m3_14_microstage
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T214_HARNESS = "/home/student4/experiments/pi05_belief_adapt/t2_1_4_quasistatic/harness"
sys.path.insert(0, T214_HARNESS)
DESIGN = json.load(open("/home/student4/experiments/pi05_belief_adapt/stage0/stage0_design.json",
                        encoding="utf-8"))
RES = "/home/student4/results/stage0"
REG = json.load(open(os.path.join(RES, "registry", "environments.json"), encoding="utf-8"))
BY_ID = {r["env_id"]: r for r in REG["environments"]}
T214_CFG = json.load(open(os.path.join(T214_HARNESS, "..", "config", "t214_config.json"),
                          encoding="utf-8"))

ap = argparse.ArgumentParser()
ap.add_argument("--env", default="L130_S1")
ap.add_argument("--out", default="/home/student4/results/m3_14_microstage")
ap.add_argument("--clear-mm", type=float, default=3.0)
args, _ = ap.parse_known_args()

os.environ.setdefault("ACCEPT_EULA", "Y")
import t214_run as T  # noqa: E402


def make_cfg(row):
    cfg = json.loads(json.dumps(T214_CFG))
    cfg["stage"] = "M3.14"
    cfg["levels"] = {row["env_id"]: {
        "clearance_um": float(row["clearance_um"]),
        "bore_radius_mm": 3.993 + float(row["clearance_um"]) / 1000.0,
        "environment_seed": 810000 + int(row["level_um"]) * 31 + int(row["slot"]),
        "environment_id": row["env_id"],
        "hole_usd": row["usd_path"]}}
    return cfg


def settle(rig, max_steps=200, tol_um=0.02, need=4):
    """Step until the joint position stops changing (free travel has no contact so it converges)."""
    prev, calm, n = None, 0, 0
    for n in range(1, max_steps + 1):
        rig.step()
        q = float(rig.joint_state()[0][0]) * 1e6
        if prev is not None and abs(q - prev) < tol_um:
            calm += 1
            if calm >= need:
                break
        else:
            calm = 0
        prev = q
    return n, float(rig.joint_state()[0][0]) * 1e6


def main():
    row = BY_ID[args.env]
    os.makedirs(args.out, exist_ok=True)
    cfg = make_cfg(row)
    rig = T.Rig(cfg, row["env_id"])
    rig.build()
    rig.threshold_n = 0.04
    park = rig.park_robot()
    # live geometry, as in T2.1.4
    rig.pin_hole()
    for _ in range(2):
        rig.step()
    hole_mesh = T.mesh_records("/World/envs/env_0/FixedAsset")
    hp = np.array([rig.fp + T.qrot(rig.fq, x) for x in hole_mesh["points"]])
    s = (hp - rig.fp) @ rig.a_h
    s_top = float(s.max())
    # FREE TRAVEL: lift the hole by --clear-mm so the peg cannot touch during calibration
    rig.s_tip = s_top + args.clear_mm * 1e-3
    rep = {"stage": "M3.14-actuator-audit", "env": args.env,
           "clearance_um": row["clearance_um"], "friction": row["friction"],
           "hole_usd": row["usd_path"], "park": park,
           "control_input": {
               "channel": "set_joint_position_target_index on PhysicsPrismaticJoint 'slider'",
               "units": "metres along the hole radial direction e1",
               "servo": dict(rig.servo), "physics_dt_s": float(rig.physics_dt),
               "decimation": int(cfg["physics"]["decimation"]),
               "force_feedback_hz": 1.0 / float(rig.physics_dt)},
           "dof": {"joint_names": list(rig.joint_names), "body_names": list(rig.body_names),
                   "n_dof": len(rig.joint_names)},
           "frames": {"e1_world": rig.e1.tolist(), "a_h_world": rig.a_h.tolist(),
                      "force_frame": "world (ContactSensor force_matrix_w, peg filtered to hole)",
                      "note": "radial component = F - (F.a_h) a_h; the slider axis is e1"}}

    # ---- 1. resolution: command one step, settle, read the actual displacement
    res = []
    for d_um in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        rig.reset_anchor()
        settle(rig)
        q0 = float(rig.joint_state()[0][0]) * 1e6
        rig.set_target((q0 * 1e-6) + d_um * 1e-6)
        n, q1 = settle(rig)
        res.append({"cmd_um": d_um, "actual_um": round(q1 - q0, 4),
                    "error_um": round(q1 - q0 - d_um, 4), "settle_steps": n,
                    "world_um": round(float(np.linalg.norm(rig.body_pose()[0] - rig.fp)) * 1e6, 3)})
        print("RES %6.2f um -> %8.4f um (settle %d)" % (d_um, q1 - q0, n), flush=True)
    rep["resolution"] = res

    # ---- 2. step response: latency to 63% / 95% of a 10 um step
    rig.reset_anchor()
    settle(rig)
    q0 = float(rig.joint_state()[0][0]) * 1e6
    rig.set_target((q0 * 1e-6) + 10e-6)
    trace = []
    for k in range(120):
        rig.step()
        trace.append(float(rig.joint_state()[0][0]) * 1e6 - q0)
    trace = np.array(trace)
    t63 = next((i for i, v in enumerate(trace) if v >= 0.63 * 10.0), None)
    t95 = next((i for i, v in enumerate(trace) if v >= 0.95 * 10.0), None)
    rep["step_response"] = {"cmd_um": 10.0, "t63_steps": t63, "t95_steps": t95,
                            "t63_ms": round(t63 * float(rig.physics_dt) * 1e3, 2) if t63 else None,
                            "t95_ms": round(t95 * float(rig.physics_dt) * 1e3, 2) if t95 else None,
                            "overshoot_um": round(float(trace.max() - 10.0), 4),
                            "trace_um": [round(float(v), 4) for v in trace[:60]]}

    # ---- 3. repeatability: 8 identical cycles +-10 um, measure spread of the two endpoints
    ends_hi, ends_lo = [], []
    for _ in range(8):
        rig.set_target(10e-6)
        settle(rig)
        ends_hi.append(float(rig.joint_state()[0][0]) * 1e6)
        rig.set_target(0.0)
        settle(rig)
        ends_lo.append(float(rig.joint_state()[0][0]) * 1e6)
    rep["repeatability"] = {
        "upper_um": {"mean": round(float(np.mean(ends_hi)), 4), "p2p": round(float(np.ptp(ends_hi)), 4),
                     "std": round(float(np.std(ends_hi)), 4)},
        "lower_um": {"mean": round(float(np.mean(ends_lo)), 4), "p2p": round(float(np.ptp(ends_lo)), 4),
                     "std": round(float(np.std(ends_lo)), 4)}}

    # ---- 4. backlash / deadband: approach 10 um from below and from above
    up, down = [], []
    for _ in range(4):
        rig.set_target(0.0)
        settle(rig)
        rig.set_target(10e-6)
        settle(rig)
        up.append(float(rig.joint_state()[0][0]) * 1e6)
        rig.set_target(20e-6)
        settle(rig)
        rig.set_target(10e-6)
        settle(rig)
        down.append(float(rig.joint_state()[0][0]) * 1e6)
    rep["hysteresis"] = {"from_below_mean_um": round(float(np.mean(up)), 4),
                         "from_above_mean_um": round(float(np.mean(down)), 4),
                         "gap_um": round(float(np.mean(up)) - float(np.mean(down)), 4)}

    # ---- 5. force channel sanity in free travel (should read ~0)
    rig.set_target(0.0)
    settle(rig)
    f = rig.force()
    rep["free_travel_force"] = {"norm_n": f["norm_n"], "matrix_available": f["matrix_available"]}

    rep["created_unix"] = time.time()
    path = os.path.join(args.out, "actuator_audit.json")
    json.dump(rep, open(path, "w", encoding="utf-8"), indent=1, default=float)
    print("AUDIT_OK " + json.dumps({k: rep[k] for k in
                                    ("resolution", "step_response", "repeatability", "hysteresis",
                                     "free_travel_force", "dof")}, default=float), flush=True)
    rig.close()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        print("FATAL " + traceback.format_exc()[-3000:], flush=True)
        sys.stdout.flush()
        os._exit(2)
