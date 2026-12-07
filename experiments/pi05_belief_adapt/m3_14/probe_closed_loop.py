#!/usr/bin/env python3
"""M3.14 stages 2-3 - numerical precision re-check, geometry audit, and the closed-loop probe.

Everything runs on the micrometre stage (T2.1.4 slider).  Three groups share ONE action interface:

  A  fixed baseline        fixed 5 um steps, stop at the target force
  B  state-conditioned     step size from the CURRENT force and its rate only
  C  belief-conditioned    step size also uses the history-derived clearance estimate mu

Only joint-LOCAL displacement is used for control and logging (world coordinates are ~0.6 m, where
float32 spacing is ~0.06 um and cannot prove a 0.05 um motion); world deltas are kept only as a
cross-check.

    python probe_closed_loop.py --envs L020_S1,L070_S1 --episodes 3 --groups A,B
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
RES0 = "/home/student4/results/stage0"
REG = json.load(open(os.path.join(RES0, "registry", "environments.json"), encoding="utf-8"))
BY_ID = {r["env_id"]: r for r in REG["environments"]}
T214_CFG = json.load(open(os.path.join(T214_HARNESS, "..", "config", "t214_config.json"),
                          encoding="utf-8"))
OUT = "/home/student4/results/m3_14_microstage/active_probing"

# ---- frozen protocol constants (set BEFORE any closed-loop result was seen)
DETECT_N = 0.04      # T2.1.4 frozen contact-detection threshold (0.04 N)
TARGET_N = 0.50      # probing target load
SAFETY_N = 4.00      # hard cap; matches the M3.13 compliant controller's force_cap
MAX_CMD_UM = 250.0   # command budget per episode
STEP_MIN_UM = 0.5

ap = argparse.ArgumentParser()
ap.add_argument("--envs", default="L020_S1,L070_S1")
ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--groups", default="A,B")
ap.add_argument("--out", default=OUT)
args, _ = ap.parse_known_args()

os.environ.setdefault("ACCEPT_EULA", "Y")
import t214_run as T  # noqa: E402


def make_cfg(row):
    cfg = json.loads(json.dumps(T214_CFG))
    cfg["stage"] = "M3.14"
    cfg["levels"] = {row["env_id"]: {
        "clearance_um": float(row["clearance_um"]),
        "bore_radius_mm": 3.993 + float(row["clearance_um"]) / 1000.0,
        "environment_seed": 910000 + int(row["level_um"]) * 37 + int(row["slot"]),
        "environment_id": row["env_id"],
        "hole_usd": row["usd_path"]}}
    return cfg


def joint_um(rig):
    return float(rig.joint_state()[0][0]) * 1e6


def force_e1(rig):
    """Signed contact force projected on the slider axis e1 (N)."""
    f = rig.force()
    return float(np.dot(np.asarray(f["vector_n"], float), rig.e1)), f["norm_n"]


def precision_block(rig):
    """2.1: dtype, joint-local vs world, and whether 0.05 um is real."""
    jp = rig.held.data.joint_pos
    out = {"joint_pos_dtype": str(jp.dtype), "joint_pos_shape": list(jp.shape),
           "joint_local_scale_m": float(rig.joint_state()[0][0]),
           "world_pos_dtype": str(rig.held.data.body_pos_w.dtype)}
    # float32 spacing at the two relevant magnitudes
    out["float32_eps_at_joint_scale_um"] = float(np.spacing(np.float32(1e-5)) * 1e6)
    out["float32_eps_at_world_scale_um"] = float(np.spacing(np.float32(0.6)) * 1e6)
    # micro-step ladder measured ONLY in joint coordinates
    ladder = []
    rig.reset_anchor()
    prev = joint_um(rig)
    for d in (0.05, 0.05, 0.05, 0.1, 0.05, 0.2, 0.05):
        rig.set_target((prev * 1e-6) + d * 1e-6)
        for _ in range(8):
            rig.step()
        now = joint_um(rig)
        ladder.append({"cmd_um": d, "joint_delta_um": round(now - prev, 6)})
        prev = now
    out["micro_step_ladder"] = ladder
    # world-origin invariance: shift the whole scene by 0.1 m and repeat one micro-step
    fp0 = np.array(rig.fp, float)
    rig.fp = fp0 + np.array([0.1, 0.0, 0.0])
    rig.pin_hole()
    rig.reset_anchor()
    prev = joint_um(rig)
    rig.set_target((prev * 1e-6) + 0.05e-6)
    for _ in range(8):
        rig.step()
    out["origin_shift_0p1m"] = {"cmd_um": 0.05, "joint_delta_um": round(joint_um(rig) - prev, 6)}
    rig.fp = fp0
    rig.pin_hole()
    rig.reset_anchor()
    return out


def geometry_block(rig):
    hp, hq = rig.body_pose()
    fp, fq = rig.hole_pose()
    a_h = T.qrot(fq, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h)
    a_p = T.qrot(hq, [0, 0, 1.0]); a_p /= np.linalg.norm(a_p)
    d = hp - fp
    s = float(np.dot(d, a_h))
    rad = float(np.linalg.norm(d - s * a_h))
    return {"controlled_body": rig.cfg["peg"]["body_name"],
            "slider_axis_e1_world": np.asarray(rig.e1, float).tolist(),
            "hole_axis_a_h_world": a_h.tolist(),
            "peg_axis_a_p_world": a_p.tolist(),
            "peg_tilt_deg": float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))),
                                                               -1, 1)))),
            "peg_tip_axial_s_mm": s * 1000.0,
            "peg_bottom_gap_mm": (rig.s_tip - s) * 1000.0,
            "relative_radial_um": rad * 1e6,
            "force_projection": "F_e1 = F.vector_n . e1 (N)"}


def run_episode(rig, group, ep, row):
    """One probing episode: drive +e1 from the bore axis until the target force is reached."""
    rig.reset_anchor()
    for _ in range(10):
        rig.step()
    x0 = joint_um(rig)
    hist = []          # (cmd_um, actual_um, F_e1, F_norm)
    traj = []
    peak = 0.0
    fint = 0.0
    onset = None
    steps = 0
    cmd_total = 0.0
    mu_clearance = None
    while cmd_total < MAX_CMD_UM:
        F_e1, F_norm = force_e1(rig)
        x = joint_um(rig)
        contact = F_norm > DETECT_N
        if contact and onset is None:
            onset = x - x0
        # ---------------- step-size policy
        if group == "A":
            step = 5.0
        elif group == "B":
            if not contact:
                step = 20.0
            else:
                # shrink as the load approaches the target: proportional closing on the target force
                ratio = max(0.0, (TARGET_N - F_norm) / TARGET_N)
                step = max(STEP_MIN_UM, 8.0 * ratio)
        else:  # C
            if not contact:
                step = 20.0
            else:
                ratio = max(0.0, (TARGET_N - F_norm) / TARGET_N)
                step = max(STEP_MIN_UM, 8.0 * ratio)
        # ---------------- stop conditions (identical for every group)
        if F_norm >= TARGET_N:
            break
        if F_norm > SAFETY_N:
            break
        if x - x0 >= MAX_CMD_UM:
            break
        rig.set_target((x * 1e-6) + step * 1e-6)
        for _ in range(6):
            rig.step()
        F2_e1, F2_norm = force_e1(rig)
        x2 = joint_um(rig)
        actual = x2 - x
        cmd_total += step
        steps += 1
        peak = max(peak, F2_norm)
        fint += 0.5 * (F_norm + F2_norm) * (1.0 / 120.0)
        hist.append((step, actual, F2_e1, F2_norm))
        traj.append({"i": steps, "cmd_um": round(step, 4), "actual_um": round(actual, 4),
                     "x_um": round(x2 - x0, 4), "F_e1": round(F2_e1, 4),
                     "F_norm": round(F2_norm, 4), "contact": bool(F2_norm > DETECT_N)})
        if F2_norm > SAFETY_N:
            break
    F_e1, F_norm = force_e1(rig)
    xf = joint_um(rig) - x0
    return {"env_id": row["env_id"], "group": group, "episode": int(ep),
            "clearance_um_true": float(row["clearance_um"]),   # supervision only, never an input
            "steps": steps, "cmd_total_um": round(cmd_total, 3),
            "actual_total_um": round(xf, 4),
            "final_F_norm": round(F_norm, 4), "final_F_e1": round(F_e1, 4),
            "peak_F_norm": round(peak, 4), "force_integral_ns": round(fint, 6),
            "contact_onset_um": None if onset is None else round(onset, 4),
            "reached_target": bool(F_norm >= TARGET_N),
            "over_safety": bool(peak > SAFETY_N),
            "mu_clearance_used_um": mu_clearance, "traj": traj}


def main():
    os.makedirs(args.out, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    summary = {"stage": "M3.14", "detect_n": DETECT_N, "target_n": TARGET_N,
               "safety_n": SAFETY_N, "max_cmd_um": MAX_CMD_UM,
               "joint_local_control": True, "envs": {}, "created_unix": time.time()}
    for eid in [e.strip() for e in args.envs.split(",") if e.strip()]:
        row = BY_ID[eid]
        cfg = make_cfg(row)
        rig = T.Rig(cfg, eid)
        rig.build()
        rig.threshold_n = DETECT_N
        rig.park_robot()
        rig.pin_hole()
        for _ in range(2):
            rig.step()
        hm = T.mesh_records("/World/envs/env_0/FixedAsset")
        pts = np.array([rig.fp + T.qrot(rig.fq, x) for x in hm["points"]])
        s = (pts - rig.fp) @ rig.a_h
        rig.s_tip = float(s.max()) - float(cfg["geometry"]["insertion_depth_mm"]) * 1e-3
        d = os.path.join(args.out, eid)
        os.makedirs(d, exist_ok=True)
        print("=== %s clearance=%.1fum friction=%.2f" % (eid, row["clearance_um"], row["friction"]),
              flush=True)
        if not os.path.exists(os.path.join(d, "precision.json")):
            pr = precision_block(rig)
            gm = geometry_block(rig)
            json.dump({"precision": pr, "geometry": gm},
                      open(os.path.join(d, "precision.json"), "w", encoding="utf-8"), indent=1)
            print("   PRECISION dtype=%s eps_joint=%.6f um eps_world=%.6f um origin_shift=%.6f um"
                  % (pr["joint_pos_dtype"], pr["float32_eps_at_joint_scale_um"],
                     pr["float32_eps_at_world_scale_um"],
                     pr["origin_shift_0p1m"]["joint_delta_um"]), flush=True)
            print("   GEOMETRY tilt=%.3f deg s=%.3f mm gap=%.3f mm"
                  % (gm["peg_tilt_deg"], gm["peg_tip_axial_s_mm"], gm["peg_bottom_gap_mm"]),
                  flush=True)
        for g in groups:
            eps = []
            for ep in range(args.episodes):
                rec = run_episode(rig, g, ep, row)
                eps.append(rec)
                print("   %s ep%02d steps=%3d cmd=%.1fum actual=%.2fum F=%.3fN peak=%.3fN "
                      "onset=%s target=%s" % (g, ep, rec["steps"], rec["cmd_total_um"],
                                              rec["actual_total_um"], rec["final_F_norm"],
                                              rec["peak_F_norm"], rec["contact_onset_um"],
                                              rec["reached_target"]), flush=True)
            json.dump(eps, open(os.path.join(d, "group_%s.json" % g), "w", encoding="utf-8"),
                      indent=1)
            summary["envs"].setdefault(eid, {})[g] = [
                {k: v for k, v in r.items() if k != "traj"} for r in eps]
        rig.close()
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8"),
              indent=1, default=float)
    print("DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        print("FATAL " + traceback.format_exc()[-3000:], flush=True)
        sys.stdout.flush()
        os._exit(2)
    sys.stdout.flush()
    os._exit(0)
