#!/usr/bin/env python3
"""M3.14 R2 - multi-episode active-probing driver.

Run one env at a time, one Isaac process, one GPU, no concurrent environments.
Writes every episode and every step immediately so a crash leaves usable data.

    python probe_multiep.py --envs L020_S1,L070_S1,L020_S3 --episodes 10 --groups A,B

The driver uses the frozen T2.1.4 Rig interface only:
reset_anchor(), set_target(), step(), joint_state(), force().
Control and logging use joint-LOCAL displacement only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_protocol as P  # noqa: E402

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
os.environ.setdefault("ACCEPT_EULA", "Y")
import t214_run as T  # noqa: E402


def make_cfg(row: Dict[str, Any]) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(T214_CFG))
    cfg["stage"] = "M3.14"
    cfg["levels"] = {row["env_id"]: {
        "clearance_um": float(row["clearance_um"]),
        "bore_radius_mm": 3.993 + float(row["clearance_um"]) / 1000.0,
        "environment_seed": 910000 + int(row["level_um"]) * 37 + int(row["slot"]),
        "environment_id": row["env_id"],
        "hole_usd": row["usd_path"]}}
    return cfg


def jdefault(o: Any) -> Any:
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError("not JSON serializable: %r" % (type(o),))


def dump_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=jdefault)
        fh.write("\n")
    os.replace(tmp, path)


def write_jsonl(fh, obj: Dict[str, Any]) -> None:
    fh.write(json.dumps(obj, ensure_ascii=False, default=jdefault) + "\n")
    fh.flush()


def joint_um(rig) -> float:
    return float(rig.joint_state()[0][0]) * 1e6


def force_e1(rig):
    f = rig.force()
    return float(np.dot(np.asarray(f["vector_n"], float), rig.e1)), float(f["norm_n"])


def settle(rig, n: int = 10) -> None:
    for _ in range(int(n)):
        rig.step()


def geometry_snapshot(rig, row: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    hp, hq = rig.body_pose()
    fp, fq = rig.hole_pose()
    a_h = T.qrot(fq, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h)
    a_p = T.qrot(hq, [0, 0, 1.0]); a_p /= np.linalg.norm(a_p)
    d = hp - fp
    s = float(np.dot(d, a_h))
    rad = float(np.linalg.norm(d - s * a_h))
    return {
        "env_id": row["env_id"],
        "split": row.get("split"),
        "clearance_um": float(row["clearance_um"]),
        "level_um": row.get("level_um"),
        "slot": row.get("slot"),
        "taper_um": row.get("taper_um"),
        "chamfer_um": row.get("chamfer_um"),
        "chamfer_frac": row.get("chamfer_frac"),
        "friction": row.get("friction"),
        "mount_tilt_deg": row.get("mount_tilt_deg"),
        "usd_path": row.get("usd_path"),
        "usd_sha256": row.get("usd_sha256"),
        "controlled_body": rig.cfg["peg"]["body_name"],
        "slider_axis_e1_world": np.asarray(rig.e1, float).tolist(),
        "hole_axis_a_h_world": a_h.tolist(),
        "peg_axis_a_p_world": a_p.tolist(),
        "peg_tilt_deg": float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1, 1)))),
        "peg_tip_axial_s_mm": s * 1000.0,
        "peg_bottom_gap_mm": (rig.s_tip - s) * 1000.0,
        "relative_radial_um": rad * 1e6,
        "force_projection": "F_e1 = F.vector_n . e1 (N)",
        "joint_local_control": True,
        "insertion_depth_mm": float(cfg["geometry"]["insertion_depth_mm"]),
    }


def setup_rig(row: Dict[str, Any]):
    cfg = make_cfg(row)
    rig = T.Rig(cfg, row["env_id"])
    rig.build()
    rig.threshold_n = P.DETECT_N
    rig.park_robot()
    rig.pin_hole()
    settle(rig, 2)
    hm = T.mesh_records("/World/envs/env_0/FixedAsset")
    pts = np.array([rig.fp + T.qrot(rig.fq, x) for x in hm["points"]])
    s = (pts - rig.fp) @ rig.a_h
    rig.s_tip = float(s.max()) - float(cfg["geometry"]["insertion_depth_mm"]) * 1e-3
    return rig, cfg


def calibrate_bias(rig, clearance_um: float, out_dir: str,
                   step_um: float = 1.0, max_um: float = 120.0) -> Dict[str, Any]:
    """Freeze the contact-detection bias from one fine +e1 approach at d=0.

    This is a protocol calibration, not a scored episode.  It is run before the
    10 data episodes and the resulting bias is used only by the offline QC rule.
    """
    rig.reset_anchor()
    settle(rig, 10)
    start = joint_um(rig)
    last_free = 0.0
    first = None
    trace: List[Dict[str, Any]] = []
    prev = start
    prev_f = 0.0
    for i in range(1, int(round(max_um / step_um)) + 1):
        rig.set_target((prev + step_um) * 1e-6)
        settle(rig, 6)
        x = joint_um(rig)
        f_e1, f_norm = force_e1(rig)
        travel = x - start
        trace.append({"i": i, "x_um": round(x, 4), "travel_um": round(travel, 4),
                      "cmd_um": step_um, "actual_delta_um": round(x - prev, 4),
                      "F_e1": round(f_e1, 6), "F_norm": round(f_norm, 6),
                      "contact": bool(f_norm > P.DETECT_N)})
        if f_norm > P.DETECT_N:
            first = travel
            break
        last_free = travel
        prev = x
        prev_f = f_norm
    if first is None:
        rec = {"env_id": None, "clearance_um": clearance_um, "ok": False,
               "reason": "no contact within %.1f um" % max_um,
               "step_um": step_um, "trace": trace}
    else:
        lo, hi = float(last_free), float(first)
        mid = 0.5 * (lo + hi)
        rec = {
            "env_id": None,
            "clearance_um": clearance_um,
            "ok": True,
            "step_um": step_um,
            "start_joint_um": round(start, 6),
            "last_free_um": round(lo, 6),
            "first_contact_um": round(hi, 6),
            "bracket_um": [round(lo, 6), round(hi, 6)],
            "bias_um": round(mid - clearance_um, 6),
            "bias_bracket_um": [round(lo - clearance_um, 6), round(hi - clearance_um, 6)],
            "formula": "bias = midpoint(first-contact bracket) - clearance",
            "trace": trace,
        }
    dump_json(os.path.join(out_dir, "calibration.json"), rec)
    return rec


def negative_capability(rig, out_dir: str, step_um: float = 5.0,
                        max_travel_um: float = 100.0) -> Dict[str, Any]:
    """Test the -e1 side once per environment.  This is capability evidence, not data."""
    rig.reset_anchor()
    settle(rig, 10)
    start = joint_um(rig)
    probe_dir = -1
    trace: List[Dict[str, Any]] = []
    contact = False
    prev = start
    for i in range(1, int(round(max_travel_um / step_um)) + 1):
        target = max(-100.0, prev + probe_dir * step_um)
        rig.set_target(target * 1e-6)
        settle(rig, 6)
        x = joint_um(rig)
        f_e1, f_norm = force_e1(rig)
        travel = probe_dir * (x - start)
        contact = bool(f_norm > P.DETECT_N)
        trace.append({"i": i, "target_um": round(target, 4), "x_um": round(x, 4),
                      "travel_um": round(travel, 4),
                      "actual_delta_um": round(probe_dir * (x - prev), 4),
                      "F_e1": round(f_e1, 6), "F_norm": round(f_norm, 6),
                      "contact": contact})
        prev = x
        if contact:
            break
    rec = {
        "env_id": None,
        "probe_direction": probe_dir,
        "requested_travel_um": max_travel_um,
        "joint_lower_limit_um": -100.0,
        "contact_detected": contact,
        "max_travel_reached_um": round(max(r["travel_um"] for r in trace), 6) if trace else 0.0,
        "final_F_norm": trace[-1]["F_norm"] if trace else None,
        "conclusion": ("negative side contact available" if contact else
                       "NO contact on -e1 side before joint lower limit"),
        "trace": trace,
    }
    dump_json(os.path.join(out_dir, "negative_capability.json"), rec)
    return rec


def step_policy(group: str, contact: bool, f_norm: float, history_view: P.HistoryView) -> float:
    if group == "A":
        return 5.0
    # B and C share the frozen state-conditioned policy in R2.  C additionally
    # receives a history view, but no C run is claimed in this deliverable.
    if not contact:
        return 20.0
    ratio = max(0.0, (P.TARGET_N - float(f_norm)) / P.TARGET_N)
    return max(P.STEP_MIN_UM, 8.0 * ratio)


def run_episode(rig, group: str, plan: Dict[str, Any], row: Dict[str, Any],
                bias_um: Optional[float], history_view: P.HistoryView,
                jsonl_fh, out_dir: str) -> Dict[str, Any]:
    env_id = row["env_id"]
    d = float(plan["init_offset_um"])
    direction = int(plan["probe_direction"])
    rig.reset_anchor()
    settle(rig, 10)
    x_anchor = joint_um(rig)

    # ---- initialization: NOT part of the 250 um probe budget ----
    rig.set_target(float(plan["init_joint_um"]) * 1e-6)
    init_prev = x_anchor
    for k in range(20):
        rig.step()
        x = joint_um(rig)
        f_e1, f_norm = force_e1(rig)
        write_jsonl(jsonl_fh, {
            "schema": "m3.14.r2.step.v1", "env_id": env_id, "group": group,
            "episode": int(plan["episode"]), "phase": "init", "counted": False,
            "i": k + 1, "x_um": round(x, 6), "travel_um": round(x - x_anchor, 6),
            "cmd_um": None, "actual_delta_um": round(x - init_prev, 6),
            "F_e1": round(f_e1, 6), "F_norm": round(f_norm, 6),
            "contact": bool(f_norm > P.DETECT_N),
            "probe_direction": direction, "init_offset_um": d,
        })
        init_prev = x
    x_start = joint_um(rig)
    init_error = x_start - float(plan["init_joint_um"])
    # Commanded position is accumulated, not re-based on the measured joint each
    # step.  In contact the measured joint saturates against the wall; re-basing
    # would leave the target at x_actual + step and the force would plateau below
    # the target (the R1 pilot's A-group limitation).  The command budget is the
    # accumulated command, exactly as specified.
    cmd_pos = float(plan["init_joint_um"])
    f_e1_0, f_norm_0 = force_e1(rig)

    traj: List[Dict[str, Any]] = []
    cmd_total = 0.0
    steps = 0
    peak = max(0.0, f_norm_0)
    fint = 0.0
    onset = None
    onset_bracket = None
    last_free = 0.0
    contact_abs = None
    contact_F_e1 = None
    stop_reason = "budget"
    f_prev = f_norm_0
    while True:
        x = joint_um(rig)
        f_e1, f_norm = force_e1(rig)
        travel = direction * (x - x_start)
        contact = bool(f_norm > P.DETECT_N)
        peak = max(peak, f_norm)
        if contact and onset is None:
            onset = travel
            contact_abs = direction * x
            contact_F_e1 = f_e1
            onset_bracket = [round(last_free, 6), round(travel, 6)]
        if not contact:
            last_free = travel

        if f_norm >= P.TARGET_N:
            stop_reason = "target"
            break
        if f_norm > P.SAFETY_N:
            stop_reason = "safety"
            break
        if cmd_total >= P.MAX_CMD_UM - 1e-9:
            stop_reason = "budget"
            break

        step = step_policy(group, contact, f_norm, history_view)
        remaining = max(0.0, P.MAX_CMD_UM - cmd_total)
        step = min(float(step), remaining)
        if step <= 1e-9:
            stop_reason = "budget"
            break
        cmd_pos += direction * step
        rig.set_target(cmd_pos * 1e-6)
        settle(rig, P.STEPS_PER_CMD)
        x2 = joint_um(rig)
        f2_e1, f2_norm = force_e1(rig)
        actual = direction * (x2 - x)
        cmd_total += step
        steps += 1
        peak = max(peak, f2_norm)
        fint += 0.5 * (f_prev + f2_norm) * P.STEPS_PER_CMD * P.PHYSICS_DT_S
        f_prev = f2_norm
        ent = {
            "i": steps, "x_um": round(x2, 6), "travel_um": round(direction * (x2 - x_start), 6),
            "cmd_pos_um": round(cmd_pos, 6),
            "cmd_um": round(step, 6), "actual_delta_um": round(actual, 6),
            "F_e1": round(f2_e1, 6), "F_norm": round(f2_norm, 6),
            "contact": bool(f2_norm > P.DETECT_N),
        }
        traj.append(ent)
        write_jsonl(jsonl_fh, {
            "schema": "m3.14.r2.step.v1", "env_id": env_id, "group": group,
            "episode": int(plan["episode"]), "phase": "probe", "counted": True,
            "i": steps, "x_um": round(x2, 6),
            "travel_um": round(direction * (x2 - x_start), 6),
            "cmd_pos_um": round(cmd_pos, 6),
            "cmd_um": round(step, 6), "actual_delta_um": round(actual, 6),
            "F_e1": round(f2_e1, 6), "F_norm": round(f2_norm, 6),
            "contact": bool(f2_norm > P.DETECT_N),
            "probe_direction": direction, "init_offset_um": d,
        })

    x_final = joint_um(rig)
    f_e1_f, f_norm_f = force_e1(rig)
    peak = max(peak, f_norm_f)
    actual_total = direction * (x_final - x_start)
    expected = P.expected_geometry(float(row["clearance_um"]), plan, bias_um)
    rec: Dict[str, Any] = {
        "schema": "m3.14.r2.episode.v1",
        "protocol_id": P.PROTOCOL_ID,
        "env_id": env_id,
        "split": row.get("split"),
        "group": group,
        "episode": int(plan["episode"]),
        "clearance_um": float(row["clearance_um"]),
        "clearance_um_true": float(row["clearance_um"]),  # supervision only
        "offset_fraction": float(plan["offset_fraction"]),
        "init_offset_um": float(d),
        "init_joint_um": round(x_start, 6),
        "init_joint_target_um": float(plan["init_joint_um"]),
        "init_error_um": round(init_error, 6),
        "probe_direction": direction,
        "probe_direction_requested": int(plan["probe_direction_requested"]),
        "fallback_positive": bool(plan["fallback_positive"]),
        "history_view": history_view.as_dict(),
        "steps": int(steps),
        "cmd_total_um": round(cmd_total, 6),
        "actual_total_um": round(actual_total, 6),
        "final_F_norm": round(f_norm_f, 6),
        "final_F_e1": round(f_e1_f, 6),
        "peak_F_norm": round(peak, 6),
        "overshoot_N": round(peak - P.TARGET_N, 6),
        "force_integral_ns": round(fint, 9),
        "force_integral_convention": "trapezoid over 6 physics steps per command (0.05 s)",
        "contact_onset_um": None if onset is None else round(onset, 6),
        "contact_onset_bracket_um": onset_bracket,
        "contact_abs_um": None if contact_abs is None else round(contact_abs, 6),
        "contact_F_e1": None if contact_F_e1 is None else round(contact_F_e1, 6),
        "reached_target": bool(f_norm_f >= P.TARGET_N),
        "over_safety": bool(peak > P.SAFETY_N),
        "stop_reason": stop_reason,
        "expected_geometry": expected,
        "geometry_residual_um": (None if onset is None or expected["predicted_contact_onset_um"] is None
                                 else round(onset - expected["predicted_contact_onset_um"], 6)),
        "traj": traj,
    }
    qc = P.qc_episode(rec, bias_um)
    rec["qc"] = qc
    rec["qc_pass"] = qc["qc_pass"]
    rec["qc_issues"] = qc["qc_issues"]
    dump_json(os.path.join(out_dir, "episode_%02d.json" % int(plan["episode"])), rec)
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M3.14 R2 multi-episode probing driver")
    ap.add_argument("--envs", default="L020_S1,L070_S1,L020_S3")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--groups", default="A,B")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--allow-negative-probe", action="store_true",
                    help="strict specification mode; default is the +e1 fallback")
    ap.add_argument("--skip-negative-test", action="store_true")
    a = ap.parse_args(argv)

    out_root = os.path.abspath(a.out)
    os.makedirs(out_root, exist_ok=True)
    groups = [g.strip() for g in a.groups.split(",") if g.strip()]
    envs = [e.strip() for e in a.envs.split(",") if e.strip()]
    summary: Dict[str, Any] = {
        "schema": "m3.14.r2.multiep_summary.v1",
        "protocol_id": P.PROTOCOL_ID,
        "generated_utc": P.utc_now(),
        "constants": {
            "DETECT_N": P.DETECT_N, "TARGET_N": P.TARGET_N, "SAFETY_N": P.SAFETY_N,
            "MAX_CMD_UM": P.MAX_CMD_UM, "STEP_MIN_UM": P.STEP_MIN_UM,
            "STEPS_PER_CMD": P.STEPS_PER_CMD, "PHYSICS_DT_S": P.PHYSICS_DT_S,
        },
        "offset_fractions": list(P.OFFSET_FRACTIONS),
        "execution": {
            "allow_negative_probe": bool(a.allow_negative_probe),
            "mode": "strict_sign" if a.allow_negative_probe else "positive_wall_fallback",
            "groups": groups,
            "episodes_per_group": int(a.episodes),
            "envs": envs,
            "serial_single_process": True,
            "code_sha256_probe_protocol": P.sha256_file(os.path.join(HERE, "probe_protocol.py")),
            "code_sha256_probe_multiep": P.sha256_file(os.path.abspath(__file__)),
        },
        "envs": {},
        "geometry_checks": [],
        "across_envs": {},
        "history_isolation": {
            "B": "HistoryCache.view(env,B,ep) always returns 0 prior records",
            "C": "HistoryCache.view(env,C,ep) returns prior C episodes in the same env",
            "env_switch": "HistoryCache.select_environment(new_env) clears all records",
        },
    }
    cache = P.HistoryCache()
    all_records: Dict[str, List[Dict[str, Any]]] = {g: [] for g in groups}

    for eid in envs:
        row = BY_ID[eid]
        env_dir = os.path.join(out_root, "multiep", eid)
        os.makedirs(env_dir, exist_ok=True)
        print("=== %s split=%s clearance=%.1fum friction=%s ===" %
              (eid, row.get("split"), row["clearance_um"], row.get("friction")), flush=True)
        rig, cfg = setup_rig(row)
        try:
            # put the peg on the bore axis before the geometry snapshot
            rig.reset_anchor()
            settle(rig, 10)
            geo = geometry_snapshot(rig, row, cfg)
            dump_json(os.path.join(env_dir, "geometry.json"), geo)
            print("   geometry e1=%s tilt=%.3fdeg s=%.3fmm gap=%.3fmm" %
                  (geo["slider_axis_e1_world"], geo["peg_tilt_deg"],
                   geo["peg_tip_axial_s_mm"], geo["peg_bottom_gap_mm"]), flush=True)

            cal = calibrate_bias(rig, float(row["clearance_um"]), env_dir)
            cal["env_id"] = eid
            dump_json(os.path.join(env_dir, "calibration.json"), cal)
            if not cal["ok"]:
                print("   CALIBRATION FAILED: %s" % cal["reason"], flush=True)
                bias = None
            else:
                bias = float(cal["bias_um"])
                print("   calibration bias=%.3f um bracket=%s" %
                      (bias, cal["bracket_um"]), flush=True)

            if not a.skip_negative_test:
                neg = negative_capability(rig, env_dir)
                neg["env_id"] = eid
                dump_json(os.path.join(env_dir, "negative_capability.json"), neg)
                print("   negative capability: contact=%s max_travel=%.1fum" %
                      (neg["contact_detected"], neg["max_travel_reached_um"]), flush=True)
            else:
                neg = None

            plan = P.make_offset_plan(float(row["clearance_um"]), a.episodes,
                                      allow_negative_probe=a.allow_negative_probe)
            dump_json(os.path.join(env_dir, "offset_plan.json"), {
                "protocol_id": P.PROTOCOL_ID, "env_id": eid,
                "clearance_um": float(row["clearance_um"]),
                "allow_negative_probe": bool(a.allow_negative_probe),
                "plan": plan, "sha256": P.json_sha256(plan)})

            env_summary: Dict[str, Any] = {
                "env_id": eid, "split": row.get("split"),
                "clearance_um": float(row["clearance_um"]),
                "geometry": geo, "calibration": cal,
                "negative_capability": neg, "offset_plan": plan,
                "groups": {},
            }
            cache.select_environment(eid)

            for g in groups:
                gdir = os.path.join(env_dir, "group_%s" % g)
                os.makedirs(gdir, exist_ok=True)
                jsonl_path = os.path.join(gdir, "steps_%s.jsonl" % g)
                eps: List[Dict[str, Any]] = []
                with open(jsonl_path, "w", encoding="utf-8") as fh:
                    for p in plan:
                        view = cache.view(eid, g, int(p["episode"]))
                        rec = run_episode(rig, g, p, row, bias, view, fh, gdir)
                        cache.record_episode(eid, g, rec)
                        eps.append(rec)
                        all_records[g].append(rec)
                        print("   %s ep%02d d=%+7.2fum start=%+7.2fum dir=%+d "
                              "steps=%3d cmd=%6.1f actual=%7.2f F=%.3f peak=%.3f "
                              "over=%+.3f onset=%s qc=%s" %
                              (g, rec["episode"], rec["init_offset_um"],
                               rec["init_joint_um"], rec["probe_direction"],
                               rec["steps"], rec["cmd_total_um"], rec["actual_total_um"],
                               rec["final_F_norm"], rec["peak_F_norm"],
                               rec["overshoot_N"], rec["contact_onset_um"],
                               rec["qc_pass"]), flush=True)
                dump_json(os.path.join(gdir, "episodes.json"), eps)
                env_summary["groups"][g] = {
                    "episodes": eps,
                    "metrics": P.summarize_episodes(eps),
                    "files": {
                        "episodes_json": os.path.join(gdir, "episodes.json"),
                        "steps_jsonl": jsonl_path,
                    },
                }
                summary["geometry_checks"].extend([
                    {"env_id": eid, "group": g, "episode": r["episode"],
                     "init_offset_um": r["init_offset_um"],
                     "init_joint_um": r["init_joint_um"],
                     "probe_direction": r["probe_direction"],
                     "clearance_um": r["clearance_um"],
                     "bias_um": bias,
                     "predicted_onset_um": r["expected_geometry"]["predicted_contact_onset_um"],
                     "last_free_um": (r["contact_onset_bracket_um"] or [None, None])[0],
                     "first_contact_um": (r["contact_onset_bracket_um"] or [None, None])[1],
                     "contact_onset_um": r["contact_onset_um"],
                     "residual_um": r["geometry_residual_um"],
                     "contact_abs_um": r["contact_abs_um"],
                     "qc_pass": r["qc_pass"],
                     "qc_issues": r["qc_issues"]}
                    for r in eps])
            summary["envs"][eid] = env_summary
            dump_json(os.path.join(env_dir, "env_summary.json"), env_summary)
        finally:
            rig.close()

    for g in groups:
        summary["across_envs"][g] = {
            "metrics": P.summarize_episodes(all_records[g]),
            "n_episodes": len(all_records[g]),
        }
    dump_json(os.path.join(out_root, "summary_multiep.json"), summary)
    dump_json(os.path.join(out_root, "multiep", "summary_multiep.json"), summary)
    print("DONE summary=%s" % os.path.join(out_root, "summary_multiep.json"), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        print("FATAL " + traceback.format_exc()[-4000:], flush=True)
        sys.stdout.flush()
        os._exit(2)
