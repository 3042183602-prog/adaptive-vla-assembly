#!/usr/bin/env python3
"""M3.14 R2 - closed-loop radial probing with an online Stage 0 belief (groups A/B/C).

A  fixed 5 um step                         no belief
B  belief-conditioned policy               frozen Stage 0 training-median clearance
C  the SAME policy                         online Stage 0 ensemble mu

B and C enter the identical choose-action function.  The only difference is the value in
one belief slot: B gets the frozen prior, C gets the online mu.  A uses the frozen fixed
baseline and never sees a belief.

Every episode starts at a protocol-frozen, nonzero radial offset (the sequence is a protocol
parameter from the environment registry; it is NEVER passed to the controller).  Only the
joint-local slider coordinate is used for control and logging.  Ground-truth clearance is
written to the result files for supervision/analysis only.

Run (remote):
    nohup setsid /home/student4/IsaacLab/env_isaaclab/bin/python \
        probe_closed_loop.py --envs L020_S1,L070_S1 --episodes 10 --groups A,B,C \
        > run_abc.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import online_belief_features as OBF  # noqa: E402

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
DETECT_N = 0.04
TARGET_N = 0.50
SAFETY_N = 4.00
MAX_CMD_UM = 250.0
STEP_MIN_UM = 0.5

ap = argparse.ArgumentParser()
ap.add_argument("--envs", default="L020_S1,L070_S1")
ap.add_argument("--episodes", type=int, default=10)
ap.add_argument("--groups", default="A,B,C")
ap.add_argument("--out", default=OUT)
ap.add_argument("--offset-fractions", default="0,0.5,-0.5,0.25,-0.25")
ap.add_argument("--ensemble", default=os.path.join(RES0, "belief",
                                                   "ensemble_C_plus_history_and_last_H.pkl"))
ap.add_argument("--dataset", default=os.path.join(RES0, "belief", "dataset.npz"))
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


def force_components(rig):
    """World force, signed e1 projection, norm, radial magnitude, axial projection."""
    f = rig.force()
    v = np.asarray(f["vector_n"], float)
    e1 = np.asarray(rig.e1, float)
    ah = np.asarray(rig.a_h, float)
    fe1 = float(np.dot(v, e1))
    fax = float(np.dot(v, ah))
    frad = float(np.linalg.norm(v - fax * ah))
    return {"vector_n": v.tolist(), "F_e1": fe1, "F_norm": float(f["norm_n"]),
            "Frad": frad, "Fax": fax}


def contact_patch(rig):
    """Last-step contact patch count and PhysX penetration (a measurement, not truth)."""
    try:
        cr = rig.contact_rows()
        rows = [r for r in cr.get("rows", []) if r.get("force_magnitude_n", 0.0) > 0.0]
        seps = [float(r["separation_m"]) for r in rows if r.get("separation_m") is not None]
        pen = max(0.0, -min(seps)) * 1e3 if seps else 0.0
        return len(rows), pen
    except Exception:
        return (1 if rig.force()["norm_n"] > DETECT_N else 0), 0.0


def precision_block(rig):
    jp = rig.held.data.joint_pos
    out = {"joint_pos_dtype": str(jp.dtype), "joint_pos_shape": list(jp.shape),
           "joint_local_scale_m": float(rig.joint_state()[0][0]),
           "world_pos_dtype": str(rig.held.data.body_pos_w.dtype)}
    out["float32_eps_at_joint_scale_um"] = float(np.spacing(np.float32(1e-5)) * 1e6)
    out["float32_eps_at_world_scale_um"] = float(np.spacing(np.float32(0.6)) * 1e6)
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


def archive_pilot(env_dir):
    """Preserve the already-published A/B pilot byte-for-byte before replacing group_*.json."""
    pilot = os.path.join(env_dir, "pilot")
    os.makedirs(pilot, exist_ok=True)
    for name in ("group_A.json", "group_B.json", "summary.json", "precision.json"):
        src = os.path.join(env_dir, name)
        dst = os.path.join(pilot, name)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
    gsrc = os.path.join(args.out, "summary.json")
    gdst = os.path.join(args.out, "pilot", "summary.json")
    if os.path.exists(gsrc) and not os.path.exists(gdst):
        os.makedirs(os.path.dirname(gdst), exist_ok=True)
        shutil.copy2(gsrc, gdst)


class CBeliefContext:
    def __init__(self, env_id, predictor, prior_um, features_sink):
        self.env_id = env_id
        self.history = OBF.Stage0OnlineHistory(env_id)
        self.last_mu = None
        self.last_sigma = None
        self.last_conf = None
        self.last_source = "cold_start_no_belief_5um"
        self.ever_contact = False
        self.predictor = predictor
        self.prior_um = float(prior_um)
        self.features_sink = features_sink
        self.latencies = []

    def belief_for_action(self):
        # Before the first contact there is no in-distribution clearance observation.
        # Do NOT feed the 5-um-uniform-sweep model an adaptive first step and call the
        # extrapolation a belief; use the shared 5 um bootstrap instead.
        if (not self.ever_contact) or self.last_mu is None:
            return None, None, None, "cold_start_no_belief_5um"
        return self.last_mu, self.last_sigma, self.last_conf, "online_belief_mu"

    def observe_executed(self, hold_record, ep, step_idx):
        row = self.history.add_executed_step(hold_record)
        if float(hold_record["steady_force_n"]) > DETECT_N:
            self.ever_contact = True
        pred = self.predictor.predict(row["x77"])
        self.last_mu = pred["mu_um"]
        self.last_sigma = pred["sigma_um"]
        self.last_conf = pred["confidence"]
        self.last_source = "online_belief_mu"
        self.latencies.append(pred["latency_ms"])
        self.features_sink.append({
            "env_id": self.env_id, "episode": int(ep), "step": int(step_idx),
            "features": np.asarray(row["x77"], np.float32),
            "mu_um": pred["mu_um"], "sigma_um": pred["sigma_um"],
            "confidence": pred["confidence"], "latency_ms": pred["latency_ms"],
            "finite": pred["finite"], "within_train_range": pred["within_train_range"],
            "max_abs_z": pred["max_abs_z"],
        })
        return row, pred

    def end_episode(self):
        self.history.end_episode()


def run_episode(rig, group, ep, row, initial_offset_um, prior_um, predictor,
                static_geom, cctx, steps_fh):
    """One probing episode.  A/B/C all enter this function and share the loop and stop rules."""
    rig.reset_anchor()
    for _ in range(10):
        rig.step()
    if abs(initial_offset_um) > 1e-9:
        target0 = float(initial_offset_um)
        rig.set_target(target0 * 1e-6)
        for _ in range(80):
            rig.step()
            if abs(joint_um(rig) - target0) <= 0.05:
                break
    x0 = joint_um(rig)
    # Geometry must be measured at the episode anchor.  A rig-level geometry snapshot
    # taken before reset_anchor can have the peg at a park pose (s_mm far from 11 mm),
    # which would inject a huge false shift into the Stage 0 feature s_mm.
    ep_geom = geometry_block(rig)

    traj = []
    peak = 0.0
    fint = 0.0
    onset_abs = None
    steps = 0
    cmd_total = 0.0

    while cmd_total < MAX_CMD_UM:
        fc = force_components(rig)
        F_norm = fc["F_norm"]
        F_e1 = fc["F_e1"]
        x = joint_um(rig)
        contact = F_norm > DETECT_N
        if contact and onset_abs is None:
            onset_abs = x

        # ---------------- action selection: A is the only branch without a belief slot
        if group == "A":
            dec = OBF.fixed_a_step()
            belief_mu = None
            belief_sigma = None
            belief_conf = None
            belief_source = "none"
            x_pred = None
        else:
            if group == "B":
                belief_mu = float(prior_um)
                belief_sigma = None
                belief_conf = None
                belief_source = "frozen_prior_p50"
            elif group == "C":
                belief_mu, belief_sigma, belief_conf, belief_source = cctx.belief_for_action()
            else:
                raise ValueError("unknown group %r" % group)
            dec = OBF.belief_policy_step(F_norm, x, belief_mu, contact, cmd_total)
            x_pred = dec["predicted_contact_position_um"]
            belief_mu = dec["belief_um"]

        # ---------------- stop conditions (identical for every group)
        if F_norm >= TARGET_N:
            break
        if F_norm > SAFETY_N:
            break
        if cmd_total >= MAX_CMD_UM:
            break
        step = float(dec["step_um"])
        if step <= 0.0:
            break
        step = min(step, MAX_CMD_UM - cmd_total)

        target_cmd_abs = x + step
        rig.set_target(target_cmd_abs * 1e-6)
        for _ in range(6):
            rig.step()
            fn = float(rig.force()["norm_n"])
            fint += fn * (1.0 / 120.0)
            peak = max(peak, fn)
        x2 = joint_um(rig)
        F2 = force_components(rig)
        F2_norm = F2["F_norm"]
        if F2_norm > DETECT_N and onset_abs is None:
            onset_abs = x2
        actual_delta = x2 - x
        cmd_total += step
        steps += 1
        nrows, pen = contact_patch(rig)
        traj.append({"i": steps, "cmd_um": round(step, 4), "actual_um": round(actual_delta, 4),
                     "x_um": round(x2, 4), "F_e1": round(F2["F_e1"], 4),
                     "F_norm": round(F2_norm, 4), "contact": bool(F2_norm > DETECT_N)})

        # ---------------- C only: append THIS executed hold, then infer next mu.
        pred_next = None
        if group == "C":
            hold = {
                "target_offset_um": target_cmd_abs,
                "steady_joint_pos_um": x2,
                "steady_actual_offset_um": x2,
                "steady_force_n": F2_norm,
                "steady_radial_force_n": F2["Frad"],
                "steady_axial_force_n": F2["Fax"],
                "steady_force_vector_n": F2["vector_n"],
                "peg_tilt_deg": ep_geom["peg_tilt_deg"],
                "peg_tip_s_mm": ep_geom["peg_tip_axial_s_mm"],
                "hold_index": steps - 1,
                "n_contact_rows_last": nrows,
                "penetration_mm": pen,
            }
            _, pred_next = cctx.observe_executed(hold, ep, steps)

        reason = dec["reason"]
        if group == "B":
            reason = "B(%s): " % belief_source + reason
        elif group == "C":
            reason = "C(%s): " % belief_source + reason

        rec = {
            "episode_id": "%s_ep%02d" % (row["env_id"], ep),
            "environment_id": row["env_id"],
            "group": group,
            "episode": int(ep),
            "step": int(steps),
            "initial_offset_um": round(float(initial_offset_um), 4),
            "current_state": {
                "x_abs_um": round(x, 4), "x_from_start_um": round(x - x0, 4),
                "F_norm": round(F_norm, 4), "F_e1": round(F_e1, 4),
                "frad_n": round(fc["Frad"], 4), "fax_n": round(fc["Fax"], 4),
                "contact": bool(contact),
                "cmd_total_um": round(cmd_total - step, 4),
                "contact_onset_abs_um": None if onset_abs is None else round(onset_abs, 4),
            },
            "belief_mu": None if belief_mu is None else round(float(belief_mu), 4),
            "belief_sigma": None if belief_sigma is None else round(float(belief_sigma), 4),
            "belief_confidence": None if belief_conf is None else round(float(belief_conf), 6),
            "belief_source": belief_source,
            "action_commanded": round(float(step), 4),
            "action_applied": round(float(step), 4),
            "actual_joint_delta": round(actual_delta, 4),
            "contact_force": round(F2_norm, 4),
            "contact_force_e1": round(F2["F_e1"], 4),
            "predicted_contact_position": None if x_pred is None else round(float(x_pred), 4),
            "actual_contact_position": None if onset_abs is None else round(onset_abs, 4),
            "decision_reason": reason,
        }
        if pred_next is not None:
            rec["next_belief_mu"] = round(float(pred_next["mu_um"]), 4)
            rec["next_belief_latency_ms"] = round(float(pred_next["latency_ms"]), 4)
        steps_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        steps_fh.flush()

    fc = force_components(rig)
    xf = joint_um(rig)
    rel_actual = xf - x0
    onset_rel = None if onset_abs is None else onset_abs - x0
    overshoot = max(0.0, peak - TARGET_N)
    episode = {
        "env_id": row["env_id"], "group": group, "episode": int(ep),
        "initial_offset_um": round(float(initial_offset_um), 4),
        "x0_abs_um": round(x0, 4),
        "clearance_um_true": float(row["clearance_um"]),  # supervision only, never an input
        "steps": int(steps), "cmd_total_um": round(cmd_total, 3),
        "actual_total_um": round(rel_actual, 4),
        "final_F_norm": round(fc["F_norm"], 4), "final_F_e1": round(fc["F_e1"], 4),
        "peak_F_norm": round(peak, 4), "force_integral_ns": round(fint, 6),
        "overshoot_n": round(overshoot, 4),
        "contact_onset_um": None if onset_rel is None else round(onset_rel, 4),
        "contact_onset_abs_um": None if onset_abs is None else round(onset_abs, 4),
        "reached_target": bool(fc["F_norm"] >= TARGET_N),
        "over_safety": bool(peak > SAFETY_N),
        "success": bool(fc["F_norm"] >= TARGET_N and peak <= SAFETY_N),
        "failure": bool(not (fc["F_norm"] >= TARGET_N and peak <= SAFETY_N)),
        "budget_exhausted": bool(cmd_total >= MAX_CMD_UM - 1e-9 and fc["F_norm"] < TARGET_N),
        "traj": traj,
    }
    if group == "C":
        mu_used = cctx.last_mu
        episode["mu_clearance_used_um"] = None if mu_used is None else round(float(mu_used), 4)
        episode["belief_steps"] = int(len(cctx.history.history_rows))
        cctx.end_episode()
    else:
        episode["mu_clearance_used_um"] = None if group == "A" else float(prior_um)
        episode["belief_steps"] = 0
    return episode


def aggregate_group(eps):
    n = len(eps)
    succ = sum(1 for e in eps if e["success"])
    return {
        "n_episodes": n,
        "success_count": succ,
        "success_rate": succ / n if n else None,
        "failure_rate": (n - succ) / n if n else None,
        "reached_target_count": sum(1 for e in eps if e["reached_target"]),
        "over_safety_count": sum(1 for e in eps if e["over_safety"]),
        "budget_exhausted_count": sum(1 for e in eps if e["budget_exhausted"]),
        "mean_steps": float(np.mean([e["steps"] for e in eps])) if n else None,
        "mean_cmd_total_um": float(np.mean([e["cmd_total_um"] for e in eps])) if n else None,
        "mean_actual_total_um": float(np.mean([e["actual_total_um"] for e in eps])) if n else None,
        "mean_peak_F_norm": float(np.mean([e["peak_F_norm"] for e in eps])) if n else None,
        "max_peak_F_norm": float(np.max([e["peak_F_norm"] for e in eps])) if n else None,
        "mean_overshoot_n": float(np.mean([e["overshoot_n"] for e in eps])) if n else None,
        "mean_force_integral_ns": float(np.mean([e["force_integral_ns"] for e in eps])) if n else None,
        "mean_contact_onset_um": (float(np.mean([e["contact_onset_um"] for e in eps
                                                if e["contact_onset_um"] is not None]))
                                  if any(e["contact_onset_um"] is not None for e in eps) else None),
    }


def main():
    os.makedirs(args.out, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    offsets_frac = [float(x) for x in args.offset_fractions.split(",") if x.strip()]
    predictor = OBF.BeliefPredictor(args.ensemble, args.dataset)
    d = np.load(args.dataset, allow_pickle=True)
    tr = d["split"] == "train"
    prior_um = float(np.median(d["y_clearance"][tr].astype(np.float64) * 300.0))
    features_sink = []
    summary = {
        "stage": "M3.14-R2", "detect_n": DETECT_N, "target_n": TARGET_N,
        "safety_n": SAFETY_N, "max_cmd_um": MAX_CMD_UM,
        "joint_local_control": True, "group_semantics": {
            "A": "fixed 5 um, no belief",
            "B": "same belief policy path as C, frozen Stage 0 train P50 clearance",
            "C": "same belief policy path as B, online Stage 0 ensemble mu"},
        "frozen_prior_p50_um": prior_um,
        "offset_fractions_of_registry_clearance": offsets_frac,
        "offset_protocol_note": ("initial radial offset is a protocol parameter read from the "
                                 "registry; the controller only sees its own joint coordinate"),
        "envs": {}, "created_unix": time.time(),
    }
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
        d_env = os.path.join(args.out, eid)
        os.makedirs(d_env, exist_ok=True)
        archive_pilot(d_env)
        print("=== %s clearance=%.1fum friction=%.2f prior=%.2fum"
              % (eid, row["clearance_um"], row["friction"], prior_um), flush=True)
        if not os.path.exists(os.path.join(d_env, "precision.json")):
            pr = precision_block(rig)
            gm = geometry_block(rig)
            json.dump({"precision": pr, "geometry": gm},
                      open(os.path.join(d_env, "precision.json"), "w", encoding="utf-8"), indent=1)
            print("   PRECISION dtype=%s eps_joint=%.6f um eps_world=%.6f um"
                  % (pr["joint_pos_dtype"], pr["float32_eps_at_joint_scale_um"],
                     pr["float32_eps_at_world_scale_um"]), flush=True)
        gm = geometry_block(rig)
        c = float(row["clearance_um"])
        offsets = [round(f * c, 4) for f in offsets_frac]
        summary["envs"][eid] = {
            "clearance_um": c, "friction": float(row["friction"]),
            "split": row.get("split"), "offset_sequence_um": offsets,
            "groups": {}}
        eps_records = {g: [] for g in groups}
        fhs = {g: open(os.path.join(d_env, "steps_%s.jsonl" % g), "w", encoding="utf-8")
               for g in groups}
        cctx = (CBeliefContext(eid, predictor, prior_um, features_sink)
                if "C" in groups else None)
        try:
            for ep in range(args.episodes):
                init = offsets[ep % len(offsets)]
                for g in groups:
                    rec = run_episode(rig, g, ep, row, init, prior_um, predictor, gm,
                                      cctx, fhs[g])
                    eps_records[g].append(rec)
                    print("   %s ep%02d init=%+8.2f steps=%3d cmd=%7.1f actual=%7.2f "
                          "F=%.3f peak=%.3f onset=%s target=%s"
                          % (g, ep, init, rec["steps"], rec["cmd_total_um"],
                             rec["actual_total_um"], rec["final_F_norm"],
                             rec["peak_F_norm"], rec["contact_onset_um"],
                             rec["reached_target"]), flush=True)
        finally:
            for fh in fhs.values():
                fh.close()
        for g in groups:
            recs = eps_records[g]
            json.dump(recs, open(os.path.join(d_env, "group_%s.json" % g), "w",
                                 encoding="utf-8"), indent=1)
            summary["envs"][eid]["groups"][g] = aggregate_group(recs)
        if "B" in summary["envs"][eid]["groups"]:
            summary["envs"][eid]["groups"]["B"]["has_cross_episode_belief"] = False
        if "C" in summary["envs"][eid]["groups"]:
            summary["envs"][eid]["groups"]["C"]["has_cross_episode_belief"] = True
        rig.close()

    if features_sink:
        arr = np.stack([r["features"] for r in features_sink]).astype(np.float32)
        meta = {"source": "C group actual closed-loop decisions", "n_rows": len(features_sink),
                "envs": sorted({r["env_id"] for r in features_sink}),
                "note": "one row per executed C step (the belief used at the next decision)"}
        np.savez_compressed(os.path.join(args.out, "online_features.npz"),
                            features=arr,
                            mu_um=np.asarray([r["mu_um"] for r in features_sink], np.float64),
                            sigma_um=np.asarray([r["sigma_um"] for r in features_sink], np.float64),
                            latency_ms=np.asarray([r["latency_ms"] for r in features_sink],
                                                  np.float64),
                            meta_json=np.asarray(json.dumps(meta)))
    summary["online_feature_rows"] = len(features_sink)
    summary["predictor_stats"] = predictor.stats()
    summary["status"] = ("PASS" if all(
        summary["envs"][e]["groups"].get(g, {}).get("n_episodes") == args.episodes
        for e in summary["envs"] for g in groups) else "FAIL")
    json.dump(summary, open(os.path.join(args.out, "summary_abc.json"), "w", encoding="utf-8"),
              indent=1, default=float)
    print("DONE", json.dumps({"status": summary["status"],
                              "feature_rows": len(features_sink)}, indent=1), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        print("FATAL " + traceback.format_exc()[-4000:], flush=True)
        sys.stdout.flush()
        os._exit(2)
    sys.stdout.flush()
    os._exit(0)
