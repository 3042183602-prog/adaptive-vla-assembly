#!/usr/bin/env python3
"""Stage 0 - continuous-interaction probe dataset over MANY physical environments.

Protocol (one process per environment, resumable)
------------------------------------------------
For one physical environment (its own hole USD + friction + mount tilt), K episodes are run back
to back inside the SAME Isaac env instance, so the bore geometry, the material and the fixture are
identical across the K episodes and differ between environments.  Each episode is a quasi-static
radial probe sweep against the bore:

    * the peg is the moving link of a 1-DOF prismatic joint whose axis is the hole radial
      direction, driven by an implicit position servo (this is the T2.1.4 mechanism, and it is what
      makes um-level radial positioning possible at all - an arm-driven approach cannot);
    * the hole is pinned every physics step to the episode's pose, which carries the episode's
      relative TILT, so the episode's contact geometry differs even inside one environment;
    * at every commanded offset the harness steps until a stated settling criterion holds and then
      measures the steady state from the peg-side ContactSensor filtered to the hole body.

What is recorded per hold: commanded offset, measured actual offset, joint state, 3-D contact
force (norm / axial / radial), contact class counts, penetration, settling diagnostics.
What is recorded per episode: the physical ground truth (clearance, taper, chamfer, friction,
mount tilt), the realised tilt, the sweep schedule, the outcome scalars.
Physical ground truth is SUPERVISION ONLY - it is never an input to any model.

    python stage0_probe.py --env L020_S0 --episodes 10
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
T214_HARNESS = "/home/student4/experiments/pi05_belief_adapt/t2_1_4_quasistatic/harness"
sys.path.insert(0, T214_HARNESS)

DESIGN = json.load(open(os.path.join(HERE, "stage0_design.json"), encoding="utf-8"))
RES = DESIGN["server"]["results_dir"]
REG = json.load(open(os.path.join(RES, "registry", "environments.json"), encoding="utf-8"))
BY_ID = {r["env_id"]: r for r in REG["environments"]}
OUT = os.path.join(RES, "probe")

T214_CFG = json.load(open(os.path.join(T214_HARNESS, "..", "config", "t214_config.json"),
                          encoding="utf-8"))
THRESHOLD_N = 0.04          # frozen in T2.1.4 from zero-offset noise, never re-tuned here

ap = argparse.ArgumentParser()
ap.add_argument("--env", required=True)
ap.add_argument("--episodes", type=int, default=10)
ap.add_argument("--out", default=OUT)
args, _ = ap.parse_known_args()

os.environ.setdefault("ACCEPT_EULA", "Y")
import t214_run as T  # noqa: E402  (imports the proven T2.1.4 Rig; its main() is __main__-guarded)


def episode_schedule(env_row, ep, n_episodes):
    """Deterministic per-episode interaction schedule (no RNG shared with the physics streams)."""
    rng = np.random.default_rng(900000 + 7919 * int(env_row["level_um"])
                               + 104729 * int(env_row["slot"]) + 17 * ep)
    clearance = float(env_row["clearance_um"])
    # sweep far enough to reach contact for this environment, with a per-episode variation so that
    # successive episodes of one environment sample different parts of the contact curve
    reach_um = clearance + float(rng.uniform(80.0, 160.0))
    max_um = float(np.ceil(reach_um / 5.0) * 5.0)
    max_um = float(min(max(40.0, max_um), 260.0))
    # relative tilt: a third of the episodes are parallel, the rest are tilted up to 0.9 deg
    tilt_deg = 0.0 if (ep % 3 == 0) else float(rng.uniform(0.15, 0.9))
    azimuth = float(rng.uniform(0.0, 2.0 * math.pi))
    return {"max_offset_um": max_um, "step_um": 5.0, "tilt_deg": tilt_deg,
            "tilt_axis_azimuth_rad": azimuth}


def base_cfg(env_row):
    cfg = json.loads(json.dumps(T214_CFG))
    cfg["stage"] = "Stage0"
    cfg["server"] = dict(cfg["server"])
    cfg["server"]["exp_dir"] = HERE
    cfg["server"]["results_dir"] = os.path.join(RES, "probe")
    cfg["server"]["store_root"] = os.path.join(RES, "probe", "store")
    cfg["levels"] = {env_row["env_id"]: {
        "clearance_um": float(env_row["clearance_um"]),
        "bore_radius_mm": 3.993 + float(env_row["clearance_um"]) / 1000.0,
        "environment_seed": 700000 + 101 * int(env_row["level_um"]) + int(env_row["slot"]),
        "environment_id": env_row["env_id"],
        "hole_usd": env_row["usd_path"],
    }}
    cfg["contact"] = dict(cfg["contact"])
    cfg["contact"]["event_threshold_n"] = THRESHOLD_N
    cfg["contact"]["friction"] = float(env_row["friction"])
    cfg["physics"] = dict(cfg["physics"])
    return cfg


def tilt_quat(axis_azimuth, tilt_deg):
    """Small-angle tilt of the hole about a horizontal axis at the given azimuth."""
    if tilt_deg <= 0.0:
        return np.array([0.0, 0.0, 0.0, 1.0])
    ax = np.array([math.cos(axis_azimuth), math.sin(axis_azimuth), 0.0])
    half = math.radians(tilt_deg) * 0.5
    return np.concatenate([ax * math.sin(half), [math.cos(half)]])


def quat_mul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                     w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


class Logger:
    def __init__(self, rig):
        self.rig = rig
        self.step = -1

    def after_step(self, phase, target_um, hold_index):
        self.step += 1
        return self.rig.observe(phase, target_um, self.step, hold_index)


def run_environment(env_row, n_episodes):
    outdir = os.path.join(args.out, env_row["env_id"])
    os.makedirs(outdir, exist_ok=True)
    index_path = os.path.join(outdir, "index.json")
    index = {"env_id": env_row["env_id"], "episodes": []}
    if os.path.exists(index_path):
        try:
            index = json.load(open(index_path, encoding="utf-8"))
        except Exception:
            pass
    done = {int(e["episode_index"]) for e in index["episodes"]}
    with open(os.path.join(outdir, "env.json"), "w", encoding="utf-8") as f:
        json.dump(env_row, f, indent=1, default=float)

    cfg = base_cfg(env_row)
    with open(os.path.join(outdir, "config_used.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1, default=float)

    # per-environment friction is a physical property of the material pair; it must be applied at
    # env construction, so the task-config factory is wrapped for the duration of this build
    _orig_parse = T.parse_env_cfg

    def _parse_with_friction(task, device="cuda:0", num_envs=1, **kw):
        c = _orig_parse(task, device=device, num_envs=num_envs, **kw)
        c.task.fixed_asset_cfg.friction = float(env_row["friction"])
        return c

    T.parse_env_cfg = _parse_with_friction
    try:
        rig = T.Rig(cfg, env_row["env_id"])
        rig.build()
    finally:
        T.parse_env_cfg = _orig_parse
    rig.threshold_n = THRESHOLD_N
    park = rig.park_robot()
    # live geometry: bore planes and the peg-tip axial station (same derivation as T2.1.4)
    rig.pin_hole()
    for _ in range(2):
        rig.step()
    hole_mesh = T.mesh_records("/World/envs/env_0/FixedAsset")
    hole_pts = np.array([rig.fp + T.qrot(rig.fq, x) for x in hole_mesh["points"]])
    hole_s = (hole_pts - rig.fp) @ rig.a_h
    s_bottom, s_top = float(hole_s.min()), float(hole_s.max())
    depth_m = float(cfg["geometry"]["insertion_depth_mm"]) * 1e-3
    rig.s_tip = float(s_top - depth_m)
    base_fp = np.array(rig.fp, float)
    base_fq = np.array(rig.fq, float)
    mount_tilt = float(env_row["mount_tilt_deg"])
    geometry = {"bore_bottom_axial_mm": s_bottom * 1000.0, "bore_top_axial_mm": s_top * 1000.0,
                "peg_tip_axial_mm": rig.s_tip * 1000.0,
                "requested_insertion_depth_mm": depth_m * 1000.0,
                "mount_tilt_deg": mount_tilt}
    with open(os.path.join(outdir, "geometry.json"), "w", encoding="utf-8") as f:
        json.dump(geometry, f, indent=1, default=float)
    print("GEOMETRY " + json.dumps(geometry), flush=True)

    rows_all = []
    for ep in range(n_episodes):
        if ep in done:
            continue
        sched = episode_schedule(env_row, ep, n_episodes)
        q_tilt = tilt_quat(sched["tilt_axis_azimuth_rad"], sched["tilt_deg"])
        q_mount = tilt_quat(math.pi * 0.5, mount_tilt)   # fixed fixture tilt, x-axis rotation
        rig.fp = base_fp.copy()
        rig.fq = quat_mul(quat_mul(base_fq, q_mount), q_tilt)
        rig.fq = rig.fq / np.linalg.norm(rig.fq)
        rig.a_h = T.qrot(rig.fq, [0.0, 0.0, 1.0])
        rig.a_h /= np.linalg.norm(rig.a_h)
        rig.reset_anchor()
        log = Logger(rig)
        holds = []
        events = []
        t0 = time.perf_counter()
        targets = np.arange(0.0, sched["max_offset_um"] + 1e-9, sched["step_um"])
        for hi, tgt in enumerate(targets):
            rig.set_target(float(tgt) * 1e-6)
            hold = rig.settle_and_measure(log, float(tgt), "sweep", hi, events if False else None)
            holds.append(hold)
        dt = time.perf_counter() - t0

        fn = [h["steady_force_n"] for h in holds]
        ao = [h["steady_actual_offset_um"] for h in holds]
        touched = [i for i, v in enumerate(fn) if v > THRESHOLD_N]
        episode = {
            "env_id": env_row["env_id"], "episode_index": int(ep),
            "physical_ground_truth": {k: env_row[k] for k in
                                      ("level_um", "clearance_um", "taper_um", "chamfer_frac",
                                       "chamfer_um", "friction", "mount_tilt_deg", "split")},
            "schedule": sched,
            "realised": {"hole_tilt_deg": float(sched["tilt_deg"]),
                         "peg_tilt_median_deg": float(np.median([h["peg_tilt_deg"]
                                                                 for h in holds])),
                         "peg_tip_s_mm_median": float(np.median([h["peg_tip_s_mm"]
                                                                 for h in holds]))},
            "n_holds": len(holds), "wall_s": round(dt, 2), "park": park,
            "threshold_n": THRESHOLD_N,
            "outcome": {
                "first_contact_hold": int(touched[0]) if touched else -1,
                "first_contact_target_um": float(targets[touched[0]]) if touched else -1.0,
                "first_contact_actual_um": float(ao[touched[0]]) if touched else -1.0,
                "max_force_n": float(max(fn)), "max_actual_offset_um": float(max(ao)),
                "n_contact_holds": len(touched),
                "n_unsettled_holds": int(sum(1 for h in holds if not h["settled"])),
                "force_at_max_offset_n": float(fn[-1]),
                # NOTE: the servo cannot push the peg past the bore wall, so the ACTUAL radial
                # displacement saturates once contact is made and a force-vs-actual slope is
                # meaningless there.  The physically meaningful stiffness is force vs the
                # COMMANDED offset, which is the T2.1.4 convention.
                "force_slope_vs_target_n_per_um": (float((fn[-1] - fn[touched[0]])
                                                         / max(float(targets[-1])
                                                               - float(targets[touched[0]]), 1e-9))
                                                   if touched else None),
                "force_slope_vs_actual_n_per_um": (float((fn[-1] - fn[touched[0]])
                                                         / max(ao[-1] - ao[touched[0]], 1e-9))
                                                   if touched else None),
            },
            "holds": [{k: v for k, v in h.items() if k != "series"} for h in holds],
        }
        with open(os.path.join(outdir, "ep_%03d.json" % ep), "w", encoding="utf-8") as f:
            json.dump(episode, f, indent=1, default=float)
        with open(os.path.join(outdir, "ep_%03d_steps.jsonl" % ep), "w", encoding="utf-8") as f:
            for h in holds:
                for o in h["series"]:
                    f.write(json.dumps({
                        "hold": o["hold_index"], "step": o["step_index"],
                        "t": round(o["time_s"], 6),
                        "target_um": o["target_offset_um"],
                        "q_um": round(o["joint_pos_um"], 4),
                        "actual_um": round(o["actual_offset_um"], 4),
                        "F": round(o["force_norm_n"], 6),
                        "F_rad": round(o["force_radial_n"], 6),
                        "F_ax": round(o["force_axial_n"], 6),
                        "fx": round(o["force_vector_n"][0], 6),
                        "fy": round(o["force_vector_n"][1], 6),
                        "fz": round(o["force_vector_n"][2], 6),
                        "tilt": round(o["peg_tilt_deg"], 4),
                        "s_mm": round(o["peg_tip_s_mm"], 4),
                    }) + "\n")
        index["episodes"].append({"episode_index": int(ep), **episode["outcome"],
                                  "wall_s": episode["wall_s"]})
        tmp = index_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=1, default=float)
        os.replace(tmp, index_path)
        rows_all.append(index["episodes"][-1])
        print("EP %s %02d holds=%d first_contact=%s maxF=%.3fN wall=%.1fs"
              % (env_row["env_id"], ep, len(holds),
                 episode["outcome"]["first_contact_target_um"],
                 episode["outcome"]["max_force_n"], dt), flush=True)
    rig.close()
    return index


def main():
    env_row = BY_ID[args.env]
    os.makedirs(args.out, exist_ok=True)
    idx = run_environment(env_row, args.episodes)
    print("DONE " + json.dumps({"env_id": args.env, "episodes": len(idx["episodes"])}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print("FATAL " + json.dumps({"error": repr(e), "tb": traceback.format_exc()[-3000:]}),
              flush=True)
        sys.stdout.flush()
        os._exit(2)
    sys.stdout.flush()
    os._exit(0)
