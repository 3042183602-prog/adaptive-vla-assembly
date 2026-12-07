#!/usr/bin/env python3
"""M3.13 - low-speed compliant force-feedback peg-in-hole baseline.

Why this exists
---------------
The frozen PPO cannot thread any bore below ~500 um (measured: 20/44/78/132/266/480/700 um all
fail, the peg stops on the bore face with 5-22 N).  A closed-loop belief experiment is meaningless
until *something* can insert, so this script builds an independent engineering baseline: a slow,
force-feedback, search-and-comply controller that drives the SAME 6-dim task action interface the
VLA uses.

What it may and may not use
---------------------------
Only observable quantities: the measured relative pose of the fingertip w.r.t. the hole
(the same signal the policy observation carries), the peg-side contact wrench filtered to the hole
body, and joint state.  The clearance, the friction and the tilt are NEVER read by the controller -
they exist only for the offline analysis of which conditions succeed.

The controller teleports nothing, disables no collision and does not change the success criterion.
It commands the task's own action interface (delta pose -> differential IK -> arm).

Action semantics (read from factory_env._apply_action)
------------------------------------------------------
    pos_action = action[0:3] * pos_threshold        metres, delta from the current fingertip pose
    rot_action = action[3:6] * rot_threshold        axis-angle radians
    the deviation from the hole frame is clipped to pos_action_bounds (5 cm)
    roll and pitch of the target are forced upright by the task -> only yaw is commandable

Therefore axis alignment through the action interface is NOT available in this task; the controller
corrects lateral position and depth only.  This is recorded as a limitation, not worked around.

    python compliant_insert.py --env L020_S0 --episodes 5
    python compliant_insert.py --all-envs --episodes 5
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
DESIGN_PATH = "/home/student4/experiments/pi05_belief_adapt/stage0/stage0_design.json"
DESIGN = json.load(open(DESIGN_PATH, encoding="utf-8"))
RES = DESIGN["server"]["results_dir"]
REG = json.load(open(os.path.join(RES, "registry", "environments.json"), encoding="utf-8"))
BY_ID = {r["env_id"]: r for r in REG["environments"]}
OUT = "/home/student4/results/m3_13_vla_closed_loop/compliant_baseline"
H_HOLE = 0.025
QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)

# --- controller parameters (fixed BEFORE any result was seen; never tuned per environment)
P = {
    "contact_force_n": 0.20,      # |F| above this counts as contact
    "force_cap_n": 4.0,           # never push harder than this during insertion
    "v_axial_m_s": 0.0004,        # 0.4 mm/s descent
    "v_lateral_m_s": 0.0006,      # 0.6 mm/s lateral search
    "hover_mm": 3.0,              # start this far above the bore mouth
    "press_depth_mm": 1.2,        # press this deep before declaring "not entering"
    "spiral_r_max_mm": 1.2,       # lateral search radius ceiling
    "spiral_pitch_mm": 0.05,      # radial growth per revolution
    "jam_steps": 60,              # no depth progress for this many steps -> jam
    "jam_progress_um": 20.0,
    "max_recoveries": 3,
    "max_steps": 900,
    "admittance_m_per_n": 5.0e-5,  # 5 N of lateral force -> 250 um of compliant motion
    "depth_target_mm": 20.0,      # considered inserted
}

ap = argparse.ArgumentParser()
ap.add_argument("--env", default="")
ap.add_argument("--all-envs", action="store_true")
ap.add_argument("--episodes", type=int, default=5)
ap.add_argument("--out", default=OUT)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--usd", default="", help="raw USD override (skips the Stage 0 registry)")
ap.add_argument("--label", default="", help="label for --usd runs")
ap.add_argument("--v-axial-mm-s", type=float, default=0.0)
ap.add_argument("--v-lateral-mm-s", type=float, default=0.0)
ap.add_argument("--settle-steps", type=int, default=45)
ap.add_argument("--spiral-r-max-mm", type=float, default=0.0)
ap.add_argument("--start-gap-mm", type=float, default=0.0,
                help="if >0, place the HOLE so its mouth sits this far below the peg tip before "
                     "the episode starts.  This only shortens the closed-loop-free air travel; the "
                     "peg is never teleported, no collision is disabled and the success criterion "
                     "is untouched.  The hole pose is an initial condition, exactly as in Stage 0.")
args, _ = ap.parse_known_args()
if args.v_axial_mm_s > 0:
    P["v_axial_m_s"] = args.v_axial_mm_s * 1e-3
if args.v_lateral_mm_s > 0:
    P["v_lateral_m_s"] = args.v_lateral_mm_s * 1e-3
if args.spiral_r_max_mm > 0:
    P["spiral_r_max_mm"] = args.spiral_r_max_mm

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"headless": True, "enable_cameras": False}).app
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

PEG_BODY = "/World/envs/env_.*/HeldAsset/" + DESIGN["peg"]["body_name"]
HOLE_BODY = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"


def quat_rot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def axis_angle(axis, ang):
    ax = np.asarray(axis, float)
    ax /= (np.linalg.norm(ax) + 1e-12)
    s = math.sin(0.5 * ang)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(0.5 * ang)])


def quat_mul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                     w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


class Rig:
    def __init__(self, row):
        self.row = row
        cfg = parse_env_cfg(DESIGN["task"], device=args.device, num_envs=1)
        # the task's own 149-step episode budget is shorter than this controller needs (settle +
        # approach + search), and it silently truncated the first run at 103 control steps
        cfg.episode_length_s = 1.0e6
        cfg.task.duration_s = 1.0e6
        cfg.task.fixed_asset_cfg.usd_path = row["usd_path"]
        cfg.task.fixed_asset.spawn.usd_path = row["usd_path"]
        cfg.task.fixed_asset_cfg.friction = float(row["friction"])
        cfg.task.fixed_asset.spawn.activate_contact_sensors = True
        cfg.task.held_asset.spawn.activate_contact_sensors = True
        cfg.scene.held_contact = ContactSensorCfg(
            prim_path=PEG_BODY, filter_prim_paths_expr=[HOLE_BODY], update_period=0.0,
            history_length=0, debug_vis=False, track_air_time=False, track_contact_points=False,
            force_threshold=1e-9)
        self.env = gym.make(DESIGN["task"], cfg=cfg)
        self.raw = self.env.unwrapped
        self.cs = self.raw.scene["held_contact"]
        # raw.pos_threshold is a per-env TENSOR built from cfg.ctrl.pos_action_threshold, and the
        # config value is a per-axis LIST [m, m, m] -- read that list, not the tensor
        self.pos_threshold = np.asarray(self.raw.cfg.ctrl.pos_action_threshold, float)
        self.rot_threshold = np.asarray(self.raw.cfg.ctrl.rot_action_threshold, float)
        self.dt = float(self.raw.step_dt)
        self.hole = self.raw.scene["fixed_asset"]

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ observation
    def state(self):
        raw = self.raw
        fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
        fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
        tp = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
        tq = raw.fingertip_midpoint_quat[0].detach().cpu().numpy().astype(float)
        a_h = quat_rot(fq, [0, 0, 1.0])
        a_h /= np.linalg.norm(a_h)
        entrance = fp + H_HOLE * a_h
        d = tp - entrance
        depth = -float(np.dot(d, a_h)) * 1000.0
        lat_vec = (d - np.dot(d, a_h) * a_h) * 1000.0
        a_p = quat_rot(tq, [0, 0, 1.0])
        a_p /= np.linalg.norm(a_p)
        tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1, 1))))
        fm = self.cs.data.force_matrix_w
        F = np.zeros(3)
        if fm is not None:
            arr = fm.detach().cpu().numpy().reshape(-1, 3)
            if len(arr):
                F = arr[int(np.argmax(np.linalg.norm(arr, axis=1)))].astype(float)
        Fn = float(np.linalg.norm(F))
        F_ax = float(np.dot(F, a_h))
        F_lat = F - F_ax * a_h
        return {"fp": fp, "fq": fq, "a_h": a_h, "tp": tp, "tq": tq, "depth_mm": depth,
                "lat_vec_mm": lat_vec, "lat_mm": float(np.linalg.norm(lat_vec)),
                "tilt_deg": tilt, "F": F, "Fn": Fn, "F_ax": F_ax,
                "F_lat": F_lat, "Fn_lat": float(np.linalg.norm(F_lat))}

    # ------------------------------------------------------------------ actuation
    def act(self, dpos_m, dyaw_rad=0.0):
        """Command a delta pose through the task's own action interface (clipped to [-1,1]... no:
        the interface accepts the raw scaled action, so normalise by the thresholds)."""
        a = np.zeros(6)
        a[0:3] = np.asarray(dpos_m, float) / self.pos_threshold
        a[5] = dyaw_rad / self.rot_threshold[2]
        with torch.no_grad():
            obs, rew, term, trunc, info = self.env.step(
                torch.as_tensor(a, dtype=torch.float32, device=args.device).reshape(1, 6))
        return obs, float(torch.as_tensor(rew).reshape(-1)[0]), bool(
            torch.as_tensor(term).reshape(-1)[0].item()), info

    def success_now(self, info):
        thr = float(self.raw.cfg_task.success_threshold)
        return bool(self.raw._get_curr_successes(thr, check_rot=True)[0].item())


def set_hole(r, offset_um, tilt_deg, azimuth):
    """Per-episode initial condition: hole offset laterally + tilted (same construction as Stage 0)."""
    fixed = r.hole
    pb = fixed.data.root_pos_w[0].detach().clone()
    qb = fixed.data.root_quat_w[0].detach().clone()
    off = np.array([offset_um * 1e-6 * math.cos(azimuth), offset_um * 1e-6 * math.sin(azimuth), 0.0])
    axis = np.array([math.cos(azimuth + math.pi / 2), math.sin(azimuth + math.pi / 2), 0.0])
    dq = axis_angle(axis, math.radians(tilt_deg))
    dev, dtp = pb.device, pb.dtype
    with torch.no_grad():
        newp = pb + torch.as_tensor(off, device=dev, dtype=dtp)
        qn = math_utils.quat_mul(torch.as_tensor(dq, device=dev, dtype=dtp).unsqueeze(0),
                                 qb.unsqueeze(0))
        qn = qn / torch.linalg.norm(qn, dim=-1, keepdim=True)
        fixed.write_root_pose_to_sim(torch.cat([newp, qn[0]], dim=0).unsqueeze(0))
        fixed.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtp))
    r.raw.step_sim_no_action()
    tl = torch.zeros((1, 3), device=r.raw.device)
    tl[:, 2] = H_HOLE
    iq = torch.tensor([QUAT_IDENTITY], device=r.raw.device, dtype=r.raw.fixed_pos.dtype)
    tip, _ = math_utils.combine_frame_transforms(r.raw.fixed_pos, r.raw.fixed_quat, tl, iq)
    r.raw.fixed_pos_obs_frame[:] = tip
    return r.raw._get_observations()


_PIN = {"fp": None, "fq": None}


def pin_hole(r):
    """Write the pinned hole pose again (the Factory env pulls the articulation root back)."""
    if _PIN["fp"] is None:
        return
    fixed = r.hole
    dev = r.raw.device      # root_pos_w.device is a warp Device, not a torch device
    with torch.no_grad():
        fixed.write_root_pose_to_sim_index(
            root_pose=torch.tensor([*_PIN["fp"], *_PIN["fq"]], dtype=torch.float32,
                                   device=dev).unsqueeze(0),
            env_ids=torch.tensor([0], device=dev))


def place_hole_below_peg(r, offset_um, tilt_deg, azimuth, gap_mm):
    """Put the bore mouth (25 mm above the hole root) gap_mm below the peg tip, laterally offset."""
    st = r.state()
    fq_old = st["fq"]
    a_h = quat_rot(fq_old, [0.0, 0.0, 1.0])
    a_h /= np.linalg.norm(a_h)
    e1 = np.array([1.0, 0.0, 0.0]) - a_h[0] * a_h
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a_h, e1)
    lat = (offset_um * 1e-6) * (math.cos(azimuth) * e1 + math.sin(azimuth) * e2)
    peg_tip = r.raw.held_pos[0].detach().cpu().numpy().astype(float)
    fp_new = peg_tip + lat - (H_HOLE + gap_mm * 1e-3) * a_h
    axis = np.cross(a_h, lat) if np.linalg.norm(np.cross(a_h, lat)) > 1e-12 else e1
    q_tilt = axis_angle(axis, math.radians(tilt_deg))
    q_new = quat_mul(q_tilt, fq_old)
    q_new /= np.linalg.norm(q_new)
    fixed = r.hole
    pb = fixed.data.root_pos_w[0].detach().clone()
    dev, dtp = pb.device, pb.dtype
    _PIN["fp"] = np.asarray(fp_new, float).copy()
    _PIN["fq"] = np.asarray(q_new, float).copy()
    with torch.no_grad():
        fixed.write_root_pose_to_sim_index(
            root_pose=torch.tensor([*fp_new, *q_new], dtype=torch.float32,
                                   device=dev).unsqueeze(0),
            env_ids=torch.tensor([0], device=dev))
        fixed.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=dev), env_ids=torch.tensor([0], device=dev))
    r.raw.step_sim_no_action()
    tl = torch.zeros((1, 3), device=r.raw.device)
    tl[:, 2] = H_HOLE
    iq = torch.tensor([QUAT_IDENTITY], device=r.raw.device, dtype=r.raw.fixed_pos.dtype)
    tip, _ = math_utils.combine_frame_transforms(r.raw.fixed_pos, r.raw.fixed_quat, tl, iq)
    r.raw.fixed_pos_obs_frame[:] = tip
    return r.raw._get_observations()


def run_episode(r, ep, offset_um, tilt_deg, azimuth):
    r.env.reset()
    if args.start_gap_mm > 0.0:
        set_hole(r, 0.0, 0.0, 0.0)          # keep the reset pose as the tilt reference
        for _ in range(max(0, args.settle_steps)):
            r.act(np.zeros(3))
        place_hole_below_peg(r, offset_um, tilt_deg, azimuth, args.start_gap_mm)
    else:
        set_hole(r, offset_um, tilt_deg, azimuth)
    # the reset leaves a large transient (measured: 7.12 mm lateral, needs 34-48 control steps),
    # so hold still before closing the loop
    if args.start_gap_mm <= 0.0:
        for _ in range(max(0, args.settle_steps)):
            r.act(np.zeros(3))
    st = r.state()
    # ---- go to the hover point above the bore mouth
    phase = "APPROACH"
    log = []
    best_depth, best_step = -1e9, 0
    recoveries, jam_count = 0, 0
    spiral_ang, spiral_r = 0.0, 0.0
    searching = False
    t = 0
    while t < P["max_steps"]:
        st = r.state()
        depth = st["depth_mm"]
        Fn = st["Fn"]
        v = P["v_axial_m_s"] * r.dt * 1000.0          # mm per control step
        lat = P["v_lateral_m_s"] * r.dt * 1000.0
        dpos = np.zeros(3)
        if phase == "APPROACH":
            # close the lateral error at the same time as descending
            e = st["lat_vec_mm"][0:2]
            dpos[0:2] = -np.clip(e, -lat, lat) * 1e-3
            if depth < -P["hover_mm"]:
                dpos[2] = -v * 1e-3
            else:
                phase = "SEARCH"
                spiral_ang, spiral_r, searching = 0.0, 0.0, True
        elif phase == "SEARCH":
            # press down gently while spiralling outwards until the force stops rising
            dpos[2] = -0.5 * v * 1e-3
            if depth > -P["press_depth_mm"] or Fn > P["contact_force_n"]:
                searching = True
            if searching:
                spiral_ang += 0.25
                spiral_r = min(P["spiral_r_max_mm"],
                               spiral_r + P["spiral_pitch_mm"] / (2 * math.pi) * 0.25)
                dirv = np.array([math.cos(spiral_ang), math.sin(spiral_ang)]) * lat
                dpos[0:2] = dirv * 1e-3
            if depth > 0.3:
                phase = "INSERT"
        elif phase == "INSERT":
            dpos[2] = -v * 1e-3 if Fn <= P["force_cap_n"] else 0.0
            # admittance: push away from the wall, proportionally to the measured radial force
            # admittance: the hole pushes the peg away from the wall, so moving ALONG the measured
            # lateral force moves the peg toward the bore axis.  Displacement in metres, clipped to
            # the per-step lateral speed limit.
            fl = st["F_lat"]
            if st["Fn_lat"] > P["contact_force_n"]:
                push_m = P["admittance_m_per_n"] * fl[0:2]
                dpos[0:2] = np.clip(push_m, -lat * 1e-3, lat * 1e-3)
            if depth > P["depth_target_mm"]:
                break
            if Fn > P["force_cap_n"] and depth <= best_depth + 1e-9:
                jam_count += 1
        if depth > best_depth + P["jam_progress_um"] / 1000.0:
            best_depth, best_step, jam_count = depth, t, 0
        if phase in ("SEARCH", "INSERT") and jam_count > P["jam_steps"]:
            if recoveries >= P["max_recoveries"]:
                log.append({"t": t, "phase": "GIVE_UP", "depth_mm": depth, "Fn": Fn})
                break
            recoveries += 1
            phase = "RECOVER"
            jam_count = 0
        if phase == "RECOVER":
            dpos = np.array([0.0, 0.0, 1.0e-3])      # lift 1 mm
            if st["Fn"] < P["contact_force_n"] and depth < -P["hover_mm"]:
                phase = "SEARCH"
                spiral_ang, spiral_r = 0.0, 0.0
                searching = True
        pin_hole(r)
        obs, rew, term, _info = r.act(dpos)
        if t % 5 == 0 or phase != (log[-1]["phase"] if log else None):
            log.append({"t": t, "phase": phase, "depth_mm": round(depth, 3),
                        "lat_mm": round(st["lat_mm"], 3), "Fn": round(Fn, 3),
                        "tilt_deg": round(st["tilt_deg"], 3), "recoveries": recoveries})
        if term:
            break
        t += 1
    st = r.state()
    ok_task = r.success_now({})
    return {"episode_index": ep, "offset_um": offset_um, "tilt_deg": tilt_deg,
            "steps": t, "wall_s": None,
            "final_depth_mm": float(st["depth_mm"]), "max_depth_mm": float(best_depth),
            "final_lat_mm": float(st["lat_mm"]), "final_tilt_deg": float(st["tilt_deg"]),
            "max_force_n": float(max([row["Fn"] for row in log] + [0.0])),
            "task_success": bool(ok_task),
            "bore_penetrated": bool(best_depth > 1.0),
            "fully_inserted": bool(best_depth > 20.0),
            "recoveries": int(recoveries), "trace": log}


def episode_conditions(row, ep):
    rng = np.random.default_rng(555000 + 7919 * int(row["level_um"]) + 104729 * int(row["slot"])
                                + 17 * ep)
    clearance = float(row["clearance_um"])
    if rng.random() < 0.35:
        off = float(rng.uniform(0.0, 0.5 * clearance))
        tilt = float(rng.uniform(0.0, 0.3))
    else:
        off = float(rng.uniform(0.0, clearance + 120.0))
        tilt = float(rng.uniform(0.0, 1.5))
    return off, tilt, float(rng.uniform(0.0, 2.0 * math.pi))


def main():
    if args.usd:
        row = {"env_id": args.label or os.path.basename(args.usd).replace(".usd", ""),
               "usd_path": args.usd, "clearance_um": 0.0, "friction": 0.75, "taper_um": 0.0,
               "chamfer_um": 0.0, "mount_tilt_deg": 0.0, "level_um": 0, "slot": 0,
               "split": "adhoc", "usd_sha256": "adhoc"}
        envs = [row]
    else:
        envs = ([r for r in REG["environments"]] if args.all_envs else [BY_ID[args.env]])
    os.makedirs(args.out, exist_ok=True)
    for row in envs:
        eid = row["env_id"]
        d = os.path.join(args.out, eid)
        os.makedirs(d, exist_ok=True)
        idx_path = os.path.join(d, "index.json")
        idx = {"env_id": eid, "episodes": []}
        if os.path.exists(idx_path):
            try:
                idx = json.load(open(idx_path, encoding="utf-8"))
            except Exception:
                pass
        done = {e["episode_index"] for e in idx["episodes"]}
        print("=== %s clearance=%.1fum friction=%.2f taper=%.0fum chamfer=%.1fum tilt=%.2fdeg"
              % (eid, row["clearance_um"], row["friction"], row["taper_um"],
                 row["chamfer_um"], row["mount_tilt_deg"]), flush=True)
        r = None
        try:
            r = Rig(row)
            print("   pos_threshold=%s m  rot_threshold=%s rad  dt=%.4f s"
                  % (r.pos_threshold.tolist(), r.rot_threshold.tolist(), r.dt), flush=True)
            for ep in range(args.episodes):
                if ep in done:
                    continue
                off, tilt, az = episode_conditions(row, ep)
                t0 = time.perf_counter()
                try:
                    rec = run_episode(r, ep, off, tilt, az)
                except Exception:
                    tb = traceback.format_exc()
                    print("   EP %d FAILED %s" % (ep, tb[-800:]), flush=True)
                    break
                rec["wall_s"] = round(time.perf_counter() - t0, 1)
                json.dump(rec, open(os.path.join(d, "ep_%03d.json" % ep), "w", encoding="utf-8"),
                          indent=1)
                idx["episodes"].append({k: rec[k] for k in
                                        ("episode_index", "offset_um", "tilt_deg", "steps",
                                         "final_depth_mm", "max_depth_mm", "max_force_n",
                                         "task_success", "bore_penetrated", "fully_inserted",
                                         "recoveries", "wall_s")})
                json.dump(idx, open(idx_path + ".tmp", "w", encoding="utf-8"), indent=1)
                os.replace(idx_path + ".tmp", idx_path)
                print("   EP %02d off=%.0fum tilt=%.2fdeg steps=%d depth=%.2fmm maxF=%.2fN "
                      "task_success=%s penetrated=%s recov=%d wall=%.1fs"
                      % (ep, off, tilt, rec["steps"], rec["max_depth_mm"], rec["max_force_n"],
                         rec["task_success"], rec["bore_penetrated"], rec["recoveries"],
                         rec["wall_s"]), flush=True)
        except Exception:
            print("   ENV FAILED %s" % traceback.format_exc()[-1500:], flush=True)
        finally:
            if r is not None:
                r.close()
    app.close()


if __name__ == "__main__":
    main()
