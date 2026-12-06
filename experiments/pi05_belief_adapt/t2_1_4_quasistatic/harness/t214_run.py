"""T2.1.4 - quasi-static radial sweep against the frozen hole wall (one clearance per process).

Why this harness exists
-----------------------
T2.1.3 placed a FREE dynamic peg by writing its root pose every physics step.  The peg then
relaxed inward during the step and touched the bore mouth, so the measured contact was a
transient rim touch and the 40-80 um signal was close to the sensor floor.  This harness replaces
free contact with a real constraint-joint actuator:

  * the peg is the moving link of a 1-DOF PhysicsPrismaticJoint whose base link is fixed to the
    world by a world fixed joint (fix_root_link=True),
  * the joint axis is the hole radial direction e1, so the axial depth and the peg/hole axis
    parallelism are held by the constraint for the entire episode,
  * the joint is driven by an implicit position servo (stiffness/damping), commanded through
    set_joint_position_target_index - the peg is never teleported during a sweep,
  * at every commanded offset the harness steps physics until a stated settling criterion holds
    (joint-position peak-to-peak, contact-force peak-to-peak over N steps, body speed cap), then
    measures the steady state from the peg-side ContactSensor filtered to the hole body.

The actual radial offset is always reconstructed from the geometric axes: a_h from fixed_quat,
the peg pose from the live peg body state.  held_pos - fixed_pos is never used (12.9 mm bias).

Phases
------
  zero  : zero-offset episodes (3 robot_reset_seed per clearance).  Produces the noise data that
          freezes the contact threshold BEFORE any nonzero result is produced.
  sweep : 4 labeled offsets {40,80,160,200} um x 3 robot_reset_seed per clearance.  Each episode
          ramps quasi-statically from 0 to its labeled offset in 5 um increments, settling at
          every increment.  The 200 um episode contains the full 0..200 um curve.

All episodes of one clearance append into the SAME PersistentHistoryStore namespace
(env0_<level>) via InteractionRecorder; no per-episode store is created.
"""
import argparse, hashlib, json, os, sys, time, traceback
os.environ.setdefault("ACCEPT_EULA", "Y")
import numpy as np

from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=False).app
import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.actuators import ImplicitActuatorCfg
import omni.usd
from pxr import Usd, UsdGeom

# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------


def qrot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def as_np(x):
    if x is None:
        return None
    if hasattr(x, "torch"):
        try:
            return x.torch.detach().cpu().numpy()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(x, "numpy"):
        try:
            return np.asarray(x.numpy())
        except Exception:  # noqa: BLE001
            pass
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_mesh(pts, fc, fi):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(pts, np.float32)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(fc, np.int32)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(fi, np.int32)).tobytes())
    return h.hexdigest()


def classify(normal, a_h, threshold_deg):
    n = np.asarray(normal, float)
    nn = float(np.linalg.norm(n))
    if nn < 1e-12:
        return {"class": "undefined", "theta_deg": None, "axial_component": None}
    nh = n / nn
    cax = float(abs(float(np.dot(nh, a_h))))
    theta = float(np.degrees(np.arccos(np.clip(cax, -1.0, 1.0))))
    if theta <= threshold_deg:
        cls = "bottom"
    elif theta >= 90.0 - threshold_deg:
        cls = "wall"
    else:
        cls = "edge"
    return {"class": cls, "theta_deg": theta, "axial_component": cax}


def mesh_records(root_path):
    """Enabled collision-mesh points/faces under root_path, body frame, plus a geometry hash."""
    stage = omni.usd.get_context().get_stage()
    pts, faces, counts = [], [], []
    recs = []
    for p in Usd.PrimRange(stage.GetPseudoRoot()):
        if not str(p.GetPath()).startswith(root_path):
            continue
        if p.IsA(UsdGeom.Mesh) and p.GetAttribute("physics:collisionEnabled").Get() is True:
            m = UsdGeom.Mesh(p)
            xf = UsdGeom.Xformable(p)
            R = np.array(xf.GetLocalTransformation()) if xf else np.eye(4)
            raw = np.asarray(m.GetPointsAttr().Get(), float)
            fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), np.int32)
            fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), np.int32)
            pts.append(raw @ R[:3, :3].T + R[:3, 3])
            faces.append(fi)
            counts.append(fc)
            recs.append({"path": str(p.GetPath()), "n_points": int(len(raw)),
                         "n_faces": int(len(fc)),
                         "geometry_sha256": sha_mesh(raw, fc, fi)})
    if not pts:
        raise RuntimeError("no enabled collider under " + root_path)
    return {"points": np.concatenate(pts, 0),
            "face_indices": np.concatenate(faces, 0),
            "face_counts": np.concatenate(counts, 0),
            "colliders": recs,
            "n_points": int(sum(r["n_points"] for r in recs))}


# --------------------------------------------------------------------------------------------------
# rig
# --------------------------------------------------------------------------------------------------


class Rig:
    def __init__(self, cfg, level):
        self.cfg = cfg
        self.level = level
        self.lev = cfg["levels"][level]
        self.servo = cfg["servo"]
        self.geom_cfg = cfg["geometry"]
        self.sweep = cfg["sweep"]
        self.phys_dt = None
        self.fp = np.asarray(self.geom_cfg["fixed_pos_w"], float)
        self.fq = np.asarray(self.geom_cfg["fixed_quat_xyzw"], float)
        self.a_h = qrot(self.fq, [0, 0, 1.0]); self.a_h /= np.linalg.norm(self.a_h)
        e1 = np.array([1.0, 0, 0]) - self.a_h[0] * self.a_h
        self.e1 = e1 / np.linalg.norm(e1)
        self.events = []
        self.event_sink = None
        self.s_tip = None
        self.threshold_n = None

    # ---------------------------------------------------------------- environment
    def build(self):
        cfg = self.cfg
        env_cfg = parse_env_cfg(cfg["task"], device="cuda:0", num_envs=1)
        env_cfg.episode_length_s = float(cfg["physics"]["episode_length_s"])
        env_cfg.task.duration_s = float(cfg["physics"]["episode_length_s"])
        env_cfg.decimation = int(cfg["physics"]["decimation"])
        env_cfg.task.fixed_asset_cfg.usd_path = self.lev["hole_usd"]
        env_cfg.task.fixed_asset.spawn.usd_path = self.lev["hole_usd"]
        assert env_cfg.task.fixed_asset.spawn.usd_path == self.lev["hole_usd"]
        env_cfg.task.held_asset_cfg.usd_path = cfg["peg"]["slider_usd"]
        env_cfg.task.held_asset.spawn.usd_path = cfg["peg"]["slider_usd"]
        assert env_cfg.task.held_asset.spawn.usd_path == cfg["peg"]["slider_usd"]
        env_cfg.task.fixed_asset.spawn.activate_contact_sensors = True
        env_cfg.task.held_asset.spawn.activate_contact_sensors = True
        env_cfg.task.fixed_asset.spawn.collision_props.contact_offset = float(cfg["physics"]["contact_offset_m"])
        env_cfg.task.held_asset.spawn.collision_props.contact_offset = float(cfg["physics"]["contact_offset_m"])
        # the slider anchor is a real world-fixed constraint, not an implicit teleport
        env_cfg.task.held_asset.spawn.fix_root_link = True
        env_cfg.task.held_asset.actuators = {
            "slider": ImplicitActuatorCfg(
                joint_names_expr=[cfg["peg"]["joint_name"]],
                stiffness=float(self.servo["stiffness_n_per_m"]),
                damping=float(self.servo["damping_ns_per_m"]),
                effort_limit_sim=float(self.servo["max_force_n"]),
                velocity_limit_sim=100.0, friction=0.0, armature=0.0)}
        env_cfg.scene.held_contact = ContactSensorCfg(
            prim_path="/World/envs/env_.*/HeldAsset/" + cfg["peg"]["body_name"],
            filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
            update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
            track_contact_points=True, max_contact_data_count_per_prim=1024,
            force_threshold=float(cfg["contact"]["sensor_force_threshold_n"]))
        self.env = gym.make(cfg["task"], cfg=env_cfg)
        self.env.reset(seed=int(self.lev["environment_seed"]))
        self.raw = self.env.unwrapped
        self.env_cfg = env_cfg
        self.physics_dt = float(self.raw.physics_dt)
        self.held = self.raw._held_asset
        self.fixed = self.raw._fixed_asset
        self.cs = self.raw.scene["held_contact"]
        self.body_names = list(self.held.data.body_names)
        self.joint_names = list(self.held.data.joint_names)
        if self.joint_names != [cfg["peg"]["joint_name"]]:
            raise RuntimeError("unexpected held joint names %r" % (self.joint_names,))
        if cfg["peg"]["body_name"] not in self.body_names:
            raise RuntimeError("peg body %r missing from %r" % (cfg["peg"]["body_name"], self.body_names))
        self.pin_hole()

    # ---------------------------------------------------------------- primitives
    def _ids(self):
        return torch.tensor([0], device="cuda:0")

    def pin_hole(self):
        ids = self._ids()
        pose = torch.tensor([*self.fp, *self.fq], dtype=torch.float32, device="cuda:0").unsqueeze(0)
        self.fixed.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.fixed.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids)
        self.fixed.reset()

    def hole_pose(self):
        return (as_np(self.fixed.data.root_pos_w)[0].astype(float),
                as_np(self.fixed.data.root_quat_w)[0].astype(float))

    def body_pose(self, name=None):
        name = name or self.cfg["peg"]["body_name"]
        i = self.body_names.index(name)
        return (as_np(self.held.data.body_pos_w)[0, i].astype(float),
                as_np(self.held.data.body_quat_w)[0, i].astype(float))

    def body_vel(self, name=None):
        name = name or self.cfg["peg"]["body_name"]
        i = self.body_names.index(name)
        return as_np(self.held.data.body_lin_vel_w)[0, i].astype(float)

    def joint_state(self):
        return (as_np(self.held.data.joint_pos)[0].astype(float).copy(),
                as_np(self.held.data.joint_vel)[0].astype(float).copy())

    def set_target(self, offset_m):
        self.held.set_joint_position_target_index(
            target=torch.tensor([[float(offset_m)]], dtype=torch.float32, device="cuda:0"),
            env_ids=self._ids())

    def step(self):
        self.pin_hole()
        self.env.step(torch.zeros((1, 6), device="cuda:0"))

    def park_robot(self, joint_offsets=None):
        ids = self._ids()
        jp = self.raw._robot.data.default_joint_pos.torch.clone()
        jp[:, 0:7] = 0.0
        jp[:, 7:] = 0.04
        if joint_offsets is not None:
            jp[:, 0:7] += torch.tensor(np.asarray(joint_offsets, np.float32),
                                       device="cuda:0").unsqueeze(0)
        self.raw._robot.write_joint_position_to_sim_index(position=jp, env_ids=ids)
        self.raw._robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=ids)
        self.raw._robot.set_joint_position_target_index(target=jp, env_ids=ids)
        pose = torch.tensor([[0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]],
                            dtype=torch.float32, device="cuda:0")
        self.raw._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.raw._robot.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids)
        self.raw._robot.reset()
        for _ in range(5):
            self.step()
        self.park_joint_pos = as_np(self.raw._robot.data.joint_pos)[0].astype(float).tolist()
        return {"robot_root_pos_w": as_np(self.raw._robot.data.root_pos_w)[0].astype(float).tolist(),
                "robot_joint_pos": self.park_joint_pos,
                "method": "arm folded, root parked at z=3 m, per-episode joint offsets from robot_reset_seed"}

    def reset_anchor(self):
        """Place the fixed slider anchor on the hole axis and zero the joint (episode start)."""
        ids = self._ids()
        p = self.fp + self.a_h * self.s_tip
        pose = torch.tensor([*p, *self.fq], dtype=torch.float32, device="cuda:0").unsqueeze(0)
        self.held.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.held.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids)
        self.held.write_joint_position_to_sim_index(
            position=torch.zeros((1, 1), device="cuda:0"), env_ids=ids)
        self.held.write_joint_velocity_to_sim_index(
            velocity=torch.zeros((1, 1), device="cuda:0"), env_ids=ids)
        self.held.set_joint_position_target_index(
            target=torch.zeros((1, 1), device="cuda:0"), env_ids=ids)
        self.held.reset()

    # ---------------------------------------------------------------- measurements
    def force(self):
        fm = self.cs.data.force_matrix_w
        out = {"vector_n": [0.0, 0.0, 0.0], "norm_n": 0.0, "matrix_available": fm is not None}
        if fm is not None:
            t = as_np(fm).reshape(-1, 3)
            n = np.linalg.norm(t, axis=1)
            i = int(np.argmax(n))
            out["vector_n"] = t[i].astype(float).tolist()
            out["norm_n"] = float(n[i])
        return out

    def contact_rows(self):
        try:
            forces, points, normals, distances, counts, starts = self.cs.contact_view.get_contact_data(
                dt=self.physics_dt)
        except Exception as e:  # noqa: BLE001
            return {"available": False, "error": repr(e), "rows": []}
        f = as_np(forces).reshape(-1)
        p = as_np(points).reshape(-1, 3)
        n = as_np(normals).reshape(-1, 3)
        d = as_np(distances).reshape(-1)
        c = as_np(counts).reshape(-1).astype(int)
        s = as_np(starts).reshape(-1).astype(int)
        rows = []
        for idx in np.flatnonzero(c > 0):
            st = int(s[idx]); cnt = int(c[idx])
            for k in range(st, min(st + cnt, len(f))):
                rows.append({"force_magnitude_n": float(f[k]),
                             "point_w": p[k].astype(float).tolist(),
                             "normal_w": n[k].astype(float).tolist(),
                             "separation_m": float(d[k]) if k < len(d) else None})
        return {"available": True, "rows": rows, "counts": c.tolist(), "starts": s.tolist(),
                "buffer_len": int(len(f))}

    def observe(self, phase, target_um, step_index, hold_index):
        hp, hq = self.body_pose()
        fp, fq = self.hole_pose()
        a_h = qrot(fq, [0, 0, 1.0]); a_h = a_h / max(np.linalg.norm(a_h), 1e-30)
        a_p = qrot(hq, [0, 0, 1.0]); a_p = a_p / max(np.linalg.norm(a_p), 1e-30)
        d = hp - fp
        s = float(np.dot(d, a_h))
        rad = d - s * a_h
        rad_off = float(np.linalg.norm(rad))
        tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1.0, 1.0))))
        jp, jv = self.joint_state()
        q = float(jp[0])
        servo_force = float(self.servo["stiffness_n_per_m"]) * (float(target_um) * 1e-6 - q)
        f = self.force()
        F = np.asarray(f["vector_n"], float)
        fax = float(np.dot(F, a_h))
        frad = F - fax * a_h
        cr = self.contact_rows()
        rows = []
        counts = {"wall": 0, "bottom": 0, "edge": 0, "undefined": 0}
        th = float(self.cfg["contact"]["classify_threshold_deg"])
        for row in cr["rows"]:
            # PhysX contact patches exist at up to contact_offset separation with zero force;
            # only patches carrying a force are contact candidates.
            if row["force_magnitude_n"] <= 0.0:
                continue
            cls = classify(row["normal_w"], a_h, th)
            counts[cls["class"]] = counts.get(cls["class"], 0) + 1
            rows.append({**row, "contact_class": cls["class"], "theta_deg": cls["theta_deg"],
                         "normal_axial_abs": cls["axial_component"]})
        vel = self.body_vel()
        obs = {
            "phase": phase, "hold_index": int(hold_index), "step_index": int(step_index),
            "time_s": float(step_index * self.physics_dt),
            "target_offset_um": float(target_um),
            "joint_pos_um": q * 1e6, "joint_vel_um_s": float(jv[0]) * 1e6,
            "body_speed_um_s": float(np.linalg.norm(vel)) * 1e6,
            "actual_offset_um": rad_off * 1e6,
            "radial_vec_um": (rad * 1e6).tolist(),
            "peg_axis": a_p.tolist(), "hole_axis": a_h.tolist(),
            "peg_tilt_deg": tilt,
            "peg_tip_s_mm": s * 1000.0,
            "peg_pos_w": hp.tolist(), "peg_quat_xyzw": hq.tolist(),
            "fixed_pos_w": fp.tolist(), "fixed_quat_xyzw": fq.tolist(),
            "force_norm_n": f["norm_n"], "force_vector_n": F.tolist(),
            "force_radial_n": float(np.linalg.norm(frad)), "force_axial_n": fax,
            "force_radial_vector_n": frad.tolist(),
            "servo_force_n": servo_force,
            "hole_pose_drift_m": float(np.linalg.norm(fp - self.fp)),
            "n_contact_rows": len(rows), "n_patch_rows": len(cr["rows"]),
            "contact_class_counts": counts,
            "contact_raw_available": cr["available"],
        }
        self.last_rows = rows
        return obs

    # ---------------------------------------------------------------- episodes
    def settle_and_measure(self, log, target_um, phase, hold_index, events_sink=None):
        sw = self.sweep
        win = int(sw["settle_window"])
        series, settle_steps, settled = [], 0, False
        for k in range(int(sw["settle_max_steps"])):
            self.step()
            obs = log.after_step(phase, target_um, hold_index)
            series.append(obs)
            settle_steps = k + 1
            if len(series) >= win:
                qs = [o["joint_pos_um"] for o in series[-win:]]
                fs = [o["force_norm_n"] for o in series[-win:]]
                sp = [o["body_speed_um_s"] for o in series[-win:]]
                q_p2p = max(qs) - min(qs)
                f_p2p = max(fs) - min(fs)
                f_mean = float(np.mean(fs))
                if (q_p2p <= float(sw["settle_q_p2p_um"])
                        and f_p2p <= max(float(sw["settle_force_p2p_abs_n"]),
                                         float(sw["settle_force_p2p_rel"]) * max(abs(f_mean), 1e-12))
                        and max(sp) <= float(sw["settle_body_speed_um_s"])):
                    settled = True
                    break
        peak = max([o["force_norm_n"] for o in series] + [0.0])
        measure = []
        meas_seps = []
        for k in range(int(sw["measure_steps"])):
            self.step()
            obs = log.after_step(phase, target_um, hold_index)
            series.append(obs)
            measure.append(obs)
            for row in self.last_rows:
                if row.get("separation_m") is not None:
                    meas_seps.append(float(row["separation_m"]))
            if events_sink is not None:
                for row in self.last_rows:
                    if row["force_magnitude_n"] > 0.0:
                        ev = ({**row, "phase": phase, "target_offset_um": target_um,
                                            "hold_index": hold_index,
                                            "step_index": obs["step_index"],
                                            "time_s": obs["time_s"],
                                            "actual_offset_um": obs["actual_offset_um"],
                                            "joint_pos_um": obs["joint_pos_um"],
                                            "hole_axis": obs["hole_axis"],
                                            "peg_axis": obs["peg_axis"],
                                            "peg_tilt_deg": obs["peg_tilt_deg"],
                                            "peg_tip_s_mm": obs["peg_tip_s_mm"]})
                        # the caller may hand in a plain callable sink (it also keeps an
                        # in-episode list) or a list-like with .append
                        if callable(events_sink):
                            events_sink(ev)
                        else:
                            events_sink.append(ev)
        last = series[-1]
        class_counts = {"wall": 0, "bottom": 0, "edge": 0, "undefined": 0}
        for o in measure:
            for c, v in o["contact_class_counts"].items():
                class_counts[c] += int(v)
        hold = {
            "phase": phase, "hold_index": int(hold_index), "target_offset_um": float(target_um),
            "settled": bool(settled), "settle_steps": int(settle_steps),
            "settle_window": win,
            "steady_force_n": float(np.mean([o["force_norm_n"] for o in measure])),
            "steady_force_std_n": float(np.std([o["force_norm_n"] for o in measure])),
            "steady_force_vector_n": np.mean([o["force_vector_n"] for o in measure], axis=0).tolist(),
            "steady_radial_force_n": float(np.mean([o["force_radial_n"] for o in measure])),
            "steady_axial_force_n": float(np.mean([o["force_axial_n"] for o in measure])),
            "steady_servo_force_n": float(np.mean([o["servo_force_n"] for o in measure])),
            "steady_actual_offset_um": float(np.mean([o["actual_offset_um"] for o in measure])),
            "steady_joint_pos_um": float(np.mean([o["joint_pos_um"] for o in measure])),
            "steady_body_speed_um_s": float(np.mean([o["body_speed_um_s"] for o in measure])),
            "joint_pos_um_range": [min(o["joint_pos_um"] for o in measure),
                                   max(o["joint_pos_um"] for o in measure)],
            "actual_offset_um_range": [min(o["actual_offset_um"] for o in measure),
                                       max(o["actual_offset_um"] for o in measure)],
            "force_um_range": [min(o["force_norm_n"] for o in measure),
                               max(o["force_norm_n"] for o in measure)],
            "peak_force_n": float(peak),
            "peak_force_including_approach_n": float(max([o["force_norm_n"] for o in series] + [0.0])),
            "peg_tilt_deg": float(last["peg_tilt_deg"]),
            "peg_tip_s_mm": float(np.mean([o["peg_tip_s_mm"] for o in measure])),
            "hole_pose_drift_m": float(max([o["hole_pose_drift_m"] for o in series] + [0.0])),
            "n_contact_rows_last": int(last["n_contact_rows"]),
            "n_patch_rows_last": int(last["n_patch_rows"]),
            # PhysX separation of the measured contact patches: negative = penetration (m).
            "separation_mm": ({
                "n": len(meas_seps),
                "min": min(meas_seps) * 1e3, "max": max(meas_seps) * 1e3,
                "mean": float(np.mean(meas_seps)) * 1e3,
                "penetration_mm": max(0.0, -min(meas_seps) * 1e3),
            } if meas_seps else {"n": 0, "min": None, "max": None, "mean": None,
                                 "penetration_mm": 0.0}),
            "contact_class_counts": class_counts,
            "contact_detected": bool(np.mean([o["force_norm_n"] for o in measure]) >
                                     (self.threshold_n if self.threshold_n is not None else 0.0)),
            "series": series,
        }
        return hold

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass


# --------------------------------------------------------------------------------------------------
# experiment
# --------------------------------------------------------------------------------------------------


def episode_seed_for(level_index, offset_index, seed_index):
    return 810000 + level_index * 100 + offset_index * 10 + seed_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True, choices=["tight", "nominal", "loose"])
    ap.add_argument("--phase", required=True, choices=["zero", "sweep"])
    ap.add_argument("--config", default="/home/student4/experiments/pi05_belief_adapt/t2_1_4_quasistatic/config/t214_config.json")
    ap.add_argument("--tag", default="run1")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    level = args.level
    lev = cfg["levels"][level]
    level_index = list(cfg["levels"]).index(level)
    os.makedirs(cfg["server"]["results_dir"], exist_ok=True)
    threshold_cfg = None
    if args.phase == "zero":
        # the zero-offset phase must produce its noise data BEFORE any threshold exists
        if cfg["contact"].get("event_threshold_n") is not None:
            raise RuntimeError("zero-offset phase runs only before the threshold is frozen; "
                               "config already carries %r" % (cfg["contact"]["event_threshold_n"],))
    if args.phase == "sweep":
        p = cfg["contact"]["threshold_file"]
        if not os.path.exists(p):
            raise RuntimeError("frozen contact threshold missing: " + p)
        threshold_cfg = json.load(open(p))
        threshold_cfg["file_sha256"] = sha_file(p)
        if not threshold_cfg.get("frozen"):
            raise RuntimeError("contact threshold is not marked frozen")
        frozen_cfg = cfg["contact"].get("event_threshold_n")
        if frozen_cfg is None or not cfg["contact"].get("threshold_frozen"):
            raise RuntimeError("config threshold is not frozen; refusing to run the sweep")
        if abs(float(frozen_cfg) - float(threshold_cfg["event_threshold_n"])) > 0.0:
            raise RuntimeError("config threshold %r != frozen threshold file %r"
                               % (frozen_cfg, threshold_cfg["event_threshold_n"]))
        threshold_cfg["config_frozen_value_n"] = float(frozen_cfg)
    t_start = time.time()
    rig = Rig(cfg, level)
    rep = {"stage": "T2.1.4", "phase": args.phase, "level": level, "tag": args.tag,
           "clearance_um": lev["clearance_um"], "started_unix": time.time()}
    try:
        rig.build()
    except Exception as e:
        rep["fatal"] = repr(e)
        print("=== RESULT " + json.dumps(rep), flush=True)
        raise

    # ---- live geometry: hole planes, peg length, measured clearance
    rig.pin_hole()
    for _ in range(2):
        rig.step()
    hole_mesh = mesh_records("/World/envs/env_0/FixedAsset")
    peg_mesh = mesh_records("/World/envs/env_0/HeldAsset")
    hp0 = rig.body_pose()
    hole_pts = np.array([rig.fp + qrot(rig.fq, x) for x in hole_mesh["points"]])
    peg_pts = np.array([hp0[0] + qrot(hp0[1], x) for x in peg_mesh["points"]])
    hole_s = (hole_pts - rig.fp) @ rig.a_h
    s_bottom, s_top = float(hole_s.min()), float(hole_s.max())
    peg_s = (peg_pts - hp0[0]) @ rig.a_h
    peg_len = float(peg_s.max() - peg_s.min())
    depth_m = float(cfg["geometry"]["insertion_depth_mm"]) * 1e-3
    rig.s_tip = s_top - depth_m
    d_h = hole_pts - rig.fp
    rad_h = d_h - np.outer(d_h @ rig.a_h, rig.a_h)
    inner = np.linalg.norm(rad_h, axis=1)
    inner = inner[inner < 0.006]
    r_hole = float(np.median(inner))
    peg_r = float(cfg["peg"]["peg_radius_m"])
    measured_clearance = r_hole - peg_r
    geometry = {
        "fixed_pos_w": rig.fp.tolist(), "fixed_quat_xyzw": rig.fq.tolist(),
        "a_h": rig.a_h.tolist(), "radial_e1_world": rig.e1.tolist(),
        "bore_bottom_axial_mm": s_bottom * 1000, "bore_top_axial_mm": s_top * 1000,
        "bore_axial_length_mm": (s_top - s_bottom) * 1000,
        "peg_local_axial_length_mm": peg_len * 1000,
        "peg_tip_axial_mm": rig.s_tip * 1000,
        "requested_insertion_depth_mm": depth_m * 1000,
        "measured_insertion_depth_mm": (s_top - rig.s_tip) * 1000,
        "measured_bottom_gap_mm": (rig.s_tip - s_bottom) * 1000,
        "measured_wall_overlap_mm": (min(rig.s_tip + peg_len, s_top) - max(rig.s_tip, s_bottom)) * 1000,
        "measured_bore_radius_mm": r_hole * 1000,
        "peg_radius_mm": peg_r * 1000,
        "measured_clearance_um": measured_clearance * 1e6,
        "nominal_clearance_um": lev["clearance_um"],
        "clearance_error_um": measured_clearance * 1e6 - lev["clearance_um"],
        "hole_mesh": {k: v for k, v in hole_mesh.items() if k != "points" and k != "face_indices" and k != "face_counts"},
        "peg_mesh": {k: v for k, v in peg_mesh.items() if k != "points" and k != "face_indices" and k != "face_counts"},
        "spawn_paths": {"fixed_cfg": rig.env_cfg.task.fixed_asset_cfg.usd_path,
                        "fixed_spawn": rig.env_cfg.task.fixed_asset.spawn.usd_path,
                        "held_cfg": rig.env_cfg.task.held_asset_cfg.usd_path,
                        "held_spawn": rig.env_cfg.task.held_asset.spawn.usd_path,
                        "spawn_matches_target": rig.env_cfg.task.fixed_asset.spawn.usd_path == lev["hole_usd"]},
        "held_body_names": rig.body_names, "held_joint_names": rig.joint_names,
    }
    geometry["checks"] = {
        "insertion_depth_14mm": abs(geometry["measured_insertion_depth_mm"] - 14.0) <= 0.002,
        "bottom_gap_at_least_1mm": geometry["measured_bottom_gap_mm"] >= float(cfg["geometry"]["min_bottom_clearance_mm"]),
        "measured_clearance_matches_level": abs(geometry["clearance_error_um"]) <= 2.0,
        "spawn_matches_target": geometry["spawn_paths"]["spawn_matches_target"],
        "one_slider_joint": rig.joint_names == [cfg["peg"]["joint_name"]],
        "two_bodies_anchor_plus_peg": len(rig.body_names) == 2,
    }
    geometry["gate"] = "PASS" if all(geometry["checks"].values()) else "FAIL"
    rep["geometry"] = geometry
    rep["assets"] = {
        "hole_usd": lev["hole_usd"], "hole_sha256": sha_file(lev["hole_usd"]),
        "peg_slider_usd": cfg["peg"]["slider_usd"], "peg_slider_sha256": sha_file(cfg["peg"]["slider_usd"]),
        "peg_derived_convex_usd": cfg["peg"]["derived_convex_usd"],
        "peg_derived_convex_sha256": sha_file(cfg["peg"]["derived_convex_usd"]),
        "factory_peg_usd": cfg["peg"]["factory_peg_usd"],
        "factory_peg_sha256": sha_file(cfg["peg"]["factory_peg_usd"]) if os.path.exists(cfg["peg"]["factory_peg_usd"]) else None,
    }
    if geometry["gate"] != "PASS":
        rep["fatal"] = "geometry gate failed"
        print("=== RESULT " + json.dumps(rep, indent=1), flush=True)
        return 2

    # ---- persistent environment + store (ONE namespace per clearance)
    sys.path.insert(0, cfg["server"]["pe_lib_parent"])
    from t2_1.pe_lib.persistent_history_store import PersistentHistoryStore
    from t2_1.pe_lib.persistent_environment import PersistentEnvironment
    from t2_1.pe_lib.environment_lifecycle import InteractionRecorder
    from t2_1.pe_lib.gap_randomizer import spec_from_clearance, verify_gap

    env_id = lev["environment_id"]
    spec = spec_from_clearance(lev["clearance_um"] * 1e-6, level)
    measured = {"status": "MEASURED", "measured_clearance_m": measured_clearance,
                "measured_hole_radius_m": r_hole,
                "collision_mesh_hash": hole_mesh["colliders"][0]["geometry_sha256"],
                "visual_mesh_hash": None,
                "nominal_clearance_m": spec.nominal_clearance_m}
    penv = PersistentEnvironment(environment_id=env_id,
                                 environment_seed=int(lev["environment_seed"]), clearance=spec)
    penv.measured = measured
    penv.gap_verification = verify_gap(spec, measured)
    store = PersistentHistoryStore(cfg["server"]["store_root"])
    meta = store.create_environment(env_id, penv.physical_params(), int(lev["environment_seed"]))
    penv.episodes_started = len(meta.get("episodes", []))
    rep["store"] = {"root": cfg["server"]["store_root"], "environment_id": env_id,
                    "environment_seed": int(lev["environment_seed"]),
                    "episodes_at_start": penv.episodes_started,
                    "physical_params": penv.physical_params(),
                    "gap_verification": penv.gap_verification}
    if not penv.gap_verification.get("verified", False):
        rep["warnings"] = ["gap verification not VERIFIED: %r" % (penv.gap_verification,)]

    intervals = cfg["sweep"]
    offsets = [float(x) for x in cfg["matrix"]["offsets_um"]]
    seeds = [int(x) for x in cfg["matrix"]["robot_reset_seeds"]]
    if args.phase == "zero":
        offsets_this = [0.0]
    else:
        offsets_this = [o for o in offsets if o > 0.0]
    rep["episodes"] = []
    if threshold_cfg is not None:
        rig.threshold_n = float(threshold_cfg["event_threshold_n"])
    event_path = os.path.join(cfg["server"]["results_dir"], "contact_events_%s_%s.jsonl" % (level, args.tag))
    events_file = open(event_path, "w")
    all_series = []

    for oi, off in enumerate(offsets_this):
        for si, seed in enumerate(seeds):
            ep_seed = episode_seed_for(level_index, offsets.index(off), si)
            ep = penv.next_episode(robot_reset_seed=seed, episode_seed=ep_seed)
            ep_meta = {k: v for k, v in ep.items() if k not in ("episode_id", "episode_index")}
            ep_meta.update({"level": level, "clearance_um": lev["clearance_um"],
                            "target_offset_um": off, "tag": args.tag,
                            "contact_threshold_n": (threshold_cfg or {}).get("event_threshold_n"),
                            "physical_params": penv.physical_params()})
            store.begin_episode(env_id, ep["episode_id"], ep["episode_index"], ep_meta)
            recorder = InteractionRecorder(store, env_id, ep["episode_id"], penv.physical_params())

            # ---- episode reset: anchor on the hole axis, joint zero, robot parked with per-episode seed
            rig.pin_hole()
            rig.reset_anchor()
            robot = rig.park_robot(ep["initial_robot_state"]["joint_pos_offset_rad"])
            for _ in range(10):
                rig.step()
            zero_obs = rig.observe("episode_zero", 0.0, 0, 0)
            log = {"k": 0, "prev": zero_obs, "recorder": recorder, "rig": rig}

            def after_step(phase, target_um, hold_index, _log=log):
                rig = _log["rig"]
                obs = rig.observe(phase, target_um, _log["k"], hold_index)
                _log["recorder"].add(
                    timestep=_log["k"], timestamp_s=_log["k"] * rig.physics_dt,
                    observation=_log["prev"], action_policy=[float(target_um) * 1e-6],
                    action_ema=[float(target_um) * 1e-6],
                    action_applied=[obs["joint_pos_um"] * 1e-6],
                    next_observation=obs,
                    interaction_outcome={
                        "phase": phase, "target_offset_um": float(target_um),
                        "actual_offset_um": obs["actual_offset_um"],
                        "force_norm_n": obs["force_norm_n"],
                        "contact": bool(obs["force_norm_n"] > 0.0),
                        "n_contact_rows": obs["n_contact_rows"]},
                    success=None, failure_stage=None)
                _log["prev"] = obs
                _log["k"] += 1
                return obs

            class _Log:
                def after_step(self, phase, target_um, hold_index):
                    return after_step(phase, target_um, hold_index)

            log_obj = _Log()
            hits = []

            def sink(ev):
                hits.append(ev)
                if event_path:
                    ev = dict(ev)
                    ev.update({"level": level, "clearance_um": lev["clearance_um"],
                               "environment_id": env_id, "episode_id": ep["episode_id"],
                               "episode_index": ep["episode_index"],
                               "robot_reset_seed": seed, "episode_seed": ep_seed})
                    events_file.write(json.dumps(ev) + "\n")

            # settle at zero first (episode baseline), then ramp
            base_hold = rig.settle_and_measure(log_obj, 0.0, "episode_settle", 0, None)
            holds = [base_hold]
            noise = None
            if off == 0.0:
                noise_series = []
                for _ in range(int(intervals["zero_measure_steps"])):
                    rig.step()
                    obs = log_obj.after_step("zero_noise", 0.0, 0)
                    noise_series.append(obs)
                fvals = [o["force_norm_n"] for o in noise_series]
                noise = {
                    "n_steps": len(noise_series),
                    "max_force_n": float(max(fvals + [0.0])),
                    "mean_force_n": float(np.mean(fvals)),
                    "std_force_n": float(np.std(fvals)),
                    "p99_force_n": float(np.percentile(fvals, 99)) if fvals else 0.0,
                    "max_joint_pos_p2p_um": max(o["joint_pos_um"] for o in noise_series)
                    - min(o["joint_pos_um"] for o in noise_series),
                    "max_body_speed_um_s": max(o["body_speed_um_s"] for o in noise_series),
                    "max_n_contact_rows": max(o["n_contact_rows"] for o in noise_series),
                    "max_n_patch_rows": max(o["n_patch_rows"] for o in noise_series),
                    "series": noise_series,
                }
            if off > 0.0:
                step_um = float(intervals["step_um"])
                n = int(round(off / step_um))
                for k in range(1, n + 1):
                    target = min(off, k * step_um)
                    rig.set_target(target * 1e-6)
                    h = rig.settle_and_measure(log_obj, target, "ramp", k, sink)
                    holds.append(h)
                    if k == n or k % 8 == 0:
                        print("EP", level, ep["episode_id"], "hold", k, "/", n,
                              "target", target, "actual", round(h["steady_actual_offset_um"], 3),
                              "force", round(h["steady_force_n"], 5),
                              "settled", h["settled"], "steps", h["settle_steps"], flush=True)
            final = holds[-1]
            ep_contacts = [h for h in holds if h["steady_force_n"] > 0.0]
            outcome = {"success": None, "failure_stage": None,
                       "episode_kind": "zero_offset" if off == 0.0 else "quasi_static_ramp",
                       "target_offset_um": off,
                       "final_actual_offset_um": final["steady_actual_offset_um"],
                       "final_force_n": final["steady_force_n"],
                       "max_force_n": max(h["peak_force_including_approach_n"] for h in holds),
                       "n_holds": len(holds), "n_contact_holds": len(ep_contacts),
                       "all_settled": all(h["settled"] for h in holds),
                       "steps": log["k"]}
            store.end_episode(env_id, ep["episode_id"], outcome)
            ep_rec = {
                "environment_id": env_id, "level": level, "clearance_um": lev["clearance_um"],
                "episode_id": ep["episode_id"], "episode_index": ep["episode_index"],
                "environment_seed": int(lev["environment_seed"]),
                "robot_reset_seed": seed, "episode_seed": ep_seed,
                "target_offset_um": off,
                "episode_kind": outcome["episode_kind"],
                "robot_reset": robot,
                "zero_state": zero_obs,
                "noise": noise,
                "holds": holds,
                "final_hold": final,
                "max_force_n": outcome["max_force_n"],
                "n_steps": log["k"],
                "all_settled": outcome["all_settled"],
                "event_count": len(hits),
            }
            rep["episodes"].append(ep_rec)
            print("EPISODE", level, args.phase, ep["episode_id"], "seed", seed, "off", off,
                  "final_force", round(final["steady_force_n"], 6),
                  "final_actual", round(final["steady_actual_offset_um"], 3),
                  "max", round(outcome["max_force_n"], 6),
                  "settled", outcome["all_settled"], flush=True)
    events_file.close()
    rep["n_episodes"] = len(rep["episodes"])
    rep["elapsed_s"] = time.time() - t_start
    rep["threshold"] = threshold_cfg
    rep["store"]["episodes_at_end"] = len(store.load_environment_state(env_id).get("episodes", []))
    out_path = os.path.join(cfg["server"]["results_dir"], "%s_%s_%s.json" % (args.phase, level, args.tag))
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=1)
    print("=== RESULT " + json.dumps({
        "phase": args.phase, "level": level, "n_episodes": rep["n_episodes"],
        "geometry_gate": geometry["gate"], "episodes": [
            {"id": e["episode_id"], "seed": e["robot_reset_seed"], "target": e["target_offset_um"],
             "final_force": e["final_hold"]["steady_force_n"],
             "final_actual": e["final_hold"]["steady_actual_offset_um"],
             "max_force": e["max_force_n"]} for e in rep["episodes"]],
        "out": out_path, "events": event_path, "elapsed_s": rep["elapsed_s"],
    }, indent=1), flush=True)
    rig.close()
    return 0


if __name__ == "__main__":
    code = 0
    try:
        code = main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print("=== RESULT " + json.dumps({"fatal": repr(e), "tb": traceback.format_exc()[-4000:]}),
              flush=True)
        code = 2
    sys.stdout.flush()
    os._exit(code if isinstance(code, int) else 0)
