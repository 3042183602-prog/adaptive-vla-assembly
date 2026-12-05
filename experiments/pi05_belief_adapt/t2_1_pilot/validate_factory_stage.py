"""Stage 2 - prove the rebuilt asset's identity inside the real Isaac Sim stage.

Usage:  python validate_factory_stage.py <tight|nominal|loose>
One level per process (as required).  The asset is injected only through the two proven
config fields; no registry, constructor, or module-instance patching is used.
"""
import hashlib
import json
import os
import sys
import traceback

os.environ.setdefault("ACCEPT_EULA", "Y")
import numpy as np

from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=False).app
import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.sensors import ContactSensorCfg
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics

LEVEL = (sys.argv[1] if len(sys.argv) > 1 else "tight").lower()
if LEVEL not in ("tight", "nominal", "loose"):
    raise SystemExit("level must be tight|nominal|loose")
TASK = "IsaacContrib-Factory-PegInsert-Direct"
FACTORY = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets/factory"
TARGET = os.path.join(FACTORY, "hole_factory_%s.usd" % LEVEL)
OUT = "/home/student4/results/t2_1_overnight"
EXPECTED_R = {"tight": 4.013, "nominal": 4.050, "loose": 4.143}[LEVEL]  # mm
NOMINAL_CLEARANCE = {"tight": 20.0, "nominal": 57.0, "loose": 150.0}[LEVEL]  # um
PEG_R = 0.007986 / 2.0
rep = {"stage": 2, "level": LEVEL, "target_usd": TARGET,
       "expected_bore_radius_mm": EXPECTED_R,
       "nominal_clearance_um": NOMINAL_CLEARANCE}


def sha_arr(pts, fc, fi):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(pts, np.float32).tobytes())
    h.update(np.ascontiguousarray(fc, np.int32).tobytes())
    h.update(np.ascontiguousarray(fi, np.int32).tobytes())
    return h.hexdigest()


def mesh_record(p):
    m = UsdGeom.Mesh(p)
    pts = np.asarray(m.GetPointsAttr().Get(), np.float32)
    fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), np.int32)
    fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), np.int32)
    ce = p.GetAttribute("physics:collisionEnabled").Get() if p.GetAttribute("physics:collisionEnabled") else None
    rr = np.hypot(pts[:, 0].astype(float), pts[:, 1].astype(float))
    zz = pts[:, 2].astype(float)
    rec = {"prim_path": str(p.GetPath()), "type": str(p.GetTypeName()),
           "applied": sorted(p.GetAppliedSchemas()), "n_points": int(len(pts)),
           "n_faces": int(len(fc)), "geometry_hash": sha_arr(pts, fc, fi),
           "collision_api": bool(p.HasAPI(UsdPhysics.CollisionAPI)),
           "collision_enabled": ce,
           "approximation": (str(p.GetAttribute("physics:approximation").Get())
                             if p.GetAttribute("physics:approximation") else None),
           "r_vertex_min_mm": float(rr[rr > 1e-6].min() * 1000) if (rr > 1e-6).any() else None,
           "r_vertex_max_mm": float(rr.max() * 1000),
           "z_bounds_mm": [float(zz.min() * 1000), float(zz.max() * 1000)]}
    inner = rr[(rr > 1e-6) & (rr < 0.006)]
    rec["r_vertex_median_inner_mm"] = float(np.median(inner) * 1000) if inner.size else None
    rec["n_inner_vertices"] = int(inner.size)
    return rec


def qrot(q, v):
    """Rotate v by Isaac Lab's root quaternion, which is (x, y, z, w)."""
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    t = 2.0 * np.cross(np.array([x, y, z]), v)
    return v + w * t + np.cross(np.array([x, y, z]), t)


def axes_and_offset(raw, env_id=0):
    fq = raw.fixed_quat[env_id].detach().cpu().numpy()
    hq = raw.held_quat[env_id].detach().cpu().numpy()
    fp = raw.fixed_pos[env_id].detach().cpu().numpy().astype(float)
    hp = raw.held_pos[env_id].detach().cpu().numpy().astype(float)
    ah = qrot(fq, [0, 0, 1.0]); ap = qrot(hq, [0, 0, 1.0])
    delta = hp - fp
    perp = delta - np.dot(delta, ah) * ah
    return {"fixed_pos": fp.tolist(), "held_pos": hp.tolist(),
            "fixed_quat_wxyz": fq.tolist(), "held_quat_wxyz": hq.tolist(),
            "a_h": ah.tolist(), "a_p": ap.tolist(),
            "delta": delta.tolist(), "radial_vec": perp.tolist(),
            "radial_offset_m": float(np.linalg.norm(perp)),
            "radial_offset_um": float(np.linalg.norm(perp) * 1e6)}


def sensor_forces(cs):
    out = {"net_force_n": None, "filtered_force_n": None, "shape_net": None,
           "shape_matrix": None, "matrix_available": False}
    nf = cs.data.net_forces_w
    if nf is not None:
        t = nf.torch if hasattr(nf, "torch") else torch.as_tensor(nf)
        out["shape_net"] = list(t.shape)
        out["net_force_n"] = float(torch.linalg.vector_norm(t.reshape(-1, 3), dim=-1).max())
    fm = cs.data.force_matrix_w
    if fm is not None:
        t = fm.torch if hasattr(fm, "torch") else torch.as_tensor(fm)
        out["matrix_available"] = True
        out["shape_matrix"] = list(t.shape)
        out["filtered_force_n"] = float(torch.linalg.vector_norm(t.reshape(-1, 3), dim=-1).max())
    return out


def max_peg_contact(raw):
    vals = []
    for name in ("contact_sensor", "held_contact"):
        try:
            cs = raw.scene[name]
        except Exception:
            continue
        vals.append({"name": name, **sensor_forces(cs)})
    return vals


def action_step(env, ax, ay, az):
    a = torch.zeros((1, 6), device="cuda:0")
    a[0, 0] = float(ax); a[0, 1] = float(ay); a[0, 2] = float(az)
    return env.step(a)


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    cfg.task.fixed_asset_cfg.usd_path = TARGET
    cfg.task.fixed_asset.spawn.usd_path = TARGET
    assert cfg.task.fixed_asset.spawn.usd_path == TARGET
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    rep["spawn_usd_path_after_injection"] = cfg.task.fixed_asset.spawn.usd_path
    rep["task_usd_path_after_injection"] = cfg.task.fixed_asset_cfg.usd_path
    rep["spawn_matches_target"] = cfg.task.fixed_asset.spawn.usd_path == TARGET
    if not rep["spawn_matches_target"]:
        raise RuntimeError("spawn path injection failed")

    # Required sensor: body-level, all FixedAsset bodies (the proven configuration).
    cfg.scene.contact_sensor = ContactSensorCfg(
        prim_path="/World/envs/env_.*/FixedAsset/.*", update_period=0.0,
        history_length=0, debug_vis=False, track_air_time=False)
    # Independent body-level sensor on the peg (used to confirm the same contact from the other side).
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path="/World/envs/env_.*/HeldAsset/.*",
        filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False)
    env = gym.make(TASK, cfg=cfg)
    env.reset(seed=11)
    raw = env.unwrapped
    stage = omni.usd.get_context().get_stage()
    rep["spawn_usd_path_after_reset"] = cfg.task.fixed_asset.spawn.usd_path
    rep["spawn_still_matches"] = cfg.task.fixed_asset.spawn.usd_path == TARGET

    # ---- walk the live FixedAsset subtree
    root_path = "/World/envs/env_0/FixedAsset"
    root = None
    for p in Usd.PrimRange(stage.GetPseudoRoot()):
        if str(p.GetPath()) == root_path:
            root = p; break
    if root is None:
        raise RuntimeError("FixedAsset root not in live stage")
    rows, meshes = [], []
    for p in Usd.PrimRange(root):
        ce = p.GetAttribute("physics:collisionEnabled").Get() if p.GetAttribute("physics:collisionEnabled") else None
        row = {"prim_path": str(p.GetPath()), "type": str(p.GetTypeName()),
               "applied": sorted(p.GetAppliedSchemas()),
               "rigid_body": bool(p.HasAPI(UsdPhysics.RigidBodyAPI)),
               "articulation_root": bool(p.HasAPI(UsdPhysics.ArticulationRootAPI)),
               "collision_api": bool(p.HasAPI(UsdPhysics.CollisionAPI)),
               "collision_enabled": ce}
        if p.HasAPI(UsdPhysics.MassAPI):
            ma = UsdPhysics.MassAPI(p)
            row["mass"] = {"mass": ma.GetMassAttr().Get(),
                           "density": ma.GetDensityAttr().Get(),
                           "diagonal_inertia": str(ma.GetDiagonalInertiaAttr().Get()),
                           "center_of_mass": str(ma.GetCenterOfMassAttr().Get())}
        if p.IsA(UsdGeom.Mesh):
            mr = mesh_record(p)
            row.update({k: mr[k] for k in ("n_points", "n_faces", "geometry_hash",
                                           "r_vertex_min_mm", "r_vertex_median_inner_mm",
                                           "n_inner_vertices", "approx" if False else "approximation")})
            meshes.append(mr)
        rows.append(row)
    rep["live_prim_count"] = len(rows)
    rep["live_prims"] = rows
    rep["live_meshes"] = meshes
    colliders = [m for m in meshes if m["collision_enabled"] is True]
    visuals = [m for m in meshes if m["collision_enabled"] is False]
    rep["n_colliders"] = len(colliders)
    rep["n_visuals"] = len(visuals)
    rep["active_collider"] = colliders[0] if colliders else None
    rep["collider_points_1536"] = bool(len(colliders) == 1 and colliders[0]["n_points"] == 1536)
    rep["visual_points_1897"] = bool(len(visuals) == 1 and visuals[0]["n_points"] == 1897)
    rep["articulation_root_prims"] = [r["prim_path"] for r in rows if r["articulation_root"]]
    rep["rigid_body_prims"] = [r["prim_path"] for r in rows if r["rigid_body"]]
    if colliders:
        r_meas = colliders[0]["r_vertex_median_inner_mm"]
        rep["active_collider_inner_radius_mm"] = r_meas
        rep["collider_radius_error_um"] = abs(r_meas - EXPECTED_R) * 1000 if r_meas is not None else None
        rep["collider_radius_within_2um"] = bool(r_meas is not None and abs(r_meas - EXPECTED_R) <= 0.002)
    else:
        rep["collider_radius_within_2um"] = False

    rep["robot_fixed_mounting_bias_mm"] = float(np.linalg.norm(
        (raw.held_pos[0] - raw.fixed_pos[0]).detach().cpu().numpy()) * 1000)
    zero = axes_and_offset(raw)
    rep["pose_at_reset"] = zero

    # ---- contact sensor state at reset
    rep["contact_sensor_state_at_reset"] = max_peg_contact(raw)
    rep["contact_sensor_body_names"] = {}
    for name in ("contact_sensor", "held_contact"):
        try:
            rep["contact_sensor_body_names"][name] = list(raw.scene[name].body_names)
        except Exception as e:
            rep["contact_sensor_body_names"][name] = repr(e)

    # ---- at least 10 steps, zero action: hole pose must not drift
    p0 = raw.fixed_pos[0].detach().cpu().numpy().copy()
    q0 = raw.fixed_quat[0].detach().cpu().numpy().copy()
    drift = []
    for k in range(10):
        action_step(env, 0.0, 0.0, 0.0)
        p = raw.fixed_pos[0].detach().cpu().numpy()
        q = raw.fixed_quat[0].detach().cpu().numpy()
        drift.append({"step": k, "dpos_m": float(np.linalg.norm(p - p0)),
                      "dquat": float(np.linalg.norm(q - q0)),
                      "peg_contact": max_peg_contact(raw)})
    rep["zero_action_steps"] = drift
    rep["hole_pose_max_drift_m"] = max(d["dpos_m"] for d in drift)
    rep["hole_quat_max_drift"] = max(d["dquat"] for d in drift)
    rep["hole_pose_stable"] = rep["hole_pose_max_drift_m"] < 1e-5
    rep["contact_at_reset_any"] = any((d["peg_contact"][0].get("filtered_force_n") or 0) > 1e-7
                                      for d in drift if d["peg_contact"])

    # ---- prove peg-hole contact is reachable, with deterministic small position increments.
    # Phase A: align the peg axis to a 0.5 mm radial offset at a safe height.
    a_h = np.asarray(axes_and_offset(raw)["a_h"])
    e1 = np.array([1.0, 0.0, 0.0]) - a_h[0] * a_h
    e1 = e1 / np.linalg.norm(e1)
    desired_vec = e1 * 0.0005
    align_trace = []
    for k in range(60):
        d = axes_and_offset(raw)
        h = np.asarray(d["held_pos"]); perp = np.asarray(d["radial_vec"])
        err = desired_vec - perp
        ax = np.clip(err[0] / 0.02 * 0.7, -0.5, 0.5)
        ay = np.clip(err[1] / 0.02 * 0.7, -0.5, 0.5)
        action_step(env, ax, ay, 0.0)
        if k % 5 == 0:
            d2 = axes_and_offset(raw)
            align_trace.append({"step": k, "radial_um": d2["radial_offset_um"],
                                "vec_um": [x * 1e6 for x in d2["radial_vec"]],
                                "held_z": d2["held_pos"][2]})
    rep["contact_align_trace"] = align_trace

    # Phase B: descend in small increments while holding the radial target.  Contact must occur
    # before the peg reaches 2 mm below the fixed tip.
    contact_steps, first_contact, fmax = [], None, 0.0
    p = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
    z_target = p[2] + 0.025 - 0.002
    descent_trace = []
    for k in range(80):
        d = axes_and_offset(raw)
        h = np.asarray(d["held_pos"]); perp = np.asarray(d["radial_vec"])
        err = desired_vec - perp
        ax = np.clip(err[0] / 0.02 * 0.7, -0.3, 0.3)
        ay = np.clip(err[1] / 0.02 * 0.7, -0.3, 0.3)
        az = np.clip((z_target - h[2]) / 0.02 * 0.7, -0.3, 0.3)
        action_step(env, ax, ay, az)
        s = max_peg_contact(raw)
        force = max([(x.get("filtered_force_n") or 0.0) for x in s] + [0.0])
        fmax = max(fmax, force)
        if k % 5 == 0:
            d2 = axes_and_offset(raw)
            descent_trace.append({"step": k, "held_z": d2["held_pos"][2],
                                  "radial_um": d2["radial_offset_um"],
                                  "force_n": force})
        if force > 1e-6:
            if first_contact is None:
                first_contact = k
            if len(contact_steps) < 20:
                contact_steps.append({"step": k, "force_n": force,
                                      "radial_offset_um": d["radial_offset_um"],
                                      "held_z": float(h[2])})
        if first_contact is not None and k > first_contact + 3:
            break
    rep["contact_descent_trace"] = descent_trace
    rep["contact_reachability"] = {"first_contact_step": first_contact,
                                   "max_contact_force_n": fmax,
                                   "contact_samples": contact_steps,
                                   "reached": first_contact is not None and fmax > 1e-5,
                                   "final_pose": axes_and_offset(raw),
                                   "z_target": z_target}
    rep["contact_sensor_state_after_motion"] = max_peg_contact(raw)

    checks = {
        "spawn_matches_target": rep["spawn_matches_target"] and rep["spawn_still_matches"],
        "collider_points_1536": rep["collider_points_1536"],
        "visual_points_1897": rep["visual_points_1897"],
        "one_articulation_root_on_fixed_joint": len(rep["articulation_root_prims"]) == 1
            and "FixedJoint" in rep["articulation_root_prims"][0],
        "one_rigid_body": len(rep["rigid_body_prims"]) == 1,
        "collider_radius_within_2um": rep["collider_radius_within_2um"],
        "hole_pose_stable_10_steps": rep["hole_pose_stable"],
        "peg_hole_contact_reachable": rep["contact_reachability"]["reached"],
    }
    rep["checks"] = checks
    rep["gate"] = "PASS" if all(checks.values()) else "FAIL"
    out_path = os.path.join(OUT, "stage_validation_%s.json" % LEVEL)
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print("=== RESULT " + json.dumps({
        "level": LEVEL, "gate": rep["gate"], "checks": checks,
        "spawn": rep["spawn_usd_path_after_reset"],
        "n_colliders": rep["n_colliders"], "collider": rep["active_collider"],
        "radius_mm": rep.get("active_collider_inner_radius_mm"),
        "radius_error_um": rep.get("collider_radius_error_um"),
        "drift_m": rep["hole_pose_max_drift_m"],
        "contact": rep["contact_reachability"],
        "contact_sensor_reset": rep["contact_sensor_state_at_reset"],
    }, indent=1, default=str))
    sys.stdout.flush()
    env.close()
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    try:
        code = main()
    except Exception as e:
        print("=== RESULT " + json.dumps({"level": LEVEL, "fatal": repr(e),
                                          "tb": traceback.format_exc()[-2000:]}, indent=1))
        sys.stdout.flush()
        code = 2
    os._exit(code)
