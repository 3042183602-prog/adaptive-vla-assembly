"""T2.1.3 zero-offset gate for one clearance level.

Hold the peg at a geometrically measured axial depth (tip 8 mm below the live bore top, leaving
>= 1 mm to the through-bore bottom plane), align its axis to the hole axis, and vary nothing.
The peg is placed deterministically; no arm IK or policy action is used.  The robot is parked so
the only reported contact is peg <-> hole.

Outputs one JSON per level plus JSONL contact events.
"""
import argparse, hashlib, json, os, sys, time, traceback

os.environ.setdefault("ACCEPT_EULA", "Y")
import numpy as np

from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=False).app
import gymnasium as gym
import torch
import warp as wp
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.sensors import ContactSensorCfg
import omni.usd
from pxr import Usd, UsdGeom

TASK = "IsaacContrib-Factory-PegInsert-Direct"
PILOT = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot"
FACTORY = os.path.join(PILOT, "assets", "factory")
DERIVED_PEG = os.path.join(PILOT, "assets", "derived", "factory_peg_8mm_sdf8192u.usd")
EXACT_PEG = os.path.join(PILOT, "assets", "derived_exact", "factory_peg_8mm_convex.usd")
SCHEMA_PEG = os.path.join(PILOT, "assets", "derived_schema", "factory_peg_8mm_schema.usd")
FIXED_PEG = os.path.join(PILOT, "assets", "derived_exact", "factory_peg_8mm_convex_fixed.usd")
OUT = "/home/student4/results/t2_1_controlled_contact"
LEVELS = {"tight": 20e-6, "nominal": 57e-6, "loose": 150e-6}
BORE_R = {"tight": 0.004013, "nominal": 0.004050, "loose": 0.004143}
PEG_R = 0.007986 / 2.0
DEPTH_M = 0.008
GATE_STEPS = 20
BASELINE_STEPS = 10
EVENT_THRESHOLD_FLOOR_N = 1e-6
RADIAL_TOL_M = 2e-6
TILT_TOL_DEG = 0.05


def qrot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def qmul(a, b):
    ax, ay, az, aw = [float(t) for t in a]
    bx, by, bz, bw = [float(t) for t in b]
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def qconj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], float)


def quat_angle_deg(q1, q2):
    d = qmul(qconj(q1), q2)
    d = d / max(np.linalg.norm(d), 1e-30)
    return float(np.degrees(2.0 * np.arccos(np.clip(abs(d[3]), -1.0, 1.0))))


def as_np(x):
    if x is None:
        return None
    if hasattr(x, "numpy"):
        try:
            return np.asarray(x.numpy())
        except Exception:
            pass
    if hasattr(x, "torch"):
        return x.torch.detach().cpu().numpy()
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def get_pose(asset):
    p = asset.data.root_pos_w.torch[0].detach().cpu().numpy().astype(float)
    q = asset.data.root_quat_w.torch[0].detach().cpu().numpy().astype(float)
    return p, q


def write_pose(asset, p, q):
    ids = torch.tensor([0], device="cuda:0")
    pose = torch.tensor([float(p[0]), float(p[1]), float(p[2]),
                         float(q[0]), float(q[1]), float(q[2]), float(q[3])],
                        dtype=torch.float32, device="cuda:0").unsqueeze(0)
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    asset.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids)
    asset.reset()


def zero_step(env, n=1):
    a = torch.zeros((1, 6), device="cuda:0")
    for _ in range(n):
        env.step(a)


def park_robot(raw, env):
    ids = torch.tensor([0], device="cuda:0")
    jp = raw._robot.data.default_joint_pos.torch.clone()
    jp[:, 0:7] = 0.0
    jp[:, 7:] = 0.04
    raw._robot.write_joint_position_to_sim_index(position=jp, env_ids=ids)
    raw._robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=ids)
    raw._robot.set_joint_position_target_index(target=jp, env_ids=ids)
    pose = torch.tensor([[0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]],
                        dtype=torch.float32, device="cuda:0")
    raw._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    raw._robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids)
    raw._robot.reset()
    zero_step(env, 5)
    return {"method": "folded_joints_plus_root_translation",
            "robot_z": float(raw._robot.data.root_pos_w.torch[0, 2]),
            "fingertip_z": float(raw.fingertip_midpoint_pos[0, 2])}


def find_collision_mesh(root_path):
    """Aggregate every enabled collision mesh under root_path into one body-frame cloud."""
    stage = omni.usd.get_context().get_stage()
    all_pts = []
    h = hashlib.sha256()
    paths = []
    approx = set()
    sdf_res = set()
    sdf_marg = set()
    total_faces = 0
    for p in Usd.PrimRange(stage.GetPseudoRoot()):
        if not str(p.GetPath()).startswith(root_path):
            continue
        if p.IsA(UsdGeom.Mesh):
            ce = p.GetAttribute("physics:collisionEnabled")
            if ce and ce.Get() is True:
                m = UsdGeom.Mesh(p)
                pts = np.asarray(m.GetPointsAttr().Get(), float)
                xf = UsdGeom.Xformable(p)
                R = np.array(xf.GetLocalTransformation()) if xf else np.eye(4)
                pts_body = pts @ R[:3, :3].T + R[:3, 3]
                all_pts.append(pts_body)
                fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), np.int32)
                fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), np.int32)
                h.update(np.ascontiguousarray(pts_body.astype(np.float32)).tobytes())
                h.update(np.ascontiguousarray(fc).tobytes())
                h.update(np.ascontiguousarray(fi).tobytes())
                total_faces += len(fc)
                paths.append(str(p.GetPath()))
                ap = p.GetAttribute("physics:approximation")
                approx.add(ap.Get() if ap else None)
                sr = p.GetAttribute("physxSDFMeshCollision:sdfResolution")
                sdf_res.add(sr.Get() if sr else None)
                sm = p.GetAttribute("physxSDFMeshCollision:sdfMargin")
                sdf_marg.add(sm.Get() if sm else None)
    if not all_pts:
        raise RuntimeError("no collision mesh under " + root_path)
    cloud = np.concatenate(all_pts, axis=0)
    return {"path": paths[0] if len(paths) == 1 else "%s (+%d more)" % (paths[0], len(paths) - 1),
            "paths": paths, "n_colliders": len(paths), "n_points": int(len(cloud)),
            "n_faces": int(total_faces), "points_local": cloud,
            "local_transform": np.eye(4).tolist(),
            "geometry_sha256": h.hexdigest(),
            "approx": sorted([str(x) for x in approx]),
            "sdf_resolution": sorted([str(x) for x in sdf_res]),
            "sdf_margin": sorted([str(x) for x in sdf_marg])}


def mesh_points_world(mesh, p, q):
    pts = np.asarray(mesh["points_local"], float)
    R = np.array(mesh["local_transform"], float)
    pts = pts @ R[:3, :3].T + R[:3, 3]
    return np.array([p + qrot(q, x) for x in pts])


def contact_rows(cs, dt):
    """Return raw contact points/normals/forces for the (single) sensor-filter pair."""
    try:
        forces, points, normals, distances, counts, starts = cs.contact_view.get_contact_data(dt=dt)
    except Exception as e:
        return {"available": False, "error": repr(e), "rows": []}
    f = as_np(forces).reshape(-1)
    p = as_np(points).reshape(-1, 3)
    n = as_np(normals).reshape(-1, 3)
    d = as_np(distances).reshape(-1)
    c = as_np(counts).reshape(-1).astype(int)
    s = as_np(starts).reshape(-1).astype(int)
    out = []
    for idx in np.flatnonzero(c > 0):
        st = int(s[idx]); cnt = int(c[idx])
        for k in range(st, min(st + cnt, len(f))):
            out.append({"force_magnitude_n": float(f[k]),
                        "point_w": p[k].astype(float).tolist(),
                        "normal_w": n[k].astype(float).tolist(),
                        "separation_m": float(d[k]) if k < len(d) else None,
                        "sensor_filter_index": int(idx)})
    return {"available": True, "rows": out,
            "counts": c.tolist(), "starts": s.tolist(),
            "buffer_len": int(len(f)), "shape_points": list(np.shape(as_np(points))),
            "force_buffer_minmax": [float(np.min(f)), float(np.max(f))] if len(f) else None}


def force_matrix(cs):
    try:
        fm = cs.data.force_matrix_w
        t = fm.torch if hasattr(fm, "torch") else torch.as_tensor(fm)
        t = t.reshape(-1, 3)
        n = torch.linalg.vector_norm(t, dim=-1)
        i = int(torch.argmax(n))
        return {"vector_n": t[i].detach().cpu().numpy().astype(float).tolist(),
                "norm_n": float(n[i])}
    except Exception as e:
        return {"vector_n": None, "norm_n": 0.0, "error": repr(e)}


def classify(normal, a_h, threshold_deg=15.0):
    n = np.asarray(normal, float)
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return {"class": "undefined", "theta_deg": None, "axial_component": None}
    nh = n / nn
    cax = float(abs(np.dot(nh, a_h)))
    theta = float(np.degrees(np.arccos(np.clip(cax, -1.0, 1.0))))
    if theta <= threshold_deg:
        cls = "bottom"
    elif theta >= 90.0 - threshold_deg:
        cls = "wall"
    else:
        cls = "edge"
    return {"class": cls, "theta_deg": theta, "axial_component": cax}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", default="tight", choices=list(LEVELS))
    ap.add_argument("--seed", type=int, default=1101)
    ap.add_argument("--depth-mm", type=float, default=DEPTH_M * 1000)
    ap.add_argument("--steps", type=int, default=GATE_STEPS)
    ap.add_argument("--peg", default="uniform", choices=["uniform", "stock", "exact", "schema", "fixed"])
    ap.add_argument("--hole", default="derived", choices=["derived", "stock", "exact", "schema", "wedge"])
    args = ap.parse_args()
    level = args.level
    depth = args.depth_mm / 1000.0
    os.makedirs(OUT, exist_ok=True)
    if args.hole == "derived":
        target_hole = os.path.join(PILOT, "assets", "derived", "hole_factory_%s_sdf8192u.usd" % level)
    elif args.hole == "exact":
        target_hole = os.path.join(PILOT, "assets", "derived_exact", "hole_factory_%s_exact.usd" % level)
    elif args.hole == "schema":
        target_hole = os.path.join(PILOT, "assets", "derived_schema", "hole_factory_%s_schema.usd" % level)
    elif args.hole == "wedge":
        target_hole = os.path.join(PILOT, "assets", "derived_wedges", "hole_factory_%s_wedges.usd" % level)
    else:
        target_hole = os.path.join(FACTORY, "hole_factory_%s.usd" % level)
    if args.peg == "fixed":
        target_peg = FIXED_PEG
    elif args.peg == "exact":
        target_peg = EXACT_PEG
    elif args.peg == "schema":
        target_peg = SCHEMA_PEG
    elif args.peg == "uniform":
        target_peg = DERIVED_PEG
    else:
        target_peg = os.path.join(
            "/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory",
            "factory_peg_8mm.usd")
    t0 = time.time()

    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    cfg.episode_length_s = 120.0
    cfg.task.duration_s = 120.0
    cfg.decimation = 1
    cfg.task.fixed_asset_cfg.usd_path = target_hole
    cfg.task.fixed_asset.spawn.usd_path = target_hole
    assert cfg.task.fixed_asset.spawn.usd_path == target_hole
    cfg.task.held_asset_cfg.usd_path = target_peg
    cfg.task.held_asset.spawn.usd_path = target_peg
    assert cfg.task.held_asset.spawn.usd_path == target_peg
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path="/World/envs/env_.*/HeldAsset/.*",
        filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
        track_contact_points=True, max_contact_data_count_per_prim=1024,
        force_threshold=1e-9)
    env = gym.make(TASK, cfg=cfg)
    env.reset(seed=args.seed)
    raw = env.unwrapped
    cs = raw.scene["held_contact"]
    peg_mesh = find_collision_mesh("/World/envs/env_0/HeldAsset")
    hole_mesh = find_collision_mesh("/World/envs/env_0/FixedAsset")
    if peg_mesh["n_points"] != 1154:
        raise RuntimeError("unexpected peg collision mesh points %d" % peg_mesh["n_points"])
    expected_hole_points = 1024 if args.hole == "wedge" else 1536
    if hole_mesh["n_points"] != expected_hole_points:
        raise RuntimeError("unexpected hole collision mesh points %d" % hole_mesh["n_points"])

    park = park_robot(raw, env)
    fp, fq = get_pose(raw._fixed_asset)
    hp0, hq0 = get_pose(raw._held_asset)
    a_h = qrot(fq, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h)
    a_p = qrot(hq0, [0, 0, 1.0]); a_p /= np.linalg.norm(a_p)
    hole_pts = mesh_points_world(hole_mesh, fp, fq)
    peg_pts = mesh_points_world(peg_mesh, hp0, hq0)
    hole_s = (hole_pts - fp) @ a_h
    peg_s = (peg_pts - hp0) @ a_h
    s_bottom = float(hole_s.min()); s_top = float(hole_s.max())
    peg_len = float(peg_s.max() - peg_s.min())
    s_tip_target = s_top - depth
    gap_bottom = s_tip_target - s_bottom
    axial_overlap = max(0.0, min(s_tip_target + peg_len, s_top) - max(s_tip_target, s_bottom))

    # Pin the hole pose at its post-reset pose, and keep it there every step.
    fixed_pose = (fp.copy(), fq.copy())
    def pin_hole():
        write_pose(raw._fixed_asset, *fixed_pose)

    def place_peg(offset_m):
        e1 = np.array([1.0, 0.0, 0.0]) - a_h[0] * a_h
        if np.linalg.norm(e1) < 1e-9:
            e1 = np.array([0.0, 1.0, 0.0]) - a_h[1] * a_h
        e1 /= np.linalg.norm(e1)
        pos = fp + a_h * s_tip_target + e1 * offset_m
        write_pose(raw._held_asset, pos, fq)
        return pos, e1

    pin_hole(); zero_step(env, 2)
    # Baseline: peg 2 mm above the bore top, same axis, zero radial offset.  This measures
    # solver/sensor noise in a genuinely non-contacting configuration.
    baseline_pos = fp + a_h * (s_top + 0.002)
    write_pose(raw._held_asset, baseline_pos, fq)
    baseline_forces = []
    baseline_events = []
    for k in range(BASELINE_STEPS):
        pin_hole()
        write_pose(raw._held_asset, baseline_pos, fq)
        env.step(torch.zeros((1, 6), device="cuda:0"))
        fm = force_matrix(cs)
        baseline_forces.append(fm["norm_n"])
        cr = contact_rows(cs, raw.physics_dt)
        for row in cr["rows"]:
            if row["force_magnitude_n"] > 0.0:
                baseline_events.append({"step": k, **row})
    noise_threshold = max(EVENT_THRESHOLD_FLOOR_N, 10.0 * max(baseline_forces + [0.0]))
    event_threshold = max(EVENT_THRESHOLD_FLOOR_N, noise_threshold)

    # Insert at the fixed geometric depth, zero radial offset.
    place_peg(0.0)
    steps = []
    events = []
    fmax = 0.0
    max_radial = 0.0
    max_tilt = 0.0
    max_quat_change = 0.0
    max_hole_drift = 0.0
    q_insert = None
    for k in range(args.steps):
        pin_hole()
        pos, e1 = place_peg(0.0)
        hp_pre, hq_pre = get_pose(raw._held_asset)
        if q_insert is None:
            q_insert = hq_pre.copy()
        env.step(torch.zeros((1, 6), device="cuda:0"))
        hp, hq = get_pose(raw._held_asset)
        fp2, fq2 = get_pose(raw._fixed_asset)
        a_h2 = qrot(fq2, [0, 0, 1.0]); a_h2 /= np.linalg.norm(a_h2)
        a_p2 = qrot(hq, [0, 0, 1.0]); a_p2 /= np.linalg.norm(a_p2)
        d = hp - fp2
        radial_vec = d - np.dot(d, a_h2) * a_h2
        radial = float(np.linalg.norm(radial_vec))
        tilt = float(np.degrees(np.arccos(np.clip(abs(np.dot(a_h2, a_p2)), -1.0, 1.0))))
        qchange = quat_angle_deg(q_insert, hq)
        hole_drift = float(np.linalg.norm(fp2 - fp))
        max_radial = max(max_radial, radial)
        max_tilt = max(max_tilt, tilt)
        max_quat_change = max(max_quat_change, qchange)
        max_hole_drift = max(max_hole_drift, hole_drift)
        fm = force_matrix(cs)
        fmax = max(fmax, fm["norm_n"])
        cr = contact_rows(cs, raw.physics_dt)
        step_events = []
        for row in cr["rows"]:
            cls = classify(row["normal_w"], a_h2)
            F = row["force_magnitude_n"] * np.asarray(row["normal_w"], float)
            fax = float(np.dot(F, a_h2))
            frad = F - fax * a_h2
            s_point = float(np.dot(np.asarray(row["point_w"], float) - fp2, a_h2))
            ev = {
                "mode": "gate", "level": level, "seed": args.seed, "run_id": 0,
                "step": k, "time_s": float(k * raw.physics_dt),
                "force_magnitude_n": float(row["force_magnitude_n"]),
                "force_vector_n": F.tolist(),
                "force_axial_n": fax, "force_radial_n": float(np.linalg.norm(frad)),
                "force_radial_vector_n": frad.tolist(),
                "point_w": row["point_w"], "normal_w": row["normal_w"],
                "normal_axial_abs": cls["axial_component"],
                "normal_angle_to_axis_deg": cls["theta_deg"],
                "contact_class": cls["class"],
                "separation_m": row["separation_m"],
                "point_axial_s_m": s_point,
                "point_bottom_gap_m": s_point - s_bottom,
                "point_top_gap_m": s_top - s_point,
                "bodies": ["HeldAsset/forge_round_peg_8mm", "FixedAsset/forge_hole_8mm/forge_hole_8mm"],
                "peg_hole_relative_pose": {
                    "held_pos_w": hp.tolist(), "held_quat_xyzw": hq.tolist(),
                    "fixed_pos_w": fp2.tolist(), "fixed_quat_xyzw": fq2.tolist(),
                    "a_h": a_h2.tolist(), "a_p": a_p2.tolist(),
                    "radial_vec_um": (radial_vec * 1e6).tolist(),
                    "radial_offset_um": radial * 1e6,
                    "peg_tip_axial_s_mm": float(np.dot(hp - fp2, a_h2) * 1000),
                    "bore_bottom_gap_mm": float((np.dot(hp - fp2, a_h2) - s_bottom) * 1000),
                    "axial_overlap_mm": float(max(0.0, min(np.dot(hp - fp2, a_h2) + peg_len, s_top)
                                                   - max(np.dot(hp - fp2, a_h2), s_bottom)) * 1000),
                    "peg_tilt_deg": tilt,
                },
                "contact_point_source": "PhysX RigidContactView.get_contact_data",
            }
            if ev["force_magnitude_n"] > event_threshold:
                events.append(ev); step_events.append(ev)
        steps.append({
            "step": k, "force_norm_n": fm["norm_n"], "force_vector_n": fm["vector_n"],
            "radial_offset_um": radial * 1e6,
            "radial_vec_um": (radial_vec * 1e6).tolist(),
            "peg_tilt_deg": tilt, "peg_quat_change_deg": qchange,
            "hole_pose_drift_m": hole_drift,
            "n_contact_rows": len(cr["rows"]),
            "n_events_above_threshold": len(step_events),
            "raw_contact_available": cr["available"],
            "raw_error": cr.get("error"),
            "contact_class_counts": {c: sum(1 for e in step_events if e["contact_class"] == c)
                                     for c in ("wall", "bottom", "edge", "undefined")},
        })

    # Re-measure the live tip geometry after insertion for the record.
    hp_end, hq_end = get_pose(raw._held_asset)
    fp_end, fq_end = get_pose(raw._fixed_asset)
    a_h_end = qrot(fq_end, [0, 0, 1.0]); a_h_end /= np.linalg.norm(a_h_end)
    s_tip_measured = float(np.dot(hp_end - fp_end, a_h_end))
    gap_measured = s_tip_measured - s_bottom
    overlap_measured = max(0.0, min(s_tip_measured + peg_len, s_top) - max(s_tip_measured, s_bottom))

    class_counts = {c: 0 for c in ("wall", "bottom", "edge", "undefined")}
    for e in events:
        class_counts[e["contact_class"]] = class_counts.get(e["contact_class"], 0) + 1
    gate_checks = {
        "radial_error_below_2um": max_radial < RADIAL_TOL_M,
        "no_bore_bottom_contact": not any(e["contact_class"] == "bottom" for e in events),
        "no_meaningful_wall_contact": fmax < noise_threshold,
        "no_peg_tilt": max_tilt < TILT_TOL_DEG and max_quat_change < TILT_TOL_DEG,
        "contact_force_below_noise_threshold": fmax < noise_threshold,
        "hole_pose_held": max_hole_drift < 1e-7,
        "axial_gap_to_bottom_at_least_1mm": gap_measured >= 0.001,
        "axial_wall_overlap_at_least_1mm": overlap_measured >= 0.001,
        "raw_contact_data_available": all(s["raw_contact_available"] for s in steps),
        "at_least_10_steps": len(steps) >= 10,
    }
    out = {
        "stage": "T2.1.3", "mode": "zero_offset_gate", "level": level,
        "clearance_um": LEVELS[level] * 1e6, "seed": args.seed,
        "host": "m361-lab", "timestamp_unix": time.time(),
        "elapsed_s": time.time() - t0,
        "assets": {
            "hole_usd": target_hole, "hole_sha256": hashlib.sha256(open(target_hole, "rb").read()).hexdigest(),
            "peg_usd": target_peg, "peg_sha256": hashlib.sha256(open(target_peg, "rb").read()).hexdigest(),
            "peg_variant": args.peg, "hole_variant": args.hole,
            "peg_collision": {k: v for k, v in peg_mesh.items() if k not in ("points_local", "local_transform")},
            "hole_collision": {k: v for k, v in hole_mesh.items() if k not in ("points_local", "local_transform")},
        },
        "spawn_paths": {
            "fixed_asset_cfg": cfg.task.fixed_asset_cfg.usd_path,
            "fixed_asset_spawn": cfg.task.fixed_asset.spawn.usd_path,
            "held_asset_cfg": cfg.task.held_asset_cfg.usd_path,
            "held_asset_spawn": cfg.task.held_asset.spawn.usd_path,
        },
        "robot_park": park,
        "geometry": {
            "fixed_pos_w": fp.tolist(), "fixed_quat_xyzw": fq.tolist(),
            "a_h": a_h.tolist(), "a_p_at_reset": a_p.tolist(),
            "bore_bottom_axial_m": s_bottom, "bore_top_axial_m": s_top,
            "bore_axial_length_m": s_top - s_bottom,
            "peg_local_axial_length_m": peg_len,
            "requested_insertion_depth_m": depth,
            "target_peg_tip_axial_m": s_tip_target,
            "target_bottom_gap_m": gap_bottom,
            "target_wall_overlap_m": axial_overlap,
            "measured_peg_tip_axial_m": s_tip_measured,
            "measured_bottom_gap_m": gap_measured,
            "measured_wall_overlap_m": overlap_measured,
            "radial_axis_direction_e1": (np.array([1.0, 0.0, 0.0]) - a_h[0] * a_h)[:].tolist(),
            "hole_mesh_points": hole_mesh["n_points"], "peg_mesh_points": peg_mesh["n_points"],
            "hole_geom_sha256": hole_mesh["geometry_sha256"],
            "peg_geom_sha256": peg_mesh["geometry_sha256"],
        },
        "baseline_no_contact": {
            "peg_axial_m": s_top + 0.002,
            "forces_n": baseline_forces,
            "max_force_n": max(baseline_forces + [0.0]),
            "n_raw_contact_rows": len(baseline_events),
            "raw_contact_rows": baseline_events[:20],
        },
        "noise_threshold_n": noise_threshold,
        "event_threshold_n": event_threshold,
        "noise_threshold_basis": "max(1e-6, 10 x max baseline force over %d non-contact steps)" % BASELINE_STEPS,
        "radial_tolerance_um": RADIAL_TOL_M * 1e6,
        "tilt_tolerance_deg": TILT_TOL_DEG,
        "steps": steps,
        "summary": {
            "n_steps": len(steps), "max_force_n": fmax,
            "max_radial_offset_um": max_radial * 1e6,
            "max_peg_tilt_deg": max_tilt, "max_peg_quat_change_deg": max_quat_change,
            "max_hole_pose_drift_m": max_hole_drift,
            "n_events": len(events), "contact_class_counts": class_counts,
            "mean_force_n": float(np.mean([s["force_norm_n"] for s in steps])),
            "contact_steps": int(sum(1 for s in steps if s["n_events_above_threshold"] > 0)),
        },
        "checks": gate_checks,
        "gate": "PASS" if all(gate_checks.values()) else "FAIL",
    }
    out_path = os.path.join(OUT, "zero_offset_gate_%s.json" % level)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(OUT, "gate_events_%s.jsonl" % level), "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    print("=== RESULT " + json.dumps({
        "level": level, "gate": out["gate"], "checks": gate_checks,
        "noise_threshold_n": noise_threshold, "max_force_n": fmax,
        "max_radial_um": max_radial * 1e6, "max_tilt_deg": max_tilt,
        "max_quat_change_deg": max_quat_change, "max_hole_drift_m": max_hole_drift,
        "geometry": out["geometry"], "summary": out["summary"],
        "baseline": out["baseline_no_contact"],
        "raw_available": all(s["raw_contact_available"] for s in steps),
    }, indent=1), flush=True)
    sys.stdout.flush()
    env.close()
    return 0 if out["gate"] == "PASS" else 1


if __name__ == "__main__":
    code = 0
    try:
        code = main()
    except Exception as e:
        print("=== RESULT " + json.dumps({"fatal": repr(e), "tb": traceback.format_exc()[-3000:]}), flush=True)
        code = 2
    os._exit(code)
