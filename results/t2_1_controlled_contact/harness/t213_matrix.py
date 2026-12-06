"""T2.1.3 controlled-contact matrix (one clearance level per process).

Uses the exact convex-wedge hole fixture and the convex-hull peg because the frozen SDF
colliders cannot resolve the 20/57 um clearances (see the gate diagnosis).  The frozen files
remain byte-unchanged and are recorded as provenance.

The hole pose is the same world pose for every run and every level; the peg tip is held at a
fixed 8 mm insertion depth (20 mm above the through-bore bottom) and only the radial offset is
varied: 0, 40, 80, 160 um.  Each run is 20 physics steps.  No arm IK and no policy action.
"""
import argparse, csv, hashlib, json, os, sys, time, traceback
import numpy as np
import t213_gate as g

PILOT = g.PILOT
FACTORY = g.FACTORY
OUT = g.OUT
LEVELS = g.LEVELS
BORE_R = g.BORE_R
PEG_R = g.PEG_R
DEPTH_M = g.DEPTH_M
STEPS = 20
OFFSETS = [0.0, 40.0, 80.0, 160.0]
SEEDS = [1101, 1102, 1103]
SHARED_GATE = os.path.join(OUT, "zero_offset_gate_tight.json")

def build_env(level, peg_kinematic=False, contact_offset=0.005, hole_variant="stock", peg_variant="exact", peg_mass=None):
    if hole_variant == "wedge":
        hole = os.path.join(PILOT, "assets", "derived_wedges", "hole_factory_%s_wedges.usd" % level)
    else:
        hole = os.path.join(FACTORY, "hole_factory_%s.usd" % level)
    if peg_variant == "fixed":
        peg = os.path.join(PILOT, "assets", "derived_exact", "factory_peg_8mm_convex_fixed.usd")
    elif peg_kinematic:
        peg = os.path.join(PILOT, "assets", "derived_exact", "factory_peg_8mm_convex_kinematic.usd")
    else:
        peg = os.path.join(PILOT, "assets", "derived_exact", "factory_peg_8mm_convex.usd")
    cfg = g.parse_env_cfg(g.TASK, device="cuda:0", num_envs=1)
    cfg.episode_length_s = 300.0
    cfg.task.duration_s = 300.0
    cfg.decimation = 1
    cfg.task.fixed_asset_cfg.usd_path = hole
    cfg.task.fixed_asset.spawn.usd_path = hole
    assert cfg.task.fixed_asset.spawn.usd_path == hole
    cfg.task.held_asset_cfg.usd_path = peg
    cfg.task.held_asset.spawn.usd_path = peg
    assert cfg.task.held_asset.spawn.usd_path == peg
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.task.fixed_asset.spawn.collision_props.contact_offset = float(contact_offset)
    cfg.task.held_asset.spawn.collision_props.contact_offset = float(contact_offset)
    if peg_mass is not None:
        cfg.task.held_asset.spawn.mass_props.mass = float(peg_mass)
    cfg.scene.held_contact = g.ContactSensorCfg(
        prim_path="/World/envs/env_.*/HeldAsset/.*",
        filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
        track_contact_points=True, max_contact_data_count_per_prim=1024,
        force_threshold=1e-9)
    env = g.gym.make(g.TASK, cfg=cfg)
    env.reset(seed=1101)
    raw = env.unwrapped
    cs = raw.scene["held_contact"]
    return env, raw, cs, hole, peg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", required=True, choices=list(LEVELS))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--peg-kinematic", action="store_true")
    ap.add_argument("--contact-offset", type=float, default=0.005)
    ap.add_argument("--depth-mm", type=float, default=14.0)
    ap.add_argument("--hole", default="stock", choices=["stock", "wedge"])
    ap.add_argument("--peg", default="exact", choices=["exact", "fixed"])
    ap.add_argument("--peg-mass", type=float, default=None)
    args = ap.parse_args()
    level = args.level
    os.makedirs(OUT, exist_ok=True)
    t_start = time.time()
    env, raw, cs, hole_path, peg_path = build_env(level, args.peg_kinematic, args.contact_offset, args.hole, args.peg, args.peg_mass)
    park = g.park_robot(raw, env)

    # Shared world pose: identical for all levels and all runs.
    gate = json.load(open(SHARED_GATE))
    fp = np.asarray(gate["geometry"]["fixed_pos_w"], float)
    fq = np.asarray(gate["geometry"]["fixed_quat_xyzw"], float)
    a_h = g.qrot(fq, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h)
    g.write_pose(raw._fixed_asset, fp, fq)
    g.zero_step(env, 2)

    peg_mesh = g.find_collision_mesh("/World/envs/env_0/HeldAsset")
    hole_mesh = g.find_collision_mesh("/World/envs/env_0/FixedAsset")
    if peg_mesh["n_points"] != 1154:
        raise RuntimeError("peg mesh points %d" % peg_mesh["n_points"])
    expected_hole_points = 1024 if args.hole == "wedge" else 1536
    if hole_mesh["n_points"] != expected_hole_points:
        raise RuntimeError("hole mesh points %d" % hole_mesh["n_points"])
    hp0, hq0 = g.get_pose(raw._held_asset)
    hole_pts = g.mesh_points_world(hole_mesh, fp, fq)
    peg_pts = g.mesh_points_world(peg_mesh, hp0, hq0)
    hole_s = (hole_pts - fp) @ a_h
    peg_s = (peg_pts - hp0) @ a_h
    s_bottom = float(hole_s.min()); s_top = float(hole_s.max())
    peg_len = float(peg_s.max() - peg_s.min())
    depth = args.depth_mm / 1000.0
    s_tip = s_top - depth
    e1 = np.array([1.0, 0.0, 0.0]) - a_h[0] * a_h
    e1 /= np.linalg.norm(e1)
    target_bottom_gap = s_tip - s_bottom
    target_overlap = min(s_tip + peg_len, s_top) - max(s_tip, s_bottom)

    rows = []
    all_events = []
    run_id = 0
    for seed in SEEDS:
        for off in OFFSETS:
            run_id += 1
            t0 = time.time()
            # Clear any previous contact by parking the peg 2 mm above the bore top.
            g.write_pose(raw._fixed_asset, fp, fq)
            g.write_pose(raw._held_asset, fp + a_h * (s_top + 0.002), fq)
            g.zero_step(env, 5)
            target = fp + a_h * s_tip + e1 * (off * 1e-6)
            steps = []
            events = []
            fmax = 0.0
            fsum = 0.0
            pre_offsets = []
            post_offsets = []
            pre_tilts = []
            post_tilts = []
            post_quat_changes = []
            hole_drifts = []
            first = None
            q0 = None
            setup_ok = True
            for k in range(args.steps):
                g.write_pose(raw._fixed_asset, fp, fq)
                g.write_pose(raw._held_asset, target, fq)
                hp_pre, hq_pre = g.get_pose(raw._held_asset)
                fp_pre, fq_pre = g.get_pose(raw._fixed_asset)
                if q0 is None:
                    q0 = hq_pre.copy()
                a_pre = g.qrot(fq_pre, [0, 0, 1.0]); a_pre /= np.linalg.norm(a_pre)
                ap_pre = g.qrot(hq_pre, [0, 0, 1.0]); ap_pre /= np.linalg.norm(ap_pre)
                d_pre = hp_pre - fp_pre
                rv_pre = d_pre - np.dot(d_pre, a_pre) * a_pre
                pre_off = float(np.linalg.norm(rv_pre) * 1e6)
                pre_tilt = float(np.degrees(np.arccos(np.clip(abs(np.dot(a_pre, ap_pre)), -1, 1))))
                pre_offsets.append(pre_off)
                pre_tilts.append(pre_tilt)
                if abs(pre_off - off) > 2.0 or pre_tilt > 0.05:
                    setup_ok = False
                env.step(g.torch.zeros((1, 6), device="cuda:0"))
                hp, hq = g.get_pose(raw._held_asset)
                fp2, fq2 = g.get_pose(raw._fixed_asset)
                a2 = g.qrot(fq2, [0, 0, 1.0]); a2 /= np.linalg.norm(a2)
                ap2 = g.qrot(hq, [0, 0, 1.0]); ap2 /= np.linalg.norm(ap2)
                d = hp - fp2
                rv = d - np.dot(d, a2) * a2
                post_off = float(np.linalg.norm(rv) * 1e6)
                post_tilt = float(np.degrees(np.arccos(np.clip(abs(np.dot(a2, ap2)), -1, 1))))
                post_quat = g.quat_angle_deg(q0, hq)
                hole_drift = float(np.linalg.norm(fp2 - fp))
                post_offsets.append(post_off)
                post_tilts.append(post_tilt)
                post_quat_changes.append(post_quat)
                hole_drifts.append(hole_drift)
                fm = g.force_matrix(cs)
                fmax = max(fmax, fm["norm_n"])
                fsum += fm["norm_n"]
                cr = g.contact_rows(cs, raw.physics_dt)
                n_above = 0
                for row in cr["rows"]:
                    if row["force_magnitude_n"] <= 1e-6:
                        continue
                    n_above += 1
                    cls = g.classify(row["normal_w"], a2)
                    F = row["force_magnitude_n"] * np.asarray(row["normal_w"], float)
                    fax = float(np.dot(F, a2))
                    frad = F - fax * a2
                    s_point = float(np.dot(np.asarray(row["point_w"], float) - fp2, a2))
                    ev = {
                        "mode": "matrix", "level": level, "clearance_um": LEVELS[level] * 1e6,
                        "seed": seed, "run_id": run_id, "requested_offset_um": off,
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
                        "bodies": ["HeldAsset/forge_round_peg_8mm",
                                   "FixedAsset/forge_hole_8mm/forge_hole_8mm"],
                        "peg_hole_relative_pose": {
                            "held_pos_w": hp.tolist(), "held_quat_xyzw": hq.tolist(),
                            "fixed_pos_w": fp2.tolist(), "fixed_quat_xyzw": fq2.tolist(),
                            "a_h": a2.tolist(), "a_p": ap2.tolist(),
                            "radial_vec_um": (rv * 1e6).tolist(),
                            "radial_offset_um": post_off,
                            "peg_tip_axial_s_mm": float(np.dot(hp - fp2, a2) * 1000),
                            "bore_bottom_gap_mm": float((np.dot(hp - fp2, a2) - s_bottom) * 1000),
                            "axial_overlap_mm": float(max(0.0, min(np.dot(hp - fp2, a2) + peg_len, s_top)
                                                           - max(np.dot(hp - fp2, a2), s_bottom)) * 1000),
                            "peg_tilt_deg": post_tilt,
                        },
                        "contact_point_source": "PhysX RigidContactView.get_contact_data",
                    }
                    events.append(ev); all_events.append(ev)
                    if first is None:
                        first = k
                steps.append({
                    "step": k, "force_norm_n": fm["norm_n"], "force_vector_n": fm["vector_n"],
                    "pre_radial_offset_um": pre_off, "post_radial_offset_um": post_off,
                    "pre_peg_tilt_deg": pre_tilt, "post_peg_tilt_deg": post_tilt,
                    "post_peg_quat_change_deg": post_quat,
                    "hole_pose_drift_m": hole_drift,
                    "n_contact_rows": len(cr["rows"]),
                    "n_events": n_above,
                    "raw_contact_available": cr["available"],
                    "contact_class_counts": {c: sum(1 for e in events if e["step"] == k and e["contact_class"] == c)
                                             for c in ("wall", "bottom", "edge", "undefined")},
                })
            class_counts = {c: sum(1 for e in events if e["contact_class"] == c)
                            for c in ("wall", "bottom", "edge", "undefined")}
            wall_peak = max([e["force_magnitude_n"] for e in events if e["contact_class"] == "wall"] + [0.0])
            bottom_peak = max([e["force_magnitude_n"] for e in events if e["contact_class"] == "bottom"] + [0.0])
            edge_peak = max([e["force_magnitude_n"] for e in events if e["contact_class"] == "edge"] + [0.0])
            axial_peak = max([abs(e["force_axial_n"]) for e in events] + [0.0])
            radial_peak = max([e["force_radial_n"] for e in events] + [0.0])
            row = {
                "run_id": run_id, "level": level, "clearance_um": LEVELS[level] * 1e6,
                "bore_radius_mm": BORE_R[level] * 1000, "peg_radius_mm": PEG_R * 1000,
                "seed": seed, "requested_offset_um": off,
                "measured_pre_offset_um_max": max(pre_offsets + [0.0]),
                "measured_pre_offset_um_mean": float(np.mean(pre_offsets)) if pre_offsets else None,
                "measured_post_offset_um_max": max(post_offsets + [0.0]),
                "measured_post_offset_um_mean": float(np.mean(post_offsets)) if post_offsets else None,
                "zero_residual_um": pre_offsets[0] if pre_offsets else None,
                "peg_tip_axial_mm": float(s_tip * 1000),
                "bottom_gap_mm": float(target_bottom_gap * 1000),
                "wall_overlap_mm": float(target_overlap * 1000),
                "n_steps": len(steps),
                "first_contact_step": first,
                "max_contact_force_n": fmax,
                "mean_contact_force_n": fsum / max(len(steps), 1),
                "contact_impulse_ns": fsum * raw.physics_dt,
                "n_events": len(events),
                "contact_class_counts": class_counts,
                "wall_peak_n": wall_peak, "bottom_peak_n": bottom_peak, "edge_peak_n": edge_peak,
                "axial_force_peak_n": axial_peak, "radial_force_peak_n": radial_peak,
                "pre_peg_tilt_max_deg": max(pre_tilts + [0.0]),
                "post_peg_tilt_max_deg": max(post_tilts + [0.0]),
                "post_peg_quat_change_max_deg": max(post_quat_changes + [0.0]),
                "hole_pose_drift_max_m": max(hole_drifts + [0.0]),
                "setup_ok": bool(setup_ok),
                "episode_outcome": "contact" if fmax > 1e-6 else "no_contact",
                "execution_time_s": time.time() - t0,
                "hole_asset": hole_path, "peg_asset": peg_path,
                "hole_asset_sha256": hashlib.sha256(open(hole_path, "rb").read()).hexdigest(),
                "peg_asset_sha256": hashlib.sha256(open(peg_path, "rb").read()).hexdigest(),
                "hole_geom_sha256": hole_mesh["geometry_sha256"],
                "peg_geom_sha256": peg_mesh["geometry_sha256"],
                "steps": steps,
            }
            rows.append(row)
            print("MATRIX", level, "run", run_id, "seed", seed, "off", off,
                  "outcome", row["episode_outcome"], "fmax", round(fmax, 6),
                  "pre", round(row["measured_pre_offset_um_max"], 4),
                  "post", round(row["measured_post_offset_um_max"], 4),
                  "first", first, "events", len(events), "setup", setup_ok, flush=True)

    meta = {
        "stage": "T2.1.3", "level": level,
        "fixture": "frozen_hole_sdf8192_plus_convex_peg" if args.hole == "stock" else "convex_wedge_hole_plus_convex_peg",
        "hole_variant": args.hole, "peg_variant": args.peg,
        "peg_mass_kg": args.peg_mass,
        "frozen_assets_untouched": True,
        "fixed_pose": {"pos_w": fp.tolist(), "quat_xyzw": fq.tolist()},
        "geometry": {
            "a_h": a_h.tolist(), "radial_direction_e1": e1.tolist(),
            "bore_bottom_axial_m": s_bottom, "bore_top_axial_m": s_top,
            "peg_tip_axial_m": s_tip, "insertion_depth_m": depth,
            "bottom_gap_m": target_bottom_gap, "wall_overlap_m": target_overlap,
            "peg_length_m": peg_len, "hole_points": hole_mesh["n_points"],
            "hole_colliders": hole_mesh["n_colliders"],
            "peg_points": peg_mesh["n_points"],
            "hole_geom_sha256": hole_mesh["geometry_sha256"],
            "peg_geom_sha256": peg_mesh["geometry_sha256"],
        },
        "robot_park": park,
        "n_runs": len(rows), "offsets_um": OFFSETS, "seeds": SEEDS, "steps_per_run": args.steps,
        "runs": rows,
    }
    jp = os.path.join(OUT, "matrix_%s.json" % level)
    with open(jp, "w") as f:
        json.dump(meta, f, indent=1)
    ep = os.path.join(OUT, "events_%s.jsonl" % level)
    with open(ep, "w") as f:
        for e in all_events:
            f.write(json.dumps(e) + "\n")
    print("=== RESULT " + json.dumps({
        "level": level, "n_runs": len(rows),
        "outcomes": {(str(r["requested_offset_um"])): [r["episode_outcome"], r["max_contact_force_n"],
                                                          r["contact_class_counts"]] for r in rows},
        "elapsed_s": time.time() - t_start,
    }, indent=1), flush=True)
    env.close()

if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception as e:
        print("=== RESULT " + json.dumps({"fatal": repr(e), "tb": traceback.format_exc()[-3000:]}), flush=True)
        code = 2
    sys.stdout.flush()
    os._exit(code)
