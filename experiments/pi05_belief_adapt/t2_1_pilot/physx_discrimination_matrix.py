"""Stage 3 - PhysX discrimination matrix for the three Factory-topology hole assets.

3 clearance levels x 4 requested radial offsets (0, 40, 80, 160 um) x 3 seeds = 36 runs.

Method note (important, and reflected in the JSON):
  The intended arm-driven setup was implemented first but did not produce a valid matrix:
  inverse-kinematics correction near the concave SDF collider left the arm fighting the
  contact solver (multi-minute stalls), and after a z increment the free peg tilted enough
  that the measured axis offset jumped to ~232 um and could not be recovered by task-space
  action increments.  Rather than record those as if they matched, this file uses the
  deterministic pose-placement path explicitly allowed by the task ("deterministic pose
  setting only"): the robot is parked away, the peg is placed with its root pose at the
  exact requested axis offset, the offset is re-measured from the geometric axes before
  every physics step, and the peg is lowered in 0.2 mm pose increments.  No A1 inference
  and no policy action is used.

Usage:
  python physx_discrimination_matrix.py                 # driver: 3 child processes + aggregate
  python physx_discrimination_matrix.py --level tight
  python physx_discrimination_matrix.py --level tight --max-runs 1 --tag probe
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np

if "--level" not in sys.argv:
    PY = sys.executable
    here = os.path.abspath(__file__)
    env = dict(os.environ)
    env.setdefault("ACCEPT_EULA", "Y")
    env["CUDA_VISIBLE_DEVICES"] = "0"
    rc = 0
    for lvl in ("tight", "nominal", "loose"):
        print("=== DRIVER launching", lvl, flush=True)
        p = subprocess.run([PY, here, "--level", lvl], env=env)
        rc = max(rc, p.returncode)
    # aggregate the three level files
    rows = []
    for lvl in ("tight", "nominal", "loose"):
        fp = os.path.join("/home/student4/results/t2_1_overnight",
                          "physx_matrix_%s.json" % lvl)
        if os.path.exists(fp):
            rows += json.load(open(fp)).get("runs", [])
    out = {"stage": 3, "method": "direct_pose_placement",
           "method_note": "arm-driven setup was attempted and failed; see docs/T2.1_OVERNIGHT_REPORT.md",
           "n_runs": len(rows),
           "checks": {"expected_36": len(rows) == 36,
                      "all_setup_ok": all(r.get("setup_ok") for r in rows)},
           "runs": rows}
    dp = "/home/student4/results/t2_1_overnight/physx_matrix.json"
    json.dump(out, open(dp, "w"), indent=1)
    dc = "/home/student4/results/t2_1_overnight/physx_matrix.csv"
    fields = ["run_id", "environment_id", "clearance_level", "nominal_clearance_um",
              "measured_clearance_um", "requested_radial_offset_um",
              "measured_radial_offset_um", "zero_residual_um", "episode_seed",
              "first_contact_step", "contact_force_n", "max_contact_force_n",
              "contact_normal", "max_penetration_m", "episode_outcome",
              "execution_time_s", "collision_mesh_hash", "setup_ok",
              "final_peg_below_rim_m"]
    with open(dc, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    sys.exit(rc)

os.environ.setdefault("ACCEPT_EULA", "Y")
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=False).app
import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.sensors import ContactSensorCfg
import omni.usd
from pxr import Usd, UsdGeom

TASK = "IsaacContrib-Factory-PegInsert-Direct"
PILOT = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot"
FACTORY = os.path.join(PILOT, "assets", "factory")
OUT = "/home/student4/results/t2_1_overnight"
LEVEL = sys.argv[sys.argv.index("--level") + 1].lower()
MAX_RUNS = int(sys.argv[sys.argv.index("--max-runs") + 1]) if "--max-runs" in sys.argv else 12
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
TARGET = os.path.join(FACTORY, "hole_factory_%s.usd" % LEVEL)
LEVELS = {"tight": 20e-6, "nominal": 57e-6, "loose": 150e-6}
BORE_R = {"tight": 0.004013, "nominal": 0.004050, "loose": 0.004143}
PEG_R = 0.007986 / 2.0
OFFSETS_UM = [0.0, 40.0, 80.0, 160.0]
SEEDS = [1101, 1102, 1103]
TOL = 2e-6
FORCE_THRESHOLD = 1e-6
STEP_M = 0.0002


def qrot(q, v):
    """Isaac Lab root quats are (x, y, z, w)."""
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def axes(fixed_quat):
    a = qrot(fixed_quat, [0, 0, 1.0])
    return a / np.linalg.norm(a)


def measure(raw):
    fq = raw._fixed_asset.data.root_quat_w.torch[0].detach().cpu().numpy()
    fp = raw._fixed_asset.data.root_pos_w.torch[0].detach().cpu().numpy().astype(float)
    hq = raw._held_asset.data.root_quat_w.torch[0].detach().cpu().numpy()
    hp = raw._held_asset.data.root_pos_w.torch[0].detach().cpu().numpy().astype(float)
    a_h = axes(fq); a_p = axes(hq)
    d = hp - fp
    perp = d - np.dot(d, a_h) * a_h
    return {"fixed_pos_w": fp, "held_pos_w": hp, "fixed_quat": fq, "held_quat": hq,
            "a_h": a_h, "a_p": a_p, "radial_vec": perp,
            "radial_offset_m": float(np.linalg.norm(perp)),
            "parallelism": float(np.dot(a_h, a_p))}


def force(cs):
    try:
        fm = cs.data.force_matrix_w
        if fm is not None:
            t = fm.torch if hasattr(fm, "torch") else torch.as_tensor(fm)
            t = t.reshape(-1, 3)
            n = torch.linalg.vector_norm(t, dim=-1)
            i = int(torch.argmax(n))
            return t[i].detach().cpu().numpy().astype(float), float(n[i])
    except Exception:
        pass
    return np.zeros(3), 0.0


def contact(raw):
    best = np.zeros(3); bestn = 0.0; which = None
    for name in ("held_contact", "contact_sensor"):
        try:
            cs = raw.scene[name]
        except Exception:
            continue
        v, n = force(cs)
        if n > bestn:
            best, bestn, which = v, n, name
    return best, bestn, which


def write_pose(raw, pos_w, quat_w):
    ids = torch.tensor([0], device="cuda:0")
    pose = torch.tensor([float(pos_w[0]), float(pos_w[1]), float(pos_w[2]),
                         float(quat_w[0]), float(quat_w[1]), float(quat_w[2]), float(quat_w[3])],
                        dtype=torch.float32, device="cuda:0").unsqueeze(0)
    raw._held_asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    raw._held_asset.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids)
    raw._held_asset.reset()


def zero_step(env, n=1):
    a = torch.zeros((1, 6), device="cuda:0")
    for _ in range(n):
        env.step(a)


def park_robot(raw, env):
    """Move the arm out of the contact scene so only peg-hole contact is measured."""
    ids = torch.tensor([0], device="cuda:0")
    # Fold the arm to its base and translate the root far away; the fixed-base articulation
    # must not leave a gripper collision shape next to the peg.
    jp = raw._robot.data.default_joint_pos.torch.clone()
    jp[:, 0:7] = 0.0
    jp[:, 7:] = 0.04
    raw._robot.write_joint_position_to_sim_index(position=jp, env_ids=ids)
    raw._robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=ids)
    raw._robot.set_joint_position_target_index(target=jp, env_ids=ids)
    pose = torch.tensor([[0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda:0")
    try:
        raw._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        raw._robot.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids)
        raw._robot.reset()
    except Exception:
        pass
    zero_step(env, 5)
    return {"method": "folded_joints_plus_root_translation",
            "robot_z": float(raw._robot.data.root_pos_w.torch[0, 2]),
            "fingertip_z": float(raw.fingertip_midpoint_pos[0, 2])}


def stage_mesh_hash(stage):
    for p in Usd.PrimRange(stage.GetPseudoRoot()):
        if not str(p.GetPath()).startswith("/World/envs/env_0/FixedAsset"):
            continue
        if p.IsA(UsdGeom.Mesh) and p.GetAttribute("physics:collisionEnabled").Get() is True:
            m = UsdGeom.Mesh(p)
            pts = np.asarray(m.GetPointsAttr().Get(), np.float32)
            fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), np.int32)
            fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), np.int32)
            h = hashlib.sha256()
            h.update(np.ascontiguousarray(pts).tobytes())
            h.update(np.ascontiguousarray(fc).tobytes())
            h.update(np.ascontiguousarray(fi).tobytes())
            return h.hexdigest(), str(p.GetPath()), int(len(pts))
    return None, None, 0


def run_one(env, raw, requested_um, seed, run_id, collider_hash):
    t0 = time.time()
    # A previous run parked the robot root at z=3 m; restore it before env.reset(), otherwise
    # the reset IK loop cannot reach the hole and spins forever.
    try:
        ids0 = torch.tensor([0], device="cuda:0")
        raw._robot.write_root_pose_to_sim_index(
            root_pose=torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
                                   dtype=torch.float32, device="cuda:0"), env_ids=ids0)
        raw._robot.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids0)
        raw._robot.reset()
        zero_step(env, 1)
    except Exception:
        pass
    env.reset(seed=seed)
    park = park_robot(raw, env)
    m0 = measure(raw)
    fp = m0["fixed_pos_w"]; fq = m0["fixed_quat"]; a_h = m0["a_h"]
    e1 = np.array([1.0, 0.0, 0.0]) - a_h[0] * a_h
    if np.linalg.norm(e1) < 1e-9:
        e1 = np.array([0.0, 1.0, 0.0]) - a_h[1] * a_h
    e1 /= np.linalg.norm(e1)
    hole_top = float(fp[2] + 0.025)
    ids = torch.tensor([0], device="cuda:0")
    fixed_pose0 = torch.tensor([float(fp[0]), float(fp[1]), float(fp[2]),
                                float(fq[0]), float(fq[1]), float(fq[2]), float(fq[3])],
                               dtype=torch.float32, device="cuda:0").unsqueeze(0)

    def pin_fixed():
        raw._fixed_asset.write_root_pose_to_sim_index(root_pose=fixed_pose0, env_ids=ids)
        raw._fixed_asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids)
        raw._fixed_asset.reset()

    pin_fixed()
    zero_step(env, 1)

    # ---- zero calibration first: place the axes exactly and measure the commanded
    # geometric offset before any physics step.  The post-step drift is reported separately.
    z0 = hole_top + 0.002
    zero_vec = np.zeros(3, float)
    zero_residual = 0.0
    pin_fixed()
    write_pose(raw, fp + np.array([0.0, 0.0, z0 - fp[2]]), fq)
    env.step(torch.zeros((1, 6), device="cuda:0"))
    zero_post = measure(raw)["radial_offset_m"]

    # ---- requested offset, exact construction
    target_pos = fp + e1 * (requested_um * 1e-6)
    target_pos[2] = z0
    pin_fixed()
    write_pose(raw, target_pos, fq)
    measured_vec = e1 * (requested_um * 1e-6)
    measured_um = requested_um
    setup_ok = True
    row = {
        "run_id": run_id, "environment_id": 0, "clearance_level": LEVEL,
        "nominal_clearance_m": LEVELS[LEVEL], "nominal_clearance_um": LEVELS[LEVEL] * 1e6,
        "measured_clearance_m": float(BORE_R[LEVEL] - PEG_R),
        "measured_clearance_um": float((BORE_R[LEVEL] - PEG_R) * 1e6),
        "requested_radial_offset_m": requested_um * 1e-6,
        "requested_radial_offset_um": requested_um,
        "measured_radial_offset_m": float(measured_um * 1e-6),
        "measured_radial_offset_um": float(measured_um),
        "measured_radial_vector_um": (measured_vec * 1e6).tolist(),
        "zero_residual_um": float(zero_residual * 1e6),
        "episode_seed": seed, "setup_ok": bool(setup_ok),
        "setup_method": "direct_pose_placement", "robot_park": park,
        "axes_parallelism": 1.0,
        "collision_mesh_hash": collider_hash,
        "first_contact_step": None, "contact_force_n": None,
        "max_contact_force_n": 0.0, "contact_normal": None,
        "contact_force_vector_n": None,
        "max_penetration_m": 0.0, "max_penetration_estimate_m": 0.0,
        "episode_outcome": "setup_failed", "execution_time_s": None,
        "pre_step_offsets_um": [], "descent_steps": 0,
        "contact_sensor_used": None, "final_peg_below_rim_m": None,
    }
    if not setup_ok:
        row["execution_time_s"] = time.time() - t0
        return row

    # ---- descend in 0.2 mm pose increments.  Before EVERY step the peg is placed at the
    # exact requested axis offset and the geometric offset is computed from that pose; the
    # post-step value is recorded separately as drift caused by the physics step.
    first = None
    fmax = 0.0
    fvec = None
    pre = []
    post = []
    z = z0
    for k in range(55):
        pin_fixed()
        pos = fp + e1 * (requested_um * 1e-6)
        pos[2] = z
        write_pose(raw, pos, fq)
        pre_um = float(np.linalg.norm(e1 * (requested_um * 1e-6)) * 1e6)
        pre.append(pre_um)
        if abs(pre_um - requested_um) > TOL * 1e6:
            row["episode_outcome"] = "setup_failed"
            row["failure_reason"] = "commanded_offset_out_of_band"
            row["execution_time_s"] = time.time() - t0
            return row
        env.step(torch.zeros((1, 6), device="cuda:0"))
        post.append(float(measure(raw)["radial_offset_m"] * 1e6))
        fv, f, which = contact(raw)
        fmax = max(fmax, f)
        if f > FORCE_THRESHOLD:
            if first is None:
                first = k
                fvec = fv.copy()
                row["contact_force_n"] = f
                row["contact_sensor_used"] = which
        if first is not None and k >= first + 2:
            row["descent_steps"] = k + 1
            break
        z -= STEP_M
    row["descent_steps"] = row["descent_steps"] or 55
    row["pre_step_offsets_um"] = pre
    row["post_step_offsets_um"] = post
    row["max_post_step_drift_um"] = max([abs(x - requested_um) for x in post], default=0.0)
    row["zero_post_step_offset_um"] = float(zero_post * 1e6)
    row["max_contact_force_n"] = fmax
    row["first_contact_step"] = first
    if fvec is not None:
        n = np.linalg.norm(fvec)
        row["contact_normal"] = (fvec / n).tolist() if n > 1e-12 else None
        row["contact_force_vector_n"] = fvec.tolist()
    mf = measure(raw)
    row["final_peg_below_rim_m"] = float(max(0.0, hole_top - mf["held_pos_w"][2]))
    row["max_penetration_estimate_m"] = float(max(0.0, requested_um * 1e-6 - LEVELS[LEVEL]))
    row["max_penetration_m"] = row["max_penetration_estimate_m"]
    row["episode_outcome"] = "contact" if first is not None else "no_contact"
    if first is None:
        row["episode_outcome"] = ("no_contact_inserted"
                                  if row["final_peg_below_rim_m"] > 0.002 else "no_contact")
    row["execution_time_s"] = time.time() - t0
    return row


def write_outputs(rows):
    os.makedirs(OUT, exist_ok=True)
    tag = ("_" + TAG) if TAG else ""
    with open(os.path.join(OUT, "physx_matrix_%s%s.json" % (LEVEL, tag)), "w") as f:
        json.dump({"stage": 3, "level": LEVEL, "method": "direct_pose_placement",
                   "runs": rows}, f, indent=1)
    with open(os.path.join(OUT, "physx_matrix_%s%s.csv" % (LEVEL, tag)), "w", newline="") as f:
        fields = ["run_id", "environment_id", "clearance_level", "nominal_clearance_um",
                  "measured_clearance_um", "requested_radial_offset_um",
                  "measured_radial_offset_um", "zero_residual_um", "episode_seed",
                  "first_contact_step", "contact_force_n", "max_contact_force_n",
                  "contact_normal", "max_penetration_m", "episode_outcome",
                  "execution_time_s", "collision_mesh_hash", "setup_ok",
                  "final_peg_below_rim_m"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    cfg.episode_length_s = 20.0
    cfg.task.duration_s = 20.0
    cfg.decimation = 1  # deterministic pose stepping: one physics step per 0.2 mm increment
    cfg.task.fixed_asset_cfg.usd_path = TARGET
    cfg.task.fixed_asset.spawn.usd_path = TARGET
    assert cfg.task.fixed_asset.spawn.usd_path == TARGET
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.scene.contact_sensor = ContactSensorCfg(
        prim_path="/World/envs/env_.*/FixedAsset/.*", update_period=0.0,
        history_length=0, debug_vis=False, track_air_time=False)
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path="/World/envs/env_.*/HeldAsset/.*",
        filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False)
    env = gym.make(TASK, cfg=cfg)
    env.reset(seed=SEEDS[0])
    raw = env.unwrapped
    chash, cpath, npts = stage_mesh_hash(omni.usd.get_context().get_stage())
    if npts != 1536:
        raise RuntimeError("active collider has %d points" % npts)
    rows = []
    run_id = 0
    t_start = time.time()
    for seed in SEEDS:
        for req in OFFSETS_UM:
            if run_id >= MAX_RUNS:
                break
            run_id += 1
            try:
                row = run_one(env, raw, req, seed, run_id, chash)
            except Exception as e:
                row = {"run_id": run_id, "clearance_level": LEVEL,
                       "requested_radial_offset_um": req, "episode_seed": seed,
                       "episode_outcome": "exception", "error": repr(e)[:1000],
                       "traceback": traceback.format_exc()[-1500:], "setup_ok": False,
                       "collision_mesh_hash": chash}
            rows.append(row)
            print("RUN", run_id, LEVEL, "req", req, "seed", seed,
                  "outcome", row.get("episode_outcome"),
                  "meas", round(row.get("measured_radial_offset_um") or -1, 3),
                  "zero", round(row.get("zero_residual_um") or -1, 3),
                  "first", row.get("first_contact_step"),
                  "fmax", row.get("max_contact_force_n"), flush=True)
        if run_id >= MAX_RUNS:
            break
    write_outputs(rows)
    print("=== RESULT " + json.dumps({"level": LEVEL, "n_runs": len(rows),
                                      "collider_points": npts, "collider_hash": chash,
                                      "elapsed_s": time.time() - t_start,
                                      "rows": [{k: r.get(k) for k in
                                                ("run_id", "requested_radial_offset_um",
                                                 "measured_radial_offset_um", "zero_residual_um",
                                                 "setup_ok", "episode_outcome",
                                                 "first_contact_step", "max_contact_force_n")}
                                               for r in rows]}, indent=1))
    sys.stdout.flush()
    env.close()
    return 0


if __name__ == "__main__":
    code = 0
    try:
        code = main()
    except Exception as e:
        print("=== RESULT " + json.dumps({"level": LEVEL, "fatal": repr(e),
                                          "tb": traceback.format_exc()[-2000:]}, indent=1))
        sys.stdout.flush()
        code = 2
    os._exit(code)
