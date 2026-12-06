"""T2.1.4 feasibility test - slider-constrained peg in the real Isaac stage.

One process, GPU 0. Verifies:
  * the derived USD spawns as a 2-link articulation with the world-fixed anchor and the prismatic
    slider joint,
  * the implicit position servo moves the peg along the radial axis and holds the axial depth,
  * the peg-side contact sensor reports a real steady force against the frozen hole wall,
  * the actual radial offset comes from the geometric axes (a_h from fixed_quat, peg pose from the
    live body state), not from held_pos - fixed_pos.
"""
import json, os, sys, traceback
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

TASK = "IsaacContrib-Factory-PegInsert-Direct"
T214 = "/home/student4/experiments/pi05_belief_adapt/t2_1_4_quasistatic"
HOLE = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets/factory/hole_factory_tight.usd"
PEG = os.path.join(T214, "assets", "factory_peg_8mm_slider.usd")
OUT = "/home/student4/results/t2_1_4"
FP = np.array([0.568482697, -0.018136233, 0.079850815], float)
FQ = np.array([0.0, 0.0, 0.112951204, -0.993600607], float)
STIFF, DAMP = 80000.0, float(os.environ.get("T214_DAMP", "200"))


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
        return x.torch.detach().cpu().numpy()
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def find_mesh(root_path, pose=None):
    """Enabled collision-mesh points in the body frame (optionally mapped into world)."""
    stage = omni.usd.get_context().get_stage()
    pts = []
    for p in Usd.PrimRange(stage.GetPseudoRoot()):
        if not str(p.GetPath()).startswith(root_path):
            continue
        if p.IsA(UsdGeom.Mesh) and p.GetAttribute("physics:collisionEnabled").Get() is True:
            m = UsdGeom.Mesh(p)
            xf = UsdGeom.Xformable(p)
            R = np.array(xf.GetLocalTransformation()) if xf else np.eye(4)
            pts.append(np.asarray(m.GetPointsAttr().Get(), float) @ R[:3, :3].T + R[:3, 3])
    if not pts:
        raise RuntimeError("no collider under " + root_path)
    cloud = np.concatenate(pts, 0)
    if pose is not None:
        pos, quat = pose
        cloud = np.array([pos + qrot(quat, x) for x in cloud])
    return cloud


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
    cfg.episode_length_s = 300.0
    cfg.decimation = 1
    cfg.task.fixed_asset_cfg.usd_path = HOLE
    cfg.task.fixed_asset.spawn.usd_path = HOLE
    assert cfg.task.fixed_asset.spawn.usd_path == HOLE
    cfg.task.held_asset_cfg.usd_path = PEG
    cfg.task.held_asset.spawn.usd_path = PEG
    assert cfg.task.held_asset.spawn.usd_path == PEG
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.task.fixed_asset.spawn.collision_props.contact_offset = 0.005
    cfg.task.held_asset.spawn.collision_props.contact_offset = 0.005
    # A world fixed joint at the slider anchor: the base link is a constraint, not a teleport.
    cfg.task.held_asset.spawn.fix_root_link = True
    cfg.task.held_asset.actuators = {
        "slider": ImplicitActuatorCfg(joint_names_expr=["slider"], stiffness=STIFF,
                                      damping=DAMP, effort_limit_sim=1e6,
                                      velocity_limit_sim=10.0, friction=0.0, armature=0.0)}
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path="/World/envs/env_.*/HeldAsset/forge_round_peg_8mm",
        filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
        track_contact_points=True, max_contact_data_count_per_prim=1024, force_threshold=1e-9)
    env = gym.make(TASK, cfg=cfg)
    env.reset(seed=1101)
    raw = env.unwrapped
    rep = {"stage": "T2.1.4", "mode": "feasibility", "ok": False}
    held = raw._held_asset
    rep["held_body_names"] = list(held.data.body_names)
    rep["held_joint_names"] = list(held.data.joint_names)
    rep["held_num_bodies"] = len(held.data.body_names)
    rep["held_num_joints"] = len(held.data.joint_names)
    rep["fixed_body_names"] = list(raw._fixed_asset.data.body_names)
    rep["fixed_joint_names"] = list(raw._fixed_asset.data.joint_names)
    cs = raw.scene["held_contact"]
    rep["sensor_body_names"] = list(cs.body_names)
    rep["spawn_paths"] = {"fixed_cfg": cfg.task.fixed_asset_cfg.usd_path,
                          "fixed_spawn": cfg.task.fixed_asset.spawn.usd_path,
                          "held_cfg": cfg.task.held_asset_cfg.usd_path,
                          "held_spawn": cfg.task.held_asset.spawn.usd_path}
    # live articulation root / world joint
    stage = omni.usd.get_context().get_stage()
    rep["live_prims"] = []
    for p in Usd.PrimRange(stage.GetPseudoRoot()):
        s = str(p.GetPath())
        if s.startswith("/World/envs/env_0/HeldAsset"):
            rep["live_prims"].append({"path": s, "type": str(p.GetTypeName()),
                                      "api": sorted(p.GetAppliedSchemas())})

    def body_pose(name):
        i = held.data.body_names.index(name)
        p = as_np(held.data.body_pos_w)[0, i].astype(float)
        q = as_np(held.data.body_quat_w)[0, i].astype(float)
        return p, q

    def root_pose():
        return (as_np(held.data.root_pos_w)[0].astype(float),
                as_np(held.data.root_quat_w)[0].astype(float))

    def pin_hole():
        ids = torch.tensor([0], device="cuda:0")
        pose = torch.tensor([*FP, *FQ], dtype=torch.float32, device="cuda:0").unsqueeze(0)
        raw._fixed_asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        raw._fixed_asset.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device="cuda:0"), env_ids=ids)
        raw._fixed_asset.reset()

    # Pin the hole at the shared world pose FIRST, then measure the live bore geometry in that
    # frame (measuring before the pin mixes the reset pose with the shared pose).
    pin_hole()
    for _ in range(2):
        env.step(torch.zeros((1, 6), device="cuda:0")); pin_hole()
    hole_pts = find_mesh("/World/envs/env_0/FixedAsset", pose=(FP, FQ))
    a_h = qrot(FQ, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h)
    e1 = np.array([1.0, 0, 0]) - a_h[0] * a_h; e1 /= np.linalg.norm(e1)
    s = (hole_pts - FP) @ a_h
    s_bottom, s_top = float(s.min()), float(s.max())
    s_tip = s_top - 0.014
    inner = np.hypot(hole_pts[:, 0] - FP[0], hole_pts[:, 1] - FP[1])
    inner = inner[inner > 1e-6]
    rep["hole_geometry"] = {"s_bottom_mm": s_bottom * 1000, "s_top_mm": s_top * 1000,
                            "s_tip_mm": s_tip * 1000,
                            "bottom_gap_mm": (s_tip - s_bottom) * 1000,
                            "a_h": a_h.tolist(), "e1": e1.tolist(),
                            "n_hole_points": int(len(hole_pts)),
                            "r_vertex_median_inner_mm": float(np.median(inner) * 1000),
                            "r_vertex_min_inner_mm": float(inner.min() * 1000),
                            "bore_points_in_mm": int(((s > s_bottom + 1e-4) & (s < s_top - 1e-4)).sum())}

    def place_base(offset_m=0.0):
        ids = torch.tensor([0], device="cuda:0")
        p = FP + a_h * s_tip + e1 * offset_m
        pose = torch.tensor([*p, *FQ], dtype=torch.float32, device="cuda:0").unsqueeze(0)
        held.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        held.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device="cuda:0"),
                                              env_ids=ids)
        held.write_joint_position_to_sim_index(
            position=torch.zeros((1, len(held.data.joint_names)), device="cuda:0"), env_ids=ids)
        held.write_joint_velocity_to_sim_index(
            velocity=torch.zeros((1, len(held.data.joint_names)), device="cuda:0"), env_ids=ids)
        held.set_joint_position_target_index(
            target=torch.zeros((1, len(held.data.joint_names)), device="cuda:0"), env_ids=ids)
        held.reset()

    def cmd(m):
        held.set_joint_position_target_index(
            target=torch.tensor([[float(m)]], dtype=torch.float32, device="cuda:0"),
            env_ids=torch.tensor([0], device="cuda:0"))

    def state():
        jp = as_np(held.data.joint_pos)[0].astype(float).tolist()
        jv = as_np(held.data.joint_vel)[0].astype(float).tolist()
        pp, pq = body_pose("forge_round_peg_8mm")
        a_p = qrot(pq, [0, 0, 1.0]); a_p /= np.linalg.norm(a_p)
        d = pp - FP
        rad = d - float(np.dot(d, a_h)) * a_h
        tip_s = float(np.dot(d, a_h))
        tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_p, a_h))), -1, 1))))
        fm = as_np(cs.data.force_matrix_w) if cs.data.force_matrix_w is not None else None
        fvec = [0.0, 0.0, 0.0]; fn = 0.0
        if fm is not None:
            fm = np.asarray(fm, float).reshape(-1, 3)
            norms = np.linalg.norm(fm, axis=1)
            i = int(np.argmax(norms)); fvec = fm[i].tolist(); fn = float(norms[i])
        vl = as_np(held.data.body_lin_vel_w)[0, held.data.body_names.index("forge_round_peg_8mm")].astype(float)
        return {"joint_pos_um": [x * 1e6 for x in jp], "joint_vel_um_s": [x * 1e6 for x in jv],
                "body_lin_vel_um_s": (vl * 1e6).tolist(),
                "body_speed_um_s": float(np.linalg.norm(vl) * 1e6),
                "peg_pos_w": pp.tolist(), "peg_tip_s_mm": tip_s * 1000,
                "radial_vec_um": (rad * 1e6).tolist(),
                "actual_offset_um": float(np.linalg.norm(rad) * 1e6),
                "tilt_deg": tilt, "force_n": fn, "force_vec_n": fvec,
                "root_pos_w": root_pose()[0].tolist(),
                "hole_drift_m": float(np.linalg.norm(
                    as_np(raw._fixed_asset.data.root_pos_w)[0].astype(float) - FP))}

    park_ids = torch.tensor([0], device="cuda:0")
    jp = raw._robot.data.default_joint_pos.torch.clone()
    jp[:, 0:7] = 0.0; jp[:, 7:] = 0.04
    raw._robot.write_joint_position_to_sim_index(position=jp, env_ids=park_ids)
    raw._robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=park_ids)
    raw._robot.set_joint_position_target_index(target=jp, env_ids=park_ids)
    pose = torch.tensor([[0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda:0")
    raw._robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=park_ids)
    raw._robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros((1, 6), device="cuda:0"),
                                                env_ids=park_ids)
    raw._robot.reset()
    for _ in range(5):
        pin_hole(); env.step(torch.zeros((1, 6), device="cuda:0"))
    pin_hole(); place_base()
    for k in range(20):
        pin_hole(); env.step(torch.zeros((1, 6), device="cuda:0")); pin_hole()
    rep["zero_state"] = state()
    rep["zero_hold"] = []
    for k in range(10):
        pin_hole(); env.step(torch.zeros((1, 6), device="cuda:0")); pin_hole()
        rep["zero_hold"].append(state()["force_n"])

    trace = []
    for target_um in (20.0, 25.0, 40.0, 200.0):
        cmd(target_um * 1e-6)
        settle = []
        for k in range(60):
            pin_hole(); env.step(torch.zeros((1, 6), device="cuda:0")); pin_hole()
            if k >= 40:
                settle.append(state())
        st = state()
        st["target_um"] = target_um
        st["servo_force_n"] = STIFF * (target_um * 1e-6 - st["joint_pos_um"][0] * 1e-6)
        st["settle_q_um"] = [s["joint_pos_um"][0] for s in settle]
        st["settle_force_n"] = [s["force_n"] for s in settle]
        st["settle_vel_um_s"] = [abs(s["joint_vel_um_s"][0]) for s in settle]
        st["force_mean_last5_n"] = float(np.mean(st["settle_force_n"][-5:]))
        st["force_std_last5_n"] = float(np.std(st["settle_force_n"][-5:]))
        trace.append(st)
        print("FEAS target", target_um, "actual", round(st["actual_offset_um"], 3),
              "q", round(st["joint_pos_um"][0], 3), "force", round(st["force_n"], 6),
              "mean5", round(st["force_mean_last5_n"], 6),
              "servo", round(st["servo_force_n"], 4), "tip_s", round(st["peg_tip_s_mm"], 4),
              "body_speed", round(st["body_speed_um_s"], 3),
              "tilt", round(st["tilt_deg"], 4), "hole_drift", st["hole_drift_m"], flush=True)
    rep["trace"] = trace
    rep["axial_s_range_mm"] = [min(t["peg_tip_s_mm"] for t in trace),
                               max(t["peg_tip_s_mm"] for t in trace)]
    rep["tilt_max_deg"] = max(t["tilt_deg"] for t in trace)
    rep["hole_drift_max_m"] = max(t["hole_drift_m"] for t in trace)
    rep["ok"] = (rep["held_num_joints"] == 1 and rep["held_joint_names"] == ["slider"]
                 and rep["zero_state"]["force_n"] < 1e-6
                 and any(t["force_n"] > 1.0 and t["target_um"] >= 80 for t in trace)
                 and rep["tilt_max_deg"] < 1e-3
                 and (rep["axial_s_range_mm"][1] - rep["axial_s_range_mm"][0]) < 0.01)
    with open(os.path.join(OUT, "feasibility.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print("=== FEASIBILITY " + json.dumps({k: rep[k] for k in
          ("ok", "held_body_names", "held_joint_names", "held_num_bodies", "held_num_joints",
           "sensor_body_names", "zero_state", "axial_s_range_mm", "tilt_max_deg",
           "hole_drift_max_m")}, indent=1), flush=True)
    sys.stdout.flush()
    env.close()


if __name__ == "__main__":
    code = 0
    try:
        main()
    except Exception as e:
        print("=== FEASIBILITY " + json.dumps({"ok": False, "fatal": repr(e),
                                              "tb": traceback.format_exc()[-3000:]}), flush=True)
        code = 2
    sys.stdout.flush()
    os._exit(code)
