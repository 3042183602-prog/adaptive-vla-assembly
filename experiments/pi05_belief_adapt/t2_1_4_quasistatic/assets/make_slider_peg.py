"""T2.1.4 - derive a slider-constrained peg asset (constraint-joint actuator).

T2.1.3 showed that a free dynamic peg is teleported into position every physics step and then
drifts inward during the step, so the contact is a transient mouth/rim touch and the 40-80 um
signal is near the noise floor.  This task needs a *controlled* radial actuator.

The derived asset keeps the proven convex-hull peg body (1154 points, exactly the T2.1.3
derived peg) and adds, inside a NEW derived USD only:

  /Root/slider_base     a link fixed to the world by a world fixed joint (fix_root_link=True
                        is set on the spawn config); it is the fixed anchor of the slider
  /Root/slider          a PhysicsPrismaticJoint base -> peg along the hole radial direction
                        (world +X projected perpendicular to the hole axis)
  linear drive          stiffness / damping / targetPosition; commanded through the Isaac Lab
                        implicit actuator = a position servo on a real PhysX constraint joint

At joint position 0 the peg body frame coincides with the anchor, which is placed on the hole
axis, so the commanded joint position IS the requested radial offset.  The prismatic joint
locks the other five DOFs, so the axial depth and the peg/hole axis parallelism are held by
the constraint for the whole sweep - not by re-teleporting the body.

The frozen hole assets and the original factory peg USD are not touched.  The source of this
derivative is the T2.1.3 derived convex peg (same 1154 points).
"""
import hashlib, json, os, shutil
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf

PILOT = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot"
FACTORY = os.path.join(PILOT, "assets", "factory")
DERIVED_EXACT = os.path.join(PILOT, "assets", "derived_exact")
SRC_PEG = os.path.join(DERIVED_EXACT, "factory_peg_8mm_convex.usd")
OUTDIR = "/home/student4/experiments/pi05_belief_adapt/t2_1_4_quasistatic/assets"
DST = os.path.join(OUTDIR, "factory_peg_8mm_slider.usd")

# The shared world hole pose of T2.1.3 (xyzw) - the same pose is used in this experiment.
HOLE_POS_W = [0.568482697, -0.018136233, 0.079850815]
HOLE_QUAT_XYZW = [0.0, 0.0, 0.112951204, -0.993600607]

STIFFNESS = 80000.0   # N/m  - servo stiffness (force = k * (target - actual))
DAMPING = 200.0       # N*s/m - overdamped, settles in a handful of steps
MAX_FORCE = 1.0e6     # N
LOWER_LIMIT = -1.0e-4
UPPER_LIMIT = 5.0e-4


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mesh_hash(prim):
    m = UsdGeom.Mesh(prim)
    pts = np.asarray(m.GetPointsAttr().Get(), np.float32)
    fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), np.int32)
    fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), np.int32)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(pts).tobytes())
    h.update(np.ascontiguousarray(fc).tobytes())
    h.update(np.ascontiguousarray(fi).tobytes())
    return h.hexdigest(), int(len(pts)), int(len(fc))


def qrot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_from_matrix(R):
    """3x3 rotation -> Gf.Quatf (w, x, y, z), numpy-free implementation."""
    m = np.asarray(R, float)
    tr = float(np.trace(m))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], float)
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3])))


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    src_sha = sha(SRC_PEG)
    frozen_peg = ("/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/"
                  "Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_peg_8mm.usd")
    frozen_sha = sha(frozen_peg)
    shutil.copyfile(SRC_PEG, DST)
    st = Usd.Stage.Open(DST)

    root = st.GetPrimAtPath("/Root")
    peg = st.GetPrimAtPath("/Root/forge_round_peg_8mm")
    mesh = st.GetPrimAtPath("/Root/forge_round_peg_8mm/mesh")
    if not peg or not mesh:
        raise RuntimeError("unexpected source peg hierarchy")
    geom_before = mesh_hash(mesh)

    # ---- hole frame and the radial direction the joint must follow
    a_h = qrot(HOLE_QUAT_XYZW, [0.0, 0.0, 1.0]); a_h /= np.linalg.norm(a_h)
    e1_w = np.array([1.0, 0.0, 0.0]) - a_h[0] * a_h
    e1_w /= np.linalg.norm(e1_w)
    # base frame = hole frame  =>  joint axis expressed in the base body frame
    q = np.asarray(HOLE_QUAT_XYZW, float)
    R = np.array([[1 - 2 * (q[1] ** 2 + q[2] ** 2), 2 * (q[0] * q[1] - q[2] * q[3]), 2 * (q[0] * q[2] + q[1] * q[3])],
                  [2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[0] ** 2 + q[2] ** 2), 2 * (q[1] * q[2] - q[0] * q[3])],
                  [2 * (q[0] * q[2] - q[1] * q[3]), 2 * (q[1] * q[2] + q[0] * q[3]), 1 - 2 * (q[0] ** 2 + q[1] ** 2)]])
    e1_b = R.T @ e1_w
    e1_b /= np.linalg.norm(e1_b)
    # joint frame: X axis == e1_b, right handed
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(helper, e1_b))) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    e2_b = np.cross(helper, e1_b); e2_b /= np.linalg.norm(e2_b)
    e3_b = np.cross(e1_b, e2_b)
    Rj = np.column_stack([e1_b, e2_b, e3_b])
    if np.linalg.det(Rj) < 0:
        Rj[:, 2] *= -1.0
    qj = quat_from_matrix(Rj)

    # ---- articulation: move the root schema from the peg link to a new fixed anchor link
    if UsdPhysics.ArticulationRootAPI(peg):
        peg.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    base = UsdGeom.Xform.Define(st, "/Root/slider_base").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(base)
    UsdPhysics.MassAPI.Apply(base).CreateMassAttr().Set(0.019)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    # the peg keeps its own mass properties (density) as in T2.1.3

    joint = UsdPhysics.PrismaticJoint.Define(st, "/Root/slider")
    joint.CreateBody0Rel().SetTargets(["/Root/slider_base"])
    joint.CreateBody1Rel().SetTargets(["/Root/forge_round_peg_8mm"])
    joint.CreateAxisAttr().Set("X")
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot0Attr().Set(qj)
    joint.CreateLocalRot1Attr().Set(qj)
    joint.CreateLowerLimitAttr().Set(LOWER_LIMIT)
    joint.CreateUpperLimitAttr().Set(UPPER_LIMIT)

    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateStiffnessAttr().Set(STIFFNESS)
    drive.CreateDampingAttr().Set(DAMPING)
    drive.CreateMaxForceAttr().Set(MAX_FORCE)
    drive.CreateTargetPositionAttr().Set(0.0)
    drive.CreateTargetVelocityAttr().Set(0.0)

    st.GetRootLayer().Save()
    st = None

    # ---- verify the derived file
    chk = Usd.Stage.Open(DST)
    peg2 = chk.GetPrimAtPath("/Root/forge_round_peg_8mm")
    mesh2 = chk.GetPrimAtPath("/Root/forge_round_peg_8mm/mesh")
    base2 = chk.GetPrimAtPath("/Root/slider_base")
    joint2 = chk.GetPrimAtPath("/Root/slider")
    geom_after = mesh_hash(mesh2)
    def rel_targets(prim, name):
        r = prim.GetRelationship(name)
        return [str(t) for t in r.GetTargets()] if r else []
    checks = {
        "source_derived_peg_unchanged": sha(SRC_PEG) == src_sha,
        "frozen_factory_peg_unchanged": sha(frozen_peg) == frozen_sha,
        "mesh_points_faces_unchanged": geom_after[:1] == geom_before[:1],
        "n_points": geom_after[1],
        "n_faces": geom_after[2],
        "peg_has_no_articulation_root": not bool(UsdPhysics.ArticulationRootAPI(peg2)),
        "base_is_articulation_root": bool(UsdPhysics.ArticulationRootAPI(base2)),
        "base_is_rigid_body": bool(UsdPhysics.RigidBodyAPI(base2)),
        "joint_is_prismatic": joint2.GetTypeName() == "PhysicsPrismaticJoint",
        "joint_axis": joint2.GetAttribute("physics:axis").Get(),
        "joint_body0": rel_targets(joint2, "physics:body0"),
        "joint_body1": rel_targets(joint2, "physics:body1"),
        "drive_stiffness": joint2.GetAttribute("drive:linear:physics:stiffness").Get(),
        "drive_damping": joint2.GetAttribute("drive:linear:physics:damping").Get(),
        "drive_max_force": joint2.GetAttribute("drive:linear:physics:maxForce").Get(),
        "joint_lower_limit": joint2.GetAttribute("physics:lowerLimit").Get(),
        "joint_upper_limit": joint2.GetAttribute("physics:upperLimit").Get(),
    }
    ok = (checks["mesh_points_faces_unchanged"] and checks["peg_has_no_articulation_root"]
          and checks["base_is_articulation_root"] and checks["joint_is_prismatic"]
          and checks["joint_body0"] == ["/Root/slider_base"]
          and checks["joint_body1"] == ["/Root/forge_round_peg_8mm"])
    rep = {
        "kind": "t2_1_4_slider_peg_derivative",
        "source_derived_peg": SRC_PEG, "source_derived_peg_sha256": src_sha,
        "frozen_factory_peg": frozen_peg, "frozen_factory_peg_sha256": frozen_sha,
        "derived": DST, "derived_sha256": sha(DST),
        "geometry": {"n_points": geom_after[1], "n_faces": geom_after[2],
                     "points_faces_sha256": geom_after[0]},
        "hole_frame": {"pos_w": HOLE_POS_W, "quat_xyzw": HOLE_QUAT_XYZW,
                       "a_h": a_h.tolist(), "radial_e1_world": e1_w.tolist(),
                       "radial_e1_base_frame": e1_b.tolist(),
                       "joint_frame_quat_wxyz": [float(qj.GetReal()),
                                                 float(qj.GetImaginary()[0]),
                                                 float(qj.GetImaginary()[1]),
                                                 float(qj.GetImaginary()[2])]},
        "servo": {"type": "prismatic constraint joint + implicit position drive",
                  "stiffness_n_per_m": STIFFNESS, "damping_ns_per_m": DAMPING,
                  "max_force_n": MAX_FORCE,
                  "joint_limits_m": [LOWER_LIMIT, UPPER_LIMIT],
                  "command": "cfg.task.held_asset actuators {slider: ImplicitActuatorCfg} + "
                             "set_joint_position_target_index"},
        "checks": checks, "gate": "PASS" if ok else "FAIL",
    }
    with open(os.path.join(OUTDIR, "slider_peg_derivative.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
