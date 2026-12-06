"""Derived exact-geometry fixture for the controlled-contact experiment.

The frozen hole files use PhysX SDF cooking for the bore.  In this build the effective SDF
surface is several tens of micrometres inside the authored bore, so the 20/57 um clearances
cannot be resolved and a zero-radial-offset peg is already in contact.  These derived copies
leave the frozen files byte-unchanged and use the exact collision geometry instead:

  hole: kinematic rigid body + triangle-mesh collider (approximation "none")
  peg : dynamic rigid body + convex-hull collider (the peg is a convex chamfered cylinder)

Only the two derived USDs are new.  Mesh point/face arrays, transforms, masses and all visual
data are copied from the frozen sources.  The frozen SDF values are retained in the provenance
JSON, not used by this fixture.
"""
import hashlib, json, os, shutil
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Sdf

PILOT = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot"
FACTORY = os.path.join(PILOT, "assets", "factory")
OUTDIR = os.path.join(PILOT, "assets", "derived_exact")
os.makedirs(OUTDIR, exist_ok=True)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def mhash(prim):
    m = UsdGeom.Mesh(prim)
    pts = np.asarray(m.GetPointsAttr().Get(), np.float32)
    fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), np.int32)
    fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), np.int32)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(pts).tobytes())
    h.update(np.ascontiguousarray(fc).tobytes())
    h.update(np.ascontiguousarray(fi).tobytes())
    return h.hexdigest()

def strip_physx(prim):
    schemas = list(prim.GetAppliedSchemas())
    keep = [s for s in schemas if not s.startswith("Physx")]
    prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(keep))
    for prop in list(prim.GetProperties()):
        name = prop.GetName()
        if name.startswith("physx") or name.startswith("physxSDF"):
            prim.RemoveProperty(name)

def derive(src, dst, approx, kinematic, expected_points):
    src_sha = sha(src)
    shutil.copyfile(src, dst)
    st = Usd.Stage.Open(dst)
    collider = None
    body = None
    for p in Usd.PrimRange(st.GetPseudoRoot()):
        if p.IsA(UsdGeom.Mesh) and p.GetAttribute("physics:collisionEnabled").Get() is True:
            collider = p
            body = p.GetParent()
            break
    if collider is None:
        raise RuntimeError("no collider in " + src)
    npts = len(UsdGeom.Mesh(collider).GetPointsAttr().Get())
    if npts != expected_points:
        raise RuntimeError("points %d in %s" % (npts, src))
    before = mhash(collider)
    strip_physx(collider)
    collider.GetAttribute("physics:approximation").Set(approx)
    if kinematic:
        # The fixed-asset body is an articulation root/fixed joint.  Make the single link
        # kinematic so PhysX accepts a triangle-mesh collider; the pose is held externally.
        rb = UsdPhysics.RigidBodyAPI(body)
        if not rb:
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
        rb.CreateKinematicEnabledAttr().Set(True)
    st.GetRootLayer().Save()
    st = None
    chk = Usd.Stage.Open(dst)
    cm = None; cb = None
    for p in Usd.PrimRange(chk.GetPseudoRoot()):
        if p.IsA(UsdGeom.Mesh) and p.GetAttribute("physics:collisionEnabled").Get() is True:
            cm = p; cb = p.GetParent(); break
    checks = {
        "source_unchanged": sha(src) == src_sha,
        "mesh_hash_unchanged": mhash(cm) == before,
        "points": len(UsdGeom.Mesh(cm).GetPointsAttr().Get()) == expected_points,
        "approx": cm.GetAttribute("physics:approximation").Get(),
        "no_physx_attrs": not any(p.GetName().startswith("physx") for p in cm.GetProperties()),
        "no_physx_schemas": not any("Physx" in s for s in cm.GetAppliedSchemas()),
    }
    if kinematic:
        checks["kinematic"] = bool(UsdPhysics.RigidBodyAPI(cb).GetKinematicEnabledAttr().Get())
    return {"source": src, "source_sha256": src_sha, "derived": dst,
            "derived_sha256": sha(dst), "collider": str(cm.GetPath()),
            "body": str(cb.GetPath()), "checks": checks,
            "gate": "PASS" if all(v is True for v in checks.values() if isinstance(v, bool)) else "FAIL"}

rep = {"kind": "exact_collider_derivatives", "assets": {}}
for level in ("tight", "nominal", "loose"):
    src = os.path.join(FACTORY, "hole_factory_%s.usd" % level)
    dst = os.path.join(OUTDIR, "hole_factory_%s_exact.usd" % level)
    rep["assets"][level] = derive(src, dst, "none", True, 1536)
src = "/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_peg_8mm.usd"
dst = os.path.join(OUTDIR, "factory_peg_8mm_convex.usd")
rep["assets"]["peg"] = derive(src, dst, "convexHull", False, 1154)
rep["note"] = ("Hole: kinematic + exact triangle mesh. Peg: dynamic + convex hull; the peg mesh is a "
               "convex chamfered cylinder, so its hull is the authored outer surface. Frozen files "
               "are byte-unchanged and are still the provenance inputs.")
rep["gate"] = "PASS" if all(a["gate"] == "PASS" for a in rep["assets"].values()) else "FAIL"
print(json.dumps(rep, indent=1))
open(os.path.join(OUTDIR, "exact_collider_derivatives.json"), "w").write(json.dumps(rep, indent=1))
