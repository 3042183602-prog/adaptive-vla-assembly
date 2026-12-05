"""Round 1.4 Task 2 - rebuild the three hole assets FROM the original USD topology."""
import json, os, sys, glob, hashlib
import numpy as np
from pxr import Usd, Sdf, UsdGeom, UsdPhysics, Gf

A = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets"
OUTR = "/home/student4/results/t2_1_pilot"
PEG_R = 0.007986/2
LEVELS = {"tight": 20e-6, "nominal": 57e-6, "loose": 150e-6}
# the frozen collision geometry of each level (1536 points) - reuse, do not regenerate
FROZEN = {l: os.path.join(A, "hole_pilot_%s.usd" % l) for l in LEVELS}

def find_original():
    cands = glob.glob("/tmp/**/factory_hole_8mm.usd", recursive=True) + \
            glob.glob(os.path.expanduser("~/.cache/**/factory_hole_8mm.usd"), recursive=True)
    cands = [c for c in cands if "hole_pilot" not in c]
    return sorted(set(cands), key=lambda p: -os.path.getsize(p))[0] if cands else None

orig = find_original()
rep = {"original_usd": orig}
if orig is None:
    print("=== RESULT " + json.dumps({"fatal": "original usd not found in cache"})); sys.exit(2)

def geom_hash(pts, fc, fi):
    return hashlib.sha256(np.round(np.asarray(pts, float), 9).tobytes()
                          + np.asarray(fc, np.int64).tobytes()
                          + np.asarray(fi, np.int64).tobytes()).hexdigest()[:24]

src = Usd.Stage.Open(orig)
dp = src.GetDefaultPrim()
rep["original_default_prim"] = str(dp.GetPath())
orig_mesh = None
for p in Usd.PrimRange(dp):
    if p.IsA(UsdGeom.Mesh):
        orig_mesh = p; break
rep["original_mesh_prim"] = str(orig_mesh.GetPath())
oV = np.asarray(UsdGeom.Mesh(orig_mesh).GetPointsAttr().Get())
rep["original_mesh_points"] = int(len(oV))
link_path = str(orig_mesh.GetParent().GetPath())
rep["original_link"] = link_path

def load_frozen_collision(lvl):
    st = Usd.Stage.Open(FROZEN[lvl])
    cands = [p for p in Usd.PrimRange(st.GetPseudoRoot()) if p.IsA(UsdGeom.Mesh)]
    coll = [p for p in cands if (p.GetAttribute("physics:collisionEnabled").Get() is True)]
    for p in (coll or cands):
            m = UsdGeom.Mesh(p)
            return (np.asarray(m.GetPointsAttr().Get()),
                    np.asarray(m.GetFaceVertexCountsAttr().Get()),
                    np.asarray(m.GetFaceVertexIndicesAttr().Get()))
    raise RuntimeError("frozen collision mesh not found for " + lvl)

out = {}
for lvl, cl in LEVELS.items():
    dst_path = os.path.join(A, "hole_pilot_%s.usd" % lvl)
    if os.path.exists(dst_path):
        os.remove(dst_path)
    dst = Usd.Stage.CreateNew(dst_path)
    UsdGeom.SetStageMetersPerUnit(dst, 1.0)
    src_layers = src.GetRootLayer()
    # copy the whole original default prim subtree (Xform + Link + mesh + FixedJoint)
    Sdf.CopySpec(src_layers, dp.GetPath(), dst.GetRootLayer(), dp.GetPath())
    dst.SetDefaultPrim(dst.GetPrimAtPath(dp.GetPath()))
    # original mesh -> visual only
    m = UsdGeom.Mesh(dst.GetPrimAtPath(orig_mesh.GetPath()))
    if m.GetPrim().GetAttribute("physics:collisionEnabled"):
        m.GetPrim().GetAttribute("physics:collisionEnabled").Set(False)
    else:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim()).CreateCollisionEnabledAttr(False)
    # add bore_collision as a SIBLING of the visual mesh, inside the same Link
    cp, cfc, cfi = load_frozen_collision(lvl)
    link = dst.GetPrimAtPath(link_path)
    cprim = UsdGeom.Mesh.Define(dst, link.GetPath().AppendChild("bore_collision"))
    cprim.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in cp])
    cprim.CreateFaceVertexCountsAttr([int(x) for x in cfc])
    cprim.CreateFaceVertexIndicesAttr([int(x) for x in cfi])
    cprim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    cprim.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    UsdPhysics.CollisionAPI.Apply(cprim.GetPrim()).CreateCollisionEnabledAttr(True)
    dst.GetRootLayer().Save()
    out[lvl] = {"path": dst_path, "sha256": hashlib.sha256(open(dst_path, "rb").read()).hexdigest(),
                "collision_points": int(len(cp)),
                "collision_geom_hash": geom_hash(cp, cfc, cfi),
                "visual_points_expected": int(len(oV))}

# ---- CPU-side verification: reopen each rebuilt asset and check the topology
ver = {}
for lvl in LEVELS:
    st = Usd.Stage.Open(out[lvl]["path"])
    dp2 = st.GetDefaultPrim()
    rows = []
    for p in Usd.PrimRange(dp2):
        r = {"path": str(p.GetPath()), "type": str(p.GetTypeName()),
             "applied": sorted(p.GetAppliedSchemas()),
             "rb": bool(p.HasAPI(UsdPhysics.RigidBodyAPI)),
             "art": bool(p.HasAPI(UsdPhysics.ArticulationRootAPI)),
             "col": bool(p.HasAPI(UsdPhysics.CollisionAPI)),
             "ce": (p.GetAttribute("physics:collisionEnabled").Get()
                    if p.GetAttribute("physics:collisionEnabled") else None)}
        if p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p)
            pts = np.asarray(m.GetPointsAttr().Get())
            r["n_points"] = int(len(pts))
            r["hash"] = geom_hash(pts, m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get())
            rr = np.hypot(pts[:, 0], pts[:, 1]); z = pts[:, 2]
            band = (z > z.min()+2e-3) & (z < z.max()-2e-3) & (rr > 1e-6)
            r["r_min_mm"] = float(np.quantile(rr[band], 0.02)*1000) if band.any() else None
        if p.IsA(UsdPhysics.FixedJoint):
            j = UsdPhysics.Joint(p)
            r["joint"] = {"body0": [str(x) for x in (j.GetBody0Rel().GetTargets() or [])],
                          "body1": [str(x) for x in (j.GetBody1Rel().GetTargets() or [])]}
        rows.append(r)
    meshes = [r for r in rows if "n_points" in r]
    colls = [r for r in meshes if r["ce"] is True]
    vis = [r for r in meshes if r["ce"] is False]
    ver[lvl] = {"default_prim": str(dp2.GetPath()), "n_prims": len(rows), "prims": rows,
                "n_visual": len(vis), "n_collision": len(colls),
                "visual_points": [r["n_points"] for r in vis],
                "collision_points": [r["n_points"] for r in colls],
                "visual_hashes": [r["hash"] for r in vis],
                "collision_hashes": [r["hash"] for r in colls],
                "collision_r_min_mm": [r["r_min_mm"] for r in colls],
                "rigid_body_prims": [r["path"] for r in rows if r["rb"]],
                "articulation_root_prims": [r["path"] for r in rows if r["art"]]}
rep["rebuilt"] = out
rep["verification"] = ver
rep["checks"] = {
    "visual_points_1897": all(v["visual_points"] == [len(oV)] for v in ver.values()),
    "collision_points_1536": all(v["collision_points"] == [1536] for v in ver.values()),
    "visual_hash_identical_across_levels": len({tuple(v["visual_hashes"]) for v in ver.values()}) == 1,
    "collision_hash_distinct": len({tuple(v["collision_hashes"]) for v in ver.values()}) == 3,
    "one_rigid_body_link_each": all(len(v["rigid_body_prims"]) == 1 for v in ver.values()),
    "articulation_root_on_joint": all(len(v["articulation_root_prims"]) == 1
                                      and "FixedJoint" in v["articulation_root_prims"][0]
                                      for v in ver.values()),
    "visual_not_colliding": all(v["n_visual"] == 1 for v in ver.values()),
    "collision_colliding": all(v["n_collision"] == 1 for v in ver.values()),
}
print("=== RESULT " + json.dumps(rep["checks"], indent=1))
for lvl, v in ver.items():
    print(lvl, "vis", v["visual_points"], "col", v["collision_points"], "r_min_mm", [round(x,4) for x in v["collision_r_min_mm"]], "art", v["articulation_root_prims"], "rb", v["rigid_body_prims"])
json.dump(rep, open(os.path.join(OUTR, "rebuilt_asset_topology.json"), "w"), indent=1, default=str)
