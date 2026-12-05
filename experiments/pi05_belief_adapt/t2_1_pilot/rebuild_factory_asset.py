"""Stage 1 - rebuild Factory-topology hole assets from the ORIGINAL factory USD.

For each clearance level:
  * Sdf.CopySpec the original default-prim subtree into a fresh stage.  This keeps the
    original Xform / Link / FixedJoint / ArticulationRootAPI placement, mass, inertia,
    transforms and materials.
  * mark the copied original mesh collisionEnabled=False (it is the VISUAL mesh)
  * add a sibling Mesh prim "bore_collision" inside the same Link, with the frozen
    1536-point through-bore geometry, CollisionAPI + MeshCollisionAPI(sdf) and
    collisionEnabled=True.
  * write atomically to assets/factory/hole_factory_<level>.usd

Inputs are read before any output is created.  frozen/ and the original cached USD are
never opened for writing.  A CPU-only re-open audit is the gate.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

PILOT = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot"
ASSETS = os.path.join(PILOT, "assets")
FROZEN = os.path.join(ASSETS, "frozen")
OUTDIR = os.path.join(ASSETS, "factory")
OUT_RESULTS = "/home/student4/results/t2_1_overnight"
LEVELS = {"tight": 20e-6, "nominal": 57e-6, "loose": 150e-6}
EXPECTED_BORE_R = {"tight": 0.004013, "nominal": 0.004050, "loose": 0.004143}
PEG_R = 0.007986 / 2.0
FROZEN_SHA = {
    "tight": "dc4a9671d7bbfc5cf83f2c0fd8c779588dc9dd3c9f399270cbd401b9eaf2dd98",
    "nominal": "fa639d11b0a27d81c1c20449aab93844bf083901c50e7b068fec5d1983813042",
    "loose": "59906dfcee956a9918eb43dbc4a7d36cae673d25391d3fcfb5693a420acb969c",
}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_original():
    pats = ["/tmp/**/factory_hole_8mm.usd",
            os.path.expanduser("~/.cache/**/factory_hole_8mm.usd")]
    cands = []
    for pat in pats:
        cands += glob.glob(pat, recursive=True)
    cands = [c for c in cands if "hole_pilot" not in c and os.path.getsize(c) > 1_000_000]
    if not cands:
        return None
    return sorted(set(cands), key=lambda p: (-os.path.getsize(p), p))[0]


def mesh_arrays(prim):
    m = UsdGeom.Mesh(prim)
    pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float32)
    fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    return pts, fc, fi


def geom_hash(pts, fc, fi):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(pts, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(fc, dtype=np.int32).tobytes())
    h.update(np.ascontiguousarray(fi, dtype=np.int32).tobytes())
    return h.hexdigest()


def load_frozen_collision(level):
    """Read the frozen collision mesh.  Read the input fully before writing anything."""
    path = os.path.join(FROZEN, "hole_pilot_%s.usd" % level)
    st = Usd.Stage.Open(path)
    meshes = [p for p in Usd.PrimRange(st.GetPseudoRoot()) if p.IsA(UsdGeom.Mesh)]
    cols = [p for p in meshes if p.GetAttribute("physics:collisionEnabled").Get() is True]
    if len(cols) != 1:
        raise RuntimeError("expected exactly one collision mesh in %s, got %d" % (path, len(cols)))
    return mesh_arrays(cols[0])


def build(level, orig_path, orig_layer, default_path, orig_mesh_path, frozen):
    fpts, ffc, ffi = frozen
    if len(fpts) != 1536:
        raise RuntimeError("frozen collision for %s has %d points, expected 1536" % (level, len(fpts)))

    out = os.path.join(OUTDIR, "hole_factory_%s.usd" % level)
    tmp = out + ".tmp-%d.usd" % os.getpid()
    if os.path.exists(tmp):
        os.remove(tmp)

    dst = Usd.Stage.CreateNew(tmp)
    UsdGeom.SetStageMetersPerUnit(dst, UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(orig_path)))
    UsdGeom.SetStageUpAxis(dst, UsdGeom.Tokens.z)
    # copy the entire original default-prim subtree (Xform -> Link -> mesh, FixedJoint)
    Sdf.CopySpec(orig_layer, default_path, dst.GetRootLayer(), default_path)
    dst.SetDefaultPrim(dst.GetPrimAtPath(default_path))

    # original mesh becomes the visual mesh only
    vis = dst.GetPrimAtPath(orig_mesh_path)
    if not vis or not vis.IsA(UsdGeom.Mesh):
        raise RuntimeError("copied original mesh missing at %s" % orig_mesh_path)
    cattr = vis.GetAttribute("physics:collisionEnabled")
    if not cattr:
        UsdPhysics.CollisionAPI.Apply(vis).CreateCollisionEnabledAttr(False)
    else:
        cattr.Set(False)

    link_path = vis.GetParent().GetPath()
    cpath = link_path.AppendChild("bore_collision")
    if dst.GetPrimAtPath(cpath):
        dst.RemovePrim(cpath)
    cp = UsdGeom.Mesh.Define(dst, cpath)
    cp.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in fpts])
    cp.CreateFaceVertexCountsAttr([int(x) for x in ffc])
    cp.CreateFaceVertexIndicesAttr([int(x) for x in ffi])
    cp.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    cp.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    cp.CreateExtentAttr([Gf.Vec3f(float(fpts[:, 0].min()), float(fpts[:, 1].min()), float(fpts[:, 2].min())),
                         Gf.Vec3f(float(fpts[:, 0].max()), float(fpts[:, 1].max()), float(fpts[:, 2].max()))])
    UsdPhysics.CollisionAPI.Apply(cp.GetPrim()).CreateCollisionEnabledAttr(True)
    # The original collider uses PhysX SDF.  A plain triangle mesh is rejected for a
    # dynamic/articulated body and silently falls back to convexHull, which would fill
    # the bore; SDF is the only approximation that preserves the through bore here.
    mc = UsdPhysics.MeshCollisionAPI.Apply(cp.GetPrim())
    mc.CreateApproximationAttr().Set("sdf")
    # ``sdf`` is a PhysX cooking token, not one of the core UsdPhysics approximation tokens.
    # PhysX only honours it when PhysxSDFMeshCollisionAPI is in the prim's apiSchemas; without
    # it the loader logs "approximation None ... falling back to convexHull", which silently
    # fills the bore.  Author the applied-schema token explicitly (the plugin is not loaded in
    # this CPU-only stage, so this is a metadata entry, resolved when Isaac Sim opens the file).
    _schemas = list(cp.GetPrim().GetAppliedSchemas())
    if "PhysxSDFMeshCollisionAPI" not in _schemas:
        _schemas.append("PhysxSDFMeshCollisionAPI")
        cp.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(_schemas))
    cp.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.005)
    cp.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    # The default SDF resolution (256 over a 56 mm block = 0.22 mm voxels) cannot resolve a
    # 20-57 um clearance; PhysX then reports the bore as effectively closed.  Sample at ~7 um
    # so the tight asset's 20 um clearance is several voxels wide.
    cp.GetPrim().CreateAttribute("physxSDFMeshCollision:sdfResolution",
                                 Sdf.ValueTypeNames.Int).Set(8192)
    cp.GetPrim().CreateAttribute("physxSDFMeshCollision:sdfMargin",
                                 Sdf.ValueTypeNames.Float).Set(0.0)
    cp.GetPrim().SetCustomDataByKey("t2_1_source", "frozen/hole_pilot_%s.usd collision mesh" % level)

    dst.GetRootLayer().Save()
    # reread before publishing the temp file
    chk = Usd.Stage.Open(tmp)
    if not chk.GetPrimAtPath(cpath):
        raise RuntimeError("new collider did not persist")
    del chk
    os.replace(tmp, out)
    return out


def verify_one(path, level, orig_pts_hash):
    st = Usd.Stage.Open(path)
    dp = st.GetDefaultPrim()
    rows = []
    for p in Usd.PrimRange(dp):
        ce = p.GetAttribute("physics:collisionEnabled").Get() if p.GetAttribute("physics:collisionEnabled") else None
        r = {"path": str(p.GetPath()), "type": str(p.GetTypeName()),
             "applied": sorted(p.GetAppliedSchemas()),
             "rigid_body": bool(p.HasAPI(UsdPhysics.RigidBodyAPI)),
             "articulation_root": bool(p.HasAPI(UsdPhysics.ArticulationRootAPI)),
             "collision_api": bool(p.HasAPI(UsdPhysics.CollisionAPI)),
             "collision_enabled": ce}
        if p.IsA(UsdGeom.Mesh):
            pts, fc, fi = mesh_arrays(p)
            r.update({"n_points": int(len(pts)), "n_faces": int(len(fc)),
                      "geometry_hash": geom_hash(pts, fc, fi)})
            rr = np.hypot(pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64))
            z = pts[:, 2].astype(np.float64)
            r["r_vertex_min_mm"] = float(rr[rr > 1e-6].min() * 1000.0) if (rr > 1e-6).any() else None
            r["z_bounds_mm"] = [float(z.min() * 1000), float(z.max() * 1000)]
            r["approx"] = str(p.GetAttribute("physics:approximation").Get()) if p.GetAttribute("physics:approximation") else None
        if p.HasAPI(UsdPhysics.MassAPI):
            ma = UsdPhysics.MassAPI(p)
            r["mass"] = {"mass": ma.GetMassAttr().Get(),
                         "diagonal_inertia": str(ma.GetDiagonalInertiaAttr().Get()),
                         "center_of_mass": str(ma.GetCenterOfMassAttr().Get())}
        if p.IsA(UsdPhysics.FixedJoint):
            j = UsdPhysics.Joint(p)
            r["joint"] = {"body0": [str(x) for x in (j.GetBody0Rel().GetTargets() or [])],
                          "body1": [str(x) for x in (j.GetBody1Rel().GetTargets() or [])]}
        rows.append(r)
    meshes = [r for r in rows if "n_points" in r]
    vis = [r for r in meshes if r["collision_enabled"] is False]
    col = [r for r in meshes if r["collision_enabled"] is True]
    art = [r for r in rows if r["articulation_root"]]
    rb = [r for r in rows if r["rigid_body"]]
    checks = {
        "visual_points_1897": len(vis) == 1 and vis[0]["n_points"] == 1897,
        "collision_points_1536": len(col) == 1 and col[0]["n_points"] == 1536,
        "visual_collision_disabled": len(vis) == 1 and vis[0]["collision_enabled"] is False,
        "collision_collision_enabled": len(col) == 1 and col[0]["collision_enabled"] is True,
        "one_rigid_body": len(rb) == 1,
        "articulation_root_on_joint": len(art) == 1 and "FixedJoint" in art[0]["path"],
        "visual_hash_matches_original": len(vis) == 1 and vis[0]["geometry_hash"] == orig_pts_hash,
        "visual_and_collider_are_siblings": len(vis) == 1 and len(col) == 1
            and os.path.dirname(vis[0]["path"]) == os.path.dirname(col[0]["path"]),
        "collider_is_sdf": len(col) == 1 and col[0].get("approx") == "sdf",
    }
    return {"path": path, "sha256": sha256_file(path), "default_prim": str(dp.GetPath()),
            "n_prims": len(rows), "prims": rows,
            "visual": vis, "collision": col,
            "checks": checks}


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(OUT_RESULTS, exist_ok=True)

    # ---- read / hash all inputs BEFORE creating any output
    frozen_paths = {l: os.path.join(FROZEN, "hole_pilot_%s.usd" % l) for l in LEVELS}
    before = {p: sha256_file(p) for p in frozen_paths.values()}
    for l, p in frozen_paths.items():
        if before[p] != FROZEN_SHA[l]:
            raise RuntimeError("frozen hash mismatch for %s: %s" % (l, before[p]))
    frozen = {l: load_frozen_collision(l) for l in LEVELS}

    orig = find_original()
    if orig is None:
        raise RuntimeError("original factory_hole_8mm.usd not found in cache")
    orig_before = sha256_file(orig)
    src = Usd.Stage.Open(orig)
    dp = src.GetDefaultPrim()
    if not dp:
        raise RuntimeError("original has no default prim")
    orig_mesh = next((p for p in Usd.PrimRange(dp) if p.IsA(UsdGeom.Mesh)), None)
    if orig_mesh is None:
        raise RuntimeError("original has no mesh")
    opts, ofc, ofi = mesh_arrays(orig_mesh)
    if len(opts) != 1897:
        raise RuntimeError("original visual mesh has %d points, expected 1897" % len(opts))
    orig_hash = geom_hash(opts, ofc, ofi)

    outputs = {}
    for l in LEVELS:
        outputs[l] = build(l, orig, src.GetRootLayer(), dp.GetPath(), orig_mesh.GetPath(), frozen[l])

    # ---- CPU re-open gate
    ver = {l: verify_one(outputs[l], l, orig_hash) for l in LEVELS}
    vis_hashes = {l: ver[l]["visual"][0]["geometry_hash"] for l in LEVELS}
    col_hashes = {l: ver[l]["collision"][0]["geometry_hash"] for l in LEVELS}
    col_r = {l: ver[l]["collision"][0]["r_vertex_min_mm"] for l in LEVELS}
    checks = {k: all(ver[l]["checks"][k] for l in LEVELS) for k in ver["tight"]["checks"]}
    checks["visual_hash_identical_across_levels"] = len(set(vis_hashes.values())) == 1
    checks["collision_hash_distinct_across_levels"] = len(set(col_hashes.values())) == 3
    checks["collision_radius_within_2um"] = all(
        abs(col_r[l] - EXPECTED_BORE_R[l] * 1000.0) <= 0.002 for l in LEVELS)
    checks["frozen_assets_unchanged"] = all(sha256_file(p) == before[p] for p in frozen_paths.values())
    checks["original_unchanged"] = sha256_file(orig) == orig_before
    checks["no_output_under_frozen"] = all("/frozen/" not in outputs[l] for l in LEVELS)
    checks["all_stage1_checks"] = all(checks.values())

    rep = {
        "stage": 1,
        "generated_utc": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "original_usd": orig,
        "original_sha256": orig_before,
        "original_default_prim": str(dp.GetPath()),
        "original_mesh_prim": str(orig_mesh.GetPath()),
        "original_visual_points": int(len(opts)),
        "original_visual_geometry_hash": orig_hash,
        "frozen": {l: {"path": frozen_paths[l], "sha256": before[frozen_paths[l]],
                       "n_points": int(len(frozen[l][0]))} for l in LEVELS},
        "outputs": outputs,
        "verification": ver,
        "summary": {"visual_hashes": vis_hashes, "collision_hashes": col_hashes,
                    "collision_vertex_r_min_mm": col_r,
                    "expected_bore_r_mm": {l: EXPECTED_BORE_R[l] * 1000 for l in LEVELS}},
        "checks": checks,
        "gate": "PASS" if checks["all_stage1_checks"] else "FAIL",
    }
    with open(os.path.join(OUT_RESULTS, "asset_identity.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print("=== RESULT " + json.dumps({
        "gate": rep["gate"], "checks": checks,
        "outputs": {l: {"path": outputs[l], "sha256": ver[l]["sha256"],
                        "visual": ver[l]["visual"][0]["n_points"],
                        "collision": ver[l]["collision"][0]["n_points"],
                        "r_min_mm": col_r[l]} for l in LEVELS}}, indent=1))
    sys.stdout.flush()
    return 0 if checks["all_stage1_checks"] else 1


if __name__ == "__main__":
    sys.exit(main())
