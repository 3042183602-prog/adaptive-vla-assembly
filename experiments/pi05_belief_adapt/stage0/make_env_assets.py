#!/usr/bin/env python3
"""Stage 0 - build one hole USD per PHYSICAL ENVIRONMENT (not per clearance level).

Why a new builder
-----------------
T2.1.4 shipped exactly three assets, one per clearance level, and each level had a single
physical environment.  The belief model needs several INDEPENDENT environments per level, and
"independent" has to mean a different physical configuration with a traceable identity - not a
different random seed on an identical asset.  This builder therefore parameterises the bore
geometry and emits one sealed USD per environment, together with a registry that records every
physical parameter and the SHA256 of the produced file.

Geometry model (metres)
-----------------------
    r(z) = r_nom + taper * (z - z_mid) / H            # linear cone
    r(z) += chamfer * clamp((z - (z1 - Lc)) / Lc, 0, 1)   # mouth chamfer on the top Lc
    r_nom = peg_radius + clearance                      # clearance is the RADIAL gap (T2.1.4)

Physical axes that differ between environments
----------------------------------------------
    clearance_um  : bore radius (geometry)
    taper_um      : radius change from bore bottom to bore mouth (geometry)
    chamfer_um    : radius increase over the top 1.5 mm (geometry)
    friction      : PhysX material friction, applied at env creation by factory_utils.set_friction
    mount_tilt_deg: fixed tilt of the hole mount (a physical property of the fixture)

Every produced USD keeps the ORIGINAL factory topology: the default-prim subtree (Xform / Link /
FixedJoint / ArticulationRootAPI / mass / inertia / materials) is copied spec-for-spec, the
original mesh is demoted to visual-only, and a sibling "bore_collision" mesh carries the SDF
collider.  Without PhysxSDFMeshCollisionAPI in apiSchemas PhysX silently falls back to
convexHull and fills the bore, so that token is authored explicitly and the resolution is raised
to 8192 (6.9 um voxels) - both were established empirically in T2.1.2/T2.1.3.

Outputs
-------
    assets/stage0/hole_env_<env_id>.usd             one per environment
    results/stage0/registry/environments.json       the registry (physical ground truth)
    results/stage0/registry/asset_build_report.json the build audit + gate
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = os.path.join(HERE, "stage0_design.json")

Z0, Z1 = -0.003, 0.025                      # bore bottom / bore mouth (peg enters at Z1)
H = Z1 - Z0
Z_MID = 0.5 * (Z0 + Z1)
HALF = 0.0283                               # outer block half-size (original r_max)
CHAMFER_LEN = 0.0015                        # chamfer spans the top 1.5 mm
CHAMFER_CAP_M = 20.0e-6                     # absolute cap on the mouth widening
N_THETA = 128
Z_RINGS_MM = [-3.0, -1.0, 2.0, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 22.0, 23.5, 25.0]
PEG_R = 0.007986 / 2.0
MIN_CLEARANCE_M = 17.0e-6


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def geom_hash(pts, fc, fi) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(pts, np.float32)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(fc, np.int32)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(fi, np.int32)).tobytes())
    return h.hexdigest()


def chamfer_of(row: dict) -> float:
    """Mouth widening in metres: a fraction of the working clearance, capped in absolute terms."""
    return float(min(row["chamfer_frac"] * row["clearance_um"] * 1e-6, CHAMFER_CAP_M))


def radius_profile(z: np.ndarray, r_nom: float, taper: float, chamfer: float) -> np.ndarray:
    r = r_nom + taper * (z - Z_MID) / H
    if chamfer > 0.0:
        t = np.clip((z - (Z1 - CHAMFER_LEN)) / CHAMFER_LEN, 0.0, 1.0)
        r = r + chamfer * t
    return r


def bore_mesh(r_nom: float, taper: float, chamfer: float):
    """Square block with a true circular through bore whose radius follows radius_profile()."""
    th = np.linspace(0.0, 2.0 * np.pi, N_THETA, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    R_out = HALF / np.maximum(np.abs(ct), np.abs(st))
    zs = np.asarray(Z_RINGS_MM, float) * 1e-3
    r_in = radius_profile(zs, r_nom, taper, chamfer)
    nz = len(zs)
    pts = []
    for k, z in enumerate(zs):
        for i in range(N_THETA):
            pts.append((r_in[k] * ct[i], r_in[k] * st[i], float(z)))
        for i in range(N_THETA):
            pts.append((R_out[i] * ct[i], R_out[i] * st[i], float(z)))
    pts = np.asarray(pts, float)

    def idx(k, ring, i):
        return k * 2 * N_THETA + (0 if ring == "in" else N_THETA) + (i % N_THETA)

    tris = []
    for k in range(nz - 1):
        for i in range(N_THETA):
            j = i + 1
            a, b = idx(k, "in", i), idx(k, "in", j)
            c, d = idx(k + 1, "in", j), idx(k + 1, "in", i)
            tris += [(a, b, c), (a, c, d)]                 # bore wall
            a, b = idx(k, "out", i), idx(k, "out", j)
            c, d = idx(k + 1, "out", j), idx(k + 1, "out", i)
            tris += [(a, d, c), (a, c, b)]                 # outer wall
    for k, flip in ((0, False), (nz - 1, True)):
        for i in range(N_THETA):
            j = i + 1
            a, b = idx(k, "in", i), idx(k, "in", j)
            c, d = idx(k, "out", j), idx(k, "out", i)
            t = [(a, b, c), (a, c, d)]
            tris += [tuple(reversed(x)) for x in t] if flip else t
    return pts, np.asarray(tris, np.int64), r_in, zs


def build_environment_table(design: dict) -> list:
    ld = design["level_design"]
    axes = ld["combo_axes"]
    n_combo = len(axes["friction"])
    rows = []
    for li, lvl in enumerate(ld["nominal_clearances_um"]):
        for slot in range(ld["envs_per_level"]):
            c = (slot + 2 * li) % n_combo
            clearance_um = float(lvl + axes["clearance_delta_um"][c])
            rows.append({
                "env_id": "L%03d_S%d" % (int(lvl), slot),
                "level_um": int(lvl),
                "slot": int(slot),
                "combo_index": int(c),
                "split": ld["split_by_slot"][str(slot)],
                "clearance_um": clearance_um,
                "taper_um": float(axes["taper_um"][c]),
                "chamfer_frac": float(axes["chamfer_frac"][c]),
                "friction": float(axes["friction"][c]),
                "mount_tilt_deg": float(axes["mount_tilt_deg"][c]),
            })
    return rows


def clearance_extremes(row: dict) -> dict:
    r_nom = PEG_R + row["clearance_um"] * 1e-6
    taper = row["taper_um"] * 1e-6
    chamfer = chamfer_of(row)
    zs = np.asarray(Z_RINGS_MM, float) * 1e-3
    r = radius_profile(zs, r_nom, taper, chamfer)
    straight = zs <= (Z1 - CHAMFER_LEN) + 1e-9
    return {"min_clearance_um": float((r[straight].min() - PEG_R) * 1e6),
            "working_clearance_um": float((r[straight].mean() - PEG_R) * 1e6),
            "mouth_clearance_um": float((r[-1] - PEG_R) * 1e6),
            "max_clearance_um": float((r.max() - PEG_R) * 1e6),
            "chamfer_um": float(chamfer * 1e6),
            "r_min_mm": float(r.min() * 1000.0), "r_max_mm": float(r.max() * 1000.0)}


def find_original(design: dict) -> str:
    p = design["server"]["original_hole_usd"]
    if os.path.exists(p):
        return p
    import glob
    cands = []
    for pat in ("/tmp/**/factory_hole_8mm.usd", os.path.expanduser("~/.cache/**/factory_hole_8mm.usd")):
        cands += glob.glob(pat, recursive=True)
    cands = [c for c in cands if os.path.getsize(c) > 1_000_000]
    if not cands:
        raise RuntimeError("original factory_hole_8mm.usd not found")
    return sorted(set(cands), key=lambda c: (-os.path.getsize(c), c))[0]


def write_asset(row: dict, outdir: str, orig_path: str, orig_layer, default_path, orig_mesh_path,
                vis_pts) -> str:
    r_nom = PEG_R + row["clearance_um"] * 1e-6
    pts, tris, r_in, zs = bore_mesh(r_nom, row["taper_um"] * 1e-6, chamfer_of(row))
    out = os.path.join(outdir, "hole_env_%s.usd" % row["env_id"])
    tmp = out + ".tmp-%d.usd" % os.getpid()
    if os.path.exists(tmp):
        os.remove(tmp)
    dst = Usd.Stage.CreateNew(tmp)
    UsdGeom.SetStageMetersPerUnit(dst, UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(orig_path)))
    UsdGeom.SetStageUpAxis(dst, UsdGeom.Tokens.z)
    Sdf.CopySpec(orig_layer, default_path, dst.GetRootLayer(), default_path)
    dst.SetDefaultPrim(dst.GetPrimAtPath(default_path))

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
    cp.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts])
    cp.CreateFaceVertexCountsAttr([3] * len(tris))
    cp.CreateFaceVertexIndicesAttr([int(x) for x in tris.reshape(-1)])
    cp.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    cp.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    cp.CreateExtentAttr([Gf.Vec3f(float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 2].min())),
                         Gf.Vec3f(float(pts[:, 0].max()), float(pts[:, 1].max()), float(pts[:, 2].max()))])
    UsdPhysics.CollisionAPI.Apply(cp.GetPrim()).CreateCollisionEnabledAttr(True)
    mc = UsdPhysics.MeshCollisionAPI.Apply(cp.GetPrim())
    mc.CreateApproximationAttr().Set("sdf")
    schemas = list(cp.GetPrim().GetAppliedSchemas())
    if "PhysxSDFMeshCollisionAPI" not in schemas:
        schemas.append("PhysxSDFMeshCollisionAPI")
        cp.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(schemas))
    cp.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.005)
    cp.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    cp.GetPrim().CreateAttribute("physxSDFMeshCollision:sdfResolution",
                                 Sdf.ValueTypeNames.Int).Set(8192)
    cp.GetPrim().CreateAttribute("physxSDFMeshCollision:sdfMargin",
                                 Sdf.ValueTypeNames.Float).Set(0.0)
    cp.GetPrim().SetCustomDataByKey("stage0_env_id", row["env_id"])
    cp.GetPrim().SetCustomDataByKey(
        "stage0_physical",
        json.dumps({k: row[k] for k in ("level_um", "clearance_um", "taper_um", "chamfer_frac",
                                        "chamfer_um", "friction", "mount_tilt_deg")},
                   sort_keys=True))
    dst.GetRootLayer().Save()
    chk = Usd.Stage.Open(tmp)
    if not chk.GetPrimAtPath(cpath):
        raise RuntimeError("collider did not persist for %s" % row["env_id"])
    del chk
    os.replace(tmp, out)
    return out


def verify_asset(path: str, row: dict, orig_vis_hash: str) -> dict:
    st = Usd.Stage.Open(path)
    dp = st.GetDefaultPrim()
    meshes, art, rb, joints = [], 0, 0, []
    for p in Usd.PrimRange(dp):
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            art += 1
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            rb += 1
        if p.IsA(UsdPhysics.FixedJoint):
            joints.append(str(p.GetPath()))
        if p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p)
            pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float32)
            fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
            fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
            ce = p.GetAttribute("physics:collisionEnabled").Get()
            approx = p.GetAttribute("physics:approximation")
            meshes.append({"path": str(p.GetPath()), "collision_enabled": ce,
                           "n_points": int(len(pts)), "geometry_hash": geom_hash(pts, fc, fi),
                           "approx": str(approx.Get()) if approx else None, "pts": pts})
    vis = [m for m in meshes if m["collision_enabled"] is False]
    col = [m for m in meshes if m["collision_enabled"] is True]
    checks = {
        "one_visual_one_collider": len(vis) == 1 and len(col) == 1,
        "visual_hash_matches_original": len(vis) == 1 and vis[0]["geometry_hash"] == orig_vis_hash,
        "collider_is_sdf": len(col) == 1 and col[0]["approx"] == "sdf",
        "one_rigid_body": rb == 1,
        "articulation_root_present": art == 1,
        "fixed_joint_present": len(joints) == 1,
    }
    if len(col) == 1:
        pts = col[0]["pts"].astype(np.float64)
        rr = np.hypot(pts[:, 0], pts[:, 1])
        z = pts[:, 2]
        inner_mask = rr < 1e-2
        zs = np.unique(np.round(z * 1e4) / 1e4)
        prof = []
        for zz in zs:
            m = (np.abs(z - zz) < 1e-6) & inner_mask
            rmin = float(rr[m].min()) if bool(m.any()) else float("nan")
            prof.append({"z_mm": float(zz * 1000.0), "r_inner_mm": float(rmin * 1000.0),
                         "clearance_um": float((rmin - PEG_R) * 1e6)})
        cl = [p["clearance_um"] for p in prof]
        straight = [p["clearance_um"] for p in prof if p["z_mm"] <= (Z1 - CHAMFER_LEN) * 1000.0 + 1e-6]
        checks["clearance_positive_everywhere"] = bool(min(cl) > 0.0)
        checks["clearance_at_least_floor"] = bool(min(cl) >= MIN_CLEARANCE_M * 1e6 - 1e-6)
        checks["taper_matches_design"] = bool(
            abs((max(straight) - min(straight)) - abs(row["taper_um"])) < 0.5)
        # the mouth ring is the LAST z ring; its un-chamfered radius follows from the cone, so the
        # chamfer is the difference to that extrapolated value, not to the global straight maximum
        # (z1 - z_mid)/H = +0.5, so a positive taper widens the mouth cone
        expected_mouth = row["clearance_um"] + 0.5 * row["taper_um"] + chamfer_of(row) * 1e6
        checks["chamfer_matches_design"] = bool(
            abs(prof[-1]["clearance_um"] - expected_mouth) < 0.5)
    else:
        prof, cl = [], []
    return {"path": path, "sha256": sha256_file(path), "default_prim": str(dp.GetPath()),
            "n_meshes": len(meshes), "collision_profile": prof, "checks": checks}


def main() -> int:
    design = json.load(open(DESIGN, encoding="utf-8"))
    outdir = design["server"]["assets_dir"]
    resdir = os.path.join(design["server"]["results_dir"], "registry")
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(resdir, exist_ok=True)

    orig = find_original(design)
    orig_sha = sha256_file(orig)
    orig_bytes = os.path.getsize(orig)
    expected_bytes = design["server"].get("original_hole_expected_bytes")
    if expected_bytes is not None and orig_bytes != expected_bytes:
        raise RuntimeError("original hole USD is %d bytes, expected %d" % (orig_bytes, expected_bytes))
    src = Usd.Stage.Open(orig)
    dp = src.GetDefaultPrim()
    orig_mesh = next((p for p in Usd.PrimRange(dp) if p.IsA(UsdGeom.Mesh)), None)
    if orig_mesh is None:
        raise RuntimeError("original has no mesh")
    o_pts = np.asarray(UsdGeom.Mesh(orig_mesh).GetPointsAttr().Get(), dtype=np.float32)
    o_fc = np.asarray(UsdGeom.Mesh(orig_mesh).GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    o_fi = np.asarray(UsdGeom.Mesh(orig_mesh).GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    orig_vis_hash = geom_hash(o_pts, o_fc, o_fi)

    rows = build_environment_table(design)
    for r in rows:
        ext = clearance_extremes(r)
        r.update(ext)
        if ext["min_clearance_um"] < MIN_CLEARANCE_M * 1e6 - 1e-9:
            raise RuntimeError("env %s violates the clearance floor: %.2f um"
                               % (r["env_id"], ext["min_clearance_um"]))

    outputs, verifs = {}, {}
    for r in rows:
        outputs[r["env_id"]] = write_asset(r, outdir, orig, src.GetRootLayer(), dp.GetPath(),
                                           orig_mesh.GetPath(), o_pts)
        v = verify_asset(outputs[r["env_id"]], r, orig_vis_hash)
        verifs[r["env_id"]] = v
        r["usd_path"] = outputs[r["env_id"]]
        r["usd_sha256"] = v["sha256"]
        r["usd_bytes"] = os.path.getsize(outputs[r["env_id"]])
        r["asset_checks"] = v["checks"]
        r["collision_profile"] = v["collision_profile"]

    per_env_ok = {e: all(v["checks"].values()) for e, v in verifs.items()}
    col_hashes = {e: v["sha256"] for e, v in verifs.items()}
    gate = {
        "all_env_asset_checks_pass": all(per_env_ok.values()),
        "usd_sha256_distinct_across_envs": len(set(col_hashes.values())) == len(col_hashes),
        "original_unchanged": sha256_file(orig) == orig_sha,
        "every_env_has_a_split": all(r["split"] in ("train", "val", "test") for r in rows),
        "min_clearance_um": float(min(r["min_clearance_um"] for r in rows)),
        "max_clearance_um": float(max(r["max_clearance_um"] for r in rows)),
    }
    bands = {}
    for r in rows:
        bands.setdefault(str(r["level_um"]), []).append(r["min_clearance_um"])
    lo = sorted((int(L), min(v)) for L, v in bands.items())
    gaps = []
    for i in range(len(lo) - 1):
        prev_max = max(r["working_clearance_um"] for r in rows if int(r["level_um"]) == lo[i][0])
        gaps.append({"between": [lo[i][0], lo[i + 1][0]], "gap_um": lo[i + 1][1] - prev_max,
                     "measured_on": "straight bore section, not the mouth chamfer"})
    gate["bands_do_not_overlap"] = all(g["gap_um"] > 0 for g in gaps)
    gate["PASS"] = all([gate["all_env_asset_checks_pass"], gate["usd_sha256_distinct_across_envs"],
                        gate["original_unchanged"], gate["every_env_has_a_split"],
                        gate["bands_do_not_overlap"]])

    registry = {
        "stage": "Stage0", "kind": "environment_registry",
        "generated_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "design_file": DESIGN,
        "original": {"path": orig, "sha256": orig_sha, "bytes": orig_bytes,
                     "default_prim": str(dp.GetPath()), "visual_geometry_hash": orig_vis_hash,
                     "n_visual_points": int(len(o_pts))},
        "geometry_model": {
            "r_of_z": "r_nom + taper*(z-z_mid)/H + chamfer*clamp((z-(z1-Lc))/Lc,0,1)",
            "z0_mm": Z0 * 1000.0, "z1_mm": Z1 * 1000.0, "chamfer_len_mm": CHAMFER_LEN * 1000.0,
            "n_theta": N_THETA, "z_rings_mm": Z_RINGS_MM,
            "sdf_resolution": 8192, "sdf_margin": 0.0,
            "collision_note": "SDF is mandatory: a triangle mesh collider on an articulation is "
                              "silently converted to convexHull, which fills the bore"},
        "peg_radius_m": PEG_R,
        "n_environments": len(rows),
        "n_levels": len(design["level_design"]["nominal_clearances_um"]),
        "environments": rows,
        "gate": gate,
    }
    with open(os.path.join(resdir, "environments.json"), "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=1, default=float)
    with open(os.path.join(resdir, "asset_build_report.json"), "w", encoding="utf-8") as f:
        json.dump({"generated_utc": registry["generated_utc"], "verification": verifs,
                   "per_env_ok": per_env_ok, "gate": gate, "band_gaps": gaps}, f, indent=1,
                  default=float)
    print(json.dumps({"n_environments": len(rows), "gate": gate,
                      "assets_dir": outdir, "registry": os.path.join(resdir, "environments.json")},
                     indent=1))
    return 0 if gate["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
