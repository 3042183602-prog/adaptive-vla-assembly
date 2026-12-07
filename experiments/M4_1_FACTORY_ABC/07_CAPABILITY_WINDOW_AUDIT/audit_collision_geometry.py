#!/usr/bin/env python3
"""M4.1-07 audit 02: collision-geometry metrology of the ORIGINAL Factory assets.

Reads the authored USD triangles directly with pxr (no Isaac app, no PhysX, no GPU).
Every radial number below comes from a ray cast from the asset axis outward, i.e. from
the *surface the physics engine actually collides with*, not from a name or a config file.

Primary targets
  factory_hole_8mm.usd : the prim with physics:collisionEnabled=True
  factory_peg_8mm.usd  : both the collision prim and the render (visual) prim

Outputs (under --out-dir)
  hole_meshes.json / peg_meshes.json   per-prim topology, API schemas, transforms, hashes
  hole_profile_coarse.csv              r(z) every 0.25 mm over the whole bore
  hole_profile_fine.csv                r(z) every 0.010 mm over the mouth region
  hole_profile_vertices.csv            vertex rings (z, r) of the collision mesh
  peg_profile.csv                      r(z) every 0.05 mm, both ends, collision + visual
  geometry_summary.json                chamfer fit, wall radii, clearances, frames
  sha256_assets.json                   file SHA256 of both assets

Run (remote, pxr only, no GPU):
  /home/student4/IsaacLab/env_isaaclab/bin/python audit_collision_geometry.py \
      --hole <factory_hole_8mm.usd> --peg <factory_peg_8mm.usd> \
      --out-dir /home/student4/results/M4_1/capability_window/geometry
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from datetime import datetime, timezone

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

N_THETA_PROFILE = 360
EPS = 1e-12


# ---------------------------------------------------------------- small helpers
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def geometry_hash(V, T):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(V, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(T, dtype="<i8").tobytes())
    return h.hexdigest()


def attr(prim, name):
    a = prim.GetAttribute(name)
    if not a or not a.IsValid():
        return None
    v = a.Get()
    return None if v is None else v


def applied_schemas(prim):
    out = set(str(x) for x in prim.GetAppliedSchemas())
    meta = prim.GetMetadata("apiSchemas")
    if meta:
        try:
            out |= set(str(x) for x in meta.GetAddedOrExplicitItems())
        except Exception:  # noqa: BLE001
            pass
    return sorted(out)


def _plain(v):
    """JSON-safe value for any USD attribute payload."""
    try:
        return [float(x) for x in v]
    except Exception:  # noqa: BLE001
        pass
    try:
        return str(v)
    except Exception:  # noqa: BLE001
        return None


def load_meshes(path):
    """Every UsdGeom.Mesh in the stage as world-space triangles + metadata."""
    st = Usd.Stage.Open(path)
    meshes = []
    for prim in Usd.PrimRange(st.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(prim)
        pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
        fv = np.asarray(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        M = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        V = (pts @ M[:3, :3].T) + M[:3, 3]
        tris = []
        k = 0
        for c in fc:
            idx = fv[k:k + c]
            k += c
            for j in range(1, c - 1):
                tris.append([idx[0], idx[j], idx[j + 1]])
        T = np.asarray(tris, dtype=np.int64)
        enabled = attr(prim, "physics:collisionEnabled")
        schemas = applied_schemas(prim)
        rec = {
            "prim_path": str(prim.GetPath()),
            "collision_enabled": (bool(enabled) if enabled is not None else None),
            "has_collision_api": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
            "has_rigidbody_api": bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)),
            "purpose": str(UsdGeom.Imageable(prim).GetPurposeAttr().Get()),
            "visibility": str(UsdGeom.Imageable(prim).GetVisibilityAttr().Get()),
            "api_schemas": schemas,
            "approximation": attr(prim, "physics:approximation"),
            "physx_sdf_mesh_api": "PhysxSDFMeshCollisionAPI" in schemas,
            "sdf_resolution": attr(prim, "physxSDFMeshCollision:sdfResolution"),
            "sdf_margin": attr(prim, "physxSDFMeshCollision:sdfMargin"),
            "contact_offset": attr(prim, "physxCollision:contactOffset"),
            "rest_offset": attr(prim, "physxCollision:restOffset"),
            "n_points": int(len(pts)),
            "n_faces": int(len(fc)),
            "n_triangles": int(len(T)),
            "local_to_world": [[float(M[r][c]) for c in range(4)] for r in range(4)],
            "geometry_sha256": geometry_hash(V, T),
            "bounds_mm": {
                "x": [float(V[:, 0].min() * 1e3), float(V[:, 0].max() * 1e3)],
                "y": [float(V[:, 1].min() * 1e3), float(V[:, 1].max() * 1e3)],
                "z": [float(V[:, 2].min() * 1e3), float(V[:, 2].max() * 1e3)],
            },
        }
        meshes.append({"rec": rec, "V": V, "T": T, "z0": float(V[:, 2].min()), "z1": float(V[:, 2].max())})
    stage_rec = {
        "path": path,
        "sha256": sha256_file(path),
        "bytes": os.path.getsize(path),
        "default_prim": str(st.GetDefaultPrim().GetPath()) if st.GetDefaultPrim() else None,
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(st)),
        "up_axis": str(UsdGeom.GetStageUpAxis(st)),
        "n_mesh_prims": len(meshes),
    }
    # primitive-level transform chain (for the mouth-face frame)
    chain = []
    for prim in Usd.PrimRange(st.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Xformable):
            continue
        M = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        chain.append({
            "prim_path": str(prim.GetPath()),
            "type": prim.GetTypeName(),
            "local_to_world": [[float(M[r][c]) for c in range(4)] for r in range(4)],
            "xform_ops": [(op.GetOpName(), _plain(op.Get())) for op in UsdGeom.Xformable(prim).GetOrderedXformOps()],
        })
    return stage_rec, meshes, chain


def mt_first(orig, dirn, V, T, chunk=256):
    """First positive hit distance along each ray (orig[i] + t*dirn[i])."""
    v0, v1, v2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    best = np.full(len(orig), np.inf)
    for s in range(0, len(T), chunk):
        ee1, ee2, vv0 = e1[s:s + chunk], e2[s:s + chunk], v0[s:s + chunk]
        pv = np.cross(dirn[:, None, :], ee2[None, :, :])
        det = np.einsum("rtf,rtf->rt", np.broadcast_to(ee1[None, :, :], pv.shape), pv)
        ok = np.abs(det) > 1e-15
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = orig[:, None, :] - vv0[None, :, :]
        u = np.einsum("rtf,rtf->rt", tv, pv) * inv
        qv = np.cross(tv, ee1[None, :, :])
        vv = (qv @ dirn[:, :, None])[:, :, 0] * inv
        t = np.einsum("rtf,rtf->rt", np.broadcast_to(ee2[None, :, :], qv.shape), qv) * inv
        hit = (ok & (u >= -1e-10) & (u <= 1 + 1e-10) &
               (vv >= -1e-10) & (u + vv <= 1 + 1e-10) & (t > 1e-10))
        if hit.any():
            best = np.minimum(best, np.where(hit, t, np.inf).min(axis=1))
    return best


def radial_slice(V, T, z, n_theta=N_THETA_PROFILE, cx=0.0, cy=0.0):
    """Inner surface radius seen from the axis at height z, sampled over n_theta directions."""
    th = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    d = np.stack([np.cos(th), np.sin(th), np.zeros(n_theta)], 1)
    o = np.stack([np.full(n_theta, cx), np.full(n_theta, cy), np.full(n_theta, z)], 1)
    t = mt_first(o, d, V, T)
    r = t[np.isfinite(t)]
    if len(r) == 0:
        return None
    return {
        "r_min": float(r.min()), "r_max": float(r.max()),
        "r_med": float(np.median(r)), "r_mean": float(r.mean()),
        "n_hit": int(len(r)),
        "theta_of_min": float(th[int(np.argmin(t))] if np.isfinite(t).any() else float("nan")),
    }


def profile_rows(V, T, zs, n_theta=N_THETA_PROFILE):
    rows = []
    for z in zs:
        s = radial_slice(V, T, z, n_theta)
        if s is None:
            rows.append({"z_mm": z * 1e3, "r_min_mm": None, "r_max_mm": None,
                         "r_med_mm": None, "n_hit": 0})
            continue
        rows.append({"z_mm": z * 1e3,
                     "r_min_mm": s["r_min"] * 1e3, "r_max_mm": s["r_max"] * 1e3,
                     "r_med_mm": s["r_med"] * 1e3, "r_mean_mm": s["r_mean"] * 1e3,
                     "n_hit": s["n_hit"]})
    return rows


def write_csv(path, rows, fields=None):
    if not rows:
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


# ---------------------------------------------------------------- hole analysis
def analyse_hole(hole_path, out_dir):
    stage, meshes, chain = load_meshes(hole_path)
    coll = [m for m in meshes if m["rec"]["collision_enabled"] is True]
    visual_only = [m for m in meshes if m["rec"]["collision_enabled"] is not True]
    if not coll:
        raise SystemExit("no physics:collisionEnabled mesh in %s" % hole_path)

    with open(os.path.join(out_dir, "hole_meshes.json"), "w", encoding="utf-8") as f:
        json.dump({"stage": stage, "meshes": [m["rec"] for m in meshes],
                   "xform_chain": chain,
                   "n_collision_meshes": len(coll),
                   "n_non_collision_meshes": len(visual_only),
                   "collision_and_visual_share_prim": (len(coll) == 1 and len(visual_only) == 0)},
                  f, indent=1)

    m = coll[0]
    V, T, z0, z1 = m["V"], m["T"], m["z0"], m["z1"]

    # --- bore floor / open-through test: straight down rays on the axis
    o = np.array([[0.0, 0.0, z1 + 0.002], [1e-4, 0.0, z1 + 0.002], [0.0, 1e-4, z1 + 0.002]])
    d = np.array([[0.0, 0.0, -1.0]] * 3)
    zs = []
    for i in range(3):
        tt = mt_first(o[i:i + 1], d[i:i + 1], V, T)
        zs.append(float((o[i, 2] - tt[0]) * 1e3) if np.isfinite(tt[0]) else None)
    bore_floor_z_mm = float(np.median([z for z in zs if z is not None])) if any(z is not None for z in zs) else None

    # --- coarse profile over the whole interior
    lo = (bore_floor_z_mm if bore_floor_z_mm is not None else z0 * 1e3) / 1e3
    coarse_zs = np.arange(lo + 0.05e-3, z1, 0.25e-3)
    coarse = profile_rows(V, T, coarse_zs, 180)
    write_csv(os.path.join(out_dir, "hole_profile_coarse.csv"), coarse)

    # --- fine profile over the last 2 mm (mouth / chamfer)
    fine_zs = np.arange(z1 - 2.0e-3, z1 - 0.001e-3, 0.010e-3)
    fine = profile_rows(V, T, fine_zs, N_THETA_PROFILE)
    write_csv(os.path.join(out_dir, "hole_profile_fine.csv"), fine)

    # --- vertex rings (independent of ray casting; needed by the chamfer analysis)
    r_xy = np.linalg.norm(V[:, :2], axis=1)
    key = np.round(np.stack([V[:, 2], r_xy], 1), 7)
    uniq, counts = np.unique(key, axis=0, return_counts=True)
    rings = [{"z_mm": float(u[0] * 1e3), "r_mm": float(u[1] * 1e3), "n_vertices": int(c)}
             for u, c in zip(uniq, counts)]
    rings.sort(key=lambda x: x["z_mm"])
    write_csv(os.path.join(out_dir, "hole_profile_vertices.csv"), rings)

    # --- cylinder section statistics (straight wall)
    cyl = [r for r in coarse if r["r_med_mm"] is not None
           and lo * 1e3 + 1.0 <= r["z_mm"] <= z1 * 1e3 - 2.0]
    r_wall_med = float(np.median([r["r_med_mm"] for r in cyl]))
    r_wall_min = float(np.min([r["r_min_mm"] for r in cyl]))
    r_wall_max = float(np.max([r["r_max_mm"] for r in cyl]))
    r_wall_inscribed = float(np.min([r["r_min_mm"] for r in cyl]))     # tightest physical wall
    r_wall_circum = float(np.max([r["r_max_mm"] for r in cyl]))

    # --- junction z: highest z whose median radius is still within tol of the wall
    tol = 0.0005  # 0.5 um
    junction_z_mm = None
    for r in fine:
        if r["r_med_mm"] is None:
            continue
        if abs(r["r_med_mm"] - r_wall_med) <= tol:
            junction_z_mm = r["z_mm"]
    if junction_z_mm is None:
        for r in reversed(coarse):
            if r["r_med_mm"] is not None and abs(r["r_med_mm"] - r_wall_med) <= tol:
                junction_z_mm = r["z_mm"]
                break

    # --- chamfer linear fit on the fine profile above the junction
    cham = [r for r in fine if junction_z_mm is not None and r["r_med_mm"] is not None
            and r["z_mm"] > junction_z_mm + 1e-3]
    fit = None
    if len(cham) >= 3:
        zz = np.array([r["z_mm"] for r in cham]) * 1e-3
        rr = np.array([r["r_med_mm"] for r in cham]) * 1e-3
        A = np.stack([zz, np.ones_like(zz)], 1)
        (a, b), res, *_ = np.linalg.lstsq(A, rr, rcond=None)
        pred = A @ np.array([a, b])
        fit = {
            "dr_dz": float(a),
            "chamfer_angle_from_axis_deg": float(np.degrees(np.arctan(a))),
            "intercept_mm": float(b * 1e3),
            "rms_residual_um": float(np.sqrt(np.mean((pred - rr) ** 2)) * 1e6),
            "n_samples": int(len(zz)),
            "z_range_mm": [float(zz.min() * 1e3), float(zz.max() * 1e3)],
            # intersection of the fit with the straight wall -> analytic junction
            "junction_from_fit_mm": float((r_wall_med * 1e-3 - b) / a * 1e3),
        }

    top = fine[-1]
    r_mouth = float(top["r_med_mm"]) if top["r_med_mm"] is not None else None
    r_mouth_vertex = None
    _ring_mouth = [x for x in rings if abs(x["z_mm"] - z1 * 1e3) < 1e-6 and x["n_vertices"] > 8]
    if _ring_mouth:
        r_mouth_vertex = float(max(x["r_mm"] for x in _ring_mouth))
    chamfer = {
        "junction_z_mm_measured": junction_z_mm,
        "mouth_z_mm": float(z1 * 1e3),
        "axial_depth_mm": (float(z1 * 1e3 - junction_z_mm) if junction_z_mm is not None else None),
        "radial_expansion_um": (float((r_mouth - r_wall_med) * 1e3) if r_mouth is not None else None),
        "r_at_mouth_mm_ray_at_0p01mm": r_mouth,
        "r_at_mouth_mm_vertex_ring": r_mouth_vertex,
        "radial_expansion_from_vertices_um": (float((r_mouth_vertex - r_wall_med) * 1e3) if r_mouth_vertex else None),
        "r_wall_med_mm": r_wall_med,
        "has_fillet": (bool(fit and fit["rms_residual_um"] > 1.0)),
        "junction_is_sharp_edge": (bool(fit and fit["rms_residual_um"] <= 1.0)),
        "fit": fit,
    }

    mouth_plane_ring = [x for x in rings if abs(x["z_mm"] - z1 * 1e3) < 1e-6]
    deep_rings = [x for x in rings if abs(x["z_mm"] - lo * 1e3) < 0.5]

    # --- height map of the block top surface vs radius (downward raycast from above the block)
    #     this is what a mis-aligned peg actually lands on.
    height_map = []
    for r_mm in [4.6, 4.9, 5.1, 5.4, 5.6, 6.0, 8.0, 10.0, 12.0, 14.0, 14.2, 14.4, 16.0, 19.0,
                 20.0, 20.9, 21.5, 25.0, 28.0, 30.0]:
        zhits = []
        for phi_deg in (0.0, 22.5, 45.0, 90.0, 135.0, 180.0):
            a = math.radians(phi_deg)
            o = np.array([[r_mm * 1e-3 * math.cos(a), r_mm * 1e-3 * math.sin(a), z1 + 0.005]])
            dd = np.array([[0.0, 0.0, -1.0]])
            t = mt_first(o, dd, V, T)
            if np.isfinite(t[0]):
                zhits.append(float((o[0, 2] - t[0]) * 1e3))
        height_map.append({"r_mm": r_mm,
                           "surface_z_mm_min": (min(zhits) if zhits else None),
                           "surface_z_mm_max": (max(zhits) if zhits else None),
                           "n_hit": len(zhits)})
    boss_top_rings = [x for x in rings if abs(x["z_mm"] - z1 * 1e3) < 1e-6 and x["n_vertices"] > 4]
    boss_outer = (float(max(x["r_mm"] for x in boss_top_rings)) if boss_top_rings else None)
    floor_rings = [x for x in rings if abs(x["z_mm"]) < 1e-6 and x["n_vertices"] > 4]
    ledge_outer = (float(max(x["r_mm"] for x in floor_rings)) if floor_rings else None)

    summary = {
        "asset": stage,
        "collision_prim": m["rec"]["prim_path"],
        "collision_prims": [x["rec"]["prim_path"] for x in coll],
        "non_collision_meshes": [x["rec"]["prim_path"] for x in visual_only],
        "collision_and_visual_share_prim": (len(coll) == 1 and len(visual_only) == 0),
        "collision_geometry_sha256": m["rec"]["geometry_sha256"],
        "collision_approximation": m["rec"]["approximation"],
        "physx_sdf_mesh_api": m["rec"]["physx_sdf_mesh_api"],
        "sdf_resolution": m["rec"]["sdf_resolution"],
        "contact_offset_mm": (float(m["rec"]["contact_offset"]) * 1e3 if m["rec"]["contact_offset"] is not None else None),
        "rest_offset_mm": (float(m["rec"]["rest_offset"]) * 1e3 if m["rec"]["rest_offset"] is not None else None),
        "z_range_mm": [float(z0 * 1e3), float(z1 * 1e3)],
        "bore_floor_z_mm": bore_floor_z_mm,
        "bore_open_through": bore_floor_z_mm is None,
        "bore_is_blind": bore_floor_z_mm is not None,
        "effective_bore_depth_mm": (float(z1 * 1e3 - bore_floor_z_mm) if bore_floor_z_mm is not None else None),
        "cylinder": {
            "z_window_mm": [lo * 1e3 + 1.0, float(z1 * 1e3 - 2.0)],
            "r_med_mm": r_wall_med,
            "r_min_inscribed_mm": r_wall_inscribed,
            "r_max_circumscribed_mm": r_wall_circum,
            "ro_um_within_slice": float((r_wall_max - r_wall_min) * 1e3),
            "diameter_med_mm": float(2 * r_wall_med),
            "implied_polygon_sides_from_roundness": (float(math.pi / math.acos(min(1.0, r_wall_inscribed / r_wall_circum))) if r_wall_circum > 0 else None),
        },
        "chamfer": chamfer,
        "mouth_plane_vertex_rings": mouth_plane_ring,
        "floor_vertex_rings": deep_rings,
        "boss_outer_radius_mm": boss_outer,
        "ledge_outer_radius_mm": ledge_outer,
        "height_map_block_top": height_map,
        "n_vertex_rings": len(rings),
        "n_vertices": int(len(V)),
        "n_triangles": int(len(T)),
    }
    return summary, rings, coarse, fine


# ---------------------------------------------------------------- peg analysis
def analyse_peg(peg_path, out_dir):
    stage, meshes, chain = load_meshes(peg_path)
    with open(os.path.join(out_dir, "peg_meshes.json"), "w", encoding="utf-8") as f:
        json.dump({"stage": stage, "meshes": [m["rec"] for m in meshes],
                   "xform_chain": chain}, f, indent=1)

    out = {"asset": stage, "meshes": {}}
    rows = []
    for m in meshes:
        tag = "collision" if m["rec"]["collision_enabled"] is True else "visual"
        V, T, z0, z1 = m["V"], m["T"], m["z0"], m["z1"]
        zs = np.arange(z0 + 0.0005e-3, z1, 0.05e-3)
        prof = profile_rows(V, T, zs, 180)
        for r in prof:
            r["mesh"] = tag
            r["prim_path"] = m["rec"]["prim_path"]
        rows.extend(prof)
        valid = [r for r in prof if r["r_med_mm"] is not None]
        r_body = float(np.median([r["r_med_mm"] for r in valid if z0 * 1e3 + 1.0 <= r["z_mm"] <= z1 * 1e3 - 1.0]))
        r_max = float(max(r["r_max_mm"] for r in valid))
        r_min_tip = float(valid[0]["r_med_mm"])
        # tip chamfer: where does r(z) reach the body radius, measuring from z0
        reach = [r["z_mm"] for r in valid if r["r_med_mm"] >= r_body - 0.001]
        reach_top = [r["z_mm"] for r in reversed(valid) if r["r_med_mm"] >= r_body - 0.001]
        tip_chamfer_axial = (float(reach[0] - z0 * 1e3) if reach else None)
        top_chamfer_axial = (float(z1 * 1e3 - reach_top[0]) if reach_top else None)
        out["meshes"][tag] = {
            "prim_path": m["rec"]["prim_path"],
            "collision_enabled": m["rec"]["collision_enabled"],
            "geometry_sha256": m["rec"]["geometry_sha256"],
            "z_range_mm": [float(z0 * 1e3), float(z1 * 1e3)],
            "length_mm": float((z1 - z0) * 1e3),
            "r_body_med_mm": r_body,
            "diameter_body_mm": float(2 * r_body),
            "r_max_over_surface_mm": r_max,
            "diameter_max_mm": float(2 * r_max),
            "r_at_tip_slice_mm": r_min_tip,
            "tip_chamfer_axial_mm": tip_chamfer_axial,
            "tip_chamfer_radial_um": (float((r_body - r_min_tip) * 1e3) if r_min_tip is not None else None),
            "tip_chamfer_angle_from_axis_deg": (float(np.degrees(np.arctan((r_body - r_min_tip) / tip_chamfer_axial))) if tip_chamfer_axial else None),
            "top_chamfer_axial_mm": top_chamfer_axial,
            "n_points": m["rec"]["n_points"], "n_triangles": m["rec"]["n_triangles"],
            "contact_offset_mm": (float(m["rec"]["contact_offset"]) * 1e3 if m["rec"]["contact_offset"] is not None else None),
            "rest_offset_mm": (float(m["rec"]["rest_offset"]) * 1e3 if m["rec"]["rest_offset"] is not None else None),
            "approximation": m["rec"]["approximation"],
            "physx_sdf_mesh_api": m["rec"]["physx_sdf_mesh_api"],
        }
    write_csv(os.path.join(out_dir, "peg_profile.csv"), rows)
    return out


# ---------------------------------------------------------------- frames
def mouth_frame(hole_path):
    """Local coordinate system of the mouth contact face, in the hole body frame and world."""
    st = Usd.Stage.Open(hole_path)
    chain = []
    for prim in Usd.PrimRange(st.GetPseudoRoot()):
        if not prim.IsA(UsdGeom.Xformable):
            continue
        M = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        chain.append((str(prim.GetPath()), M))
    # mouth plane z comes from the mesh bounds; recompute cheaply
    z1 = None
    mesh_path = None
    for prim in Usd.PrimRange(st.GetPseudoRoot()):
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
            M = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            V = (pts @ M[:3, :3].T) + M[:3, 3]
            z1 = float(V[:, 2].max())
            mesh_path = str(prim.GetPath())
    return {
        "asset_root_prim": chain[0][0] if chain else None,
        "mesh_prim": mesh_path,
        "mouth_plane_z_in_asset_frame_mm": float(z1 * 1e3) if z1 is not None else None,
        "frame_definition": (
            "origin = hole axis intersected with the mouth plane (asset-local z = mouth z); "
            "z_hat = +hole axis pointing OUT of the hole (= asset-local +Z); "
            "x_hat, y_hat = any orthonormal pair in the mouth plane. "
            "The env's action reference frame fixed_pos_obs_frame is exactly this origin "
            "(fixed_pos + height*axis, height=0.025, base_height=0)."),
        "asset_frame_axes": {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]},
        "world_frame_axes_note": ("the FixedAsset spawn applies the episode pose "
                                  "(pos, yaw-only rotation from fixed_asset_init_orn_range_deg=360); "
                                  "roll/pitch of the hole are exactly 0 in factory_env.randomize_initial_state"),
        "xform_chain": [{"prim_path": p, "local_to_world": M.tolist()} for p, M in chain],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hole", required=True)
    ap.add_argument("--peg", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    hole_sum, rings, coarse, fine = analyse_hole(args.hole, args.out_dir)
    peg_sum = analyse_peg(args.peg, args.out_dir)
    frames = mouth_frame(args.hole)

    # --- clearance between the peg body and the hole cylinder
    peg = peg_sum["meshes"].get("collision") or peg_sum["meshes"].get("visual")
    r_peg = peg["r_body_med_mm"]
    cyl = hole_sum["cylinder"]
    clearance = {
        "r_peg_body_mm": r_peg,
        "r_hole_wall_med_mm": cyl["r_med_mm"],
        "radial_clearance_med_um": float((cyl["r_med_mm"] - r_peg) * 1e3),
        "radial_clearance_min_um": float((cyl["r_min_inscribed_mm"] - r_peg) * 1e3),
        "radial_clearance_max_um": float((cyl["r_max_circumscribed_mm"] - r_peg) * 1e3),
        "diametral_clearance_med_um": float((cyl["r_med_mm"] - r_peg) * 2e3),
        "contact_offset_sum_mm": ((hole_sum["contact_offset_mm"] or 0.0) + (peg["contact_offset_mm"] or 0.0)),
        "note": ("radial clearance is what limits lateral misalignment; the diametral value is exactly twice it"),
    }
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tool": "pxr + private Moller-Trumbore ray caster; no Isaac app, no PhysX, no GPU",
        "hole": hole_sum,
        "peg": peg_sum,
        "clearance": clearance,
        "mouth_frame": frames,
        "n_theta_profile": N_THETA_PROFILE,
    }
    with open(os.path.join(args.out_dir, "geometry_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=str)
    with open(os.path.join(args.out_dir, "sha256_assets.json"), "w", encoding="utf-8") as f:
        json.dump({"hole": {"path": args.hole, "sha256": hole_sum["asset"]["sha256"],
                            "bytes": hole_sum["asset"]["bytes"]},
                   "peg": {"path": args.peg, "sha256": peg_sum["asset"]["sha256"],
                           "bytes": peg_sum["asset"]["bytes"]}}, f, indent=1)
    print(json.dumps({"ok": True, "out_dir": args.out_dir,
                      "r_wall_med_mm": hole_sum["cylinder"]["r_med_mm"],
                      "chamfer": hole_sum["chamfer"],
                      "peg_r_body_mm": r_peg,
                      "radial_clearance_med_um": clearance["radial_clearance_med_um"]}, indent=1))


if __name__ == "__main__":
    main()
