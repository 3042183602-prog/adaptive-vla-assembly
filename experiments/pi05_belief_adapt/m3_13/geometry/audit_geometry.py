#!/usr/bin/env python3
"""M3.13 geometry audit: independent USD triangle-mesh metrology.

No Isaac Sim app / PhysX runtime is used.  Every number here comes from the
authored UsdGeom.Mesh points/faces through a private Moller-Trumbore ray caster.
Visual and collision meshes are measured separately.

Command (on m361-lab):
  /home/student4/IsaacLab/env_isaaclab/bin/python audit_geometry.py \
      --root /home/student4/experiments/pi05_belief_adapt \
      --registry /home/student4/results/stage0/registry/environments.json \
      --out /home/student4/results/m3_13_vla_closed_loop/geometry_audit.json \
      --csv-dir /home/student4/results/m3_13_vla_closed_loop/geometry_csv

Coordinate convention: Factory assets author metre-valued points even though
their stage declares metersPerUnit=0.01.  The task cfg's peg diameter (7.986 mm)
matches the point extents exactly, so points are interpreted as metres.  The
stale metersPerUnit metadata is reported but not used to rescale.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
from pxr import Usd, UsdGeom

PEG_PATH_DEFAULT = "/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_peg_8mm.usd"
ORIG_HOLE_DEFAULT = "/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_hole_8mm.usd"
N_THETA = 96
N_Z = 57
EPS = 1e-12


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError("not JSON serializable: %r" % (type(o),))


def geometry_hash(V, T):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(V, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(T, dtype="<i8").tobytes())
    return h.hexdigest()


def approx(prim, name='physics:approximation'):
    a = prim.GetAttribute(name)
    return str(a.Get()) if a and a.IsValid() and a.Get() is not None else None


def float_attr(prim, name):
    a = prim.GetAttribute(name)
    return float(a.Get()) if a and a.IsValid() and a.Get() is not None else None


def int_attr(prim, name):
    a = prim.GetAttribute(name)
    return int(a.Get()) if a and a.IsValid() and a.Get() is not None else None


def bool_attr(prim, name):
    a = prim.GetAttribute(name)
    return bool(a.Get()) if a and a.IsValid() and a.Get() is not None else None


def load_hole(path):
    st = Usd.Stage.Open(path)
    meshes = []
    for p in Usd.PrimRange(st.GetPseudoRoot()):
        if not p.IsA(UsdGeom.Mesh):
            continue
        m = UsdGeom.Mesh(p)
        pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
        fv = np.asarray(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        M = np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        V = (pts @ M[:3, :3].T) + M[:3, 3]
        tris = []
        k = 0
        for c in fc:
            idx = fv[k:k + c]
            k += c
            for j in range(1, c - 1):
                tris.append([idx[0], idx[j], idx[j + 1]])
        T = np.asarray(tris, dtype=np.int64)
        enabled = bool_attr(p, "physics:collisionEnabled")
        api = list(p.GetAppliedSchemas())
        api_meta = p.GetMetadata("apiSchemas")
        meta_items = []
        if api_meta:
            try:
                meta_items = list(api_meta.GetAddedOrExplicitItems())
            except Exception:
                meta_items = []
        api_all = sorted(set(str(x) for x in api) | set(str(x) for x in meta_items))
        rec = {
            "prim_path": str(p.GetPath()),
            "collision_enabled": enabled,
            "role": "collision" if enabled else "visual",
            "visibility": str(UsdGeom.Imageable(p).GetVisibilityAttr().Get()),
            "purpose": str(UsdGeom.Imageable(p).GetPurposeAttr().Get()),
            "n_points": int(len(pts)),
            "n_faces": int(len(fc)),
            "n_triangles": int(len(T)),
            "local_to_world": [[float(M[r][c]) for c in range(4)] for r in range(4)],
            "geometry_sha256": geometry_hash(V, T),
            "bounds_mm": {
                "x": [float(V[:, 0].min() * 1000), float(V[:, 0].max() * 1000)],
                "y": [float(V[:, 1].min() * 1000), float(V[:, 1].max() * 1000)],
                "z": [float(V[:, 2].min() * 1000), float(V[:, 2].max() * 1000)],
            },
            "physics": {
                "approximation": approx(p),
                "api_schemas": api,
                "api_schemas_metadata": api_all,
                "physx_sdf_mesh_api": "PhysxSDFMeshCollisionAPI" in api_all,
                "sdf_resolution": int_attr(p, "physxSDFMeshCollision:sdfResolution"),
                "sdf_margin": float_attr(p, "physxSDFMeshCollision:sdfMargin"),
                "contact_offset": float_attr(p, "physxCollision:contactOffset"),
                "rest_offset": float_attr(p, "physxCollision:restOffset"),
            },
        }
        meshes.append({"rec": rec, "V": V, "T": T, "z0": float(V[:, 2].min()), "z1": float(V[:, 2].max())})
    return {
        "path": path,
        "sha256": sha256_bytes(open(path, "rb").read()),
        "bytes": os.path.getsize(path),
        "default_prim": str(st.GetDefaultPrim().GetPath()) if st.GetDefaultPrim() else None,
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(st)),
        "up_axis": str(UsdGeom.GetStageUpAxis(st)),
        "meshes": meshes,
    }


def mt_first(orig, dirn, V, T, chunk=384):
    """First positive hit distance for each ray."""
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
        best = np.minimum(best, np.where(hit, t, np.inf).min(axis=1))
    return best


def mt_all(orig, dirn, V, T, chunk=384):
    """All positive hit distances for each ray, sorted."""
    v0, v1, v2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    rows = [[] for _ in range(len(orig))]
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
        rr, cc = np.where(hit)
        if len(rr):
            for r, c in zip(rr, cc):
                rows[r].append(float(t[r, c]))
    return [np.sort(np.unique(np.asarray(x, dtype=float))) for x in rows]


def axial_openness(mesh):
    V, T = mesh["V"], mesh["T"]
    z0, z1 = mesh["z0"], mesh["z1"]
    o = np.array([[0.0, 0.0, z1 + 0.002], [0.0001, 0.0, z1 + 0.002], [0.0, 0.0001, z1 + 0.002]])
    d = np.array([[0.0, 0.0, -1.0]] * 3)
    hits = mt_all(o, d, V, T)
    zs = [float((z1 + 0.002) - h[0]) * 1000 for h in hits if len(h)]
    zs_deep = [float((z1 + 0.002) - h[-1]) * 1000 for h in hits if len(h)]
    if zs:
        floor = float(np.median(zs))
        return {"open_through": False, "bore_floor_z_mm": floor,
                "first_hit_z_mm": zs, "deepest_hit_z_mm": zs_deep,
                "n_hits": [int(len(h)) for h in hits]}
    return {"open_through": True, "bore_floor_z_mm": float(z0 * 1000),
            "first_hit_z_mm": [None] * 3, "deepest_hit_z_mm": [None] * 3,
            "n_hits": [0, 0, 0]}


def radial_profile(mesh, floor_z_mm, n_theta=N_THETA, n_z=N_Z):
    V, T = mesh["V"], mesh["T"]
    z0, z1 = mesh["z0"], mesh["z1"]
    lo = max(z0, floor_z_mm / 1000.0)
    zs = np.linspace(lo + 0.05e-3, z1 - 0.02e-3, n_z)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    d = np.stack([np.cos(th), np.sin(th), np.zeros(n_theta)], 1)
    rows = []
    for z in zs:
        o = np.stack([np.zeros(n_theta), np.zeros(n_theta), np.full(n_theta, z)], 1)
        t = mt_first(o, d, V, T)
        rr = np.where(np.isfinite(t), t, np.nan)
        good = rr[np.isfinite(rr)]
        if len(good) == 0:
            rows.append({"z_mm": float(z * 1000), "r_min_mm": None, "r_max_mm": None,
                         "r_med_mm": None, "r_mean_mm": None, "n_hit": 0})
            continue
        rows.append({"z_mm": float(z * 1000),
                     "r_min_mm": float(good.min() * 1000),
                     "r_max_mm": float(good.max() * 1000),
                     "r_med_mm": float(np.median(good) * 1000),
                     "r_mean_mm": float(good.mean() * 1000),
                     "n_hit": int(len(good))})
    return rows


def summarize_hole(mesh, prof, floor_z_mm, peg):
    z0, z1 = mesh["z0"], mesh["z1"]
    valid = [r for r in prof if r["r_min_mm"] is not None]
    # straight bore section: no mouth chamfer, no bottom floor/cap influence
    straight = [r for r in valid if z0 + 0.3e-3 <= r["z_mm"] / 1000.0 <= z1 - 1.5e-3]
    if not straight:
        straight = valid
    # The last 1.5 mm is where the profile generator puts the mouth chamfer.
    top = [r for r in valid if r["z_mm"] / 1000.0 >= z1 - 1.5e-3]
    mouth_row = min(valid, key=lambda r: abs(r["z_mm"] - (z1 * 1000 - 0.002)))
    mid_row = min(valid, key=lambda r: abs(r["z_mm"] - 11.0))
    vmin = min(r["r_max_mm"] for r in straight)
    vmax = max(r["r_max_mm"] for r in straight)
    vmean = float(np.mean([r["r_max_mm"] for r in straight]))
    wmin = min(r["r_min_mm"] for r in straight)
    wmed = float(np.mean([r["r_med_mm"] for r in straight]))
    all_min = min(r["r_min_mm"] for r in valid)
    all_max = max(r["r_max_mm"] for r in valid)
    # mouth chamfer slope: maximum local dr/dz in the top 1.5 mm (the fitted
    # 1.5 mm average under-reports a 1 mm chamfer followed by a flat land).
    zt = np.array([r["z_mm"] for r in top])
    rt = np.array([r["r_med_mm"] for r in top])
    if len(zt) >= 2:
        slope = float(np.max(np.abs(np.diff(rt) / np.diff(zt))))
    else:
        slope = 0.0
    # taper fit over the straight section
    zs = np.array([r["z_mm"] for r in straight])
    rs = np.array([r["r_med_mm"] for r in straight])
    taper = float(np.polyfit(zs, rs, 1)[0]) if len(zs) >= 2 else 0.0
    # Extrapolate the last two sampled sections to the actual mouth plane z1.
    zlast = valid[-1]["z_mm"]
    zprev = valid[-2]["z_mm"]
    v_slope = (valid[-1]["r_max_mm"] - valid[-2]["r_max_mm"]) / (zlast - zprev)
    w_slope = (valid[-1]["r_med_mm"] - valid[-2]["r_med_mm"]) / (zlast - zprev)
    vmax_mouth = valid[-1]["r_max_mm"] + v_slope * (z1 * 1000 - zlast)
    wmed_mouth = valid[-1]["r_med_mm"] + w_slope * (z1 * 1000 - zlast)
    all_max = max(all_max, vmax_mouth)
    roundness = max(r["r_max_mm"] - r["r_min_mm"] for r in valid)
    peg_r = peg["r_straight_mean_mm"]
    peg_r_max = peg["r_max_mm"]
    return {
        "z0_mm": float(z0 * 1000), "z1_mm": float(z1 * 1000),
        "block_depth_mm": float((z1 - z0) * 1000),
        "bore_floor_z_mm": float(floor_z_mm),
        "bore_depth_from_mouth_mm": float(z1 * 1000 - floor_z_mm),
        "r_straight_vertex_min_mm": float(vmin),
        "r_straight_vertex_mean_mm": float(vmean),
        "r_straight_vertex_max_mm": float(vmax),
        "r_straight_wall_min_mm": float(wmin),
        "r_straight_wall_mean_mm": float(wmed),
        "r_mid_vertex_mm": float(mid_row["r_max_mm"]),
        "r_mid_wall_mm": float(mid_row["r_med_mm"]),
        "r_mouth_vertex_mm": float(vmax_mouth),
        "r_mouth_wall_mm": float(wmed_mouth),
        "r_all_min_mm": float(all_min),
        "r_all_max_mm": float(all_max),
        "d_straight_vertex_min_mm": float(2 * vmin),
        "d_straight_vertex_max_mm": float(2 * vmax),
        "d_straight_wall_min_mm": float(2 * wmin),
        "d_all_min_mm": float(2 * all_min),
        "d_all_max_mm": float(2 * all_max),
        "roundness_span_um": float(roundness * 1000),
        "mouth_slope_mm_per_mm": slope,
        "mouth_angle_deg": float(math.degrees(math.atan(abs(slope)))),
        "taper_um_per_mm": float(taper * 1000),
        "taper_total_um_over_28mm": float(taper * 28 * 1000),
        "n_z": len(valid), "n_theta": N_THETA,
        "clearance_nominal_radial_um": float((vmean - peg_r) * 1000),
        "clearance_nominal_diametral_um": float((2 * vmean - 2 * peg_r) * 1000),
        "clearance_min_radial_um": float((wmin - peg_r_max) * 1000),
        "clearance_min_diametral_um": float((2 * wmin - 2 * peg_r_max) * 1000),
        "clearance_mid_radial_um": float((mid_row["r_med_mm"] - peg_r) * 1000),
        "clearance_mid_diametral_um": float((2 * mid_row["r_med_mm"] - 2 * peg_r) * 1000),
        "clearance_mouth_radial_um": float((wmed_mouth - peg_r) * 1000),
        "clearance_mouth_diametral_um": float((2 * wmed_mouth - 2 * peg_r) * 1000),
        "clearance_all_min_radial_um": float((all_min - peg_r_max) * 1000),
        "clearance_all_max_radial_um": float((all_max - peg_r) * 1000),
        "profile": prof,
    }


def peg_geometry(path):
    st = Usd.Stage.Open(path)
    p = next(p for p in Usd.PrimRange(st.GetPseudoRoot()) if p.IsA(UsdGeom.Mesh))
    m = UsdGeom.Mesh(p)
    V = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
    z = V[:, 2]
    order = np.argsort(z)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if abs(z[i] - z[cur[-1]]) <= 1e-7:
            cur.append(i)
        else:
            groups.append(cur); cur = [i]
    groups.append(cur)
    rings = []
    for g in groups:
        P = V[g]
        r = np.hypot(P[:, 0], P[:, 1])
        rings.append({
            "z_mm": float(z[g].mean() * 1000), "n": int(len(g)),
            "r_min_mm": float(r.min() * 1000), "r_max_mm": float(r.max() * 1000),
            "r_mean_mm": float(r.mean() * 1000),
            "cx_um": float(P[:, 0].mean() * 1e6), "cy_um": float(P[:, 1].mean() * 1e6),
        })
    straight = [r for r in rings if 0.4 <= r["z_mm"] <= 49.6]
    rmean = float(np.mean([r["r_mean_mm"] for r in straight]))
    rmax = float(max(r["r_max_mm"] for r in rings))
    rmin = float(min(r["r_min_mm"] for r in rings if r["r_min_mm"] > 1e-6))
    centers = np.array([[r["cx_um"], r["cy_um"]] for r in rings])
    conc = float(np.max(np.hypot(centers[:, 0], centers[:, 1])))
    # end chamfers: first/last ring vs straight radius
    bottom = rings[0]
    top = rings[-1]
    chamfer_h = float(rings[1]["z_mm"] - bottom["z_mm"])
    chamfer_rad = float(rings[1]["r_max_mm"] - bottom["r_max_mm"])
    return {
        "path": path, "sha256": sha256_bytes(open(path, "rb").read()),
        "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(st)),
        "up_axis": str(UsdGeom.GetStageUpAxis(st)),
        "n_points": int(len(V)), "n_rings": len(rings), "rings": rings,
        "length_mm": float((z.max() - z.min()) * 1000),
        "diameter_max_mm": float(2 * rmax), "diameter_min_mm": float(2 * rmin),
        "diameter_straight_mean_mm": float(2 * rmean),
        "r_straight_mean_mm": rmean, "r_max_mm": rmax, "r_min_mm": rmin,
        "concentricity_um": conc,
        "roundness_span_um": float(max(r["r_max_mm"] - r["r_min_mm"] for r in straight) * 1000),
        "bottom": {"z_mm": bottom["z_mm"], "rim_radius_mm": bottom["r_max_mm"],
                   "chamfer_axial_mm": chamfer_h, "chamfer_radial_mm": chamfer_rad,
                   "chamfer_angle_deg": float(math.degrees(math.atan2(chamfer_rad, chamfer_h)))},
        "top": {"z_mm": top["z_mm"], "rim_radius_mm": top["r_max_mm"],
                "chamfer_axial_mm": float(top["z_mm"] - rings[-2]["z_mm"]),
                "chamfer_radial_mm": float(top["r_max_mm"] - rings[-2]["r_max_mm"]),
                "chamfer_angle_deg": float(math.degrees(math.atan2(top["r_max_mm"] - rings[-2]["r_max_mm"],
                                                                   top["z_mm"] - rings[-2]["z_mm"])))},
        "cross_section_radius_mm": [
            {"z_mm": 0.0, "r_mm": bottom["r_max_mm"]},
            {"z_mm": 0.25, "r_mm": (bottom["r_max_mm"] + rings[1]["r_max_mm"]) / 2},
            {"z_mm": 0.5, "r_mm": rings[1]["r_max_mm"]},
            {"z_mm": 25.0, "r_mm": rmean},
            {"z_mm": 49.5, "r_mm": rings[-2]["r_max_mm"]},
            {"z_mm": 50.0, "r_mm": top["r_max_mm"]},
        ],
    }


def continuity(mesh, summary, n_theta=N_THETA):
    V, T = mesh["V"], mesh["T"]
    z0, z1 = mesh["z0"], mesh["z1"]
    floor = summary["bore_floor_z_mm"]
    base = summary["r_straight_wall_min_mm"]
    radii = [0.0, 0.5, 1.0, 2.0, 3.0, 3.5, 3.9,
             base - 0.05, base - 0.01, base - 0.002, base,
             base + 0.002, base + 0.01, base + 0.05,
             summary["r_mouth_wall_mm"] - 0.05, summary["r_mouth_wall_mm"] - 0.002,
             summary["r_mouth_wall_mm"] + 0.01]
    radii = sorted(set(round(float(r), 6) for r in radii if r >= 0))
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    o = np.stack([np.broadcast_to(np.zeros(n_theta), (len(radii), n_theta)).reshape(-1),
                  np.broadcast_to(np.zeros(n_theta), (len(radii), n_theta)).reshape(-1),
                  np.full(len(radii) * n_theta, z1 + 0.002)], 1)
    # radii are mm -> m; theta varies fastest
    rr = np.repeat(np.asarray(radii), n_theta)
    tt = np.tile(th, len(radii))
    o[:, 0] = rr / 1000.0 * np.cos(tt)
    o[:, 1] = rr / 1000.0 * np.sin(tt)
    d = np.tile(np.array([0.0, 0.0, -1.0]), (len(o), 1))
    hits = mt_all(o, d, V, T)
    rays = []
    for i, (r_mm, theta) in enumerate(zip(rr, tt)):
        h = hits[i]
        zs = (z1 + 0.002 - h) * 1000 if len(h) else np.array([])
        first = float(zs.max()) if len(zs) else None
        deep = float(zs.min()) if len(zs) else None
        rays.append({
            "r_mm": float(r_mm), "theta_deg": float(math.degrees(theta)),
            "n_hits": int(len(zs)),
            "first_hit_z_mm": first,
            "deepest_hit_z_mm": deep,
            "open_through": bool(len(zs) == 0),
            "passes_bore_floor": bool(len(zs) == 0 or (first is not None and first < floor + 0.02)),
        })
    by_r = {}
    for r in radii:
        sub = [x for x in rays if abs(x["r_mm"] - r) < 1e-9]
        by_r[str(r)] = {
            "n_rays": len(sub),
            "n_open_through": int(sum(x["open_through"] for x in sub)),
            "n_passes_bore_floor": int(sum(x["passes_bore_floor"] for x in sub)),
            "n_blocked_at_mouth": int(sum((not x["open_through"]) and x["first_hit_z_mm"] is not None and x["first_hit_z_mm"] > z1 * 1000 - 0.1 for x in sub)),
            "first_hit_z_min_mm": float(min(x["first_hit_z_mm"] for x in sub if x["first_hit_z_mm"] is not None)) if any(x["first_hit_z_mm"] is not None for x in sub) else None,
            "first_hit_z_max_mm": float(max(x["first_hit_z_mm"] for x in sub if x["first_hit_z_mm"] is not None)) if any(x["first_hit_z_mm"] is not None for x in sub) else None,
            "deepest_hit_z_min_mm": float(min(x["deepest_hit_z_mm"] for x in sub if x["deepest_hit_z_mm"] is not None)) if any(x["deepest_hit_z_mm"] is not None for x in sub) else None,
        }
    pass_r = [r for r in radii if by_r[str(r)]["n_passes_bore_floor"] == n_theta]
    blocked_r = [r for r in radii if by_r[str(r)]["n_blocked_at_mouth"] > 0]
    return {"z_start_mm": float((z1 + 0.002) * 1000), "z_bottom_mm": float(z0 * 1000),
            "bore_floor_z_mm": floor, "radii_mm": radii, "by_radius": by_r,
            "r_all_96_pass_max_mm": float(max(pass_r)) if pass_r else None,
            "r_first_blocked_mouth_mm": float(min(blocked_r)) if blocked_r else None,
            "rays": rays}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/student4/experiments/pi05_belief_adapt")
    ap.add_argument("--registry", default="/home/student4/results/stage0/registry/environments.json")
    ap.add_argument("--peg", default=PEG_PATH_DEFAULT)
    ap.add_argument("--original-hole", default=ORIG_HOLE_DEFAULT)
    ap.add_argument("--out", default="/home/student4/results/m3_13_vla_closed_loop/geometry_audit.json")
    ap.add_argument("--csv-dir", default="/home/student4/results/m3_13_vla_closed_loop/geometry_csv")
    ap.add_argument("--only", default="", help="comma-separated asset-id substrings; empty = all")
    ap.add_argument("--skip-continuity", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.csv_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    peg = peg_geometry(args.peg)
    registry = json.load(open(args.registry, encoding="utf-8"))
    assets = []

    def add_asset(asset_id, group, path, meta=None):
        rec = load_hole(path)
        rec["asset_id"] = asset_id
        rec["group"] = group
        rec["meta"] = meta or {}
        assets.append(rec)
        return rec

    add_asset("ORIGINAL_FACTORY", "original", args.original_hole)
    for lvl in ("tight", "nominal", "loose"):
        add_asset("FROZEN_" + lvl.upper(), "frozen",
                  os.path.join(args.root, "t2_1_pilot/assets/frozen/hole_pilot_%s.usd" % lvl))
    for lvl in ("tight", "nominal", "loose"):
        add_asset("FACTORY_TOPOLOGY_" + lvl.upper(), "factory_topology",
                  os.path.join(args.root, "t2_1_pilot/assets/factory/hole_factory_%s.usd" % lvl))
    for row in registry["environments"]:
        add_asset(row["env_id"], "stage0", row["usd_path"], meta=row)

    if args.only:
        needles = [s.strip() for s in args.only.split(",") if s.strip()]
        assets = [a for a in assets if any(n in a["asset_id"] for n in needles)]
        print("FILTER", [a["asset_id"] for a in assets])

    cache = {}
    for a in assets:
        a["roles"] = {}
        for m in a["meshes"]:
            role = m["rec"]["role"]
            gh = m["rec"]["geometry_sha256"]
            if gh not in cache:
                op = axial_openness(m)
                prof = radial_profile(m, op["bore_floor_z_mm"])
                sumry = summarize_hole(m, prof, op["bore_floor_z_mm"], peg)
                cache[gh] = {"openness": op, "summary": sumry}
            c = cache[gh]
            a["roles"].setdefault(role, []).append({
                "prim_path": m["rec"]["prim_path"],
                "n_points": m["rec"]["n_points"],
                "n_triangles": m["rec"]["n_triangles"],
                "visibility": m["rec"]["visibility"],
                "purpose": m["rec"]["purpose"],
                "physics": m["rec"]["physics"],
                "openness": c["openness"],
                "summary": c["summary"],
            })
        # For a single visual+collision mesh, expose the same data under both roles.
        if not a["roles"].get("visual") and a["roles"].get("collision"):
            a["roles"]["visual"] = a["roles"]["collision"]
            a["visual_equals_collision_prim"] = True
        if not a["roles"].get("collision") and a["roles"].get("visual"):
            a["roles"]["collision"] = a["roles"]["visual"]
            a["collision_equals_visual_prim"] = True
        # delta between the first visual and first collision
        if a["roles"].get("visual") and a["roles"].get("collision"):
            v = a["roles"]["visual"][0]["summary"]
            c = a["roles"]["collision"][0]["summary"]
            a["visual_collision_delta"] = {
                "straight_radial_um": float(v["clearance_nominal_radial_um"] - c["clearance_nominal_radial_um"]),
                "mid_radial_um": float(v["clearance_mid_radial_um"] - c["clearance_mid_radial_um"]),
                "mouth_radial_um": float(v["clearance_mouth_radial_um"] - c["clearance_mouth_radial_um"]),
                "bore_floor_delta_mm": float(v["bore_floor_z_mm"] - c["bore_floor_z_mm"]),
                "same_prim": bool(a.get("visual_equals_collision_prim", False)),
            }

    # Continuity for the four required assets (plus frozen nominal/loose for context).
    cont_ids = ["ORIGINAL_FACTORY", "FROZEN_TIGHT", "L700_S0", "L020_S0",
                "FROZEN_NOMINAL", "FROZEN_LOOSE", "FACTORY_TOPOLOGY_TIGHT"]
    continuity_out = {}
    by_id = {a["asset_id"]: a for a in assets}
    if args.skip_continuity:
        cont_ids = []
    for aid in cont_ids:
        if aid not in by_id:
            continue
        a = by_id[aid]
        collision = a["roles"]["collision"][0]
        # re-load the mesh object for continuity (cache has geometry, but not V/T)
        rec = load_hole(a["path"])
        m = next((x for x in rec["meshes"] if x["rec"]["prim_path"] == collision["prim_path"]), None)
        if m is None:
            continue
        continuity_out[aid] = continuity(m, collision["summary"])

    cont_csv = os.path.join(args.csv_dir, "geometry_continuity_rays.csv")
    with open(cont_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["asset_id", "r_mm", "theta_deg", "n_hits", "first_hit_z_mm",
                    "deepest_hit_z_mm", "open_through", "passes_bore_floor"])
        for aid, c in continuity_out.items():
            for x in c["rays"]:
                w.writerow([aid, round(x["r_mm"], 6), round(x["theta_deg"], 4),
                            x["n_hits"], x["first_hit_z_mm"], x["deepest_hit_z_mm"],
                            x["open_through"], x["passes_bore_floor"]])
    for c in continuity_out.values():
        c["rays_count"] = len(c["rays"])
        c["rays_csv"] = cont_csv
        del c["rays"]

    # Drop the heavy V/T arrays before JSON; meshes are represented by their metadata.
    for a in assets:
        a["meshes"] = [m["rec"] for m in a["meshes"]]

    # Registry consistency, using both the authored vertex radii and the ray-cast wall.
    stage_rows = []
    for a in assets:
        if a["group"] != "stage0":
            continue
        row = a["meta"]
        s = a["roles"]["collision"][0]["summary"]
        # The registry's radius_profile uses ring vertices (circumradius).
        vertex = {
            "clearance_um": float((s["r_mid_vertex_mm"] - peg["r_straight_mean_mm"]) * 1000),
            "working_clearance_um": float((s["r_straight_vertex_mean_mm"] - peg["r_straight_mean_mm"]) * 1000),
            "min_clearance_um": float((s["r_straight_vertex_min_mm"] - peg["r_straight_mean_mm"]) * 1000),
            "mouth_clearance_um": float((s["r_mouth_vertex_mm"] - peg["r_straight_mean_mm"]) * 1000),
            "max_clearance_um": float((s["r_all_max_mm"] - peg["r_straight_mean_mm"]) * 1000),
        }
        wall = {
            "clearance_um": float(s["clearance_mid_radial_um"]),
            "working_clearance_um": float((s["r_straight_wall_mean_mm"] - peg["r_straight_mean_mm"]) * 1000),
            "min_clearance_um": float(s["clearance_min_radial_um"]),
            "mouth_clearance_um": float(s["clearance_mouth_radial_um"]),
            "max_clearance_um": float(s["clearance_all_max_radial_um"]),
        }
        reg = {k: float(row[k]) for k in ("clearance_um", "working_clearance_um", "min_clearance_um",
                                          "mouth_clearance_um", "max_clearance_um")}
        stage_rows.append({
            "env_id": row["env_id"], "level_um": row["level_um"], "combo_index": row["combo_index"],
            "taper_um": row["taper_um"], "chamfer_frac": row["chamfer_frac"],
            "friction": row["friction"], "mount_tilt_deg": row["mount_tilt_deg"],
            "registry": reg, "measured_vertex": vertex, "measured_wall": wall,
            "dev_vertex_um": {k: float(vertex[k] - reg[k]) for k in reg},
            "dev_wall_um": {k: float(wall[k] - reg[k]) for k in reg},
            "registry_r_min_mm": row["r_min_mm"], "measured_r_min_vertex_mm": s["r_straight_vertex_min_mm"],
        })

    devs_v = [abs(x) for r in stage_rows for x in r["dev_vertex_um"].values()]
    devs_w = [abs(x) for r in stage_rows for x in r["dev_wall_um"].values()]
    reg_summary = {
        "n_assets": len(stage_rows),
        "max_abs_dev_vertex_um": float(max(devs_v)),
        "max_abs_dev_wall_um": float(max(devs_w)),
        "mean_abs_dev_vertex_um": float(np.mean(devs_v)),
        "mean_abs_dev_wall_um": float(np.mean(devs_w)),
        "worst_wall_rows": sorted(
            [{"env_id": r["env_id"], "metric": k, "dev_um": v}
             for r in stage_rows for k, v in r["dev_wall_um"].items()],
            key=lambda x: -abs(x["dev_um"]))[:10],
        "note": ("registry is an exact description of ring VERTICES (circumradius). "
                 "The physical wall between 128 facets is lower by cos(pi/128); the "
                 "measured_wall columns use the flat-facet inradius and therefore differ "
                 "by ~1.1-1.3 um at these radii."),
    }

    # CSV: one row per asset/role
    summary_csv = os.path.join(args.csv_dir, "geometry_audit_assets.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["asset_id", "group", "role", "prim_path", "n_points", "n_triangles",
                    "visibility", "purpose", "approximation", "sdf_api", "sdf_resolution", "collision_enabled",
                    "z0_mm", "z1_mm", "bore_floor_z_mm", "bore_depth_from_mouth_mm",
                    "straight_radial_um", "straight_diametral_um", "min_radial_um", "min_diametral_um",
                    "max_radial_um", "max_diametral_um", "mouth_radial_um", "mouth_diametral_um", "r_straight_vertex_mm",
                    "r_straight_wall_mm", "mouth_slope", "taper_um_per_mm", "open_through"])
        for a in assets:
            for role in ("visual", "collision"):
                for x in a["roles"].get(role, []):
                    s = x["summary"]; ph = x["physics"]
                    w.writerow([a["asset_id"], a["group"], role, x["prim_path"],
                                x["n_points"], x["n_triangles"], x["visibility"], x["purpose"],
                                ph["approximation"],
                                ph["physx_sdf_mesh_api"], ph["sdf_resolution"],
                                a["meshes"][0]["collision_enabled"] if len(a["meshes"]) == 1 else "",
                                s["z0_mm"], s["z1_mm"], s["bore_floor_z_mm"],
                                s["bore_depth_from_mouth_mm"],
                                round(s["clearance_nominal_radial_um"], 4),
                                round(s["clearance_nominal_diametral_um"], 4),
                                round(s["clearance_min_radial_um"], 4),
                                round(s["clearance_min_diametral_um"], 4),
                                round(s["clearance_all_max_radial_um"], 4),
                                round(2 * s["clearance_all_max_radial_um"], 4),
                                round(s["clearance_mouth_radial_um"], 4),
                                round(s["clearance_mouth_diametral_um"], 4),
                                round(s["r_straight_vertex_mean_mm"], 6),
                                round(s["r_straight_wall_min_mm"], 6),
                                round(s["mouth_slope_mm_per_mm"], 6),
                                round(s["taper_um_per_mm"], 6),
                                x["openness"]["open_through"]])
    # CSV: profiles
    prof_csv = os.path.join(args.csv_dir, "geometry_audit_profiles.csv")
    with open(prof_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["asset_id", "group", "role", "prim_path", "z_mm", "r_min_mm", "r_max_mm",
                    "r_med_mm", "r_mean_mm", "n_hit"])
        for a in assets:
            for role in ("visual", "collision"):
                for x in a["roles"].get(role, []):
                    for r in x["summary"]["profile"]:
                        w.writerow([a["asset_id"], a["group"], role, x["prim_path"],
                                    round(r["z_mm"], 6), r["r_min_mm"], r["r_max_mm"],
                                    r["r_med_mm"], r["r_mean_mm"], r["n_hit"]])
    # CSV: registry consistency
    reg_csv = os.path.join(args.csv_dir, "stage0_registry_vs_measured.csv")
    with open(reg_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["env_id", "level_um", "combo_index", "taper_um", "chamfer_frac",
                    "registry_clearance_um", "vertex_clearance_um", "wall_clearance_um",
                    "registry_min_um", "vertex_min_um", "wall_min_um",
                    "registry_working_um", "vertex_working_um", "wall_working_um",
                    "registry_mouth_um", "vertex_mouth_um", "wall_mouth_um",
                    "max_abs_dev_vertex_um", "max_abs_dev_wall_um"])
        for r in stage_rows:
            w.writerow([r["env_id"], r["level_um"], r["combo_index"], r["taper_um"],
                        r["chamfer_frac"], r["registry"]["clearance_um"],
                        round(r["measured_vertex"]["clearance_um"], 4),
                        round(r["measured_wall"]["clearance_um"], 4),
                        r["registry"]["min_clearance_um"],
                        round(r["measured_vertex"]["min_clearance_um"], 4),
                        round(r["measured_wall"]["min_clearance_um"], 4),
                        r["registry"]["working_clearance_um"],
                        round(r["measured_vertex"]["working_clearance_um"], 4),
                        round(r["measured_wall"]["working_clearance_um"], 4),
                        r["registry"]["mouth_clearance_um"],
                        round(r["measured_vertex"]["mouth_clearance_um"], 4),
                        round(r["measured_wall"]["mouth_clearance_um"], 4),
                        round(max(abs(v) for v in r["dev_vertex_um"].values()), 6),
                        round(max(abs(v) for v in r["dev_wall_um"].values()), 6)])

    result = {
        "audit": "M3.13 geometry audit (independent USD triangle mesh; no PhysX raycast)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "coordinate_policy": {
            "points_units": "metres (inferred from task-cfg peg diameter 0.007986 m matching point extents)",
            "stage_metadata_not_used_for_scaling": True,
            "note": "Factory USD declares metersPerUnit=0.01 while authoring metre-valued points; "
                    "frozen assets declare 1.0; Stage0 copies 0.01 but authors the same metre values. "
                    "The task config and peg extents establish the metre interpretation.",
        },
        "method": {
            "ray_caster": "private Moller-Trumbore, numpy; no Isaac/PhysX raycast API",
            "n_theta": N_THETA, "n_z": N_Z,
            "visual_role": "physics:collisionEnabled == False",
            "collision_role": "physics:collisionEnabled == True",
            "clearance_radial_definition": "r_bore - r_peg",
            "clearance_diametral_definition": "D_bore - D_peg = 2*(r_bore - r_peg) for a concentric bore",
        },
        "peg": peg,
        "assets": assets,
        "continuity": continuity_out,
        "stage0_registry_consistency": {"summary": reg_summary, "rows": stage_rows},
        "outputs": {"summary_csv": summary_csv, "profiles_csv": prof_csv,
                    "registry_csv": reg_csv, "continuity_rays_csv": cont_csv},
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=json_default)
    print("WROTE", args.out)
    print("CSV", summary_csv)
    print("CSV", prof_csv)
    print("CSV", reg_csv)
    print("CSV", cont_csv)
    print("ASSETS", len(assets), "STAGE0", len(stage_rows))


if __name__ == "__main__":
    main()
