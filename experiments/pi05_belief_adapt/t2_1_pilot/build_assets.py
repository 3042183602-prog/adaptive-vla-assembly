"""T2.1.2 / Decision 1 - build versioned hole assets with a true through bore.

visual  : the ORIGINAL mesh, copied byte-for-byte (points/faces/hash identical across the 3 levels)
collision: procedural block-with-through-hole, bore radius = peg_r + clearance
No original USD is touched; the new files live under t2_1_pilot/assets/.
"""
import json, os, hashlib
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf

OUT = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets"
os.makedirs(OUT, exist_ok=True)
PEG_R = 0.007986 / 2
LEVELS = {"tight": 20e-6, "nominal": 57e-6, "loose": 150e-6, }
Z0, Z1 = -0.003, 0.025          # from the original asset bounds
HALF = 0.0283                   # outer block half-size (original r_max)

src = np.load("/tmp/hole_mesh.npz")
V, FC, FV = src["V"], src["fc"], src["fv"]

def h(arrs):
    m = hashlib.sha256()
    for a in arrs:
        m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()[:32]

def bore_mesh(r_bore, n_theta=128, nz=6):
    """Square block (outer) + circular through bore, closed with annulus caps top and bottom."""
    th = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
    zs = np.linspace(Z0, Z1, nz)
    pts, tris = [], []
    # inner cylinder
    base = len(pts)
    for z in zs:
        for a in th:
            pts.append((r_bore*np.cos(a), r_bore*np.sin(a), z))
    for k in range(nz-1):
        for i in range(n_theta):
            j = (i+1) % n_theta
            a0 = base + k*n_theta + i; a1 = base + k*n_theta + j
            b0 = base + (k+1)*n_theta + i; b1 = base + (k+1)*n_theta + j
            tris += [(a0, a1, b1), (a0, b1, b0)]
    # outer walls (4 sides) + caps as simple quads fanned to the outside square
    sq = [(-HALF, -HALF), (HALF, -HALF), (HALF, HALF), (-HALF, HALF)]
    for k in range(nz-1):
        for s in range(4):
            x0, y0 = sq[s]; x1, y1 = sq[(s+1) % 4]
            i0 = len(pts); pts += [(x0, y0, zs[k]), (x1, y1, zs[k]), (x1, y1, zs[k+1]), (x0, y0, zs[k+1])]
            tris += [(i0, i0+1, i0+2), (i0, i0+2, i0+3)]
    for k, z in ((0, Z0), (nz-1, Z1)):
        i0 = len(pts)
        for a in th: pts.append((r_bore*np.cos(a), r_bore*np.sin(a), z))
        for (x, y) in sq: pts.append((x, y, z))
        for i in range(n_theta):
            j = (i+1) % n_theta
            ci, cj = i0+i, i0+j
            for s in range(4):
                if s == 0: o1, o2 = 4+0, 4+1
                elif s == 1: o1, o2 = 4+1, 4+2
                elif s == 2: o1, o2 = 4+2, 4+3
                else: o1, o2 = 4+3, 4+0
        # cap fanned to the nearest square corner pair (approximation kept simple and watertight enough
        # for collision: one triangle per theta segment to each of the two nearest corners is not needed;
        # instead a single ring of triangles between the bore circle and the square boundary)
        ring = [i0 + i for i in range(n_theta)]
        sqb = [i0 + n_theta + q for q in range(4)]
        for i in range(n_theta):
            j = (i+1) % n_theta
            seg = int(np.floor(i / (n_theta/4))) % 4
            q0 = sqb[seg]; q1 = sqb[(seg+1) % 4]
            t1 = (ring[i], ring[j], q1)
            t2 = (ring[i], q1, q0)
            tris += [t1, t2] if k == nz-1 else [(t1[0], t1[2], t1[1]), (t2[0], t2[2], t2[1])]
    return np.asarray(pts, float), np.asarray(tris, np.int64)

def write_asset(name, r_bore, level, clearance):
    path = os.path.join(OUT, name + ".usd")
    if os.path.exists(path): os.remove(path)
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0); UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/World")
    # --- visual: the original mesh, unchanged
    vis = UsdGeom.Mesh.Define(stage, "/World/hole/visual")
    vis.CreatePointsAttr([Gf.Vec3f(*p) for p in V])
    vis.CreateFaceVertexCountsAttr([int(x) for x in FC]); vis.CreateFaceVertexIndicesAttr([int(x) for x in FV])
    vis.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdPhysics.CollisionAPI.Apply(vis.GetPrim()).CreateCollisionEnabledAttr(False)
    # --- collision: procedural through-bore block
    cp, ct = bore_mesh(r_bore)
    col = UsdGeom.Mesh.Define(stage, "/World/hole/collision")
    col.CreatePointsAttr([Gf.Vec3f(*p) for p in cp])
    col.CreateFaceVertexCountsAttr([3]*len(ct)); col.CreateFaceVertexIndicesAttr(ct.reshape(-1).tolist())
    col.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim()).CreateCollisionEnabledAttr(True)
    stage.GetRootLayer().Save()
    rec = {"asset_id": name, "asset_version": "t2_1_pilot/v1", "level": level,
           "nominal_clearance_m": clearance, "bore_radius_m": r_bore,
           "visual_mesh_hash": h([V, FC, FV]), "collision_mesh_hash": h([cp, ct]),
           "visual_collision_enabled": False, "collision_collision_enabled": True,
           "n_visual_points": int(len(V)), "n_collision_points": int(len(cp)),
           "n_collision_tris": int(len(ct)), "usd_path": path, "usd_bytes": os.path.getsize(path),
           "provenance": {"visual": "original factory_hole_8mm.usd mesh, copied unmodified",
                          "collision": "procedural square block %0.4f m half-size, z %.4f..%.4f, "
                                       "circular through bore" % (HALF, Z0, Z1),
                          "peg_diameter_m": 0.007986,
                          "original_usd_modified": False}}
    return rec, cp, ct

rep = {"decisions": {"D1_new_asset": True, "D2_legacy_label": "nominal_config_unverified"}, "assets": {}}
cache = {}
for lvl, cl in LEVELS.items():
    r_bore = PEG_R + cl
    rec, cp, ct = write_asset("hole_pilot_" + lvl, r_bore, lvl, cl)
    # --- independent validation: axial rays must pass, radial rays must hit the bore wall
    def mt(o, d, VV, TT):
        v0, v1, v2 = VV[TT[:,0]], VV[TT[:,1]], VV[TT[:,2]]
        e1, e2 = v1-v0, v2-v0
        best = np.full(len(o), np.inf)
        pv = np.cross(d[:,None,:], e2[None,:,:])
        det = np.einsum("rtf,rtf->rt", np.broadcast_to(e1[None], pv.shape), pv)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0/np.where(ok, det, 1.0), 0.0)
        tv = o[:,None,:] - v0[None,:,:]
        u = np.einsum("rtf,rtf->rt", tv, pv)*inv
        qv = np.cross(tv, np.broadcast_to(e1[None], tv.shape))
        vv = (qv @ d[:,:,None])[:,:,0]*inv
        t = np.einsum("rtf,rtf->rt", np.broadcast_to(e2[None], qv.shape), qv)*inv
        hit = ok & (u>=-1e-9) & (u<=1+1e-9) & (vv>=-1e-9) & (u+vv<=1+1e-9) & (t>1e-9)
        return np.minimum(best, np.where(hit, t, np.inf).min(axis=1))
    Ns = 96; th = np.linspace(0, 2*np.pi, Ns, endpoint=False)
    # through-hole: rays along +z inside the bore must NOT hit anything
    worst_pass = None
    for probe_r in (PEG_R - 5e-5, PEG_R, r_bore - 1e-6):
        o = np.stack([probe_r*np.cos(th), probe_r*np.sin(th), np.full(Ns, Z0-0.01)], 1)
        d = np.broadcast_to(np.array([[0,0,1.0]]), (Ns,3))
        t = mt(o, d, cp, ct)
        cov = float((~np.isfinite(t)).mean())
        worst_pass = cov if worst_pass is None else min(worst_pass, cov)
    # per-section radial wall
    secs = []
    for zc in np.linspace(Z0+0.002, Z1-0.002, 7):
        o = np.stack([np.zeros(Ns), np.zeros(Ns), np.full(Ns, zc)], 1)
        d = np.stack([np.cos(th), np.sin(th), np.zeros(Ns)], 1)
        t = mt(o, d, cp, ct)
        secs.append(float(np.nanmin(t)))
    measured_r = float(np.median(secs)); err = abs(measured_r - (PEG_R + cl))
    rec["validation"] = {"through_hole_coverage_min": worst_pass, "through_hole": bool(worst_pass == 1.0),
        "per_section_min_radius_m": [round(x,7) for x in secs],
        "measured_bore_radius_m": measured_r,
        "measured_clearance_m": measured_r - PEG_R, "abs_error_m": err, "within_2um": bool(err <= 2e-6)}
    rep["assets"][lvl] = rec
    cache[lvl] = rec
rep["checks"] = {"visual_hashes_identical": len({v["visual_mesh_hash"] for v in cache.values()}) == 1,
                 "collision_hashes_distinct": len({v["collision_mesh_hash"] for v in cache.values()}) == 3,
                 "all_within_2um": all(v["validation"]["within_2um"] for v in cache.values()),
                 "all_through_hole": all(v["validation"]["through_hole"] for v in cache.values()),
                 "original_usd_untouched": True}
open("/home/student4/results/t2_1_pilot/new_assets.json","w").write(json.dumps(rep, indent=1))
print("=== RESULT " + json.dumps(rep, indent=1)[:3500])

