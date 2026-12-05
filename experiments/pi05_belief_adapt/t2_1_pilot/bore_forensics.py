"""T2.1.3 - forensics on the three real collision meshes: which triangle blocks the bore?"""
import json, numpy as np
from pxr import Usd, UsdGeom

def mt(orig, dirn, V, T, two_sided=True):
    o = np.asarray(orig, float); d = np.asarray(dirn, float)
    if o.ndim == 1: o = o[None]
    if d.ndim == 1: d = np.broadcast_to(d, o.shape)
    best = np.full(len(o), np.inf); bi = np.full(len(o), -1, int)
    bu = np.zeros(len(o)); bv = np.zeros(len(o))
    for s in range(0, len(T), 1500):
        TT = T[s:s+1500]
        v0, v1, v2 = V[TT[:,0]], V[TT[:,1]], V[TT[:,2]]
        e1, e2 = v1-v0, v2-v0
        pv = np.cross(d[:,None,:], e2[None,:,:])
        det = np.einsum("rtf,rtf->rt", np.broadcast_to(e1[None], pv.shape), pv)
        ok = (np.abs(det) > 1e-15) if two_sided else (det > 1e-15)
        inv = np.where(ok, 1.0/np.where(ok, det, 1.0), 0.0)
        tv = o[:,None,:] - v0[None,:,:]
        u = np.einsum("rtf,rtf->rt", tv, pv)*inv
        qv = np.cross(tv, np.broadcast_to(e1[None], tv.shape))
        vv = (qv @ d[:,:,None])[:,:,0]*inv
        t = np.einsum("rtf,rtf->rt", np.broadcast_to(e2[None], qv.shape), qv)*inv
        hit = ok & (u>=-1e-9) & (u<=1+1e-9) & (vv>=-1e-9) & (u+vv<=1+1e-9) & (t>1e-9)
        tt = np.where(hit, t, np.inf)
        k = tt.argmin(1); val = tt[np.arange(len(o)), k]
        b = val < best
        best[b] = val[b]; bi[b] = (s+k)[b]
        bu[b] = u[np.arange(len(o)), k][b]; bv[b] = vv[np.arange(len(o)), k][b]
    return best, bi, bu, bv

PEG_R = 0.007986/2
LEVELS = {"tight": 20e-6, "nominal": 57e-6, "loose": 150e-6}
rep = {"levels": {}}
for lvl, cl in LEVELS.items():
    p = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets/hole_pilot_%s.usd" % lvl
    st = Usd.Stage.Open(p)
    m = UsdGeom.Mesh(st.GetPrimAtPath("/World/hole/collision"))
    V = np.asarray(m.GetPointsAttr().Get(), float)
    F = np.asarray(m.GetFaceVertexIndicesAttr().Get(), int).reshape(-1, 3)
    z = V[:, 2]; z0, z1 = float(z.min()), float(z.max())
    rb = PEG_R + cl
    Ns = 24; th = np.linspace(0, 2*np.pi, Ns, endpoint=False)
    r = {"bore_radius_m": rb, "n_pts": len(V), "n_tris": len(F), "z": [z0, z1]}
    # watertightness: every undirected edge shared by exactly 2 triangles
    E = {}
    for tri in F:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            k = (min(a, b), max(a, b)); E[k] = E.get(k, 0) + 1
    cnt = np.array(list(E.values()))
    r["topology"] = {"n_edges": int(len(E)), "n_edge_used_once": int((cnt == 1).sum()),
                     "n_edge_used_twice": int((cnt == 2).sum()),
                     "n_edge_more": int((cnt > 2).sum()), "watertight": bool((cnt == 2).all())}
    # normal consistency: triangle normals must point AWAY from the bore axis on the wall
    c = V[F].mean(1)
    n = np.cross(V[F[:,1]]-V[F[:,0]], V[F[:,2]]-V[F[:,0]])
    rad = c[:, :2]/np.maximum(np.linalg.norm(c[:, :2], axis=1, keepdims=True), 1e-12)
    wall = np.linalg.norm(c[:, :2], axis=1) < rb*1.05
    outward = (n[:, 0]*rad[:, 0] + n[:, 1]*rad[:, 1])
    r["normals"] = {"n_wall_tris": int(wall.sum()),
                    "n_wall_outward": int((outward[wall] > 0).sum()),
                    "n_wall_inward": int((outward[wall] < 0).sum())}
    # axial rays both ways
    fore = {}
    for tag, (zz, dz) in (("up", (z0-0.01, 1.0)), ("down", (z1+0.01, -1.0))):
        for pr in (0.5*rb, 0.9*rb, rb-1e-6):
            o = np.stack([pr*np.cos(th), pr*np.sin(th), np.full(Ns, zz)], 1)
            d = np.broadcast_to(np.array([[0, 0, dz]]), (Ns, 3))
            t, ti, u, vv = mt(o, d, V, F, two_sided=True)
            blocked = np.isfinite(t)
            ev = []
            for i in np.nonzero(blocked)[0][:3]:
                hp = o[i] + t[i]*d[i]
                ev.append({"ray": i, "origin": np.round(o[i], 6).tolist(),
                           "dir": d[i].tolist(), "t": float(t[i]),
                           "tri": int(ti[i]), "hit": np.round(hp, 6).tolist(),
                           "uv": [float(u[i]), float(vv[i])],
                           "tri_pts": np.round(V[F[ti[i]]], 6).tolist(),
                           "tri_normal": np.round(n[ti[i]], 6).tolist()})
            fore["%s_r%.6f" % (tag, pr)] = {"coverage": float((~blocked).mean()),
                                            "n_blocked": int(blocked.sum()),
                                            "evidence": ev}
    r["axial"] = fore
    # radial
    o = np.stack([np.zeros(Ns), np.zeros(Ns), np.full(Ns, (z0+z1)/2)], 1)
    d = np.stack([np.cos(th), np.sin(th), np.zeros(Ns)], 1)
    t, ti, u, vv = mt(o, d, V, F)
    r["radial"] = {"t_min": float(np.nanmin(t)), "t_med": float(np.nanmedian(t)),
                   "clearance_from_median_m": float(np.nanmedian(t)) - PEG_R,
                   "facet_corrected_radius_m": float(np.nanmedian(t))/np.cos(np.pi/128),
                   "clearance_facet_corrected_m": float(np.nanmedian(t))/np.cos(np.pi/128) - PEG_R}
    rep["levels"][lvl] = r
print("=== RESULT " + json.dumps(rep, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))[:6000])
json.dump(rep, open("/home/student4/results/t2_1_pilot/bore_forensics.json", "w"), indent=1,
          default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))

