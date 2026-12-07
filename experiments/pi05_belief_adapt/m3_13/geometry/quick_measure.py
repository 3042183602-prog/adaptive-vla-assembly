#!/usr/bin/env python3
"""Quick, independent USD mesh metrology (no Isaac/PhysX runtime).

Measures peg rings and hole inner-radius profiles by Moller-Trumbore ray casting
against the authored triangle mesh.  Coordinates are treated as metres; the
stage metersPerUnit metadata is reported but NOT used to rescale coordinates
(the Factory assets author metre-valued points while declaring 0.01).
"""
import json, math, sys
import numpy as np
from pxr import Usd, UsdGeom


def load_meshes(path):
    st = Usd.Stage.Open(path)
    out = []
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
            idx = fv[k:k + c]; k += c
            for j in range(1, c - 1):
                tris.append([idx[0], idx[j], idx[j + 1]])
        T = np.asarray(tris, dtype=np.int64)
        ca = p.GetAttribute("physics:collisionEnabled")
        out.append({"path": str(p.GetPath()), "V": V, "T": T,
                    "collision": bool(ca.Get()) if ca and ca.IsValid() else None,
                    "n_points": len(pts), "n_tris": len(T),
                    "z0": float(V[:,2].min()), "z1": float(V[:,2].max())})
    return st, out


def mt_first(orig, dirn, V, T):
    """First positive hit distance for each ray (Moller-Trumbore)."""
    v0, v1, v2 = V[T[:,0]], V[T[:,1]], V[T[:,2]]
    e1, e2 = v1-v0, v2-v0
    best = np.full(len(orig), np.inf)
    for s in range(0, len(T), 512):
        ee1, ee2, vv0 = e1[s:s+512], e2[s:s+512], v0[s:s+512]
        pv = np.cross(dirn[:,None,:], ee2[None,:,:])
        det = np.einsum("rtf,rtf->rt", np.broadcast_to(ee1[None,:,:], pv.shape), pv)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0/np.where(ok, det, 1.0), 0.0)
        tv = orig[:,None,:] - vv0[None,:,:]
        u = np.einsum("rtf,rtf->rt", tv, pv)*inv
        qv = np.cross(tv, ee1[None,:,:])
        vv = (qv @ dirn[:,:,None])[:,:,0]*inv
        t = np.einsum("rtf,rtf->rt", np.broadcast_to(ee2[None,:,:], qv.shape), qv)*inv
        hit = ok & (u >= -1e-9) & (u <= 1+1e-9) & (vv >= -1e-9) & (u+vv <= 1+1e-9) & (t > 1e-9)
        best = np.minimum(best, np.where(hit, t, np.inf).min(axis=1))
    return best


def radial_profile(mesh, n_theta=96, n_z=57, rmax=0.03):
    V, T = mesh["V"], mesh["T"]
    z0, z1 = mesh["z0"], mesh["z1"]
    zs = np.linspace(z0 + 1e-5, z1 - 1e-5, n_z)
    th = np.linspace(0, 2*np.pi, n_theta, endpoint=False)
    d = np.stack([np.cos(th), np.sin(th), np.zeros(n_theta)], 1)
    rows = []
    for z in zs:
        o = np.stack([np.zeros(n_theta), np.zeros(n_theta), np.full(n_theta, z)], 1)
        t = mt_first(o, d, V, T)
        rr = np.where(np.isfinite(t), t, np.nan)
        rows.append({"z_mm": float(z*1000),
                     "r_min_mm": float(np.nanmin(rr)*1000),
                     "r_max_mm": float(np.nanmax(rr)*1000),
                     "r_med_mm": float(np.nanmedian(rr)*1000),
                     "r_mean_mm": float(np.nanmean(rr)*1000),
                     "n_hit": int(np.isfinite(t).sum())})
    return rows


def peg_rings(mesh):
    V = mesh["V"]
    z = V[:,2]
    # cluster z values
    order = np.argsort(z)
    zs = z[order]
    groups = []
    cur = [order[0]]
    for i in order[1:]:
        if abs(z[i]-z[cur[-1]]) <= 1e-7:
            cur.append(i)
        else:
            groups.append(cur); cur=[i]
    groups.append(cur)
    rows=[]
    for g in groups:
        P=V[g]
        r=np.hypot(P[:,0],P[:,1])
        rows.append({"z_mm":float(z[g].mean()*1000),"n":len(g),
                     "r_min_mm":float(r.min()*1000),"r_max_mm":float(r.max()*1000),
                     "r_mean_mm":float(r.mean()*1000),
                     "cx_um":float(P[:,0].mean()*1e6),"cy_um":float(P[:,1].mean()*1e6)})
    return rows


if __name__ == "__main__":
    path=sys.argv[1]
    st, meshes=load_meshes(path)
    print("stage", path, "mpu", UsdGeom.GetStageMetersPerUnit(st), "up", UsdGeom.GetStageUpAxis(st))
    for m in meshes:
        print("MESH",m["path"],"collision",m["collision"],"npts",m["n_points"],"ntris",m["n_tris"],"z",m["z0"],m["z1"])
    if "peg" in path:
        m=meshes[0]
        for r in peg_rings(m):
            print("RING",json.dumps(r))
    else:
        for m in meshes:
            prof=radial_profile(m)
            print("PROFILE",m["path"])
            for p in prof: print(json.dumps(p))
