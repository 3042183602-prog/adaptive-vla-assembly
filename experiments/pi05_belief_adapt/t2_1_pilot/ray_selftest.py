"""T2.1.2-DIAG - ray-triangle self-test + real-asset cross-validation. No asset regeneration."""
import json, numpy as np

def mt(orig, dirn, V, T):
    """Moller-Trumbore, rays x triangles, double sided. Returns (t, tri_idx, u, v)."""
    o = np.asarray(orig, float); d = np.asarray(dirn, float)
    if o.ndim == 1: o = o[None]
    if d.ndim == 1: d = np.broadcast_to(d, o.shape)
    best = np.full(len(o), np.inf); bi = np.full(len(o), -1, int)
    bu = np.zeros(len(o)); bv = np.zeros(len(o))
    for s in range(0, len(T), 1500):
        TT = T[s:s+1500]
        v0, v1, v2 = V[TT[:,0]], V[TT[:,1]], V[TT[:,2]]
        e1, e2 = v1-v0, v2-v0
        pv = np.cross(d[:,None,:], e2[None,:,:])              # (R,F,3)
        det = np.einsum("rtf,rtf->rt", np.broadcast_to(e1[None], pv.shape), pv)
        ok = np.abs(det) > 1e-15
        inv = np.where(ok, 1.0/np.where(ok, det, 1.0), 0.0)
        tv = o[:,None,:] - v0[None,:,:]
        u = np.einsum("rtf,rtf->rt", tv, pv)*inv
        qv = np.cross(tv, np.broadcast_to(e1[None], tv.shape))
        vv = (qv @ d[:,:,None])[:,:,0]*inv
        t = np.einsum("rtf,rtf->rt", np.broadcast_to(e2[None], qv.shape), qv)*inv
        hit = ok & (u >= -1e-9) & (u <= 1+1e-9) & (vv >= -1e-9) & (u+vv <= 1+1e-9) & (t > 1e-9)
        tt = np.where(hit, t, np.inf)
        k = tt.argmin(1); val = tt[np.arange(len(o)), k]
        better = val < best
        best[better] = val[better]; bi[better] = (s + k)[better]
        bu[better] = u[np.arange(len(o)), k][better]; bv[better] = vv[np.arange(len(o)), k][better]
    return best, bi, bu, bv

def mt2(orig, dirn, V, T):
    """Independent implementation: plane intersection + edge-sign inside test (no barycentrics)."""
    o = np.asarray(orig, float); d = np.asarray(dirn, float)
    if o.ndim == 1: o = o[None]
    if d.ndim == 1: d = np.broadcast_to(d, o.shape)
    best = np.full(len(o), np.inf)
    n = np.cross(V[T[:,1]]-V[T[:,0]], V[T[:,2]]-V[T[:,0]])     # (F,3)
    num = np.einsum("rtf,rtf->rt", o[:,None,:]-V[T[:,0]][None,:,:], np.broadcast_to(n[None], (len(o),len(T),3)))
    den = n @ d.T                                              # (F,R)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -num / den.T
    for r in range(len(o)):
        cand = np.nonzero(np.isfinite(t[r]) & (t[r] > 1e-9))[0]
        for f in cand:
            p = o[r] + t[r][f]*d[r]
            a, b, c = V[T[f,0]], V[T[f,1]], V[T[f,2]]
            s = np.cross(b-a, p-a) @ np.cross(b-a, c-a)
            s2 = np.cross(c-b, p-b) @ np.cross(c-b, a-b)
            s3 = np.cross(a-c, p-c) @ np.cross(a-c, b-c)
            if s >= -1e-14 and s2 >= -1e-14 and s3 >= -1e-14:
                best[r] = min(best[r], t[r][f])
    return best

def cyl_mesh(r, n=128, z0=-0.003, z1=0.025, cap_out=0.03, through=True):
    th = np.linspace(0, 2*np.pi, n, endpoint=False); ct, st = np.cos(th), np.sin(th)
    R = cap_out/np.maximum(abs(ct), abs(st))
    pts, tris = [], []
    for z in (z0, z1):
        pts += [(r*ct[i], r*st[i], z) for i in range(n)]
        pts += [(R[i]*ct[i], R[i]*st[i], z) for i in range(n)]
    idx = lambda k, ring, i: k*2*n + (0 if ring == "in" else n) + (i % n)
    for i in range(n):
        j = i+1
        tris += [(idx(0,"in",i), idx(0,"in",j), idx(1,"in",j)), (idx(0,"in",i), idx(1,"in",j), idx(1,"in",i))]
        tris += [(idx(0,"out",i), idx(1,"out",j), idx(0,"out",j)), (idx(0,"out",i), idx(1,"out",i), idx(1,"out",j))]
        if not through:
            tris += [(idx(0,"in",i), idx(0,"in",j), idx(0,"out",j)), (idx(0,"in",i), idx(0,"out",j), idx(0,"out",i))]
        tris += [(idx(1,"in",i), idx(1,"out",j), idx(1,"in",j)), (idx(1,"in",i), idx(1,"out",i), idx(1,"out",j))]
    return np.asarray(pts, float), np.asarray(tris, np.int64)

R = {}
# ---------------- A: single plane triangle
V = np.array([[0,0,0],[1,0,0],[0,1,0]], float)
T = np.array([[0,1,2]])
for name, TT in (("ccw", T), ("cw", T[:, ::-1])):
    t, *_ = mt([[0.25,0.25,-1]], [[0,0,1]], V, TT)
    R[f"A_plane_{name}_hit"] = {"t": float(t[0]), "ok": abs(t[0]-1.0) < 1e-12}
t, *_ = mt([[5.0,5.0,-1]], [[0,0,1]], V, T)
R["A_plane_miss"] = {"t": float(t[0]), "ok": not np.isfinite(t[0])}
t, *_ = mt([[0.25,0.25,1]], [[0,0,-1]], V, T)
R["A_plane_reverse_dir"] = {"t": float(t[0]), "ok": abs(t[0]-1.0) < 1e-12}

# ---------------- B: finite cylinder with a TRUE through bore
rb = 0.004
Vc, Tc = cyl_mesh(rb, through=True)
Ns = 24; th = np.linspace(0, 2*np.pi, Ns, endpoint=False)
def axial(rs, z_from, dz):
    o = np.stack([rs*np.cos(th), rs*np.sin(th), np.full(Ns, z_from)], 1)
    d = np.broadcast_to(np.array([[0,0,dz]]), (Ns,3))
    t, *_ = mt(o, d, Vc, Tc); return float((~np.isfinite(t)).mean())
R["B_through_inside_0.9r_up"] = {"coverage": axial(0.9*rb*1.0, -0.02, 1.0), "ok": axial(0.9*rb, -0.02, 1.0) == 1.0}
R["B_through_inside_0.9r_down"] = {"coverage": axial(0.9*rb, 0.04, -1.0), "ok": axial(0.9*rb, 0.04, -1.0) == 1.0}
R["B_solid_outside_blocked"] = {"coverage": axial(2.0*rb, -0.02, 1.0),
                                "ok": axial(2.0*rb, -0.02, 1.0) == 0.0}
o = np.stack([np.zeros(Ns), np.zeros(Ns), np.full(Ns, 0.01)], 1)
d = np.stack([np.cos(th), np.sin(th), np.zeros(Ns)], 1)
t, *_ = mt(o, d, Vc, Tc)
R["B_radial_hits_wall"] = {"t_min": float(np.nanmin(t)), "t_med": float(np.nanmedian(t)),
                           "ok": abs(float(np.nanmedian(t)) - rb) < 2e-6}
# ---------------- C: solid disc (closed cap) must block the centre ray
Vs, Ts = cyl_mesh(rb, through=False)
t, *_ = mt([[0,0,-0.02]], [[0,0,1]], Vs, Ts)
R["C_disc_center_blocked"] = {"t": float(t[0]), "ok": np.isfinite(t[0])}
# ---------------- cross-check the two implementations on B
t1, _, _, _ = mt([[0.5*rb,0,-0.02]], [[0,0,1]], Vc, Tc)
t2 = mt2([[0.5*rb,0,-0.02]], [[0,0,1]], Vc, Tc)
R["crosscheck_impl_agree"] = {"mt": float(t1[0]), "mt2": float(t2[0]),
                              "ok": (not np.isfinite(t1[0])) and (not np.isfinite(t2[0]))}
unit_fail = [k for k, v in R.items() if not v["ok"]]
R["unit_tests_n_fail"] = len(unit_fail); R["unit_tests_failed"] = unit_fail
print("=== UNIT " + json.dumps(R, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))
json.dump(R, open("/home/student4/results/t2_1_pilot/ray_selftest.json", "w"), indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))

