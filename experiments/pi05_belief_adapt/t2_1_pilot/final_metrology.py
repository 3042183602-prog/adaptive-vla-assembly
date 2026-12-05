"""T2.1 final metrology: r_min / r_med / r_max per level, plus the facet-corrected clearance."""
import json, numpy as np
from pxr import Usd, UsdGeom
PEG_R = 0.007986/2
LEVELS = {"tight": 20e-6, "nominal": 57e-6, "loose": 150e-6}
NS = 96
def mt(orig, dirn, V, T):
    o = np.asarray(orig, float); d = np.asarray(dirn, float)
    best = np.full(len(o), np.inf)
    for s in range(0, len(T), 1500):
        TT = T[s:s+1500]
        v0, v1, v2 = V[TT[:,0]], V[TT[:,1]], V[TT[:,2]]
        e1, e2 = v1-v0, v2-v0
        pv = np.cross(d[:,None,:], e2[None,:,:])
        det = np.einsum("rtf,rtf->rt", np.broadcast_to(e1[None], pv.shape), pv)
        ok = np.abs(det) > 1e-15
        inv = np.where(ok, 1.0/np.where(ok, det, 1.0), 0.0)
        tv = o[:,None,:]-v0[None,:,:]
        u = np.einsum("rtf,rtf->rt", tv, pv)*inv
        qv = np.cross(tv, np.broadcast_to(e1[None], tv.shape))
        vv = (qv@d[:,:,None])[:,:,0]*inv
        t = np.einsum("rtf,rtf->rt", np.broadcast_to(e2[None], qv.shape), qv)*inv
        hit = ok & (u>=-1e-9)&(u<=1+1e-9)&(vv>=-1e-9)&(u+vv<=1+1e-9)&(t>1e-9)
        best = np.minimum(best, np.where(hit, t, np.inf).min(1))
    return best
rep = {}
for lvl, cl in LEVELS.items():
    st = Usd.Stage.Open("/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets/hole_pilot_%s.usd"%lvl)
    m = UsdGeom.Mesh(st.GetPrimAtPath("/World/hole/collision"))
    V = np.asarray(m.GetPointsAttr().Get(), float); F = np.asarray(m.GetFaceVertexIndicesAttr().Get(), int).reshape(-1,3)
    z = V[:,2]; z0, z1 = float(z.min()), float(z.max())
    th = np.linspace(0, 2*np.pi, NS, endpoint=False)
    allr = []
    for zc in np.linspace(z0+0.002, z1-0.002, 13):
        o = np.stack([np.zeros(NS), np.zeros(NS), np.full(NS, zc)], 1)
        d = np.stack([np.cos(th), np.sin(th), np.zeros(NS)], 1)
        t = mt(o, d, V, F); allr.append(t[np.isfinite(t)])
    a = np.concatenate(allr)
    r_min, r_med, r_max = float(a.min()), float(np.median(a)), float(a.max())
    k = np.cos(np.pi/128)
    rep[lvl] = {"target_clearance_um": cl*1e6,
                "r_min_m": r_min, "r_median_m": r_med, "r_max_m": r_max,
                "clearance_from_r_min_um": (r_min-PEG_R)*1e6,
                "clearance_from_r_median_um": (r_med-PEG_R)*1e6,
                "clearance_from_r_max_um": (r_max-PEG_R)*1e6,
                "facet_factor_cos_pi_128": k,
                "corrected_r_min_um": (r_min/k-PEG_R)*1e6,
                "corrected_r_median_um": (r_med/k-PEG_R)*1e6,
                "corrected_r_max_um": (r_max/k-PEG_R)*1e6,
                "error_uncorrected_min_um": abs((r_min-PEG_R)*1e6-cl*1e6),
                "error_corrected_min_um": abs((r_min/k-PEG_R)*1e6-cl*1e6),
                "n_rays": int(a.size), "n_sections": 13}
rep["summary"] = {"all_within_2um_corrected": all(v["error_corrected_min_um"] <= 2.0 for k,v in rep.items() if k!="summary"),
                  "note": "r_min is the inscribed radius of the 128-gon bore (facet effect cos(pi/128)=0.99970); "
                          "the corrected column divides it out. Peg radius 3.993 mm from the frozen asset."}
print("=== RESULT " + json.dumps(rep, indent=1))
json.dump(rep, open("/home/student4/results/t2_1_pilot/final_metrology.json","w"), indent=1)

