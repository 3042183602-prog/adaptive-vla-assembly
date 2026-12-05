"""T2.1.2 / Task 1 + Task 2A,B - independent bore geometry validation.

No radial quantiles.  Ray casting against the real triangle mesh:
  * rays parallel to the bore axis at (r, theta) -> does the hole pass through?
  * per-z-slice inner radius from where the rays are blocked
  * what the 4.5 mm ring actually is
"""
import json, os, sys, hashlib
os.environ.setdefault("ACCEPT_EULA", "Y")
import numpy as np

from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=False).app
import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import omni.usd
from pxr import Usd, UsdGeom

PEG_R = 0.007986 / 2
cfg = parse_env_cfg("IsaacContrib-Factory-PegInsert-Direct", device="cuda:0", num_envs=1)
env = gym.make("IsaacContrib-Factory-PegInsert-Direct", cfg=cfg)
env.reset()
stage = omni.usd.get_context().get_stage()
rep = {"stage": {"metersPerUnit": float(UsdGeom.GetStageMetersPerUnit(stage)),
                 "upAxis": str(UsdGeom.GetStageUpAxis(stage))}}

prim = None
for p in Usd.PrimRange(stage.GetPseudoRoot()):
    if p.IsA(UsdGeom.Mesh) and "FixedAsset" in str(p.GetPath()):
        prim = p; break
m = UsdGeom.Mesh(prim)
pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
fv = np.asarray(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
rep["stage"]["prim"] = str(prim.GetPath())
rep["stage"]["local_transform"] = [list(r) for r in
                                  np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation())]
rep["stage"]["n_points"] = int(len(pts)); rep["stage"]["n_faces"] = int(len(fc))
# triangulate (faces may be quads)
tris = []
i = 0
for c in fc:
    idx = fv[i:i + c]; i += c
    for k in range(1, c - 1):
        tris.append([idx[0], idx[k], idx[k + 1]])
T = np.asarray(tris, dtype=np.int64)
V = pts
rep["stage"]["n_triangles"] = int(len(T))

def mt(orig, dirn):
    """Moller-Trumbore, vectorised over rays x triangles. Returns t (inf where no hit)."""
    v0, v1, v2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    best = np.full(len(orig), np.inf)
    for s in range(0, len(T), 2000):
        ee1, ee2, vv0 = e1[s:s+2000], e2[s:s+2000], v0[s:s+2000]
        pv = np.cross(dirn[:, None, :], ee2[None, :, :])
        det = np.einsum("rtf,rtf->rt", np.broadcast_to(ee1[None, :, :], pv.shape), pv)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = orig[:, None, :] - vv0[None, :, :]
        u = np.einsum("rtf,rtf->rt", tv, pv) * inv
        qv = np.cross(tv, ee1[None, :, :])
        vv = (qv @ dirn[:, :, None])[:, :, 0] * inv
        t = np.einsum("rtf,rtf->rt", np.broadcast_to(ee2[None, :, :], qv.shape), qv) * inv
        hit = ok & (u >= -1e-9) & (u <= 1 + 1e-9) & (vv >= -1e-9) & (u + vv <= 1 + 1e-9) & (t > 1e-9)
        best = np.minimum(best, np.where(hit, t, np.inf).min(axis=1))
    return best

z = V[:, 2]
zlo, zhi = float(z.min()), float(z.max())
rep["bounds"] = {"z": [zlo, zhi], "r_max": float(np.hypot(V[:, 0], V[:, 1]).max())}

# ---- the 4.5 mm ring: radial histogram of vertices, weighted and unweighted
r_all = np.hypot(V[:, 0], V[:, 1])
hist, edges = np.histogram(r_all[r_all > 1e-6], bins=60)
top = np.argsort(hist)[-6:][::-1]
rep["vertex_radial_histogram_peaks"] = [
    {"r_range_mm": [round(edges[b] * 1000, 3), round(edges[b + 1] * 1000, 3)], "n": int(hist[b])} for b in top]

# ---- A. axial rays: from below the part upwards, at (r, theta)
Ns = 96
thetas = np.linspace(0, 2 * np.pi, Ns, endpoint=False)
z0 = zlo - 0.005
dirn = np.array([[0, 0, 1.0]])
results = {}
for rr_mm in (2.0, 3.0, 3.5, 3.9, 4.0, 4.05, 4.1, 4.2, 4.3, 4.5, 4.8, 5.0, 6.0):
    rr = rr_mm / 1000.0
    o = np.stack([rr * np.cos(thetas), rr * np.sin(thetas), np.full(Ns, z0)], 1)
    d = np.broadcast_to(dirn, (Ns, 3))
    t = mt(o, d)
    # a ray passes if its first hit is above the top of the part (i.e. it never meets geometry)
    passed = ~np.isfinite(t)
    results[rr_mm] = {"n_passed": int(passed.sum()), "coverage": float(passed.mean()),
                      "min_t": float(np.nanmin(t)) if np.isfinite(t).any() else None}
rep["A_axial_rays_parallel"] = results
# the largest radius that passes at every angle = the true bore radius
pass_all = [k for k, v in results.items() if v["coverage"] == 1.0]
rep["A_max_radius_passing_all_angles_mm"] = max(pass_all) if pass_all else None

# ---- B. per-z-slice inner radius from RADIAL rays (from the axis outward)
zs = np.linspace(zlo + 0.002, zhi - 0.002, 9)
slices = []
for zc in zs:
    o = np.stack([np.zeros(Ns), np.zeros(Ns), np.full(Ns, zc)], 1)
    d = np.stack([np.cos(thetas), np.sin(thetas), np.zeros(Ns)], 1)
    t = mt(o, d)
    first = np.where(np.isfinite(t), t, np.nan)
    r_first = first
    slices.append({"z_m": float(zc), "n_hit": int(np.isfinite(first).sum()),
                   "r_min_m": float(np.nanmin(r_first)) if np.isfinite(first).any() else None,
                   "r_max_m": float(np.nanmax(r_first)) if np.isfinite(first).any() else None,
                   "r_median_m": float(np.nanmedian(r_first)) if np.isfinite(first).any() else None})
rep["B_radial_rays_per_z_slice"] = slices
valid = [s["r_min_m"] for s in slices if s["r_min_m"]]
rep["B_min_passable_radius_m"] = min(valid) if valid else None
rep["B_implied_clearance_m"] = (min(valid) - PEG_R) if valid else None
rep["B_expected_radius_from_frozen_asset_m"] = 0.0081 / 2
np.savez("/tmp/hole_mesh.npz", V=V, T=T, fc=fc, fv=fv)
print("=== RESULT " + json.dumps(rep, indent=1)[:4000])
open("/home/student4/results/t2_1_pilot/bore_geometry.json", "w").write(json.dumps(rep, indent=1))
sys.stdout.flush(); os._exit(0)

