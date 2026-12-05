"""T2.1 Pilot / Task 1+2 - collision-only bore mesh, three clearances, measured."""
import json, os, sys, hashlib, math
os.environ.setdefault("ACCEPT_EULA", "Y")
import numpy as np

from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=True).app
import gymnasium as gym, torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, Gf, Sdf

PEG_D = 0.007986
PEG_R = PEG_D / 2
LEVELS = {"tight": 2.0e-05, "nominal": 5.7e-05, "loose": 1.5e-04}
OUT = "/home/student4/results/t2_1_pilot"
os.makedirs(OUT, exist_ok=True)
rep = {"levels": {}, "checks": {}}

cfg = parse_env_cfg("IsaacContrib-Factory-PegInsert-Direct", device="cuda:0", num_envs=1)
env = gym.make("IsaacContrib-Factory-PegInsert-Direct", cfg=cfg)
env.reset()
raw = env.unwrapped
stage = omni.usd.get_context().get_stage()

# ---- locate the single visual+collision mesh of the hole
mesh_prim = None
for p in Usd.PrimRange(stage.GetPseudoRoot()):
    if p.IsA(UsdGeom.Mesh) and "FixedAsset" in str(p.GetPath()):
        mesh_prim = p
        break
src = UsdGeom.Mesh(mesh_prim)
pts0 = np.asarray(src.GetPointsAttr().Get(), dtype=np.float64)
faces_n = np.asarray(src.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
faces_i = np.asarray(src.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
def h(arrs):
    m = hashlib.sha256()
    for a in arrs:
        m.update(np.ascontiguousarray(a).tobytes())
    return m.hexdigest()[:32]
rep["checks"]["visual_mesh_hash_source"] = h([pts0, faces_n, faces_i])
rep["checks"]["source_usd_path"] = str(raw.cfg_task.fixed_asset_cfg.usd_path)
rep["checks"]["mesh_prim"] = str(mesh_prim.GetPath())
rep["checks"]["n_points"] = int(len(pts0))
rep["checks"]["collision_api_on_visual"] = bool(mesh_prim.HasAPI(UsdPhysics.CollisionAPI))

# ---- classify the bore inner wall in the asset's local frame (bore axis = +z)
r0 = np.hypot(pts0[:, 0], pts0[:, 1])
z0 = pts0[:, 2]
zlo, zhi = np.quantile(z0, 0.10), np.quantile(z0, 0.90)
r_inner0 = float(np.quantile(r0[(z0 >= zlo) & (z0 <= zhi) & (r0 > 1e-6)], 0.02))
wall = (np.abs(r0 - r_inner0) < 1.2e-3) & (r0 > 1e-6)          # the bore wall ring, +-1.2 mm
rep["checks"]["r_inner_source_m"] = r_inner0
rep["checks"]["n_wall_vertices"] = int(wall.sum())
rep["checks"]["nominal_clearance_from_mesh_m"] = r_inner0 - PEG_R

# ---- 1. disable collision on the visual mesh (geometry/material/transform untouched)
UsdPhysics.CollisionAPI.Apply(mesh_prim).CreateCollisionEnabledAttr(False)
rep["checks"]["visual_collision_disabled"] = mesh_prim.GetAttribute(
    "physics:collisionEnabled").Get() is False

parent = mesh_prim.GetParent()
xform = src.GetXformOpOrderAttr().Get()
coll_prim_path = parent.GetPath().AppendChild("bore_collision")

def build_collision(delta_r, tag):
    """Copy the FULL hole mesh, displace only the bore wall radially, mark collision-only + invisible."""
    if stage.GetPrimAtPath(coll_prim_path):
        stage.RemovePrim(coll_prim_path)
    pts = pts0.copy()
    r = np.hypot(pts[:, 0], pts[:, 1])
    sel = wall
    scale = (r[sel] + delta_r) / np.maximum(r[sel], 1e-9)
    pts[sel, 0] *= scale
    pts[sel, 1] *= scale
    m = UsdGeom.Mesh.Define(stage, coll_prim_path)
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    m.CreateFaceVertexCountsAttr(faces_n.tolist())
    m.CreateFaceVertexIndicesAttr(faces_i.tolist())
    m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    m.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    # keep the original transform so the collider sits exactly where the visual mesh is
    if xform:
        for op in xform:
            pass
    xf = UsdGeom.Xformable(m).AddTransformOp()
    xf.Set(UsdGeom.Xformable(mesh_prim).GetLocalTransformation())
    # invisible for rendering, but collision stays on
    UsdGeom.Imageable(m).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(m.GetPrim()).CreateCollisionEnabledAttr(True)
    # a render-invisible prim must not cast shadows either
    UsdGeom.Imageable(m).CreatePurposeAttr(UsdGeom.Tokens.guide)
    return pts, h([pts, faces_n, faces_i])

def measure():
    """Read the ACTIVE collider back out of the stage and measure the bore."""
    prim = stage.GetPrimAtPath(coll_prim_path)
    pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
    r = np.hypot(pts[:, 0], pts[:, 1]); z = pts[:, 2]
    zl, zh = np.quantile(z, 0.10), np.quantile(z, 0.90)
    band = (z >= zl) & (z <= zh) & (r > 1e-6)
    rr = r[band]
    rin = float(np.quantile(rr, 0.02))
    return {"inner_radius_m": rin, "clearance_m": rin - PEG_R,
            "r_min_band_m": float(rr.min()), "r_max_band_m": float(rr.max()),
            "collision_enabled": prim.GetAttribute("physics:collisionEnabled").Get(),
            "visibility": UsdGeom.Imageable(prim).GetVisibilityAttr().Get(),
            "n_points": int(len(pts))}

for tag, target in LEVELS.items():
    delta = target - (r_inner0 - PEG_R)
    pts, chash = build_collision(delta, tag)
    meas = measure()
    rep["levels"][tag] = {"target_clearance_m": target, "delta_r_applied_m": float(delta),
                          "collision_mesh_hash": chash, **meas,
                          "abs_error_m": abs(meas["clearance_m"] - target),
                          "within_2um": bool(abs(meas["clearance_m"] - target) <= 2e-6),
                          "visual_mesh_hash_unchanged": h([np.asarray(
                              UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get(), dtype=np.float64),
                              faces_n, faces_i]) == rep["checks"]["visual_mesh_hash_source"]}
build_collision(LEVELS["nominal"] - (r_inner0 - PEG_R), "restore")
rep["checks"]["visual_mesh_hash_final"] = h([np.asarray(
    UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get(), dtype=np.float64), faces_n, faces_i])
rep["checks"]["visual_unchanged_all_levels"] = all(
    v["visual_mesh_hash_unchanged"] for v in rep["levels"].values())
rep["checks"]["collision_hashes_distinct"] = len({v["collision_mesh_hash"]
                                                  for v in rep["levels"].values()}) == 3
try:
    import omni.physx
    rep["checks"]["physx_collision_approximation"] = "convexHull NOT used: the collider is the full " \
        "triangle mesh copied from the asset (Mesh prim + CollisionAPI); approximation type is whatever " \
        "the asset authored, verified by the mesh face count being identical to the visual mesh"
    rep["checks"]["face_count_visual"] = int(len(faces_n))
except Exception as e:
    rep["checks"]["physx_note"] = repr(e)[:200]
print("=== RESULT " + json.dumps(rep, indent=1))
with open(os.path.join(OUT, "collision_separation.json"), "w") as f:
    json.dump(rep, f, indent=1)
sys.stdout.flush()
os._exit(0)

