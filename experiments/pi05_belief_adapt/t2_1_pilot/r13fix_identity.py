"""Round 1.3-FIX - patch the SPAWN object (the one FactoryEnv actually uses)."""
import json, os, sys, hashlib
os.environ.setdefault("ACCEPT_EULA", "Y")
import numpy as np
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=False).app
import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics

LEVEL = sys.argv[1]
ASSETS = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets"
USD = os.path.abspath(os.path.join(ASSETS, "hole_pilot_%s.usd" % LEVEL))
EXPECT_R = {"tight": 4.013e-3, "nominal": 4.050e-3, "loose": 4.143e-3}[LEVEL]
rep = {"level": LEVEL, "expected_usd": USD, "usd_sha256": hashlib.sha256(open(USD, "rb").read()).hexdigest()}
task = "IsaacContrib-Factory-PegInsert-Direct"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
t = cfg.task
rep["has_fixed_asset_cfg"] = hasattr(t, "fixed_asset_cfg")
rep["has_fixed_asset_spawn"] = bool(hasattr(t, "fixed_asset") and hasattr(t.fixed_asset, "spawn"))
rep["spawn_usd_before"] = getattr(getattr(getattr(t, "fixed_asset", None), "spawn", None), "usd_path", None)
t.fixed_asset_cfg.usd_path = USD
t.fixed_asset.spawn.usd_path = USD
assert t.fixed_asset.spawn.usd_path == USD, "spawn assert failed: %r" % t.fixed_asset.spawn.usd_path
rep["spawn_usd_after"] = t.fixed_asset.spawn.usd_path
env = gym.make(task, cfg=cfg)
env.reset(seed=11)
stage = omni.usd.get_context().get_stage()
meshes = []
for p in Usd.PrimRange(stage.GetPseudoRoot()):
    if not p.IsA(UsdGeom.Mesh) or "FixedAsset" not in str(p.GetPath()):
        continue
    m = UsdGeom.Mesh(p)
    pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
    fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    ce = p.GetAttribute("physics:collisionEnabled").Get() if p.GetAttribute("physics:collisionEnabled") else None
    meshes.append({"path": str(p.GetPath()), "n_points": int(len(pts)), "n_faces": int(len(fc)),
                   "collision_api": bool(p.HasAPI(UsdPhysics.CollisionAPI)), "collisionEnabled": ce,
                   "geom_hash": hashlib.sha256(np.round(pts, 9).tobytes()+fc.tobytes()+fi.tobytes()).hexdigest()[:24],
                   "layer": str(m.GetPrimStack()[0].layer.identifier)[-46:] if m.GetPrimStack() else None})
rep["stage_meshes"] = meshes
col = [m for m in meshes if m["collisionEnabled"] is True]
vis = [m for m in meshes if m["collisionEnabled"] is False]
rep["n_visual"], rep["n_collision"] = len(vis), len(col)
rep["visual_points"] = [m["n_points"] for m in vis]
rep["collision_points"] = [m["n_points"] for m in col]
rep["visual_hashes"] = [m["geom_hash"] for m in vis]
rep["collision_hashes"] = [m["geom_hash"] for m in col]
rep["asset_swapped"] = bool(col and all(m["n_points"] == 1536 for m in col))
if col:
    prim = next(p for p in Usd.PrimRange(stage.GetPseudoRoot()) if p.IsA(UsdGeom.Mesh)
                and "FixedAsset" in str(p.GetPath())
                and p.GetAttribute("physics:collisionEnabled").Get() is True)
    V = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
    r = np.hypot(V[:, 0], V[:, 1]); z = V[:, 2]
    band = (z > z.min()+2e-3) & (z < z.max()-2e-3) & (r > 1e-6)
    rep["active_r_min_m"] = float(np.quantile(r[band], 0.02))
    rep["radius_err_um"] = abs(rep["active_r_min_m"] - EXPECT_R)*1e6
    rep["radius_ok"] = bool(rep["radius_err_um"] < 2.0)
print("=== RESULT " + json.dumps(rep, indent=1, default=str))
json.dump(rep, open("/home/student4/results/t2_1_pilot/r13fix_%s.json" % LEVEL, "w"), indent=1, default=str)
sys.stdout.flush(); os._exit(0)
