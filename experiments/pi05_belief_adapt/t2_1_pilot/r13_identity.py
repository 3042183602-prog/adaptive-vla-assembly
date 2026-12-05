"""Round 1.3 - asset injection via the module-level task cfg instance + full stage identity."""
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
USD = os.path.join(ASSETS, "hole_pilot_%s.usd" % LEVEL)
EXPECT_R = {"tight": 4.013e-3, "nominal": 4.050e-3, "loose": 4.143e-3}[LEVEL]
rep = {"level": LEVEL, "expected_usd": USD}

# --- Task 1: patch the MODULE-LEVEL instance of the task cfg (instantiated at import time)
import isaaclab_tasks.contrib.factory.factory_tasks_cfg as FTC
patched = []
for n in dir(FTC):
    o = getattr(FTC, n, None)
    if isinstance(o, type):
        fac = getattr(o, "fixed_asset_cfg", None)
        if fac is not None and hasattr(fac, "usd_path"):
            fac.usd_path = USD
            patched.append(n)
rep["task_cfg_classes_patched"] = patched

task = "IsaacContrib-Factory-PegInsert-Direct"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
got = getattr(getattr(cfg, "task", cfg), "fixed_asset_cfg", None)
rep["cfg_usd_after_parse"] = getattr(got, "usd_path", None)
assert rep["cfg_usd_after_parse"] == USD, "ASSERT FAIL: cfg usd path is %r" % rep["cfg_usd_after_parse"]
env = gym.make(task, cfg=cfg)
env.reset(seed=11)
stage = omni.usd.get_context().get_stage()
meshes = []
for p in Usd.PrimRange(stage.GetPseudoRoot()):
    if not p.IsA(UsdGeom.Mesh):
        continue
    path = str(p.GetPath())
    if "FixedAsset" not in path:
        continue
    m = UsdGeom.Mesh(p)
    pts = np.asarray(m.GetPointsAttr().Get(), dtype=np.float64)
    fc = np.asarray(m.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    fi = np.asarray(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    ce = p.GetAttribute("physics:collisionEnabled").Get() if p.GetAttribute("physics:collisionEnabled") else None
    meshes.append({"path": path, "n_points": int(len(pts)), "n_faces": int(len(fc)),
                   "collision_api": bool(p.HasAPI(UsdPhysics.CollisionAPI)), "collisionEnabled": ce,
                   "approx": str(p.GetAttribute("physxCollision:contactOffset").Get())
                   if p.GetAttribute("physxCollision:contactOffset") else None,
                   "geom_hash": hashlib.sha256(np.round(pts, 9).tobytes()
                                               + fc.tobytes() + fi.tobytes()).hexdigest()[:24],
                   "layer": str(m.GetPrimStack()[0].layer.identifier)[-40:] if m.GetPrimStack() else None})
rep["stage_meshes"] = meshes
col = [m for m in meshes if m["collisionEnabled"] is True]
vis = [m for m in meshes if m["collisionEnabled"] is False]
rep["n_collision"] = len(col); rep["n_visual"] = len(vis)
rep["visual_points"] = [m["n_points"] for m in vis]
rep["collision_points"] = [m["n_points"] for m in col]
rep["visual_hashes"] = [m["geom_hash"] for m in vis]
rep["collision_hashes"] = [m["geom_hash"] for m in col]
rep["asset_swapped"] = bool(col and all(m["n_points"] == 1536 for m in col))
# active collider bore radius, measured independently from its points
if col:
    prim = next(p for p in Usd.PrimRange(stage.GetPseudoRoot())
                if p.IsA(UsdGeom.Mesh) and "FixedAsset" in str(p.GetPath())
                and p.GetAttribute("physics:collisionEnabled").Get() is True)
    V = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
    r = np.hypot(V[:, 0], V[:, 1]); z = V[:, 2]
    band = (z > z.min() + 2e-3) & (z < z.max() - 2e-3) & (r > 1e-6)
    rep["active_r_min_m"] = float(np.quantile(r[band], 0.02))
    rep["expected_r_m"] = EXPECT_R
    rep["radius_err_um"] = abs(rep["active_r_min_m"] - EXPECT_R) * 1e6
    rep["radius_ok"] = bool(rep["radius_err_um"] < 2.0)
print("=== RESULT " + json.dumps(rep, indent=1, default=str))
json.dump(rep, open("/home/student4/results/t2_1_pilot/r13_identity_%s.json" % LEVEL, "w"), indent=1, default=str)
sys.stdout.flush(); os._exit(0)
