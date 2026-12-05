"""Round 1.2 - force the asset through the REAL construction path and assert on the stage."""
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

LEVEL = sys.argv[1] if len(sys.argv) > 1 else "tight"
ASSETS = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets"
USD = os.path.join(ASSETS, "hole_pilot_%s.usd" % LEVEL)
rep = {"level": LEVEL, "expected_usd": USD}

# ---- patch the DATACLASS CONSTRUCTOR of Hole8mm so every fresh instance carries our path
import isaaclab_tasks.contrib.factory.factory_tasks_cfg as FTC
cls = getattr(FTC, "Hole8mm", None)
rep["hole8mm_class"] = str(cls)
if cls is not None:
    orig_init = cls.__init__
    def patched(self, *a, **kw):
        kw["usd_path"] = USD
        orig_init(self, *a, **kw)
    cls.__init__ = patched
    rep["constructor_patched"] = True


# ROOT CAUSE: the task cfg (PegInsert) instantiates Hole8mm() at MODULE IMPORT time, and
# parse_env_cfg deep-copies that instance. Patching Hole8mm.__init__ afterwards cannot help.
# So patch the module-level INSTANCE held by the task cfg class.
_patched = []
for _n in dir(FTC):
    _o = getattr(FTC, _n, None)
    if _o is None or not isinstance(_o, type):
        continue
    _fac = getattr(_o, "fixed_asset_cfg", None)
    if _fac is not None and hasattr(_fac, "usd_path"):
        try:
            _fac.usd_path = USD
            _patched.append(_n)
        except Exception:
            pass
rep["task_cfg_classes_patched"] = _patched

task = "IsaacContrib-Factory-PegInsert-Direct"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
fac = None
for name in ("task",):
    o = getattr(cfg, name, None)
    if o is not None and hasattr(o, "fixed_asset_cfg"):
        fac = o.fixed_asset_cfg
rep["cfg_task_usd_after_parse"] = getattr(fac, "usd_path", None)
rep["parse_matches_expected"] = bool(rep["cfg_task_usd_after_parse"] == USD)
if not rep["parse_matches_expected"]:
    rep["fatal"] = "parse_env_cfg did not pick up the patched constructor"
    print("=== RESULT " + json.dumps(rep, indent=1)); sys.stdout.flush(); os._exit(2)
env = gym.make(task, cfg=cfg)
env.reset(seed=11)
stage = omni.usd.get_context().get_stage()
meshes = []
for p in Usd.PrimRange(stage.GetPseudoRoot()):
    if p.IsA(UsdGeom.Mesh) and "FixedAsset" in str(p.GetPath()):
        m = UsdGeom.Mesh(p)
        pts = np.asarray(m.GetPointsAttr().Get())
        meshes.append({"path": str(p.GetPath()), "n_points": int(len(pts)),
                       "collision_api": bool(p.HasAPI(UsdPhysics.CollisionAPI)),
                       "collisionEnabled": (p.GetAttribute("physics:collisionEnabled").Get()
                                            if p.GetAttribute("physics:collisionEnabled") else None),
                       "layer": str(UsdGeom.Mesh(p).GetPrimStack()[0].layer.identifier)
                                if p.GetPrimStack() else None,
                       "points_sha256": hashlib.sha256(np.ascontiguousarray(pts, dtype=np.float32).tobytes()).hexdigest()[:24]})
rep["stage_meshes"] = meshes
cols = [m for m in meshes if m["collisionEnabled"] is True]
rep["collision_meshes"] = cols
rep["asset_swapped_1536"] = bool(any(m["n_points"] == 1536 for m in cols))
rep["n_collision_meshes"] = len(cols)
# independent geometric probe: does the ACTIVE collider have a bore of the expected radius?
prim = next((p for p in Usd.PrimRange(stage.GetPseudoRoot())
             if p.IsA(UsdGeom.Mesh) and "FixedAsset" in str(p.GetPath())
             and p.GetAttribute("physics:collisionEnabled").Get() is True), None)
if prim is not None:
    V = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
    r = np.hypot(V[:, 0], V[:, 1]); z = V[:, 2]
    band = (z > z.min() + 0.002) & (z < z.max() - 0.002) & (r > 1e-6)
    rep["active_collider_r_min_mm"] = float(np.quantile(r[band], 0.02) * 1000)
    rep["expected_r_mm"] = {"tight": 4.013, "nominal": 4.050, "loose": 4.143}[LEVEL]
    rep["radius_matches_expected"] = bool(abs(rep["active_collider_r_min_mm"] - rep["expected_r_mm"]) < 0.005)
print("=== RESULT " + json.dumps(rep, indent=1))
json.dump(rep, open("/home/student4/results/t2_1_pilot/identity2_%s.json" % LEVEL, "w"), indent=1)
sys.stdout.flush(); os._exit(0)

