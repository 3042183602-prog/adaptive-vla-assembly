"""Round 1.4 Task 1 - audit the physics topology of the ORIGINAL hole asset."""
import json, os, sys
os.environ.setdefault("ACCEPT_EULA", "Y")
import numpy as np
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=False).app
import gymnasium as gym
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics, Gf

task = "IsaacContrib-Factory-PegInsert-Direct"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
env = gym.make(task, cfg=cfg); env.reset(seed=11)
stage = omni.usd.get_context().get_stage()

def walk(p, depth=0, out=None):
    if out is None: out = []
    if not str(p.GetPath()).startswith("/World/envs/env_0/FixedAsset"):
        return out
    x = UsdGeom.Xformable(p)
    lt = x.GetLocalTransformation() if x else None
    rec = {"prim_path": str(p.GetPath()), "depth": depth, "type": p.GetTypeName(),
           "applied": sorted(p.GetAppliedSchemas()),
           "rigid_body": bool(p.HasAPI(UsdPhysics.RigidBodyAPI)),
           "collision": bool(p.HasAPI(UsdPhysics.CollisionAPI)),
           "articulation_root": bool(p.HasAPI(UsdPhysics.ArticulationRootAPI)),
           "mass_api": bool(p.HasAPI(UsdPhysics.MassAPI)),
           "local_transform": [list(r) for r in np.asarray(lt)] if lt is not None else None}
    if p.IsA(UsdPhysics.FixedJoint) or "Joint" in str(p.GetTypeName()):
        j = UsdPhysics.Joint(p)
        rec["joint"] = {"body0": [str(r) for r in (j.GetBody0Rel().GetTargets() or [])],
                        "body1": [str(r) for r in (j.GetBody1Rel().GetTargets() or [])],
                        "local_pos0": str(j.GetLocalPos0Attr().Get()),
                        "local_pos1": str(j.GetLocalPos1Attr().Get())}
    if rec["mass_api"]:
        m = UsdPhysics.MassAPI(p)
        rec["mass"] = {"mass": m.GetMassAttr().Get(),
                       "diagonal_inertia": str(m.GetDiagonalInertiaAttr().Get()),
                       "center_of_mass": str(m.GetCenterOfMassAttr().Get())}
    if p.IsA(UsdGeom.Mesh):
        pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
        rec["mesh"] = {"n_points": int(len(pts)),
                       "collisionEnabled": (p.GetAttribute("physics:collisionEnabled").Get()
                                            if p.GetAttribute("physics:collisionEnabled") else None),
                       "approx": str(p.GetAttribute("physxCollision:contactOffset").Get()) if p.GetAttribute("physics:collisionEnabled") else None}
    out.append(rec)
    for c in p.GetChildren():
        walk(c, depth+1, out)
    return out

root = None
for p in Usd.PrimRange(stage.GetPseudoRoot()):
    if str(p.GetPath()) == "/World/envs/env_0/FixedAsset":
        root = p; break
topo = walk(root) if root else []
rep = {"fixed_asset_root": str(root.GetPath()) if root else None,
       "n_prims": len(topo), "prims": topo,
       "summary": {"articulation_root_prims": [r["prim_path"] for r in topo if r["articulation_root"]],
                   "rigid_body_prims": [r["prim_path"] for r in topo if r["rigid_body"]],
                   "collision_prims": [r["prim_path"] for r in topo if r["collision"]],
                   "mesh_prims": [(r["prim_path"], r.get("mesh", {}).get("n_points")) for r in topo if "mesh" in r],
                   "joints": [r["prim_path"] for r in topo if "joint" in r],
                   "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None}}
print("=== RESULT " + json.dumps(rep, indent=1, default=str)[:5000])
json.dump(rep, open("/home/student4/results/t2_1_pilot/original_physics_topology.json", "w"), indent=1, default=str)
sys.stdout.flush(); os._exit(0)
