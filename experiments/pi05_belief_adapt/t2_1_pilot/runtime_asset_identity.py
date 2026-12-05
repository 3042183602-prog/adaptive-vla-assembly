import json, os, sys, traceback
os.environ.setdefault("ACCEPT_EULA", "Y")
import numpy as np
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=False).app
import gymnasium as gym, torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.sensors import ContactSensorCfg
import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics

LEVEL = sys.argv[1] if len(sys.argv) > 1 else "tight"
ASSETS = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets"
TARGET = {"tight": "dc4a9671", "nominal": "fa639d11", "loose": "59906dfc"}[LEVEL]
CU = {"tight": 18.93e-6, "nominal": 55.92e-6, "loose": 148.89e-6}[LEVEL]
usd = os.path.join(ASSETS, "hole_pilot_%s.usd" % LEVEL)
rep = {"level": LEVEL, "requested_usd": usd}
task = "IsaacContrib-Factory-PegInsert-Direct"
cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
rep["cfg_type"] = str(type(cfg))
rep["cfg_has"] = [n for n in dir(cfg) if "asset" in n or n == "task"][:20]
# find the task sub-config that actually holds fixed_asset_cfg, reporting WHICH path we used
holder_path = None
for path in ("task", "cfg_task", ""):
    obj = cfg
    ok = True
    for part in ([path] if path else []):
        obj = getattr(obj, part, None)
        if obj is None:
            ok = False
    if ok and obj is not None and hasattr(obj, "fixed_asset_cfg"):
        obj.fixed_asset_cfg.usd_path = usd
        try:
            obj.fixed_asset_cfg.spawn.activate_contact_sensors = True
        except Exception:
            pass
        holder_path = path or "<cfg root>"
        break
rep["holder_path_used"] = holder_path
cfg.scene.contact_sensor = ContactSensorCfg(prim_path="/World/envs/env_.*/FixedAsset/.*",
                                            update_period=0.0, history_length=0)
env = gym.make(task, cfg=cfg)
env.reset(seed=11)
raw = env.unwrapped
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
                       "visibility": str(UsdGeom.Imageable(p).GetVisibilityAttr().Get())})
rep["stage_meshes"] = meshes
rep["n_meshes"] = len(meshes)
rep["collision_mesh_points"] = [m["n_points"] for m in meshes if m["collisionEnabled"] is True]
rep["asset_swapped"] = bool(1536 in rep["collision_mesh_points"])
# smoke: three offsets
cs = raw.scene["contact_sensor"]
rows = []
for ratio in (0.0, 0.5, 1.5):
    env.reset(seed=11)
    off = ratio * CU
    ncon = 0; first = None; fmax = 0.0
    for k in range(60):
        a = torch.zeros((1, 6), device="cuda")
        a[0, 0] = float(off) / max(CU, 1e-9) * 0.02
        a[0, 2] = -0.2
        env.step(a)
        f = cs.data.net_forces_w
        fm = float(torch.linalg.norm(f[0]).item()) if f is not None else 0.0
        if fm > 1e-6:
            ncon += 1
            if first is None:
                first = k
            fmax = max(fmax, fm)
    hp = raw.fixed_pos[0].detach().cpu().numpy(); pp = raw.held_pos[0].detach().cpu().numpy()
    rows.append({"offset_ratio": ratio, "requested_offset_um": off*1e6,
                 "actual_offset_xy_um": [float((pp[0]-hp[0])*1e6), float((pp[1]-hp[1])*1e6)],
                 "n_contact_steps": ncon, "first_contact_step": first, "max_force_n": fmax})
rep["smoke"] = rows
print("=== RESULT " + json.dumps(rep, indent=1, default=str))
json.dump(rep, open("/home/student4/results/t2_1_pilot/asset_identity_%s.json" % LEVEL, "w"), indent=1, default=str)
sys.stdout.flush(); os._exit(0)

