"""Is the generated bore actually open in the COOKED physics geometry?

Builds the same 700 um bore with three SDF resolutions and runs one insertion attempt per variant.
A bore that admits the peg at one resolution and not another isolates the cooker as the cause;
a bore that admits it at none means the defect is in the mesh, not the resolution.
"""
import json
import math
import os
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = json.load(open(os.path.join(HERE, "stage0_design.json"), encoding="utf-8"))
RES = DESIGN["server"]["results_dir"]
OUTDIR = os.path.join(DESIGN["server"]["assets_dir"], "sdf_probe")
os.makedirs(OUTDIR, exist_ok=True)
PEG_R = 0.003993
sys.path.insert(0, HERE)
from make_env_assets import bore_mesh, find_original  # noqa: E402

orig = find_original(DESIGN)
src = Usd.Stage.Open(orig)
dp = src.GetDefaultPrim()
orig_mesh = next(p for p in Usd.PrimRange(dp) if p.IsA(UsdGeom.Mesh))
RESOLUTIONS = [256, 1024, 4096, 8192]
paths = {}
for res in RESOLUTIONS:
    pts, tris, r_in, zs = bore_mesh(PEG_R + 700e-6, 0.0, 0.0)
    out = os.path.join(OUTDIR, "hole_sdfres_%d.usd" % res)
    tmp = out + ".tmp.usd"
    if os.path.exists(tmp):
        os.remove(tmp)
    dst = Usd.Stage.CreateNew(tmp)
    UsdGeom.SetStageMetersPerUnit(dst, UsdGeom.GetStageMetersPerUnit(src))
    UsdGeom.SetStageUpAxis(dst, UsdGeom.Tokens.z)
    Sdf.CopySpec(src.GetRootLayer(), dp.GetPath(), dst.GetRootLayer(), dp.GetPath())
    dst.SetDefaultPrim(dst.GetPrimAtPath(dp.GetPath()))
    vis = dst.GetPrimAtPath(orig_mesh.GetPath())
    cattr = vis.GetAttribute("physics:collisionEnabled")
    if not cattr:
        UsdPhysics.CollisionAPI.Apply(vis).CreateCollisionEnabledAttr(False)
    else:
        cattr.Set(False)
    cpath = vis.GetParent().GetPath().AppendChild("bore_collision")
    if dst.GetPrimAtPath(cpath):
        dst.RemovePrim(cpath)
    cp = UsdGeom.Mesh.Define(dst, cpath)
    cp.CreatePointsAttr([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts])
    cp.CreateFaceVertexCountsAttr([3] * len(tris))
    cp.CreateFaceVertexIndicesAttr([int(x) for x in tris.reshape(-1)])
    cp.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    cp.CreateOrientationAttr(UsdGeom.Tokens.rightHanded)
    UsdPhysics.CollisionAPI.Apply(cp.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(cp.GetPrim()).CreateApproximationAttr().Set("sdf")
    sch = list(cp.GetPrim().GetAppliedSchemas())
    if "PhysxSDFMeshCollisionAPI" not in sch:
        sch.append("PhysxSDFMeshCollisionAPI")
        cp.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(sch))
    cp.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.005)
    cp.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    cp.GetPrim().CreateAttribute("physxSDFMeshCollision:sdfResolution",
                                 Sdf.ValueTypeNames.Int).Set(int(res))
    cp.GetPrim().CreateAttribute("physxSDFMeshCollision:sdfMargin",
                                 Sdf.ValueTypeNames.Float).Set(0.0)
    dst.GetRootLayer().Save()
    os.replace(tmp, out)
    paths[res] = out
print("BUILT " + json.dumps({str(k): v for k, v in paths.items()}), flush=True)

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"headless": True, "enable_cameras": False}).app
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402

for res in RESOLUTIONS:
    cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
    cfg.task.fixed_asset_cfg.usd_path = paths[res]
    cfg.task.fixed_asset.spawn.usd_path = paths[res]
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path="/World/envs/env_.*/HeldAsset/" + DESIGN["peg"]["body_name"],
        filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
        track_contact_points=False, force_threshold=1e-9)
    env = gym.make(DESIGN["task"], cfg=cfg)
    raw = env.unwrapped
    wenv = RlGamesVecEnvWrapper(env, "cuda:0", 100.0, 1.0)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper",
                                          "env_creator": lambda **kw: wenv})
    runner = Runner()
    runner.load(yaml.safe_load(open(DESIGN["server"]["ppo_cfg"], encoding="utf-8")))
    runner.reset()
    player = runner.create_player()
    player.env = wenv
    player.restore(DESIGN["server"]["ppo_ckpt"])
    player.is_deterministic = True
    env.reset()
    o = raw._get_observations()
    o = o["policy"] if isinstance(o, dict) else o
    try:
        player.reset()
    except Exception:
        pass
    cs = raw.scene["held_contact"]
    dep, lat, F = [], [], 0.0
    for t in range(149):
        fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
        fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
        hp = raw.held_pos[0].detach().cpu().numpy().astype(float)
        x, y, z, w = fq
        a_h = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        a_h /= np.linalg.norm(a_h)
        dv = hp - (fp + 0.025 * a_h)
        dep.append(-float(np.dot(dv, a_h)) * 1000.0)
        lat.append(float(np.linalg.norm(dv - np.dot(dv, a_h) * a_h)) * 1000.0)
        fm = cs.data.force_matrix_w
        if fm is not None:
            F = max(F, float(np.linalg.norm(fm.detach().cpu().numpy().reshape(-1, 3), axis=1).max()))
        pol = player.get_action(o, is_deterministic=True)
        pol = torch.as_tensor(pol, dtype=torch.float32, device="cuda:0").reshape(1, 6)
        obs, rew, term, trunc, info = env.step(pol)
        o = obs["policy"] if isinstance(obs, dict) else obs
        if bool(torch.as_tensor(term).reshape(-1)[0].item()):
            break
    print("SDFPROBE " + json.dumps({"sdf_resolution": res, "max_depth_mm": round(max(dep), 2),
                                    "min_lateral_mm": round(min(lat), 3),
                                    "max_force_n": round(F, 2),
                                    "inserted": bool(max(dep) > 20.0)}), flush=True)
    env.close()
app.close()
