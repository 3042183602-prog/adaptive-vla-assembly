"""Falsifiable prediction test: with a 2 mm mouth chamfer, does the tilted peg get guided in?

Root cause (measured): the peg enters with ~2.03 deg residual tilt and the action space cannot
correct roll/pitch, so at 25 mm engagement it needs 25*tan(2.03 deg) = 884 um of room at the mouth.
A 1 mm chamfer provides only 1000 um of radial growth over 1 mm depth -> not enough at the plane
where the shank crosses.  A 2 mm chamfer gives 2000 um -> predicted to work.
"""
import json
import os
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = json.load(open("/home/student4/experiments/pi05_belief_adapt/stage0/stage0_design.json",
                        encoding="utf-8"))
PEG_R = 0.003993
Z0, Z1, HALF, N_TH = -0.003, 0.025, 0.0283, 128
ZR = [-3.0, -1.0, 2.0, 5.0, 8.0, 11.0, 14.0, 17.0, 19.0, 20.0, 21.0, 22.0, 22.5, 23.0, 23.5,
      23.8, 24.0, 24.25, 24.5, 24.75, 25.0]
OUTDIR = os.path.join(HERE, "assets_chamfer")
os.makedirs(OUTDIR, exist_ok=True)


def build(clearance_um, chamfer_m):
    name = "hole_chamfer%02dmm_%03dum.usd" % (int(round(chamfer_m * 1000)), int(clearance_um))
    out = os.path.join(OUTDIR, name)
    th = np.linspace(0, 2 * np.pi, N_TH, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    Rout = HALF / np.maximum(np.abs(ct), np.abs(st))
    zs = np.asarray(ZR) * 1e-3
    rin = np.full_like(zs, PEG_R + clearance_um * 1e-6)
    t = np.clip((zs - (Z1 - chamfer_m)) / chamfer_m, 0.0, 1.0)
    rin = rin + t * chamfer_m
    pts = []
    for k, z in enumerate(zs):
        for i in range(N_TH):
            pts.append((rin[k] * ct[i], rin[k] * st[i], float(z)))
        for i in range(N_TH):
            pts.append((Rout[i] * ct[i], Rout[i] * st[i], float(z)))
    pts = np.asarray(pts, float)

    def idx(k, ring, i):
        return k * 2 * N_TH + (0 if ring == "in" else N_TH) + (i % N_TH)

    tris = []
    for k in range(len(zs) - 1):
        for i in range(N_TH):
            j = i + 1
            a, b = idx(k, "in", i), idx(k, "in", j)
            c, d = idx(k + 1, "in", j), idx(k + 1, "in", i)
            tris += [(a, b, c), (a, c, d)]
            a, b = idx(k, "out", i), idx(k, "out", j)
            c, d = idx(k + 1, "out", j), idx(k + 1, "out", i)
            tris += [(a, d, c), (a, c, b)]
    for k, flip in ((0, False), (len(zs) - 1, True)):
        for i in range(N_TH):
            j = i + 1
            a, b = idx(k, "in", i), idx(k, "in", j)
            c, d = idx(k, "out", j), idx(k, "out", i)
            tt = [(a, b, c), (a, c, d)]
            tris += [tuple(reversed(x)) for x in tt] if flip else tt
    tris = np.asarray(tris, np.int64)

    orig = ("/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/"
            "Isaac/IsaacLab/Factory/factory_hole_8mm.usd")
    src = Usd.Stage.Open(orig)
    dp = src.GetDefaultPrim()
    vis_src = next(p for p in Usd.PrimRange(dp) if p.IsA(UsdGeom.Mesh))
    tmp = out + ".tmp.usd"
    if os.path.exists(tmp):
        os.remove(tmp)
    dst = Usd.Stage.CreateNew(tmp)
    UsdGeom.SetStageMetersPerUnit(dst, UsdGeom.GetStageMetersPerUnit(src))
    UsdGeom.SetStageUpAxis(dst, UsdGeom.Tokens.z)
    Sdf.CopySpec(src.GetRootLayer(), dp.GetPath(), dst.GetRootLayer(), dp.GetPath())
    dst.SetDefaultPrim(dst.GetPrimAtPath(dp.GetPath()))
    vis = dst.GetPrimAtPath(vis_src.GetPath())
    ca = vis.GetAttribute("physics:collisionEnabled")
    if not ca:
        UsdPhysics.CollisionAPI.Apply(vis).CreateCollisionEnabledAttr(False)
    else:
        ca.Set(False)
    cpath = vis.GetParent().GetPath().AppendChild("bore_collision")
    if dst.GetPrimAtPath(cpath):
        dst.RemovePrim(cpath)
    cp = UsdGeom.Mesh.Define(dst, cpath)
    cp.CreatePointsAttr([Gf.Vec3f(float(a[0]), float(a[1]), float(a[2])) for a in pts])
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
                                 Sdf.ValueTypeNames.Int).Set(8192)
    cp.GetPrim().CreateAttribute("physxSDFMeshCollision:sdfMargin",
                                 Sdf.ValueTypeNames.Float).Set(0.0)
    dst.GetRootLayer().Save()
    os.replace(tmp, out)
    return out


TARGETS = [(700.0, 2.0e-3), (130.0, 2.0e-3)]
paths = {}
for cl, ch in TARGETS:
    p = build(cl, ch)
    paths["%03dum_%dmm" % (int(cl), int(round(ch * 1000)))] = p
    print("BUILT %s" % os.path.basename(p), flush=True)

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

res = {}
for tag, usd in paths.items():
    cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
    cfg.task.fixed_asset_cfg.usd_path = usd
    cfg.task.fixed_asset.spawn.usd_path = usd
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
    for trial in range(2):
        env.reset()
        o = raw._get_observations()
        d = 0
        while isinstance(o, dict) and d < 4:
            o = o["policy"] if "policy" in o else next(iter(o.values()))
            d += 1
        try:
            player.reset()
        except Exception:
            pass
        dep = []
        for t in range(149):
            fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
            fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
            hp = raw.held_pos[0].detach().cpu().numpy().astype(float)
            x, y, z, w = fq
            a_h = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
            a_h /= np.linalg.norm(a_h)
            dep.append(-float(np.dot(hp - (fp + 0.025 * a_h), a_h)) * 1000.0)
            pol = player.get_action(o, is_deterministic=True)
            pol = torch.as_tensor(pol, dtype=torch.float32, device="cuda:0").reshape(1, 6)
            obs, rew, term, trunc, info = env.step(pol)
            o = obs
            d = 0
            while isinstance(o, dict) and d < 4:
                o = o["policy"] if "policy" in o else next(iter(o.values()))
                d += 1
            if bool(torch.as_tensor(term).reshape(-1)[0].item()):
                break
        res.setdefault(tag, []).append(round(max(dep), 2))
        print("CHAMFER2 %s trial %d max_depth=%.2fmm inserted=%s"
              % (tag, trial, round(max(dep), 2), bool(max(dep) > 20.0)), flush=True)
    env.close()
print("RESULT " + json.dumps(res), flush=True)
app.close()
