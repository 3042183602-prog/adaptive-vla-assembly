"""Does a 45 deg x 1 mm mouth chamfer (like the native factory hole) let the frozen policy insert?

The geometry audit found the native hole has a 45 deg x 1 mm mouth chamfer and a blind bottom at
z=0, while every Stage 0 asset is a straight through bore with NO chamfer.  That - not the
clearance - is the plausible reason the policy inserts into the native 507 um hole and not into a
700 um straight bore.  This builds one chamfered variant per level and tests insertion.
"""
import json
import os
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

HERE = "/home/student4/experiments/pi05_belief_adapt/m3_13"
sys.path.insert(0, "/home/student4/experiments/pi05_belief_adapt/stage0")
DESIGN = json.load(open("/home/student4/experiments/pi05_belief_adapt/stage0/stage0_design.json",
                        encoding="utf-8"))
RES = DESIGN["server"]["results_dir"]
REG = json.load(open(os.path.join(RES, "registry", "environments.json"), encoding="utf-8"))
PEG_R = 0.003993
Z0, Z1 = -0.003, 0.025
HALF = 0.0283
N_TH = 128
# denser rings near the mouth so the 45 deg chamfer is resolved
ZR = [-3.0, -1.0, 2.0, 5.0, 8.0, 11.0, 14.0, 17.0, 19.0, 20.5, 21.5, 22.0, 22.5, 23.0, 23.5,
      23.8, 24.0, 24.25, 24.5, 24.75, 25.0]
CHAMFER_M = 1.0e-3


def r_of_z(z, r_nom):
    """Straight bore, then a 45 deg chamfer over the top CHAMFER_M."""
    z = np.asarray(z, float)
    r = np.full_like(z, r_nom, dtype=float)
    c0 = Z1 - CHAMFER_M
    t = np.clip((z - c0) / CHAMFER_M, 0.0, 1.0)
    return r + t * CHAMFER_M


def mesh(r_nom):
    th = np.linspace(0, 2 * np.pi, N_TH, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    Rout = HALF / np.maximum(np.abs(ct), np.abs(st))
    zs = np.asarray(ZR) * 1e-3
    rin = r_of_z(zs, r_nom)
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
            t = [(a, b, c), (a, c, d)]
            tris += [tuple(reversed(x)) for x in t] if flip else t
    return pts, np.asarray(tris, np.int64), rin


def build(clearance_um, outdir):
    name = "hole_chamfer_%03dum.usd" % int(round(clearance_um))
    out = os.path.join(outdir, name)
    orig = os.path.join("/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com",
                        "Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_hole_8mm.usd")
    src = Usd.Stage.Open(orig)
    dp = src.GetDefaultPrim()
    vis_src = next(p for p in Usd.PrimRange(dp) if p.IsA(UsdGeom.Mesh))
    pts, tris, rin = mesh(PEG_R + clearance_um * 1e-6)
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
                                 Sdf.ValueTypeNames.Int).Set(8192)
    cp.GetPrim().CreateAttribute("physxSDFMeshCollision:sdfMargin",
                                 Sdf.ValueTypeNames.Float).Set(0.0)
    dst.GetRootLayer().Save()
    os.replace(tmp, out)
    return out, float(rin[0] * 1e6), float(rin[-1] * 1e6)


if __name__ == "__main__":
    outdir = os.path.join(HERE, "assets_chamfer")
    os.makedirs(outdir, exist_ok=True)
    built = {}
    for lvl in (20, 40, 70, 130, 260, 700):
        p, r0, r1 = build(float(lvl), outdir)
        built[lvl] = p
        print("BUILT %s  straight_clearance=%.2fum mouth_clearance=%.2fum"
              % (os.path.basename(p), r0 - PEG_R * 1e6, r1 - PEG_R * 1e6), flush=True)
    json.dump(built, open(os.path.join(outdir, "built.json"), "w"), indent=1)
