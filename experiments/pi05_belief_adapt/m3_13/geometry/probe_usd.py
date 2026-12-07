#!/usr/bin/env python3
"""Inventory USD prims, meshes and physics attributes without Isaac Sim app.

Usage:
  python probe_usd.py FILE [FILE ...]
"""
import json
import sys
from pxr import Usd, UsdGeom, UsdPhysics, Gf


def attr_value(prim, name):
    a = prim.GetAttribute(name)
    if not a or not a.IsValid():
        return None
    v = a.Get()
    if v is None:
        return None
    if isinstance(v, (bool, int, float, str)):
        return v
    try:
        return [float(x) for x in v]
    except Exception:
        return str(v)


def xform_world(prim):
    x = UsdGeom.Xformable(prim)
    if not x:
        return None
    m = x.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return [[float(m[r][c]) for c in range(4)] for r in range(4)]


def main(paths):
    out = {}
    for path in paths:
        st = Usd.Stage.Open(path)
        rec = {
            "path": path,
            "default_prim": str(st.GetDefaultPrim().GetPath()) if st.GetDefaultPrim() else None,
            "meters_per_unit": float(UsdGeom.GetStageMetersPerUnit(st)),
            "up_axis": str(UsdGeom.GetStageUpAxis(st)),
            "prims": [],
        }
        for p in Usd.PrimRange(st.GetPseudoRoot()):
            if not p or not p.IsValid():
                continue
            typ = p.GetTypeName()
            item = {
                "path": str(p.GetPath()),
                "type": str(typ),
                "active": bool(p.IsActive()),
                "defined": bool(p.IsDefined()),
                "children": [str(c.GetName()) for c in p.GetChildren()],
                "applied_schemas": list(p.GetAppliedSchemas()),
                "attrs": {},
            }
            for an in ("physics:collisionEnabled", "physics:rigidBodyEnabled",
                       "physics:approximation", "physxCollision:approximation",
                       "physxCollision:sdfResolution", "physxCollision:sdfMargin",
                       "physxCollision:contactOffset", "physxCollision:restOffset",
                       "xformOp:translate", "xformOp:orient", "xformOp:scale"):
                item["attrs"][an] = attr_value(p, an)
            if typ == "Mesh":
                m = UsdGeom.Mesh(p)
                pts = m.GetPointsAttr().Get()
                fv = m.GetFaceVertexIndicesAttr().Get()
                fc = m.GetFaceVertexCountsAttr().Get()
                item["mesh"] = {
                    "n_points": len(pts) if pts else 0,
                    "n_faces": len(fc) if fc else 0,
                    "n_face_indices": len(fv) if fv else 0,
                    "world_transform": xform_world(p),
                    "has_physx_sdf_api": bool(p.HasAPI("PhysxSDFMeshCollisionAPI") or p.HasAPI("PhysxSchema:PhysxSDFMeshCollisionAPI")),
                }
                if pts:
                    import numpy as np
                    V = np.asarray(pts, dtype=float)
                    item["mesh"]["local_bounds"] = [[float(V[:, i].min()), float(V[:, i].max())] for i in range(3)]
            rec["prims"].append(item)
        out[path] = rec
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
