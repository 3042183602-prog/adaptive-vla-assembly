#!/usr/bin/env python3
import os, sys, json
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA","YES")
os.environ.setdefault("CUDA_VISIBLE_DEVICES","0")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD","1")
from isaaclab.app import AppLauncher
L=AppLauncher({"headless":True,"enable_cameras":False}); app=L.app
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import audit_common as C
envs,_=C.load_envs(); row=envs["L020_S0"]
h=C.build_env(C.make_row(row,env_id="GEOM_PROBE"))
C.reset_matched(h,{"lateral_um":30,"tilt_deg":0.4,"gap_um":0.0})
from pxr import Usd, UsdGeom
stage = __import__("omni.usd", fromlist=["usd"]).get_context().get_stage()
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
for path in ["/World/envs/env_0/HeldAsset/forge_round_peg_8mm/mesh",
             "/World/envs/env_0/FixedAsset/forge_hole_8mm/forge_hole_8mm/mesh",
             "/World/envs/env_0/FixedAsset/forge_hole_8mm/forge_hole_8mm/bore_collision"]:
    prim=stage.GetPrimAtPath(path)
    if not prim:
        print("MISSING",path); continue
    r=cache.ComputeWorldBound(prim).ComputeAlignedRange()
    print("BBOX",path,"min",list(r.GetMin()),"max",list(r.GetMax()))
print("MEASURE",json.dumps(C.measure(h),indent=1))
# sensor variants: nested body + collider
import torch
from isaaclab.sensors import ContactSensorCfg
# cannot add after env build; print existing sensor data only
print("fm",h["cs"].data.force_matrix_w.detach().cpu().numpy().tolist())
app.close()
