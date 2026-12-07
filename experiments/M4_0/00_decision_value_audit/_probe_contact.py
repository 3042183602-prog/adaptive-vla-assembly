#!/usr/bin/env python3
import os, sys, json, math
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA","YES")
os.environ.setdefault("CUDA_VISIBLE_DEVICES","0")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD","1")
from isaaclab.app import AppLauncher
L=AppLauncher({"headless":True,"enable_cameras":False}); app=L.app
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import audit_common as C
envs,_=C.load_envs(); row=envs["L020_S0"]
h=C.build_env(C.make_row(row,env_id="CONTACT_PROBE"))
# print all prim paths containing forge or FixedAsset
import omni.usd
stage=omni.usd.get_context().get_stage()
paths=[]
for p in stage.Traverse():
    s=str(p.GetPath())
    if ("FixedAsset" in s or "forge" in s.lower()) and ("env_0" in s):
        paths.append({"path":s,"type":p.GetTypeName()})
print("PATHS "+json.dumps(paths[:200],indent=1))
obs=C.reset_matched(h,{"lateral_um":30,"tilt_deg":0.4,"gap_um":0.0})
print("PRE",json.dumps(C.measure(h),indent=1))
cs=h["cs"]
print("SENSOR prim",cs.cfg.prim_path,"filter",cs.cfg.filter_prim_paths_expr)
print("force matrix",None if cs.data.force_matrix_w is None else cs.data.force_matrix_w.detach().cpu().numpy().tolist())
print("net",None if cs.data.net_forces_w is None else cs.data.net_forces_w.detach().cpu().numpy().tolist())
# step with down action
C.step(h,[0,0,-1,0,0,0])
print("POST",json.dumps(C.measure(h),indent=1))
print("force matrix post",None if cs.data.force_matrix_w is None else cs.data.force_matrix_w.detach().cpu().numpy().tolist())
print("net post",None if cs.data.net_forces_w is None else cs.data.net_forces_w.detach().cpu().numpy().tolist())
print("raw actions",h["raw"].actions.detach().cpu().numpy().tolist())
app.close()