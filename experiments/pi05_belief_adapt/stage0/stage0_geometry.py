"""Where is the peg, really?  Print the geometric ground truth the Factory task uses."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = json.load(open(os.path.join(HERE, "stage0_design.json"), encoding="utf-8"))
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"headless": True, "enable_cameras": False}).app
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.contrib.factory import factory_utils  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402

cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
env = gym.make(DESIGN["task"], cfg=cfg)
raw = env.unwrapped
env.reset()
env.step(torch.zeros((1, 6), device="cuda:0"))

def np_(t):
    return t.detach().cpu().numpy().reshape(-1)

held = raw.scene["held_asset"]
fixed = raw.scene["fixed_asset"]
print("held body names:", list(held.data.body_names))
print("held joint names:", list(held.data.joint_names))
print("fixed body names:", list(fixed.data.body_names))
print("cfg fixed_asset_cfg height=%r base_height=%r" % (
    getattr(raw.cfg_task.fixed_asset_cfg, "height", None),
    getattr(raw.cfg_task.fixed_asset_cfg, "base_height", None)))
print("cfg held_asset_cfg height=%r " % (getattr(raw.cfg_task.held_asset_cfg, "height", None),))
print("fixed_pos_w", np_(fixed.data.root_pos_w[0]))
print("held_pos_w ", np_(held.data.root_pos_w[0]))
for i, n in enumerate(held.data.body_names):
    print("  held body %-24s pos_w %s" % (n, np_(held.data.body_pos_w[0, i])))
print("fingertip_midpoint_pos", np_(raw.fingertip_midpoint_pos[0]))
hb, hq = factory_utils.get_held_base_pose(raw.held_pos, raw.held_quat, raw.cfg_task.name,
                                          raw.cfg_task.fixed_asset_cfg, raw.num_envs, raw.device)
tp, tq = factory_utils.get_target_held_base_pose(raw.fixed_pos, raw.fixed_quat, raw.cfg_task.name,
                                                 raw.cfg_task.fixed_asset_cfg, raw.num_envs,
                                                 raw.device)
print("held_base_pos  ", np_(hb[0]))
print("target_base_pos", np_(tp[0]))
print("delta (base - target)", np_(hb[0]) - np_(tp[0]))
print("task cfg:", {k: getattr(raw.cfg_task, k) for k in
                    ("name", "success_threshold", "engage_threshold", "ee_success_yaw")
                    if hasattr(raw.cfg_task, k)})

# peg geometry in its own frame
stage = Usd.Stage.Open(DESIGN["server"]["original_hole_usd"].replace(
    "factory_hole_8mm.usd", "factory_peg_8mm.usd"))
for p in Usd.PrimRange(stage.GetPseudoRoot()):
    if p.IsA(UsdGeom.Mesh):
        pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
        print("PEG mesh %-50s n=%d z=[%.4f, %.4f] r_max=%.4f" % (
            str(p.GetPath()), len(pts), pts[:, 2].min(), pts[:, 2].max(),
            np.hypot(pts[:, 0], pts[:, 1]).max()))
app.close()
