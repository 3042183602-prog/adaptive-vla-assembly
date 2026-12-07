"""Bisect the Factory SIGSEGV: same 2 mm-chamfer asset, but ZERO actions (no PPO).

If this survives 60 steps, the crash lives in the PPO/observation path, not in the asset or scene.
"""
import json
import os

import numpy as np

DESIGN = json.load(open("/home/student4/experiments/pi05_belief_adapt/stage0/stage0_design.json",
                        encoding="utf-8"))
USD = ("/home/student4/experiments/pi05_belief_adapt/m3_13/assets_chamfer/"
       "hole_chamfer02mm_700um.usd")
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"headless": True, "enable_cameras": False}).app
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
cfg.task.fixed_asset_cfg.usd_path = USD
cfg.task.fixed_asset.spawn.usd_path = USD
print("BUILDING", flush=True)
env = gym.make(DESIGN["task"], cfg=cfg)
raw = env.unwrapped
print("BUILT fixeds spawn=%s" % raw.cfg_task.fixed_asset.spawn.usd_path, flush=True)
env.reset()
print("RESET ok", flush=True)
dep = []
for t in range(60):
    with torch.no_grad():
        env.step(torch.zeros((1, 6), device="cuda:0"))
    fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
    fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
    hp = raw.held_pos[0].detach().cpu().numpy().astype(float)
    x, y, z, w = fq
    a_h = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    a_h /= np.linalg.norm(a_h)
    dep.append(round(-float(np.dot(hp - (fp + 0.025 * a_h), a_h)) * 1000.0, 3))
print("ZERO_ACTION_OK " + json.dumps({"steps": 60, "depth_first": dep[0], "depth_last": dep[-1],
                                     "depth_min": min(dep)}), flush=True)
app.close()
