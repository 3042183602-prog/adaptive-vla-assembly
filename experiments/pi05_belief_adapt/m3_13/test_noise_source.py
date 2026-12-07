"""Which body is noisy: the arm (fingertip) or the grasp (held peg)?

Holds still for 60 steps after settling and reports the variability of both.
"""
import json
import os

import numpy as np

DESIGN = json.load(open("/home/student4/experiments/pi05_belief_adapt/stage0/stage0_design.json",
                        encoding="utf-8"))
REG = json.load(open(os.path.join(DESIGN["server"]["results_dir"], "registry", "environments.json"),
                    encoding="utf-8"))
ROW = {r["env_id"]: r for r in REG["environments"]}["L130_S0"]
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"headless": True, "enable_cameras": False}).app
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
cfg.task.fixed_asset_cfg.usd_path = ROW["usd_path"]
cfg.task.fixed_asset.spawn.usd_path = ROW["usd_path"]
env = gym.make(DESIGN["task"], cfg=cfg)
raw = env.unwrapped
env.reset()
for _ in range(60):
    with torch.no_grad():
        env.step(torch.zeros((1, 6), device="cuda:0"))
tp, hp, jp = [], [], []
for _ in range(60):
    tp.append(raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float))
    hp.append(raw.held_pos[0].detach().cpu().numpy().astype(float))
    jp.append(raw.joint_pos[0, :7].detach().cpu().numpy().astype(float))
    with torch.no_grad():
        env.step(torch.zeros((1, 6), device="cuda:0"))
tp, hp, jp = np.array(tp), np.array(hp), np.array(jp)
# the peg's pose in the GRIPPER frame: how much does the grasp itself move?
rel = (hp - tp)
out = {"fingertip_p2p_um": (tp.max(0) - tp.min(0)).tolist(),
       "held_peg_p2p_um": (hp.max(0) - hp.min(0)).tolist(),
       "peg_relative_to_fingertip_p2p_um": (rel.max(0) - rel.min(0)).tolist(),
       "joint_p2p_rad": (jp.max(0) - jp.min(0)).tolist(),
       "fingertip_std_um": (tp.std(0) * 1e6).tolist(),
       "joint_std_rad": jp.std(0).tolist()}
print("NOISE " + json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v)
                             for k, v in out.items()}), flush=True)
app.close()
