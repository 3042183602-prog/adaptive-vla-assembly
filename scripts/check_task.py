#!/usr/bin/env python3
"""M3.0: official Factory Peg-Insertion task reset/step/reward/success check."""
import os, json, time
os.environ.setdefault("HYDRA_FULL_ERROR", "1")
from isaaclab.app import AppLauncher
launcher = AppLauncher({"headless": True, "enable_cameras": True})
sim_app = launcher.app
import gymnasium as gym
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

TASK = "Isaac-Factory-PegInsert-Direct-v0"
env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=4)
env = gym.make(TASK, cfg=env_cfg)
obs, info = env.reset()
n = int(env_cfg.scene.num_envs)
out = {"task": TASK, "num_envs": n, "steps": []}
t0 = time.time()
for i in range(50):
    act = torch.zeros((n, env.action_space.shape[-1]), device="cuda:0")
    obs, rew, terminated, truncated, info = env.step(act)
    if i % 10 == 0:
        out["steps"].append({"i": i, "reward_mean": float(rew.mean()),
                             "terminated": int(terminated.sum()), "truncated": int(truncated.sum())})
out["info_keys"] = list(info.keys()) if isinstance(info, dict) else str(type(info))
out["wall_s"] = round(time.time() - t0, 3)
print(json.dumps(out, indent=1))
os.makedirs("logs", exist_ok=True)
open("logs/m3_0_check_task.json", "w").write(json.dumps(out, indent=1))
env.close(); sim_app.close()
