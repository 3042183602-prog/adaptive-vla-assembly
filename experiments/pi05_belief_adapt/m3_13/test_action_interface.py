"""Does the Factory 6-dim action interface actually move the arm?  Minimal, explicit test."""
import json
import os
import sys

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
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
cfg.task.fixed_asset_cfg.usd_path = ROW["usd_path"]
cfg.task.fixed_asset.spawn.usd_path = ROW["usd_path"]
env = gym.make(DESIGN["task"], cfg=cfg)
raw = env.unwrapped
env.reset()
PTH = np.asarray(raw.cfg.ctrl.pos_action_threshold, float)
print("pos_action_threshold", PTH.tolist(), "bounds", raw.cfg.ctrl.pos_action_bounds,
      "ema_factor", raw.cfg.ctrl.ema_factor, "decimation", raw.cfg.decimation, "dt", raw.step_dt,
      flush=True)
print("action_space", env.action_space, "actions shape", tuple(raw.actions.shape), flush=True)


def state():
    fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
    fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
    tp = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
    x, y, z, w = fq
    a_h = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    a_h /= np.linalg.norm(a_h)
    depth = -float(np.dot(tp - (fp + 0.025 * a_h), a_h)) * 1000.0
    return tp, depth


for gain, steps in ((0.05, 20), (0.5, 20), (2.0, 10)):
    env.reset()
    tp0, d0 = state()
    for i in range(steps):
        a = np.zeros(6)
        a[2] = -gain                     # normalised: gain * pos_threshold metres downward
        with torch.no_grad():
            obs, rew, term, trunc, info = env.step(
                torch.as_tensor(a, dtype=torch.float32, device="cuda:0").reshape(1, 6))
        if i < 3 or i == steps - 1:
            tp, d = state()
            print("  gain=%.2f step=%2d depth=%8.2f mm  ema_action_z=%+.4f  moved_z=%+.3f mm"
                  % (gain, i, d, float(raw.actions[0, 2]), (tp[2] - tp0[2]) * 1000.0), flush=True)
    tp1, d1 = state()
    print("GAIN %.2f : depth %.2f -> %.2f mm  (delta %.2f mm over %d steps, expected %.1f mm)"
          % (gain, d0, d1, d1 - d0, steps, steps * gain * PTH[2] * 1000.0), flush=True)
app.close()
