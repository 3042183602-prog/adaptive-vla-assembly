"""Clean measurement: what single-step displacement can this action interface realise?

One command step of size d, then 4 hold steps (zero action), 3 moves per size, total descent kept
under 3 mm so nothing touches the hole.  Reports the settled displacement per move.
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
PTH = float(np.asarray(raw.cfg.ctrl.pos_action_threshold, float)[2])


def tipz():
    return float(raw.fingertip_midpoint_pos[0, 2].detach().cpu().numpy())


def step(a6):
    with torch.no_grad():
        env.step(torch.as_tensor(a6, dtype=torch.float32, device="cuda:0").reshape(1, 6))


rows = []
for d_um in (5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0):
    moves = []
    env.reset()
    for _ in range(3):
        z0 = tipz()
        a = np.zeros(6)
        a[2] = -(d_um * 1e-6) / PTH
        step(a)
        for _ in range(4):
            step(np.zeros(6))
        moves.append((tipz() - z0) * 1e6)
    rows.append({"step_um": d_um, "moves_um": [round(m, 2) for m in moves],
                 "mean_um": round(float(np.mean(moves)), 2),
                 "ratio": round(float(np.mean(moves) / -d_um), 3)})
    print("STEP %6.1f um -> realised %8.2f um (ratio %+.3f)  n=3" %
          (d_um, np.mean(moves), np.mean(moves) / -d_um), flush=True)
print("RESULT " + json.dumps(rows), flush=True)
app.close()
