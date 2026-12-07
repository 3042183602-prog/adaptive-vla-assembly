"""Steady-state positioning accuracy of the arm through the 6-dim action interface.

Command one displacement, then hold with zero action until the arm is fully settled, and measure
where it actually ended up.  This is the quantity that decides whether um-scale insertion is
possible at all; the transient behaviour is a separate (settling-time) issue.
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
PTH = np.asarray(raw.cfg.ctrl.pos_action_threshold, float)


def pos():
    return raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)


def step(a6):
    with torch.no_grad():
        env.step(torch.as_tensor(a6, dtype=torch.float32, device="cuda:0").reshape(1, 6))


def settle(max_steps=120):
    prev, n = None, 0
    for _ in range(max_steps):
        p = pos()
        step(np.zeros(6))
        n += 1
        q = pos()
        if np.linalg.norm(q - p) < 1e-9:
            break
        prev = q
    return n


rows = []
for axis, name in ((2, "z_down"), (0, "x_lateral")):
    for d_um in (5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0):
        env.reset()
        settle()
        p0 = pos()
        a = np.zeros(6)
        a[axis] = (-d_um if axis == 2 else d_um) * 1e-6 / PTH[axis]
        step(a)
        n = settle()
        p1 = pos()
        achieved = float((p0[axis] - p1[axis]) if axis == 2 else (p1[axis] - p0[axis])) * 1e6
        rows.append({"axis": name, "cmd_um": d_um, "achieved_um": round(achieved, 3),
                     "error_um": round(achieved - d_um, 3), "settle_steps": n})
        print("AXIS %-9s cmd %6.1f um -> achieved %9.3f um  err %+8.3f um  settle %3d steps"
              % (name, d_um, achieved, achieved - d_um, n), flush=True)
print("RESULT " + json.dumps(rows), flush=True)
app.close()
