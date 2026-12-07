"""Resolution measurement AFTER the arm has settled.

The reset produces a ~7 mm lateral transient that takes ~40 control steps to die out; any
measurement taken during it is meaningless.  This version waits for the arm to settle, then
measures single-step displacement resolution and the residual hold noise.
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


def state():
    p = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
    v = raw.fingertip_midpoint_linvel[0].detach().cpu().numpy().astype(float)
    return p, v


def step(a6):
    with torch.no_grad():
        env.step(torch.as_tensor(a6, dtype=torch.float32, device="cuda:0").reshape(1, 6))


def settle(max_steps=120, v_thresh=0.0002, need=6):
    n, calm = 0, 0
    while n < max_steps:
        p, v = state()
        step(np.zeros(6))
        n += 1
        calm = calm + 1 if float(np.linalg.norm(v)) < v_thresh else 0
        if calm >= need:
            break
    return n


rows = []
for d_um in (5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0):
    env.reset()
    n_settle = settle()
    moves, noises = [], []
    for _ in range(3):
        p0, _v = state()
        a = np.zeros(6)
        a[2] = -(d_um * 1e-6) / PTH
        step(a)
        for _ in range(4):
            step(np.zeros(6))
        p1, _v = state()
        moves.append(float(p1[2] - p0[2]) * 1e6)
        # residual noise over the same window with no command at all
        p2, _v = state()
        for _ in range(5):
            step(np.zeros(6))
        p3, _v = state()
        noises.append(float(np.linalg.norm(p3 - p2)) * 1e6)
    rows.append({"step_um": d_um, "settle_steps": n_settle,
                 "moves_um": [round(m, 2) for m in moves],
                 "mean_move_um": round(float(np.mean(moves)), 2),
                 "ratio": round(float(np.mean(moves) / -d_um), 3),
                 "noise_um": round(float(np.mean(noises)), 2)})
    print("STEP %6.1f um settled_in=%3d  realised %9.2f um (ratio %+6.3f)  hold_noise %6.2f um" %
          (d_um, n_settle, np.mean(moves), np.mean(moves) / -d_um, np.mean(noises)), flush=True)
print("RESULT " + json.dumps(rows), flush=True)
app.close()
