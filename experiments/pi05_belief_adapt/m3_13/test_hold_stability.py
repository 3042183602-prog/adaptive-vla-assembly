"""How stable is the arm in this task when it is simply asked to hold still?

40 zero-action control steps after reset, fingertip position sampled every step.  This is the
positional floor of the 6-dim arm interface: anything below it cannot be commanded.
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
trace = []
for t in range(60):
    p = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
    v = raw.fingertip_midpoint_vel[0].detach().cpu().numpy().astype(float) \
        if hasattr(raw, "fingertip_midpoint_vel") else np.zeros(3)
    trace.append({"t": t, "z_mm": p[2] * 1000.0, "x_mm": p[0] * 1000.0, "y_mm": p[1] * 1000.0,
                  "speed_mm_s": float(np.linalg.norm(v)) * 1000.0})
    with torch.no_grad():
        env.step(torch.zeros((1, 6), device="cuda:0"))
z = np.array([r["z_mm"] for r in trace])
x = np.array([r["x_mm"] for r in trace])
y = np.array([r["y_mm"] for r in trace])
out = {"z_first_mm": float(z[0]), "z_last_mm": float(z[-1]),
       "z_drift_mm": float(z[-1] - z[0]),
       "z_p2p_first20_mm": float(z[:20].max() - z[:20].min()),
       "z_p2p_last20_mm": float(z[20:].max() - z[20:].min()),
       "xy_drift_mm": float(np.hypot(x[-1] - x[0], y[-1] - y[0])),
       "speed_last_mm_s": trace[-1]["speed_mm_s"],
       "trace_head": [round(v, 4) for v in z[:8].tolist()],
       "trace_tail": [round(v, 4) for v in z[-5:].tolist()]}
print("HOLD " + json.dumps(out), flush=True)
app.close()
