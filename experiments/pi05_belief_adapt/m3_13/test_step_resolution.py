"""What is the finest position step this task's action interface can actually execute?

Commands a constant downward delta of a given size for N control steps and reports the achieved
displacement ratio.  This defines the controller's usable resolution, which decides whether a
sub-100 um clearance is reachable at all through this interface.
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
N = 40


def tip():
    return raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)


print("step_um  commanded_um  achieved_um  ratio", flush=True)
for step_um in (10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 1000.0):
    env.reset()
    p0 = tip()
    for _ in range(N):
        a = np.zeros(6)
        a[2] = -(step_um * 1e-6) / PTH
        with torch.no_grad():
            env.step(torch.as_tensor(a, dtype=torch.float32, device="cuda:0").reshape(1, 6))
    dz = (tip()[2] - p0[2]) * 1e6
    print("%7.1f %12.1f %12.1f %7.3f" % (step_um, step_um * N, dz, dz / (step_um * N)),
          flush=True)
app.close()
