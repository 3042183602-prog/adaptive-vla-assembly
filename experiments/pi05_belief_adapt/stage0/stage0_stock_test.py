"""Bisect harness additions one at a time; every mode runs N independent resets.

modes
  stock        : stock task + frozen PPO, nothing added
  sensor       : + contact sensors (both assets) + peg->hole ContactSensorCfg
  inject       : sensor + fixed_asset usd_path/friction assignment (same values as stock)
  objframe     : inject + step_sim_no_action + fixed_pos_obs_frame update (offset 0)
  offset       : objframe with a 3000 um lateral hole offset (M3.12.1's protocol)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = json.load(open(os.path.join(HERE, "stage0_design.json"), encoding="utf-8"))
MODE = sys.argv[1] if len(sys.argv) > 1 else "stock"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
OFFSET_UM = float(sys.argv[3]) if len(sys.argv) > 3 else 3000.0

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"headless": True, "enable_cameras": False}).app
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402

cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
HOLE_USD = DESIGN["server"]["original_hole_usd"]
with_sensor = MODE != "stock"
with_inject = MODE in ("inject", "objframe", "offset")
with_objframe = MODE in ("objframe", "offset")
if with_inject:
    cfg.task.fixed_asset_cfg.usd_path = HOLE_USD
    cfg.task.fixed_asset.spawn.usd_path = HOLE_USD
    cfg.task.fixed_asset_cfg.friction = 0.75
if with_sensor:
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path="/World/envs/env_.*/HeldAsset/" + DESIGN["peg"]["body_name"],
        filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
        update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
        track_contact_points=False, force_threshold=1e-9)
env = gym.make(DESIGN["task"], cfg=cfg)
raw = env.unwrapped
wenv = RlGamesVecEnvWrapper(env, "cuda:0", 100.0, 1.0)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper",
                                      "env_creator": lambda **kw: wenv})
runner = Runner()
runner.load(yaml.safe_load(open(DESIGN["server"]["ppo_cfg"], encoding="utf-8")))
runner.reset()
player = runner.create_player()
player.env = wenv
player.restore(DESIGN["server"]["ppo_ckpt"])
player.is_deterministic = True
cs = raw.scene["held_contact"] if with_sensor else None
fixed = raw.scene["fixed_asset"]
TIP = 0.025
res = []
for trial in range(N):
    env.reset()
    if with_objframe:
        pb = fixed.data.root_pos_w[0].detach().clone()
        qb = fixed.data.root_quat_w[0].detach().clone()
        off = np.array([OFFSET_UM * 1e-6, 0.0, 0.0]) if MODE == "offset" else np.zeros(3)
        with torch.no_grad():
            newp = pb + torch.as_tensor(off, device=pb.device, dtype=pb.dtype)
            fixed.write_root_pose_to_sim(torch.cat([newp, qb], dim=0).unsqueeze(0))
            fixed.write_root_velocity_to_sim(torch.zeros((1, 6), device=pb.device, dtype=pb.dtype))
        raw.step_sim_no_action()
        tl = torch.zeros((1, 3), device=raw.device)
        tl[:, 2] = TIP
        iq = torch.tensor([0.0, 0.0, 0.0, 1.0], device=raw.device, dtype=raw.fixed_pos.dtype)
        tip, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tl, iq)
        raw.fixed_pos_obs_frame[:] = tip
    o = raw._get_observations()
    o = o["policy"] if isinstance(o, dict) else o
    try:
        player.reset()
    except Exception:
        pass
    dep, lat, F = [], [], 0.0
    for t in range(149):
        fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
        fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
        hp = raw.held_pos[0].detach().cpu().numpy().astype(float)
        x, y, z, w = fq
        a_h = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        a_h /= np.linalg.norm(a_h)
        dep.append(-float(np.dot(hp - (fp + TIP * a_h), a_h)) * 1000.0)
        lat.append(float(np.linalg.norm((hp - fp) - np.dot(hp - fp, a_h) * a_h)) * 1000.0)
        if cs is not None:
            fm = cs.data.force_matrix_w
            if fm is not None:
                F = max(F, float(np.linalg.norm(fm.detach().cpu().numpy().reshape(-1, 3),
                                                axis=1).max()))
        pol = player.get_action(o, is_deterministic=True)
        pol = torch.as_tensor(pol, dtype=torch.float32, device="cuda:0").reshape(1, 6)
        obs, rew, term, trunc, info = env.step(pol)
        o = obs["policy"] if isinstance(obs, dict) else obs
        if bool(torch.as_tensor(term).reshape(-1)[0].item()):
            break
    r = {"trial": trial, "final_depth_mm": round(dep[-1], 2), "max_depth_mm": round(max(dep), 2),
         "final_lat_mm": round(lat[-1], 2), "max_force_n": round(F, 2),
         "inserted": bool(max(dep) > 20.0)}
    res.append(r)
    print("TRIAL " + json.dumps(r), flush=True)
print("MODE", MODE, "inserted %d/%d" % (sum(1 for r in res if r["inserted"]), len(res)), flush=True)
app.close()
