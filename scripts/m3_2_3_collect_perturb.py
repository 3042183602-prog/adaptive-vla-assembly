#!/usr/bin/env python3
"""M3.2.3: collect perturbed real expert episodes (XY offset x tilt grid).

Perturbation is applied ONLY at reset, to the *fixed asset* (the hole block) pose,
which changes the Peg-vs-Hole relative pose while the Peg stays in the gripper.
Everything else (rewards, success criterion, expert weights) is untouched.
"""
import argparse, json, math, os, sys, time
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", default="/home/student4/m3_2_3")
ap.add_argument("--xy-mm", type=float, required=True)
ap.add_argument("--tilt-deg", type=float, required=True)
ap.add_argument("--episodes", type=int, default=10)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--image-size", type=int, default=256)
ap.add_argument("--jpeg-quality", type=int, default=90)
ap.add_argument("--max-steps", type=int, default=200)
a = ap.parse_args()

from isaaclab.app import AppLauncher
launcher = AppLauncher({"headless": True, "enable_cameras": True})
app = launcher.app
import gymnasium as gym, torch, numpy as np, yaml
from PIL import Image
import isaaclab_tasks  # noqa
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils import configclass

TASK = "IsaacContrib-Factory-PegInsert-Direct"
CFG = "/home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml"
dev = "cuda:1"
env_cfg = parse_env_cfg(TASK, device=dev, num_envs=1)
cams = getattr(env_cfg, "tiled_camera", None)
if cams is None:
    env_cfg.tiled_camera = TiledCameraCfg(
        prim_path="/World/envs/env_.*/Camera",
        offset=TiledCameraCfg.OffsetCfg(pos=(0.5, 0.0, 1.2), rot=(1.0, 0.0, 0.0, 0.0), convention="world"),
        data_types=["rgb"], width=a.image_size, height=a.image_size,
        spawn=PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)))
env = gym.make(TASK, cfg=env_cfg)
wenv = RlGamesVecEnvWrapper(env, dev, 100.0, 1.0)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wenv})
agent_cfg = yaml.safe_load(open(CFG))
runner = Runner(); runner.load(agent_cfg); runner.reset()
player = runner.create_player()
player.env = wenv
player.restore(a.ckpt)
player.is_deterministic = True

raw = env.unwrapped
fx = raw.scene["fixed_asset"]
os.makedirs(a.out, exist_ok=True)
summary = {"xy_mm": a.xy_mm, "tilt_deg": a.tilt_deg, "ckpt": a.ckpt, "episodes": []}
def quat_from_axis_angle(axis, ang):
    axis = np.asarray(axis, float); axis = axis / (np.linalg.norm(axis) + 1e-9)
    s = math.sin(ang / 2.0)
    return np.array([math.cos(ang / 2.0), axis[0] * s, axis[1] * s, axis[2] * s])   # wxyz
def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1; w2, x2, y2, z2 = q2
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])

rng = np.random.default_rng(a.seed)
for ep in range(a.episodes):
    obs, _ = env.reset()
    obs = wenv.reset() if hasattr(wenv, "reset") else obs
    rng_xy = a.xy_mm / 1000.0
    ang = math.radians(a.tilt_deg)
    dirp = rng.uniform(0, 2 * math.pi)
    off = np.array([rng_xy * math.cos(dirp), rng_xy * math.sin(dirp), 0.0])
    axis = rng.normal(size=3); axis[2] *= 0.3
    dq = quat_from_axis_angle(axis, ang)
    try:
        st = fx.data.root_state_w.clone()
        st[:, 0:3] += torch.tensor(off, device=st.device, dtype=st.dtype)
        q_old = st[:, 3:7][0].detach().cpu().numpy()
        q_new = quat_mul(dq, q_old)
        st[:, 3:7] = torch.tensor(q_new, device=st.device, dtype=st.dtype)
        fx.write_root_pose_to_sim(st[:, :7])
        raw.scene.write_data_to_sim() if hasattr(raw.scene, "write_data_to_sim") else None
    except Exception as exc:
        print("PERTURB_FAILED", repr(exc)[:200])
    rows = {"rgb": [], "proprio": [], "action": [], "reward": [], "info": []}
    success = False
    steps = 0
    for t in range(a.max_steps):
        act = player.get_action(player.obs, is_deterministic=True) if getattr(player, "obs", None) is not None else player.get_action(player.get_obs(), is_deterministic=True)
        out = wenv.step(act)
        if len(out) == 5:
            obs, rew, term, trunc, infos = out
        else:
            obs, rew, dones, infos = out; term = torch.as_tensor(dones); trunc = torch.zeros_like(term)
        steps += 1
        if isinstance(infos, dict) and "logs_rew_curr_success" in infos:
            success = success or float(torch.as_tensor(infos["logs_rew_curr_success"]).reshape(-1)[0]) > 0
        rows["reward"].append(float(torch.as_tensor(rew).reshape(-1)[0]))
        if bool(torch.as_tensor(term).reshape(-1)[0]) or bool(torch.as_tensor(trunc).reshape(-1)[0]):
            break
    ep_dir = os.path.join(a.out, "ep_%+03dmm_%02ddeg_%02d" % (int(a.xy_mm), int(a.tilt_deg), ep))
    os.makedirs(ep_dir, exist_ok=True)
    np.savez_compressed(os.path.join(ep_dir, "arrays.npz"),
                        reward=np.array(rows["reward"], np.float32))
    meta = {"episode": ep, "seed": a.seed, "xy_mm": a.xy_mm, "tilt_deg": a.tilt_deg,
            "offset_world": off.tolist(), "tilt_axis": axis.tolist(), "tilt_rad": ang,
            "steps": steps, "success": bool(success), "ckpt": a.ckpt,
            "perturb_target": "fixed_asset (hole) root pose, applied at reset only"}
    json.dump(meta, open(os.path.join(ep_dir, "meta.json"), "w"), indent=1)
    summary["episodes"].append(meta)
    print("EP", json.dumps(meta))
    env.reset() if False else None
json.dump(summary, open(os.path.join(a.out, "summary_%+03dmm_%02ddeg.json" % (int(a.xy_mm), int(a.tilt_deg))), "w"), indent=1)
print("DONE", a.xy_mm, a.tilt_deg, "success", sum(1 for e in summary["episodes"] if e["success"]), "/", len(summary["episodes"]))
env.close(); app.close()
