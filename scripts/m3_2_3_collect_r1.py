#!/usr/bin/env python3
"""M3.2.3-R1: perturbed expert collection via the OFFICIAL Runner.run(play) path.

No player.get_obs(), no manual inference: the official Runner drives the policy.
A thin wrapper logs (obs_t, action_t, reward, done, success) at every env step and
applies the hole-block (fixed_asset) perturbation right after each reset, so only
the Peg-vs-Hole relative pose changes (the Peg stays held by the robot).
"""
import argparse, json, math, os, time
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", default="/home/student4/m3_2_3")
ap.add_argument("--xy-mm", type=float, default=0.0)
ap.add_argument("--tilt-deg", type=float, default=0.0)
ap.add_argument("--episodes", type=int, default=2)
ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--tag", default="pilot")
ap.add_argument("--max-steps", type=int, default=220)
a = ap.parse_args()

from isaaclab.app import AppLauncher
launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app
import gymnasium as gym, torch, numpy as np, yaml
import isaaclab_tasks  # noqa
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner

TASK = "IsaacContrib-Factory-PegInsert-Direct"
CFG = "/home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml"
dev = "cuda:1"
env_cfg = parse_env_cfg(TASK, device=dev, num_envs=1)
env = gym.make(TASK, cfg=env_cfg)
wenv = RlGamesVecEnvWrapper(env, dev, 100.0, 1.0)
raw = env.unwrapped
fx = raw.scene["fixed_asset"]

rng = np.random.default_rng(a.seed)
OUT = a.out
os.makedirs(OUT, exist_ok=True)

def q_axis(axis, ang):
    axis = np.asarray(axis, float); axis /= (np.linalg.norm(axis) + 1e-9)
    s = math.sin(ang / 2.0)
    return np.array([math.cos(ang / 2.0), axis[0]*s, axis[1]*s, axis[2]*s])
def qmul(q1, q2):
    w1,x1,y1,z1 = q1; w2,x2,y2,z2 = q2
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])

state = {"ep": 0, "t": 0, "rew": 0.0, "success": False, "obs": None, "actions": [], "rewards": [],
         "offsets": [], "perturbed": False, "seed_ep": None}

def perturb():
    r = a.xy_mm / 1000.0
    ang = math.radians(a.tilt_deg)
    dirp = rng.uniform(0, 2*math.pi)
    off = np.array([r*math.cos(dirp), r*math.sin(dirp), 0.0])
    axis = rng.normal(size=3); axis[2] *= 0.3
    dq = q_axis(axis, ang)
    seed_ep = int(rng.integers(1 << 30))
    with torch.no_grad():
        st = fx.data.root_state_w.clone()
        pos_before = st[0, :3].detach().cpu().numpy().copy()
        quat_before = st[0, 3:7].detach().cpu().numpy().copy()
        st[:, 0:3] += torch.tensor(off, device=st.device, dtype=st.dtype)
        qn = qmul(dq, quat_before)
        st[:, 3:7] = torch.tensor(qn / np.linalg.norm(qn), device=st.device, dtype=st.dtype)
        fx.write_root_pose_to_sim(st[:, :7])
    state["perturbed"] = True
    state["seed_ep"] = seed_ep
    return {"offset_m": off.tolist(), "axis": axis.tolist(), "tilt_rad": ang, "seed": seed_ep,
            "hole_pos_before": pos_before.tolist(), "hole_quat_before": quat_before.tolist(),
            "hole_pos_after": (pos_before + off).tolist(), "quat_norm": float(np.linalg.norm(qn))}

class Logging:
    def __init__(self, inner): self.inner = inner
    def __getattr__(self, k): return getattr(self.inner, k)
    def reset(self, *args, **kw):
        out = self.inner.reset(*args, **kw)
        state["t"] = 0; state["rew"] = 0.0; state["success"] = False
        state["actions"], state["rewards"], state["offsets"] = [], [], []
        state["pert"] = perturb()
        return out
    def step(self, actions):
        if isinstance(actions, dict):
            actions = actions.get("actions", actions)
        out = self.inner.step(actions)
        # Isaac Lab's RlGamesVecEnvWrapper returns a 4-tuple (obs, rew, dones, infos);
        # the 5-tuple is only for raw gymnasium envs. Handle both explicitly.
        if len(out) == 5:
            obs, rew, term, trunc, infos = out
        else:
            obs, rew, term, infos = out
            trunc = torch.zeros_like(torch.as_tensor(term))
        r = float(torch.as_tensor(rew).reshape(-1)[0])
        act = torch.as_tensor(actions).reshape(-1).detach().cpu().numpy()
        state["rew"] += r; state["t"] += 1
        state["actions"].append(act.astype(np.float32)); state["rewards"].append(r)
        if isinstance(infos, dict) and "logs_rew_curr_success" in infos:
            state["success"] = state["success"] or float(torch.as_tensor(infos["logs_rew_curr_success"]).reshape(-1)[0]) > 0
        done = bool(torch.as_tensor(term).reshape(-1)[0]) or bool(torch.as_tensor(trunc).reshape(-1)[0])
        if done:
            ep_dir = os.path.join(OUT, "%s_%+03dmm_%02ddeg_%02d" % (a.tag, int(a.xy_mm), int(a.tilt_deg), state["ep"]))
            os.makedirs(ep_dir, exist_ok=True)
            np.savez_compressed(os.path.join(ep_dir, "arrays.npz"),
                                action=np.asarray(state["actions"], np.float32),
                                reward=np.asarray(state["rewards"], np.float32))
            meta = {"episode": state["ep"], "xy_mm": a.xy_mm, "tilt_deg": a.tilt_deg,
                    "steps": state["t"], "reward_sum": round(state["rew"], 4),
                    "success": bool(state["success"]), "perturbation": state["pert"],
                    "ckpt": a.ckpt, "note": "perturbation applied to fixed_asset (hole) root pose at reset only"}
            json.dump(meta, open(os.path.join(ep_dir, "meta.json"), "w"), indent=1)
            print("EPISODE " + json.dumps({k: meta[k] for k in ("episode", "steps", "reward_sum", "success")}) +
                  " decay=" + json.dumps(meta["perturbation"]["offset_m"]), flush=True)
            state["ep"] += 1
            if state["ep"] >= a.episodes:
                raise SystemExit(0)
        return out

logger = Logging(wenv)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: logger)
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: logger})
agent_cfg = yaml.safe_load(open(CFG))
runner = Runner(); runner.load(agent_cfg); runner.reset()
try:
    runner.run({"train": False, "play": True, "checkpoint": a.ckpt, "sigma": None})
except SystemExit:
    pass
print("COLLECT_DONE", a.tag, a.xy_mm, a.tilt_deg, state["ep"])
env.close(); app.close()