#!/usr/bin/env python3
"""Official-path PPO evaluation: runner.run(play) + env-level episode/success counter."""
import os, sys, json, time, argparse
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--out", default="/home/student4/m3_1_eval")
ap.add_argument("--video", default="")
a = ap.parse_args()
from isaaclab.app import AppLauncher
launcher = AppLauncher({"headless": True, "enable_cameras": bool(a.video)})
app = launcher.app
import torch, numpy as np, gymnasium as gym, yaml
import isaaclab_tasks  # noqa
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
from rl_games.common import env_configurations, vecenv
from rl_games.torch_runner import Runner

TASK = "IsaacContrib-Factory-PegInsert-Direct"
CFG = "/home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml"
os.makedirs(a.out, exist_ok=True)
env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
env = gym.make(TASK, cfg=env_cfg)
wenv = RlGamesVecEnvWrapper(env, "cuda:0", 100.0, 1.0)

records = []
state = {"ep": 0, "rew": 0.0, "steps": 0, "succ": False, "first": True, "t0": time.time()}
class Counter:
    def __init__(self, inner):
        self.inner = inner
    def __getattr__(self, k):
        return getattr(self.inner, k)
    def step(self, actions):
        out = self.inner.step(actions)
        if isinstance(out, tuple) and len(out) == 5:
            obs, rew, term, trunc, infos = out
        else:
            obs, rew, dones, infos = out
            term = torch.as_tensor(dones); trunc = torch.zeros_like(term)
        r = float(torch.as_tensor(rew).reshape(-1)[0])
        state["rew"] += r; state["steps"] += 1
        if isinstance(infos, dict) and "logs_rew_curr_success" in infos:
            if float(torch.as_tensor(infos["logs_rew_curr_success"]).reshape(-1)[0]) > 0:
                state["succ"] = True
        done = bool(torch.as_tensor(term).reshape(-1)[0]) or bool(torch.as_tensor(trunc).reshape(-1)[0])
        if done:
            rec = {"episode_id": state["ep"], "reward_sum": round(state["rew"], 4),
                   "steps": state["steps"], "success": state["succ"],
                   "terminated": bool(torch.as_tensor(term).reshape(-1)[0]),
                   "truncated": bool(torch.as_tensor(trunc).reshape(-1)[0]),
                   "duration_s": round(time.time() - state["t0"], 3)}
            records.append(rec)
            print("EPISODE " + json.dumps(rec), flush=True)
            json.dump(records, open(os.path.join(a.out, "evaluation_partial.json"), "w"), indent=1)
            state.update({"ep": state["ep"] + 1, "rew": 0.0, "steps": 0, "succ": False, "t0": time.time()})
            if state["ep"] >= a.episodes:
                raise SystemExit(0)
        return out

counter = Counter(wenv)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: counter)
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: counter})
agent_cfg = yaml.safe_load(open(CFG))
agent_cfg["params"]["config"]["num_actors"] = 1
runner = Runner()
runner.load(agent_cfg)
runner.reset()
try:
    runner.run({"train": False, "play": True, "checkpoint": a.ckpt, "sigma": None})
except SystemExit:
    pass
n = len(records); s = sum(1 for r in records if r["success"])
summary = {"ckpt": a.ckpt, "episodes": n, "successes": s,
           "success_rate": round(s / max(1, n), 4),
           "mean_reward": round(float(np.mean([r["reward_sum"] for r in records])), 3) if records else None,
           "mean_steps": round(float(np.mean([r["steps"] for r in records])), 1) if records else None}
json.dump({"summary": summary, "episodes": records}, open(os.path.join(a.out, "evaluation_20.json"), "w"), indent=1)
print("SUMMARY " + json.dumps(summary), flush=True)
env.close(); app.close()
