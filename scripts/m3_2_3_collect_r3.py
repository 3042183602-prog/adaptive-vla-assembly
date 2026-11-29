#!/usr/bin/env python3
"""M3.2.3-R3: perturbed expert collection with RGB + 30-D proprio (official Runner path)."""
import argparse, json, math, os, sys
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--out", default="/home/student4/m3_2_3")
ap.add_argument("--xy-mm", type=float, default=0.0); ap.add_argument("--tilt-deg", type=float, default=0.0)
ap.add_argument("--episodes", type=int, default=2); ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("--tag", default="pilot"); ap.add_argument("--max-steps", type=int, default=220)
ap.add_argument("--image", type=int, default=256); ap.add_argument("--jpeg", type=int, default=95)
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

TASK = "IsaacContrib-Factory-PegInsert-Direct"
CFG = "/home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml"
dev = "cuda:1"
env_cfg = parse_env_cfg(TASK, device=dev, num_envs=1)
env = gym.make(TASK, cfg=env_cfg)
wenv = RlGamesVecEnvWrapper(env, dev, 100.0, 1.0)
raw = env.unwrapped
fx = raw.scene["fixed_asset"]
cams = getattr(raw.scene, "sensors", {}) or {}
cam_name = next((k for k in cams if "camera" in k.lower()), None)
print("SCENE_SENSORS", list(cams.keys()), "CAM", cam_name, flush=True)
robot = raw.scene["robot"]
held = raw.scene["held_asset"] if "held_asset" in raw.scene.articulations else None
rng = np.random.default_rng(a.seed)
os.makedirs(a.out, exist_ok=True)

def q_axis(axis, ang):
    axis = np.asarray(axis, float); axis /= (np.linalg.norm(axis) + 1e-9); s = math.sin(ang/2)
    return np.array([math.cos(ang/2), axis[0]*s, axis[1]*s, axis[2]*s])
def qmul(q1, q2):
    w1,x1,y1,z1=q1; w2,x2,y2,z2=q2
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])

S = {"ep": 0, "t": 0, "rew": 0.0, "succ": False, "A": [], "R": [], "T": [], "JP": [], "JV": [],
     "FQ": [], "EL": [], "EA": [], "PA": [], "IMG": [], "PRIV": [], "PERT": None}
prev_action = np.zeros(6, np.float32)

def proprio(prev):
    jp = robot.data.joint_pos[0].detach().float().cpu().numpy()[:7]
    jv = robot.data.joint_vel[0].detach().float().cpu().numpy()[:7]
    fq = raw.fingertip_quat[0].detach().float().cpu().numpy() if hasattr(raw, "fingertip_quat") else np.zeros(4, np.float32)
    el = raw.ee_linvel[0].detach().float().cpu().numpy() if hasattr(raw, "ee_linvel") else np.zeros(3, np.float32)
    ea = raw.ee_angvel[0].detach().float().cpu().numpy() if hasattr(raw, "ee_angvel") else np.zeros(3, np.float32)
    return np.concatenate([jp, jv, fq, el, ea, prev]).astype(np.float32)

def priv():
    return np.concatenate([fx.data.root_pos_w[0].detach().float().cpu().numpy(),
                           fx.data.root_quat_w[0].detach().float().cpu().numpy(),
                           (held.data.root_pos_w[0] if held is not None else torch.zeros(3, device=dev)).detach().float().cpu().numpy(),
                           (held.data.root_quat_w[0] if held is not None else torch.zeros(4, device=dev)).detach().float().cpu().numpy(),
                           raw.fingertip_pos[0].detach().float().cpu().numpy(),
                           raw.fingertip_pos_rel_fixed[0].detach().float().cpu().numpy()]).astype(np.float32)

def grab_rgb():
    if cam_name is None: return None
    sen = cams[cam_name]
    try:
        out = sen.data.output
        rgb = out.get("rgb") if isinstance(out, dict) else None
        if rgb is None: return None
        arr = rgb[0].detach().cpu().numpy()
        if arr.dtype != np.uint8: arr = (arr[..., :3] * 255).clip(0, 255).astype(np.uint8)
        else: arr = arr[..., :3]
        return arr
    except Exception:
        return None

def perturb():
    r = a.xy_mm/1000.0; ang = math.radians(a.tilt_deg)
    d = rng.uniform(0, 2*math.pi); off = np.array([r*math.cos(d), r*math.sin(d), 0.0])
    axis = rng.normal(size=3); axis[2] *= 0.3; dq = q_axis(axis, ang); sd = int(rng.integers(1<<30))
    with torch.no_grad():
        st = fx.data.root_state_w.clone(); pb = st[0,:3].detach().cpu().numpy().copy(); qb = st[0,3:7].detach().cpu().numpy().copy()
        st[:,0:3] += torch.tensor(off, device=st.device, dtype=st.dtype)
        qn = qmul(dq, qb); qn = qn/np.linalg.norm(qn)
        st[:,3:7] = torch.tensor(qn, device=st.device, dtype=st.dtype)
        fx.write_root_pose_to_sim(st[:, :7])
    return {"offset_m": off.tolist(), "tilt_rad": ang, "axis": axis.tolist(), "seed": sd,
            "hole_pos_before": pb.tolist(), "hole_pos_after": (pb+off).tolist(), "quat_norm": float(np.linalg.norm(qn))}

class Logging:
    def __init__(self, inner): self.inner = inner
    def __getattr__(self, k): return getattr(self.inner, k)
    def reset(self, *args, **kw):
        out = self.inner.reset(*args, **kw)
        S.update({"t":0,"rew":0.0,"succ":False,"A":[],"R":[],"T":[],"JP":[],"JV":[],"FQ":[],
                  "EL":[],"EA":[],"PA":[],"IMG":[],"PRIV":[]})
        S["PERT"] = perturb()
        return out
    def step(self, actions):
        global prev_action
        if isinstance(actions, dict): actions = actions.get("actions", actions)
        out = self.inner.step(actions)
        if len(out) == 5: obs, rew, term, trunc, infos = out
        else: obs, rew, term, infos = out; trunc = torch.zeros_like(torch.as_tensor(term))
        act = torch.as_tensor(actions).reshape(-1).detach().cpu().numpy().astype(np.float32)
        S["A"].append(act); S["PA"].append(prev_action.copy())
        S["R"].append(float(torch.as_tensor(rew).reshape(-1)[0])); S["T"].append(float(raw.common_step_counter) * float(raw.step_dt))
        S["JP"].append(proprio(prev_action)); S["PRIV"].append(priv())
        img = grab_rgb(); S["IMG"].append(img)
        prev_action = act.copy()
        if isinstance(infos, dict) and "logs_rew_curr_success" in infos:
            S["succ"] = S["succ"] or float(torch.as_tensor(infos["logs_rew_curr_success"]).reshape(-1)[0]) > 0
        done = bool(torch.as_tensor(term).reshape(-1)[0]) or bool(torch.as_tensor(trunc).reshape(-1)[0])
        if done:
            d = os.path.join(a.out, "%s_%+03dmm_%02ddeg_%02d" % (a.tag, int(a.xy_mm), int(a.tilt_deg), S["ep"]))
            os.makedirs(os.path.join(d, "rgb"), exist_ok=True)
            for i, im in enumerate(S["IMG"]):
                if im is not None: Image.fromarray(im).save(os.path.join(d, "rgb", "frame_%06d.jpg" % i), quality=a.jpeg)
            np.savez_compressed(os.path.join(d, "arrays.npz"),
                action=np.asarray(S["A"]), reward=np.asarray(S["R"], np.float32),
                timestamp=np.asarray(S["T"], np.float32), proprio=np.asarray(S["JP"]),
                prev_actions=np.asarray(S["PA"]), privileged=np.asarray(S["PRIV"]),
                frame=np.arange(len(S["A"]), dtype=np.int64))
            json.dump({"episode": S["ep"], "xy_mm": a.xy_mm, "tilt_deg": a.tilt_deg, "steps": len(S["A"]),
                       "reward_sum": round(S["rew"] + sum(S["R"]), 4) if False else round(float(np.sum(S["R"])), 4),
                       "success": bool(S["succ"]), "perturbation": S["PERT"], "rgb_frames": sum(1 for x in S["IMG"] if x is not None),
                       "proprio_dim": int(np.asarray(S["JP"]).shape[1]), "action_dim": int(np.asarray(S["A"]).shape[1]),
                       "ckpt": a.ckpt}, open(os.path.join(d, "meta.json"), "w"), indent=1)
            print("EPISODE " + json.dumps({"ep": S["ep"], "steps": len(S["A"]), "success": bool(S["succ"]),
                  "rgb": sum(1 for x in S["IMG"] if x is not None), "proprio": list(np.asarray(S["JP"]).shape)}), flush=True)
            S["ep"] += 1
            if S["ep"] >= a.episodes: raise SystemExit(0)
        return out

lg = Logging(wenv)
vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: lg)
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: lg})
ac = yaml.safe_load(open(CFG)); runner = Runner(); runner.load(ac); runner.reset()
try: runner.run({"train": False, "play": True, "checkpoint": a.ckpt, "sigma": None})
except SystemExit: pass
print("COLLECT_DONE", a.tag, a.xy_mm, a.tilt_deg, S["ep"])
env.close(); app.close()
