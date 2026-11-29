#!/usr/bin/env python3
"""M3.3 closed-loop evaluation: PPO vs VLA-BC vs Adaptive VLA in Isaac Lab Factory.

One Isaac Sim instance runs every policy, every perturbation and every seed in a
single process, so the GPU is never shared with a second simulator.

Reused, verified infrastructure (no re-implementation):
  * RGB camera injection and read_rgb()          <- M3.1 / M3.2.3 collector
  * 30-D proprio + 24-D privileged construction  <- M3.1 collector (privileged is
    only written to the log, never fed to a policy)
  * official reward / success criterion          <- env itself (logs_rew_curr_success)
  * official PPO player inference                <- runner.create_player() + get_action
  * fixed_asset perturbation                     <- M3.2.3 R5 (physical pose + observation
    frame recomputation)

Matching across policies: for a given (group, seed) the environment RNG is reseeded
and the hole perturbation uses the same generator, so all three policies face the
same initial state and the same disturbance; the achieved hole poses are logged and
asserted equal.

Usage
  python3 scripts/m3_3_eval.py --policies ppo,bc,adaptive --seeds 0 --tag pilot
  python3 scripts/m3_3_eval.py --policies ppo,bc,adaptive --seeds 0,1,2,3,4 --tag round1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

ap = argparse.ArgumentParser()
ap.add_argument("--policies", default="ppo,bc,adaptive")
ap.add_argument("--groups", default="0:0,3:3,3:5")
ap.add_argument("--seeds", default="0")
ap.add_argument("--tag", default="pilot")
ap.add_argument("--ckpt-dir", default=str(Path(__file__).resolve().parent.parent / "models" / "m3_3"))
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "m3_3"))
ap.add_argument("--ppo-ckpt", default="<home>/IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth")
ap.add_argument("--agent-cfg", default="<home>/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml")
ap.add_argument("--vlm", default="<home>/models/Qwen3-VL-4B-Instruct")
ap.add_argument("--predictor", default=str(Path(__file__).resolve().parent.parent / "models" / "innovation" / "m3_2_4" / "armC_seed2" / "ckpt.pt"))
ap.add_argument("--task", default="IsaacContrib-Factory-PegInsert-Direct")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--camera-name", default="tiled_camera")
ap.add_argument("--camera-pos", type=float, nargs=3, default=(0.5, 0.0, 1.2))
ap.add_argument("--camera-rot", type=float, nargs=4, default=(0.0, 0.0, 0.0, 1.0))
ap.add_argument("--image-size", type=int, default=256)
ap.add_argument("--max-steps", type=int, default=200)
ap.add_argument("--instruction", default="Insert the peg into the hole.")
ap.add_argument("--action-clip-sigma", type=float, default=3.0)
ap.add_argument("--probe-expert", action="store_true",
                help="M3.5: also record the frozen PPO expert action at every state the "
                     "VLA policy actually visits (same obs, official player).")
ap.add_argument("--takeover-stagnation", action="store_true",
                help="M3.5: hand control to the frozen expert when a stagnation condition is met "
                     "(XY error above stag-xy-mm, no downward Z progress for stag-patience steps).")
ap.add_argument("--stag-xy-mm", type=float, default=2.0)
ap.add_argument("--stag-patience", type=int, default=15)
ap.add_argument("--stag-z-tol-mm", type=float, default=0.5)
ap.add_argument("--stag-min-step", type=int, default=20)
ap.add_argument("--dump-visual", action="store_true",
                help="M3.5: store the 64x2560 visual tokens of every step so the GRU hidden state "
                     "can be reconstructed offline and compared between probe and takeover.")
ap.add_argument("--stag-xy-max-mm", type=float, default=5.0,
                help="M3.5 v2: only take over while the XY error is still small enough for the teacher")
ap.add_argument("--stag-z-min-mm", type=float, default=8.0,
                help="M3.5 v2: only take over while the peg is still above the hole tip frame "
                     "(obs_policy[2] = fingertip minus hole-tip frame, so > 0 means outside the hole)")
ap.add_argument("--takeover-at", type=int, default=-1,
                help="M3.5: after this many steps hand control to the frozen PPO expert for the "
                     "rest of the episode (teacher-recovery test). -1 disables.")
ap.add_argument("--arm", default="control", choices=["control", "treatment", "bias", "probe"],
                help="M3.6.1: control = frozen VLA-BC only. treatment = frozen VLA-BC plus a "
                     "fixed-length frozen-PPO intervention that starts on the step where the "
                     "existing L1 near-stagnation condition (unchanged thresholds) first fires. "
                     "M3.7.0.1: bias = frozen VLA-BC plus a constant Z offset added to the BC "
                     "action for the same fixed-length window (no expert involved).")
ap.add_argument("--l1-takeover-steps", type=int, default=15,
                help="M3.6.1: number of consecutive control steps executed by the frozen expert "
                     "after the L1 trigger (only used with --arm treatment).")
ap.add_argument("--z-bias", type=float, default=0.153,
                help="M3.7.0.1: constant offset added to the Z component (index 2) of the BC "
                     "action inside the L1 window, i.e. after the +-3 sigma clip and after the XY "
                     "gain, and before the official env position clip. Only index 2 is touched.")
ap.add_argument("--stop-after-window", action="store_true",
                help="M3.7.0.1: stop the episode right after the L1 window ends. Used only by the "
                     "open-loop direction probe; such runs are never part of any statistic.")
ap.add_argument("--probe-hold-steps", type=int, default=10,
                help="M3.7.0.1 kinematic probe: number of zero-action hold steps before the scripted "
                     "Z-only action is applied (--arm probe only).")
ap.add_argument("--probe-delta", type=float, default=0.0,
                help="M3.7.0.1 kinematic probe: constant value written into action[2] after the hold "
                     "(no policy is queried at all; --arm probe only).")
ap.add_argument("--write-prefix", default="",
                help="M3.7.0.1: when the L1 condition first fires, store the complete pre-L1 record "
                     "(executed actions, every per-step row, and the policy state that produced the "
                     "next action) under this directory, so the other arms can replay it exactly.")
ap.add_argument("--prefix-dir", default="",
                help="M3.7.0.1: replay the stored pre-L1 record from this directory instead of "
                     "querying the policy for the first K steps. The environment is deterministic "
                     "given the action sequence, so every arm then starts from a bit-identical "
                     "state even across separate processes.")
ap.add_argument("--sim-reset", action="store_true",
                help="M3.7.0.1: call sim.reset() before the env reset of every episode. Needed "
                     "because env.reset() alone does not erase the previous episode's physical "
                     "state: after a deep insertion the next episode of the same process starts "
                     "from a contaminated state (measured: the prefix replay of that episode then "
                     "diverges by 9.7 mm).")
ap.add_argument("--render-settle", type=int, default=0,
                help="M3.7.0.1: number of extra render passes per step before the camera frame is "
                     "read (0 = the historical behaviour, which is known to return stale frames).")
ap.add_argument("--render-settle-mode", default="render", choices=["render", "update"],
                help="M3.7.0.1: 'render' repeats sim.render(), 'update' calls app.update() first.")
ap.add_argument("--repeat", type=int, default=1,
                help="M3.7.0.1 determinism check: run every (policy, group, seed) this many times "
                     "inside ONE process and store the repeats in numbered directories.")
ap.add_argument("--probe-z-delta", default="",
                help="M3.7.0.1: not used by the policy loop; carried through to meta.json so the "
                     "probe tag records which Z offset an episode belongs to.")
ap.add_argument("--adapter", default="",
                help="M3.4: innovation-driven residual adapter checkpoint; "
                     "a_final = gain * a_base + gate * delta_a (frozen base policy)")
ap.add_argument("--gain-sweep", default="",
                help="M3.3.2: comma separated XY action gains applied to VLA policies "
                     "(e.g. 1.0,1.15,1.30). The gain scales the policy's XY displacement "
                     "command before the official env semantics; no double scaling.")
a, _unknown = ap.parse_known_args()

from isaaclab.app import AppLauncher

launcher = AppLauncher({"headless": True, "enable_cameras": True})
app = launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
from innovation_predictor import PredictorConfig, build_predictor  # noqa: E402
from m3_3_policy import PolicyConfig, build_policy  # noqa: E402
from qwen3vl_backbone import Qwen3VLBackbone  # noqa: E402

OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
POLICIES = [p.strip() for p in a.policies.split(",") if p.strip()]
GROUPS = []
for chunk in a.groups.split(","):
    xy, tilt = chunk.split(":")
    GROUPS.append((int(xy), int(tilt)))
SEEDS = [int(x) for x in a.seeds.split(",") if x.strip()]
QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)
CAMERA_PRIM = "/World/envs/env_.*/Camera"


def log(*xs):
    print(*xs, flush=True)


def sha256_short(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ------------------------------------------------------------------ environment
env_cfg = parse_env_cfg(a.task, device=a.device, num_envs=1)
camera_cfg = CameraCfg(
    prim_path=CAMERA_PRIM,
    offset=CameraCfg.OffsetCfg(pos=tuple(float(x) for x in a.camera_pos),
                               rot=tuple(float(x) for x in a.camera_rot),
                               convention="opengl"),
    data_types=["rgb"], width=int(a.image_size), height=int(a.image_size), update_period=0.0,
    spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0,
                                     horizontal_aperture=20.955, clipping_range=(0.1, 20.0)))
setattr(env_cfg.scene, a.camera_name, camera_cfg)
env = gym.make(a.task, cfg=env_cfg)
raw = env.unwrapped
camera = raw.scene[a.camera_name]
fixed_asset = raw._fixed_asset
step_dt = float(getattr(raw, "step_dt", raw.physics_dt * raw.cfg.decimation))
TIP_LOCAL_Z = float(raw.cfg_task.fixed_asset_cfg.height) + float(raw.cfg_task.fixed_asset_cfg.base_height)
log("ENV_READY step_dt=%.6f max_episode_length=%d cameras=%s" % (
    step_dt, int(raw.max_episode_length), list(getattr(raw.scene, "sensors", {}).keys())))


# ------------------------------------------------------------------ M3.1 helpers
def read_rgb():
    raw.sim.render()
    # M3.7.0.1 note: two identical rollouts of the same seed inside ONE process do not agree from
    # control step 0 (action[0] differs by up to 0.9 even though the recorded state is identical),
    # which means the frame the policy reads is not a deterministic function of the physics state.
    # Extra render passes were tried (--render-settle) and did NOT remove it, so the historical
    # behaviour is kept unchanged and the matched-block design instead replays the recorded pre-L1
    # action sequence, which the physics engine does reproduce bit-exactly.
    for _ in range(max(0, int(a.render_settle))):
        if a.render_settle_mode == "update":
            app.update()
        raw.sim.render()
    rgb = camera.data.output["rgb"]
    if rgb is None or rgb.ndim != 4 or rgb.shape[0] < 1:
        raise RuntimeError("bad camera output")
    arr = rgb[0].detach().cpu().numpy()
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[0] != a.image_size or arr.shape[1] != a.image_size:
        raise RuntimeError("unexpected frame size %s" % (arr.shape[:2],))
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def policy_obs_tensor(obs):
    if isinstance(obs, dict):
        obs = obs["policy"]
    if not torch.is_tensor(obs):
        obs = torch.as_tensor(obs)
    if obs.ndim != 2 or obs.shape[1] != 19:
        raise RuntimeError("policy obs must be [N,19], got %s" % (tuple(obs.shape),))
    return obs


def proprio_from_state(obs_policy):
    joint_pos = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
    joint_vel = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
    obs = obs_policy[0].detach().cpu().numpy().astype(np.float32)
    if not np.array_equal(obs[13:19], raw.prev_actions[0, :6].detach().cpu().numpy()):
        raise RuntimeError("obs prev_actions mismatch")
    proprio = np.concatenate((joint_pos, joint_vel, obs[3:7], obs[7:10], obs[10:13], obs[13:19]), 0)
    if proprio.shape != (30,):
        raise RuntimeError("proprio shape %s" % (proprio.shape,))
    return proprio.astype(np.float32)


def privileged_from_state(obs_policy):
    def vec(v):
        return v[0].detach().cpu().numpy().astype(np.float32)
    obs = obs_policy[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((vec(raw.fixed_pos), vec(raw.fixed_quat), vec(raw.held_pos),
                           vec(raw.held_quat), vec(raw.fingertip_midpoint_pos),
                           vec(raw.fingertip_midpoint_quat), obs[0:3]), 0).astype(np.float32)


def quat_angle_deg(q1, q2):
    """Absolute rotation angle (deg) between two xyzw quaternions (measurement only)."""
    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    q2 = q2 / (np.linalg.norm(q2) + 1e-12)
    w = float(np.clip(abs(float(np.dot(q1, q2))), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(w)))


def tilt_error_deg(priv):
    """Angle between the held peg frame and the hole frame, from the 24-D privileged vector.

    Measurement only: the privileged vector is never a policy input (see DATA_CONTRACT).
    """
    return quat_angle_deg(priv[10:14], priv[3:7])


def scalar_bool(value):
    try:
        return bool(float(torch.as_tensor(value).reshape(-1)[0].item()) > 0.0)
    except Exception:
        return False


def step_success(info):
    if not isinstance(info, dict):
        return False
    for key in ("logs_rew_curr_success", "success"):
        if key in info:
            return scalar_bool(info[key])
    for container_key in ("log", "episode"):
        container = info.get(container_key)
        if isinstance(container, dict):
            for key in ("logs_rew_curr_success", "Metrics/success_rate"):
                if key in container:
                    return scalar_bool(container[key])
    return False


def perturb_fixed_asset(xy_mm, tilt_deg, rng):
    pos_before = fixed_asset.data.root_pos_w[0].detach().clone()
    quat_before = fixed_asset.data.root_quat_w[0].detach().clone()
    radius = float(xy_mm) / 1000.0
    if radius > 0:
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        offset = np.array([radius * math.cos(ang), radius * math.sin(ang), 0.0])
    else:
        ang = 0.0
        offset = np.zeros(3)
    angle = math.radians(float(tilt_deg))
    if angle > 0:
        axis = rng.normal(size=3)
        axis[2] *= 0.2
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        s = math.sin(0.5 * angle)
        dquat = np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)])
    else:
        axis = np.array([0.0, 0.0, 1.0])
        dquat = np.array(QUAT_IDENTITY)
    dev, dtype = pos_before.device, pos_before.dtype
    with torch.no_grad():
        new_pos = pos_before + torch.as_tensor(offset, device=dev, dtype=dtype)
        q_new = math_utils.quat_mul(torch.as_tensor(dquat, device=dev, dtype=dtype).unsqueeze(0),
                                    quat_before.unsqueeze(0))
        q_new = q_new / torch.linalg.norm(q_new, dim=-1, keepdim=True)
        fixed_asset.write_root_pose_to_sim(torch.cat([new_pos, q_new[0]], dim=0).unsqueeze(0))
        fixed_asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtype))
    raw.step_sim_no_action()
    tip_local = torch.zeros((1, 3), device=raw.device)
    tip_local[:, 2] = TIP_LOCAL_Z
    identity_q = torch.tensor([QUAT_IDENTITY], device=raw.device, dtype=raw.fixed_pos.dtype)
    tip_pos, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tip_local, identity_q)
    raw.fixed_pos_obs_frame[:] = tip_pos
    obs = raw._get_observations()
    return obs, {
        "offset_mm": float(np.linalg.norm(offset) * 1000.0),
        "offset_vec_m": [float(x) for x in offset],
        "tilt_deg": float(tilt_deg),
        "tilt_axis": [float(x) for x in axis],
        "direction_rad": float(ang),
        "hole_pos_before": [float(x) for x in pos_before.detach().cpu().numpy()],
        "hole_pos_after": [float(x) for x in fixed_asset.data.root_pos_w[0].detach().cpu().numpy()],
        "hole_quat_after_xyzw": [float(x) for x in fixed_asset.data.root_quat_w[0].detach().cpu().numpy()],
        "fingertip_pos_rel_fixed_after": [float(x) for x in obs["policy"][0, 0:3].detach().cpu().numpy()],
    }


# ------------------------------------------------------------------ policy wrappers
class PpoPolicy:
    name = "ppo"

    def __init__(self):
        wenv = RlGamesVecEnvWrapper(env, a.device, 100.0, 1.0)
        vecenv.register("IsaacRlgWrapper", lambda *args, **kw: wenv)
        env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper",
                                              "env_creator": lambda **kw: wenv})
        agent_cfg = yaml.safe_load(open(a.agent_cfg, encoding="utf-8"))
        runner = Runner()
        runner.load(agent_cfg)
        runner.reset()
        self.player = runner.create_player()
        self.player.restore(a.ppo_ckpt)
        self.player.is_deterministic = True
        self.sha = sha256_short(Path(a.ppo_ckpt))
        self.meta = {"kind": "official_rl_games_ppo", "ckpt": a.ppo_ckpt, "sha256_16": self.sha}

    def reset(self):
        self.player.reset()

    def act(self, obs_policy, proprio, rgb):
        t0 = time.perf_counter()
        action = self.player.get_action(obs_policy, is_deterministic=True)
        if not torch.is_tensor(action):
            action = torch.as_tensor(action)
        action = action.reshape(1, 6).to(a.device)
        dt = time.perf_counter() - t0
        return action, {"latency_s": dt, "innovation_norm": float("nan"),
                        "gate": float("nan"), "context_change": float("nan")}, 0.0


class VlaPolicy:
    def __init__(self, name: str, ckpt_path: Path, backbone: Qwen3VLBackbone):
        self.name = name
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.ckpt = ckpt
        self.model = build_policy(PolicyConfig(**ckpt["config"]))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(a.device)
        self.backbone = backbone
        self.sha = sha256_short(ckpt_path)
        st = ckpt["stats"]
        self.proprio_ext = ckpt.get("proprio_ext", "none")   # M3.3.1: 'rel_pos' -> 33-D input
        self.a_mean = torch.tensor(st["action_mean"], dtype=torch.float32, device=a.device)
        self.a_std = torch.tensor(st["action_std"], dtype=torch.float32, device=a.device)
        self.clip = float(a.action_clip_sigma)
        self.gain_xy = 1.0
        self.adapter = None
        if a.adapter:
            import importlib.util as _ilu
            spec = _ilu.spec_from_file_location("m34adapter", str(Path(__file__).parent / "m3_4_adapter_module.py"))
            mod = _ilu.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.adapter = mod.load_adapter(a.adapter, a.device)
            self.adapter_meta = {"path": a.adapter,
                                 "sha256_16": sha256_short(Path(a.adapter)),
                                 "arm": self.adapter["arm"]}
        self.meta = {"kind": "vla_policy", "ckpt": str(ckpt_path), "sha256_16": self.sha,
                     "mode": ckpt["mode"], "params": ckpt["history"]["params"],
                     "proprio_ext": self.proprio_ext,
                     "best_val_action_rmse": ckpt["history"]["best_val_action_rmse"],
                     "best_epoch": ckpt["history"]["best_epoch"]}

    def reset(self):
        self.h = torch.zeros(1, self.model.cfg.gru_hidden, device=a.device)
        self.prev_proprio = None
        self.prev_action = None
        self.visual_log = []
        self.hidden_log = []
        self.raw_log = []

    def act(self, obs_policy, proprio, rgb):
        t0 = time.perf_counter()
        feats = self.backbone([__import__("PIL.Image").Image.fromarray(rgb)], a.instruction)
        vis = feats.visual_tokens.float()                       # (1, 64, 2560)
        if self.proprio_ext == "rel_pos":
            # append the official current-step peg-hole relative position (obs_policy[0:3])
            rel = obs_policy[0, 0:3].detach().cpu().numpy().astype(np.float32)
            proprio = np.concatenate([proprio, rel], axis=0)
        prop = torch.tensor(proprio, dtype=torch.float32, device=a.device).unsqueeze(0)
        innov = None
        innov_norm = float("nan")
        if self.model.use_innovation and self.prev_proprio is not None:
            with torch.no_grad():
                s_prev = self.prev_proprio.unsqueeze(0)
                a_prev = self.prev_action.unsqueeze(0)
                pred = self.predictor((s_prev - self.P_MEAN) / self.P_STD,
                                      (a_prev - self.A_MEAN) / self.A_STD, None)["delta"]
                pred_raw = pred * self.T_STD + self.T_MEAN
                actual = self.actual_delta(self.prev_proprio, prop[0])
                innov = actual - pred_raw
                innov_norm = float(innov.norm())
        if a.dump_visual:
            self.visual_log.append(vis[0].detach().to(torch.float16).cpu().numpy())
        out = self.model.act_step(vis, prop, self.h, innov)
        action = out["action"]
        self.raw_log.append(action[0].detach().float().cpu().numpy().copy())  # pre-clip, pre-gain
        action = torch.clamp(action, self.a_mean - self.clip * self.a_std,
                             self.a_mean + self.clip * self.a_std)
        if self.gain_xy != 1.0:
            action = action.clone()
            action[:, 0:3] = action[:, 0:3] * self.gain_xy
        gate_val, delta_val = float("nan"), float("nan")
        if self.adapter is not None:
            # a_final = (gain * a_base) + gate * delta_a ; innovation is causal (t-1 -> t)
            model = self.adapter["model"]
            z = innov if innov is not None else torch.zeros(1, 23, device=a.device)
            with torch.no_grad():
                gate, delta = model(z, action, prop)
            action = action + gate * delta
            gate_val = float(gate.mean())
            delta_val = float(delta.abs().mean())
        self.h = out["hidden"]
        self.hidden_log.append(self.h[0].detach().float().cpu().numpy())
        self.prev_proprio = prop[0].clone()
        self.prev_action = action[0].clone()
        dt = time.perf_counter() - t0
        if self.adapter is not None:
            action = torch.clamp(action, self.a_mean - self.clip * self.a_std,
                                 self.a_mean + self.clip * self.a_std)
        return action, {"latency_s": dt, "innovation_norm": innov_norm,
                        "gate": (gate_val if self.adapter is not None else
                                 (float(out["gate"][0]) if out["gate"] is not None else float("nan"))),
                        "context_change": float(out["context_change"][0]),
                        "delta_a_abs": delta_val}, float(innov.norm()) if innov is not None else 0.0

    def actual_delta(self, prev, cur):
        """23-D physical delta between two absolute contract states.

        Must match the predictor target definition exactly:
        rotation part = rotation vector of q_cur * conj(q_prev) with xyzw quaternions.
        """
        out = torch.zeros(1, 23, device=a.device)
        out[0, 0:7] = cur[0:7] - prev[0:7]
        out[0, 7:14] = cur[7:14] - prev[7:14]
        q_prev = prev[14:18] / prev[14:18].norm().clamp_min(1e-9)
        q_cur = cur[14:18] / cur[14:18].norm().clamp_min(1e-9)
        conj = torch.cat([-q_prev[:3], q_prev[3:4]])
        w1, x1, y1, z1 = q_cur[3], q_cur[0], q_cur[1], q_cur[2]
        x2, y2, z2, w2 = conj[0], conj[1], conj[2], conj[3]
        dq = torch.stack([
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
        dq = dq / dq.norm().clamp_min(1e-9)
        if float(dq[3]) < 0:
            dq = -dq
        n = torch.linalg.norm(dq[:3])
        angle = 2.0 * torch.atan2(n, dq[3])
        if float(n) > 1e-9:
            out[0, 14:17] = dq[:3] * (angle / n)
        out[0, 17:20] = cur[18:21] - prev[18:21]
        out[0, 20:23] = cur[21:24] - prev[21:24]
        return out

    def attach_predictor(self, predictor, norm):
        self.predictor = predictor
        self.P_MEAN = torch.tensor(norm["proprio_mean"], dtype=torch.float32, device=a.device)
        self.P_STD = torch.tensor(norm["proprio_std"], dtype=torch.float32, device=a.device)
        self.A_MEAN = torch.tensor(norm["action_mean"], dtype=torch.float32, device=a.device)
        self.A_STD = torch.tensor(norm["action_std"], dtype=torch.float32, device=a.device)
        self.T_MEAN = torch.tensor(norm["target_mean"], dtype=torch.float32, device=a.device)
        self.T_STD = torch.tensor(norm["target_std"], dtype=torch.float32, device=a.device)


# ------------------------------------------------------------------ build policies
need_backbone = any(p in ("bc", "adaptive", "control") for p in POLICIES)
backbone = None
if need_backbone:
    t0 = time.time()
    backbone = Qwen3VLBackbone(a.vlm, dtype=torch.bfloat16, grid=8, device=a.device)
    log("BACKBONE_LOADED %s in %.1fs" % (backbone.param_stats(), time.time() - t0))

policies = {}
for name in POLICIES:
    if name == "ppo":
        policies[name] = PpoPolicy()
    else:
        ckpt_path = Path(a.ckpt_dir) / ("adaptive" if name == "adaptive" else name) / "ckpt.pt"
        pol = VlaPolicy(name, ckpt_path, backbone)
        pred_ckpt = torch.load(a.predictor, map_location="cpu", weights_only=False)
        predictor = build_predictor(PredictorConfig(**pred_ckpt["config"]))
        predictor.load_state_dict(pred_ckpt["state_dict"])
        predictor.eval().to(a.device)
        for prm in predictor.parameters():
            prm.requires_grad_(False)
        pol.attach_predictor(predictor, pred_ckpt["norm"])
        pol.meta["predictor_sha256_16"] = sha256_short(Path(a.predictor))
        policies[name] = pol
    log("POLICY_READY %s %s" % (name, json.dumps(policies[name].meta)))


# ------------------------------------------------------------------ episode loop
_TEACHER = {}


def teacher():
    """Cached frozen PPO player (created inside the Isaac process, as M3.1 does)."""
    if "ppo" not in _TEACHER:
        _TEACHER["ppo"] = PpoPolicy()
    return _TEACHER["ppo"]


def save_prefix(path: Path, rows, K, h, prev_proprio, prev_action, stag_best_z, stag_count,
                l1_count, l1_step, prev_rel_xyz):
    """M3.7.0.1: freeze the complete pre-L1 record so the other arms can start from it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"m__K": np.int32(K), "m__stag_best_z": np.float64(stag_best_z),
               "m__stag_count": np.int32(stag_count), "m__l1_count": np.int32(l1_count),
               "m__l1_step": np.int32(l1_step),
               "m__prev_rel_xyz": np.asarray(prev_rel_xyz, dtype=np.float32)}
    for name, val in (("h", h), ("prev_proprio", prev_proprio), ("prev_action", prev_action)):
        payload["m__" + name] = (val.detach().float().cpu().numpy() if val is not None
                                 else np.zeros(1, dtype=np.float32))
    for key, val in rows.items():
        payload["r__" + key] = np.asarray(val[:K + 1])
    np.savez_compressed(path, **payload)
    return path


def load_prefix(path: Path):
    with np.load(path) as zp:
        meta = {k[3:]: zp[k] for k in zp.files if k.startswith("m__")}
        rows = {k[3:]: [np.array(x) for x in zp[k]] for k in zp.files if k.startswith("r__")}
    return meta, rows


def run_episode(policy_name, xy_mm, tilt_deg, seed, gain_xy: float = 1.0, rep: int = 0):
    pol = policies[policy_name]
    if hasattr(pol, "gain_xy"):
        pol.gain_xy = float(gain_xy)
    torch.manual_seed(seed)
    np.random.seed(seed)
    pol.reset()
    if a.sim_reset:
        raw.sim.reset()          # full simulation reset: erase the previous episode completely
    obs = env.reset()[0]
    rng = np.random.default_rng(seed)
    obs, pert = perturb_fixed_asset(xy_mm, tilt_deg, rng)
    obs_policy = policy_obs_tensor(obs)
    rows = {k: [] for k in ("step", "action", "proprio", "reward", "success_step", "terminated",
                            "truncated", "latency_s", "innovation_norm", "gate", "context_change",
                            "action_magnitude", "action_delta_norm", "privileged", "expert_action",
                            "is_takeover", "hidden", "wall_ts", "action_raw",
                            # ---- M3.6.1 intervention records (all per executed control step) ----
                            "actor", "action_bc_raw", "action_bc_clip_gain", "action_expert_raw",
                            "rel_xyz", "d_rel_xyz", "tilt_err_deg", "l1_count", "action_saturated",
                            "finite_ok",
                            # ---- M3.7.0.1 constant-bias records ----
                            "in_window", "z_bias")}
    teach = teacher() if (a.probe_expert or a.takeover_at >= 0 or a.takeover_stagnation
                          or a.arm == "treatment") else None
    stag_best_z = 1e9
    stag_count = 0
    takeover_step = -1
    trigger_info = {}
    l1_count = 0
    l1_step = -1
    if teach is not None:
        teach.reset()
    # action-clip statistics of the frozen BC policy, used only to audit saturation
    A_MEAN_NP = A_STD_NP = None
    A_CLIP = float(getattr(pol, "clip", a.action_clip_sigma))
    if getattr(pol, "a_mean", None) is not None:
        A_MEAN_NP = np.asarray(pol.a_mean.detach().cpu().numpy(), dtype=np.float32)
        A_STD_NP = np.asarray(pol.a_std.detach().cpu().numpy(), dtype=np.float32)
    success_any = False
    steps = 0
    stopped_early = False
    prev_action = None
    # M3.6.1 bookkeeping
    l1_ref_step = -1      # index of the state where L1 first fired (identical definition as before)
    l1_win_start = -1     # first control step executed by the frozen expert (treatment only)
    l1_pre = None         # trigger snapshot  -> XY(t)
    l1_post = None        # snapshot at t+15 -> XY(t+15)
    capture_prefix_at = -1
    ppo_steps = 0
    bias_steps = 0
    prev_rel_xyz = None
    # ---------------- M3.7.0.1: replay a stored pre-L1 record ----------------
    # The environment is deterministic given the action sequence (verified: two independent
    # processes holding the same zero action produce bit-identical states), while the frozen VLA
    # policy is not deterministic across processes (its camera frame is read asynchronously).
    # Replaying the recorded pre-L1 action sequence therefore reproduces the pre-intervention
    # state exactly, which is what the matched-block design requires.
    start_t = 0
    replay_report = None
    prefix_meta_out = None
    if a.prefix_dir:
        scene_key_ = "xy%02dmm_tilt%02ddeg" % (int(xy_mm), int(tilt_deg))
        ppath = Path(a.prefix_dir) / scene_key_ / ("seed_%d_gain%.2f.npz" % (seed, gain_xy))
        if not ppath.exists():
            # no L1 trigger was recorded for this (scene, seed): there is nothing to replay and
            # the arm is identical to plain frozen-BC control. Recorded, never silently dropped.
            log("REPLAY_MISSING %s -> running without a prefix (no L1 trigger recorded)" % ppath)
            replay_report = {"prefix": str(ppath), "missing": True}
            ppath = None
    if a.prefix_dir and ppath is not None:
        pmeta, prows = load_prefix(ppath)
        Kpre = int(pmeta["K"])
        if Kpre <= 0:
            raise SystemExit("prefix record has no usable L1 trigger: %s" % ppath)
        pre_act = np.asarray(prows["action"], dtype=np.float32)
        for i in range(Kpre):
            read_rgb()   # keep the render history identical to a live rollout, then discard it
            obs, reward, terminated, truncated, info = env.step(
                torch.as_tensor(pre_act[i], device=a.device).reshape(1, 6))
        obs_policy = policy_obs_tensor(obs)
        cur_prop = proprio_from_state(obs_policy)
        cur_priv = privileged_from_state(obs_policy)
        diff = {"rel_xyz": float(np.abs(cur_priv[21:24]
                                        - np.asarray(prows["rel_xyz"][Kpre], np.float32)).max()),
                "proprio": float(np.abs(cur_prop
                                       - np.asarray(prows["proprio"][Kpre], np.float32)).max()),
                "privileged": float(np.abs(cur_priv
                                          - np.asarray(prows["privileged"][Kpre],
                                                       np.float32)).max())}
        replay_report = {"prefix": str(ppath), "K": int(Kpre), "max_abs_diff": diff}
        log("REPLAY %s K=%d max_abs_diff=%s" % (ppath.name, Kpre, json.dumps(diff)))
        if max(diff.values()) > 1e-9:
            raise SystemExit("prefix replay does not reproduce the recorded pre-L1 state "
                             "(%.3e): refusing to call the block paired" % max(diff.values()))
        rows = {k: list(v)[:Kpre] for k, v in prows.items()}
        stag_best_z = float(pmeta["stag_best_z"])
        stag_count = int(pmeta["stag_count"])
        l1_count = int(pmeta["l1_count"])
        prev_rel_xyz = np.asarray(pmeta["prev_rel_xyz"], dtype=np.float32)
        prev_action = (np.asarray(prows["action"][Kpre - 1], dtype=np.float32) if Kpre > 0
                       else None)
        if isinstance(pol, VlaPolicy):
            h_np = np.asarray(pmeta["h"], dtype=np.float32)
            if h_np.size > 1:
                pol.h = torch.as_tensor(h_np, device=a.device).reshape(1, -1)
            pp_np = np.asarray(pmeta["prev_proprio"], dtype=np.float32)
            if pp_np.size > 1:
                pol.prev_proprio = torch.as_tensor(pp_np, device=a.device)
            pa_np = np.asarray(pmeta["prev_action"], dtype=np.float32)
            if pa_np.size > 1:
                pol.prev_action = torch.as_tensor(pa_np, device=a.device)
        start_t = Kpre
    t_start = time.time()
    for t in range(start_t, a.max_steps):
        rgb = read_rgb()
        proprio = proprio_from_state(obs_policy)
        # state that the L1 branch point needs: the policy state BEFORE this step's action and the
        # detector counters BEFORE they are updated, so a replay can reproduce them exactly
        h_before = pol.h.clone() if isinstance(pol, VlaPolicy) else None
        pp_before = pol.prev_proprio if isinstance(pol, VlaPolicy) else None
        pa_before = pol.prev_action if isinstance(pol, VlaPolicy) else None
        det_before = (stag_best_z, stag_count, l1_count)
        if a.arm == "probe":
            # M3.7.0.1 pure-kinematic direction probe: no policy is queried, the action is a
            # scripted constant on the Z channel only, applied after a zero-action hold. Used
            # exclusively to establish the sign of the action -> physical motion mapping.
            probe_a = np.zeros(6, dtype=np.float32)
            if t >= a.probe_hold_steps:
                probe_a[2] = float(a.probe_delta)
            action = torch.as_tensor(probe_a, device=a.device).reshape(1, 6)
            diag = {"latency_s": 0.0, "innovation_norm": float("nan"), "gate": float("nan"),
                    "context_change": 0.0, "delta_a_abs": float("nan")}
        else:
            action, diag, _ = pol.act(obs_policy, proprio, rgb)
        bc_action_np = action[0].detach().float().cpu().numpy().astype(np.float32)
        bc_raw_np = np.asarray(getattr(pol, "raw_log", [])[-1] if getattr(pol, "raw_log", None)
                               else bc_action_np, dtype=np.float32)
        expert_a = None
        if teach is not None:
            expert_act, _, _ = teach.act(obs_policy, proprio, rgb)
            expert_a = expert_act[0].detach().cpu().numpy().astype(np.float32)
        rel_xyz = obs_policy[0, 0:3].detach().cpu().numpy()
        xy_err_m = float((rel_xyz[0] ** 2 + rel_xyz[1] ** 2) ** 0.5)
        z_now = float(rel_xyz[2])
        if z_now < stag_best_z - a.stag_z_tol_mm / 1000.0:
            stag_best_z = z_now
            stag_count = 0
        elif t >= a.stag_min_step and xy_err_m * 1000.0 > a.stag_xy_mm:
            stag_count += 1
        teacher_ok = (xy_err_m * 1000.0 < a.stag_xy_max_mm and z_now * 1000.0 > a.stag_z_min_mm)
        # L1 near-stagnation (diagnostic only, never mixed with the L2 gate)
        if z_now < stag_best_z - a.stag_z_tol_mm / 1000.0:
            l1_count = 0
        elif teacher_ok:
            l1_count += 1
        if l1_step < 0 and l1_count >= 8:
            l1_step = t
        if (a.takeover_stagnation and takeover_step < 0 and stag_count >= a.stag_patience
                and teacher_ok):
            takeover_step = t
            trigger_info.update({"trigger_xy_mm": xy_err_m * 1000.0, "trigger_z_mm": z_now * 1000.0,
                                 "trigger_step": t})
        priv = privileged_from_state(obs_policy)
        tilt_now = tilt_error_deg(priv)
        # ---------------- M3.6.1: L1-triggered fixed-length expert window ----------------
        # The L1 condition above is reused verbatim (same thresholds, same counter): nothing
        # about detection changes here. Only what the episode does with the trigger changes.
        if l1_step >= 0 and l1_ref_step < 0:
            l1_ref_step = l1_step
            l1_pre = {"step": int(l1_step), "xy_mm": xy_err_m * 1000.0, "z_mm": z_now * 1000.0,
                      "tilt_deg": tilt_now}
            if a.arm in ("treatment", "bias"):
                l1_win_start = l1_step
                trigger_info.update({"trigger_xy_mm": xy_err_m * 1000.0,
                                     "trigger_z_mm": z_now * 1000.0,
                                     "trigger_tilt_deg": tilt_now, "trigger_step": t})
            capture_prefix_at = t
        if l1_post is None and l1_ref_step >= 0 and t == l1_ref_step + a.l1_takeover_steps:
            # protocol index t+15: the state reached after exactly N control steps from t
            l1_post = {"step": int(t), "xy_mm": xy_err_m * 1000.0, "z_mm": z_now * 1000.0,
                       "tilt_deg": tilt_now}
        in_window = bool(a.arm in ("treatment", "bias") and l1_win_start >= 0
                         and l1_win_start <= t < l1_win_start + a.l1_takeover_steps)
        takeover = bool((a.takeover_at >= 0 and t >= a.takeover_at) or takeover_step == t
                        or (a.arm == "treatment" and in_window))
        if takeover:
            if expert_a is None:
                raise RuntimeError("takeover requested but no frozen expert action was computed")
            action = torch.as_tensor(expert_a, device=a.device).reshape(1, 6)
            ppo_steps += 1
        # ---------------- M3.7.0.1: constant Z bias arm ----------------
        # bc_exec has already been through clip(+-3 sigma) and the XY gain inside VlaPolicy.act();
        # the only change here is a constant offset on the Z component (index 2). XY and the three
        # rotation channels are untouched, and the official env position clip (pos_action_bounds)
        # still applies downstream inside Isaac Lab. No second gain, no rescaling of the offset.
        z_bias_applied = 0.0
        if a.arm == "bias" and in_window:
            action = action.clone()
            action[0, 2] = action[0, 2] + float(a.z_bias)
            z_bias_applied = float(a.z_bias)
            bias_steps += 1
        act_np = action[0].detach().cpu().numpy().astype(np.float32)
        rel_np = np.asarray(rel_xyz, dtype=np.float32)
        d_rel = (rel_np - prev_rel_xyz) if prev_rel_xyz is not None else np.zeros(3, np.float32)
        prev_rel_xyz = rel_np
        sat = 0.0
        if A_MEAN_NP is not None:
            sat = float(np.any(np.abs(bc_raw_np - A_MEAN_NP) > A_CLIP * A_STD_NP))
        rows["step"].append(t)
        rows["action"].append(act_np)
        rows["proprio"].append(proprio)
        rows["privileged"].append(priv)
        rows["expert_action"].append(expert_a if expert_a is not None else np.full(6, np.nan, np.float32))
        rows["is_takeover"].append(float(takeover))
        rows["action_raw"].append(bc_raw_np)
        rows["wall_ts"].append(float(time.perf_counter()))
        # the GRU hidden state is needed to prove that A/B/C share the same BC history at L1,
        # so it is always recorded (512 floats per step); the visual tokens stay optional.
        if getattr(pol, "hidden_log", None) and isinstance(pol, VlaPolicy):
            rows["hidden"].append(pol.hidden_log[-1])
        rows["actor"].append(float(takeover))
        rows["action_bc_raw"].append(bc_raw_np)
        rows["action_bc_clip_gain"].append(bc_action_np)
        rows["action_expert_raw"].append(expert_a if expert_a is not None
                                         else np.full(6, np.nan, np.float32))
        rows["rel_xyz"].append(rel_np)
        rows["d_rel_xyz"].append(d_rel)
        rows["tilt_err_deg"].append(float(tilt_now))
        rows["l1_count"].append(int(l1_count))
        rows["action_saturated"].append(sat)
        rows["in_window"].append(float(in_window))
        rows["z_bias"].append(float(z_bias_applied))
        rows["finite_ok"].append(float(bool(np.isfinite(act_np).all() and np.isfinite(proprio).all()
                                            and np.isfinite(bc_raw_np).all())))
        if a.write_prefix and capture_prefix_at == t and prefix_meta_out is None:
            scene_key_ = "xy%02dmm_tilt%02ddeg" % (int(xy_mm), int(tilt_deg))
            ppath_out = (Path(a.write_prefix) / scene_key_
                         / (("seed_%d_gain%.2f" % (seed, gain_xy))
                            + ("" if rep == 0 else "_r%d" % rep) + ".npz"))
            save_prefix(ppath_out, rows, t, h_before, pp_before, pa_before,
                        det_before[0], det_before[1], det_before[2], t, rel_np)
            prefix_meta_out = {"path": str(ppath_out), "K": int(t)}
            log("PREFIX_WRITTEN %s K=%d" % (ppath_out, t))
        rows["latency_s"].append(diag["latency_s"])
        rows["innovation_norm"].append(diag["innovation_norm"])
        rows["gate"].append(diag["gate"])
        rows["context_change"].append(diag["context_change"])
        rows["action_magnitude"].append(float(np.linalg.norm(act_np)))
        rows["action_delta_norm"].append(float(np.linalg.norm(act_np - prev_action)) if prev_action is not None else 0.0)
        prev_action = act_np
        obs, reward, terminated, truncated, info = env.step(action)
        obs_policy = policy_obs_tensor(obs)
        if isinstance(pol, VlaPolicy):
            # M3.6.1 requirement: the policy's own prev_action must be the action that was
            # actually executed (during an expert window that is the expert action, not the
            # frozen BC action that was computed and discarded).
            pol.prev_action = torch.as_tensor(act_np, device=a.device).clone()
        rows["reward"].append(float(torch.as_tensor(reward).reshape(-1)[0].item()))
        succ = step_success(info)
        success_any = success_any or succ
        rows["success_step"].append(float(succ))
        term = bool(torch.as_tensor(terminated).reshape(-1)[0].item())
        trunc = bool(torch.as_tensor(truncated).reshape(-1)[0].item())
        rows["terminated"].append(float(term))
        rows["truncated"].append(float(trunc))
        steps += 1
        if term or trunc:
            break
        # stop after the post-window state t+15 has been recorded: the window itself occupies
        # control steps [t, t+15) and the state at t+15 is the one M3.6.1 reports as "plus 15".
        if (a.stop_after_window and a.arm in ("bias", "treatment") and l1_win_start >= 0
                and t >= l1_win_start + a.l1_takeover_steps):
            stopped_early = True
            break
    wall = time.time() - t_start
    # include the run tag: without it two runs of the same (policy, group, seed) overwrite
    # each other (this actually happened in the M3.5 pilot and destroyed the probe records)
    ep_dir = OUT / a.tag / policy_name / ("xy%02dmm_tilt%02ddeg" % (int(xy_mm), int(tilt_deg))) / (
        ("seed_%d" % seed if gain_xy == 1.0 else "seed_%d_gain%.2f" % (seed, gain_xy))
        + ("" if rep == 0 else "_r%d" % rep))
    ep_dir.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray(v) for k, v in rows.items()}
    np.savez_compressed(ep_dir / "arrays.npz", **arrays)
    if a.dump_visual and getattr(pol, "visual_log", None):
        np.savez_compressed(ep_dir / "visual.npz",
                            visual=np.stack(pol.visual_log).astype(np.float16))
    meta = {
        "policy": policy_name, "policy_meta": pol.meta, "gain_xy": float(gain_xy),
        "perturbation": pert, "seed": seed,
        "xy_mm": float(xy_mm), "tilt_deg": float(tilt_deg),
        "steps": steps, "success": bool(success_any),
        "success_definition": "any step with logs_rew_curr_success > 0",
        "reward_sum": float(np.sum(rows["reward"])),
        "reward_mean": float(np.mean(rows["reward"])),
        "terminated": float(rows["terminated"][-1]), "truncated": float(rows["truncated"][-1]),
        "wall_time_s": round(wall, 2),
        "step_dt": step_dt,
        "latency_mean_s": float(np.mean(rows["latency_s"])),
        "latency_p95_s": float(np.percentile(rows["latency_s"], 95)),
        "action_magnitude_mean": float(np.mean(rows["action_magnitude"])),
        "action_delta_norm_mean": float(np.mean(rows["action_delta_norm"])),
        "innovation_norm_mean": (float(np.nanmean(rows["innovation_norm"]))
                                 if np.any(np.isfinite(rows["innovation_norm"])) else None),
        "gate_mean": (float(np.nanmean(rows["gate"])) if np.any(np.isfinite(rows["gate"])) else None),
        "context_change_mean": (float(np.nanmean(rows["context_change"]))
                                if np.any(np.isfinite(rows["context_change"])) else None),
        "instruction": a.instruction, "takeover_at": int(a.takeover_at),
        "takeover_stagnation": bool(a.takeover_stagnation),
        "takeover_step": int(takeover_step),
        "trigger_info": trigger_info, "l1_step": int(l1_step),
        "contact_state": "unknown (this Factory task exposes no contact sensor; not inferred)",
        "stag_params": {"xy_mm": a.stag_xy_mm, "patience": a.stag_patience,
                        "z_tol_mm": a.stag_z_tol_mm, "min_step": a.stag_min_step},
        "probe_expert": bool(a.probe_expert),
        "privileged_used_as_input": False,
        # ---------------- M3.6.1 ----------------
        "arm": a.arm,
        "l1_takeover_steps": int(a.l1_takeover_steps),
        "l1_ref_step": int(l1_ref_step),
        "l1_window_start": int(l1_win_start),
        "l1_window_end_exclusive": (int(l1_win_start + a.l1_takeover_steps)
                                    if l1_win_start >= 0 else -1),
        "ppo_steps_executed": int(ppo_steps),
        "z_bias": float(a.z_bias),
        "bias_steps_executed": int(bias_steps),
        "stop_after_window": bool(a.stop_after_window),
        "stopped_early": bool(stopped_early),
        "probe_z_delta": a.probe_z_delta,
        "repeat_index": int(rep),
        "prefix_written": prefix_meta_out,
        "prefix_replay": replay_report,
        "l1_trigger": l1_pre,
        "l1_plus15": l1_post,
        "delta_xy_15_mm": ((l1_post["xy_mm"] - l1_pre["xy_mm"])
                           if (l1_pre is not None and l1_post is not None) else None),
        "delta_z_15_mm": ((l1_post["z_mm"] - l1_pre["z_mm"])
                          if (l1_pre is not None and l1_post is not None) else None),
        "delta_tilt_15_deg": ((l1_post["tilt_deg"] - l1_pre["tilt_deg"])
                              if (l1_pre is not None and l1_post is not None) else None),
        "window_completed": bool(l1_post is not None),
        "final_rel_xyz_m": ([float(x) for x in np.asarray(rows["rel_xyz"])[-1]]
                            if rows["rel_xyz"] else None),
        "final_xy_mm": (float((np.asarray(rows["rel_xyz"])[-1][0] ** 2
                               + np.asarray(rows["rel_xyz"])[-1][1] ** 2) ** 0.5) * 1000.0
                        if rows["rel_xyz"] else None),
        "final_z_mm": (float(np.asarray(rows["rel_xyz"])[-1][2]) * 1000.0
                       if rows["rel_xyz"] else None),
        "action_saturation_ratio": (float(np.mean(rows["action_saturated"]))
                                    if rows["action_saturated"] else None),
        "all_finite": bool(all(v > 0.0 for v in rows["finite_ok"])) if rows["finite_ok"] else None,
        "wall_ts_monotonic": (bool(np.all(np.diff(np.asarray(rows["wall_ts"])) > 0.0))
                              if len(rows["wall_ts"]) > 1 else None),
        "failure_type": ("success" if success_any else
                         ("timeout" if float(rows["truncated"][-1]) > 0 else
                          ("overshoot_or_penetration"
                           if (float(np.asarray(rows["rel_xyz"])[-1][2]) * 1000.0) < -4.0
                           else "not_inserted"))),
    }
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log("EPISODE " + json.dumps({k: meta[k] for k in ("policy", "xy_mm", "tilt_deg", "seed", "steps",
                                                     "success", "reward_sum", "latency_mean_s")}))
    return meta


GAINS = [float(x) for x in a.gain_sweep.split(",") if x.strip()] or [1.0]
results = []
for policy_name in POLICIES:
    gains = GAINS if policy_name != "ppo" else [1.0]
    for gain in gains:
        for (xy_mm, tilt_deg) in GROUPS:
            for seed in SEEDS:
                for rep in range(max(1, int(a.repeat))):
                    results.append(run_episode(policy_name, xy_mm, tilt_deg, seed, gain, rep))

# ------------------------------------------------------------------ summary
summary = {"tag": a.tag, "policies": POLICIES, "groups": GROUPS, "seeds": SEEDS,
           "instruction": a.instruction, "step_dt": step_dt,
           "success_definition": "official logs_rew_curr_success", "episodes": results}
per_policy = {}
for p in POLICIES:
    eps = [r for r in results if r["policy"] == p]
    per_policy[p] = {"episodes": len(eps),
                     "success": int(sum(bool(r["success"]) for r in eps)),
                     "success_rate": (sum(bool(r["success"]) for r in eps) / len(eps)) if eps else None,
                     "mean_reward": float(np.mean([r["reward_sum"] for r in eps])) if eps else None,
                     "mean_steps": float(np.mean([r["steps"] for r in eps])) if eps else None,
                     "mean_latency_s": float(np.mean([r["latency_mean_s"] for r in eps])) if eps else None,
                     "per_group": {}}
    for (xy_mm, tilt_deg) in GROUPS:
        key = "xy%02dmm_tilt%02ddeg" % (int(xy_mm), int(tilt_deg))
        sub = [r for r in eps if r["xy_mm"] == float(xy_mm) and r["tilt_deg"] == float(tilt_deg)]
        per_policy[p]["per_group"][key] = {
            "episodes": len(sub), "success": int(sum(bool(r["success"]) for r in sub)),
            "mean_reward": float(np.mean([r["reward_sum"] for r in sub])) if sub else None,
            "mean_steps": float(np.mean([r["steps"] for r in sub])) if sub else None}
summary["per_policy"] = per_policy

# matching check: identical achieved hole poses per (group, seed) across policies
matching = {}
for (xy_mm, tilt_deg) in GROUPS:
    for seed in SEEDS:
        key = "xy%02dmm_tilt%02ddeg_seed%d" % (int(xy_mm), int(tilt_deg), seed)
        poses = {}
        for p in POLICIES:
            for r in results:
                if r["policy"] == p and r["seed"] == seed and r["xy_mm"] == float(xy_mm) and r["tilt_deg"] == float(tilt_deg):
                    poses[p] = r["perturbation"]["hole_pos_after"]
        if len(poses) > 1:
            ref = np.array(next(iter(poses.values())))
            matching[key] = max(float(np.abs(np.array(v) - ref).max()) for v in poses.values())
summary["matching_hole_pose_max_abs_diff_m"] = matching
summary["matching_ok"] = all(v < 1e-6 for v in matching.values()) if matching else None

(OUT / "results").mkdir(parents=True, exist_ok=True)
(OUT / "results" / ("summary_%s.json" % a.tag)).write_text(json.dumps(summary, indent=1), encoding="utf-8")
log("SUMMARY " + json.dumps({p: {k: per_policy[p][k] for k in ("episodes", "success", "success_rate",
                                                               "mean_reward", "mean_latency_s")}
                             for p in POLICIES}))
log("MATCHING ok=%s max_diff=%s" % (summary["matching_ok"], summary["matching_hole_pose_max_abs_diff_m"]))
log("M3_3_EVAL_DONE %s" % a.tag)   # BEFORE shutdown: Kit can swallow logs during app.close()
env.close()
app.close()
