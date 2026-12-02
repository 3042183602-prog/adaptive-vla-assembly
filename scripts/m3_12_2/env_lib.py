#!/usr/bin/env python3
"""M3.12.2 - shared environment / frozen-policy / controller-introspection library.

Every constant in CTRL below was read out of the Isaac Lab source on the server, not inferred from
the name of an action channel:

  factory_env_cfg.py  CtrlCfg:   ema_factor 0.2, pos_action_threshold [0.02]*3,
                                 rot_action_threshold [0.097]*3, pos_action_bounds [0.05]*3,
                                 default_task_prop_gains [100,100,100, 30,30,30]
  factory_utils.py    get_deriv_gains: kd = 2*sqrt(kp)          -> kd_lin 20, kd_rot 10.95
  factory_env.py      _apply_action:  target = fingertip_midpoint_pos + 0.02 * actions_ema
                                      target clipped to +-0.05 m around fixed_pos_obs_frame
                                      roll := pi, pitch := 0 every step -> only yaw survives
                      _pre_physics_step: actions = 0.2*action + 0.8*actions   (EMA, 1/control step)
  factory_control.py  compute_dof_torque: task_wrench = kp*pos_error + kd*vel_error, no dead zone
                                          (dead_zone_thresholds is None), dof_torque = J^T tau
  rl_games.py:303     RlGamesVecEnvWrapper.step: actions = clamp(actions, -1, 1)

Consequences that drive the M3.12.2 design:
  * action[0..2] are WORLD-frame position-target increments (position, never force);
  * action[3..4] are overwritten every step by roll=pi / pitch=0, so they cannot actuate;
  * action[5] is a yaw increment, and for PegInsert unidirectional_rot is False so its full range
    survives;
  * the wrapper clips the TOTAL action to [-1, 1] AFTER our residual is added, so a channel whose
    policy action already sits near +-1 cannot carry a probe;
  * task_wrench (= self.applied_wrench) is the controller's own PD wrench.  In quasi-static
    equilibrium it equals the external (contact) wrench, and on real hardware the equivalent
    deployable quantity is the external wrench estimated from joint-torque sensing.  It is NOT a
    measured contact force in this simulation and is always labelled as the PD wrench.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
HOME = Path.home()
CFG = str(HOME / "IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/"
                "rl_games_ppo_cfg.yaml")
CKPT = str(HOME / "IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth")
TASK = "IsaacContrib-Factory-PegInsert-Direct"

CTRL = {
    "decimation": 8,
    "physics_dt": 1.0 / 120.0,
    "control_dt": 8.0 / 120.0,
    "ema_factor": 0.2,
    "pos_action_threshold": 0.02,     # m per unit of EMA action
    "rot_action_threshold": 0.097,    # rad per unit of EMA action
    "pos_action_bounds": 0.05,        # m, clip around fixed_pos_obs_frame
    "kp_lin": 100.0,                  # N/m
    "kd_lin": 20.0,                   # N s/m
    "kp_rot": 30.0,
    "kd_rot": 10.954,
    "action_clip": 1.0,               # rl_games wrapper clamp
}
CONTROL_HZ = 1.0 / CTRL["control_dt"]
QUAT_IDENTITY = (0.0, 0.0, 0.0, 1.0)


# --------------------------------------------------------------------------- app / env
def launch(enable_cameras=False):
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from isaaclab.app import AppLauncher
    return AppLauncher({"headless": True, "enable_cameras": bool(enable_cameras)}).app


def parse_args(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--out", default=None)
    a, _unknown = ap.parse_known_args(argv)
    return a


def build_env(task=TASK, device="cuda:0", num_envs=1):
    import gymnasium as gym
    import isaaclab.sim  # noqa: F401
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg
    cfg = parse_env_cfg(task, device=device, num_envs=int(num_envs))
    return gym.make(task, cfg=cfg)


def load_policy(env, device="cuda:0"):
    import yaml
    from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner
    wenv = RlGamesVecEnvWrapper(env, device, 100.0, 1.0)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
    env_configurations.register(
        "rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: wenv})
    runner = Runner()
    runner.load(yaml.safe_load(open(CFG, encoding="utf-8")))
    runner.reset()
    player = runner.create_player()
    player.env = wenv
    player.restore(CKPT)
    player.is_deterministic = True
    return player


# --------------------------------------------------------------------------- observations
def policy_obs_tensor(o):
    import torch
    if isinstance(o, dict):
        o = o["policy"]
    return o if torch.is_tensor(o) else torch.as_tensor(o)


def proprio_of(raw, o):
    """30-D deployable proprioception, identical definition to M3.11.0/M3.12.1."""
    jp = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
    jv = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
    x = policy_obs_tensor(o)[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((jp, jv, x[3:7], x[7:10], x[10:13], x[13:19]), 0).astype(np.float32)


def priv_of(raw, o):
    """24-D privileged record: supervision/labelling only, never a model input."""
    def vec(v):
        return v[0].detach().cpu().numpy().astype(np.float32)
    x = policy_obs_tensor(o)[0].detach().cpu().numpy().astype(np.float32)
    return np.concatenate((vec(raw.fixed_pos), vec(raw.fixed_quat), vec(raw.held_pos),
                           vec(raw.held_quat), vec(raw.fingertip_midpoint_pos),
                           vec(raw.fingertip_midpoint_quat), x[0:3]), 0)


def wrench_of(raw):
    """Controller PD wrench (6-D, world frame): kp*pos_error + kd*vel_error.  Deployable."""
    return raw.applied_wrench[0].detach().cpu().numpy().astype(np.float64)


def joint_torque_of(raw):
    return raw.joint_torque[0, :7].detach().cpu().numpy().astype(np.float64)


def jacobian_of(raw):
    return raw.fingertip_midpoint_jacobian[0].detach().cpu().numpy().astype(np.float64)


def pos_error_of(raw, fingertip_pos):
    """target - measured for the position channels, in world metres.

    Reproduces factory_env.py::_apply_action exactly, including the +-0.05 m clip, so the amount of
    the command that actually reached the controller is known per step.
    """
    a = raw.actions[0].detach().cpu().numpy().astype(np.float64)
    frame = (raw.fixed_pos_obs_frame + raw.init_fixed_pos_obs_noise)[0].detach().cpu().numpy()
    frame = frame.astype(np.float64)
    tgt = fingertip_pos + CTRL["pos_action_threshold"] * a[0:3]
    clipped = np.clip(tgt - frame, -CTRL["pos_action_bounds"], CTRL["pos_action_bounds"])
    tgt = frame + clipped
    return tgt - fingertip_pos, np.abs(tgt - frame) >= CTRL["pos_action_bounds"] - 1e-9


# --------------------------------------------------------------------------- scene perturbation
def quat_to_rotmat(q):
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def bore_axis(quat_xyzw):
    return quat_to_rotmat(quat_xyzw) @ np.array([0.0, 0.0, 1.0])


def perturb_bore(raw, xy_mm, tilt_deg, rng):
    """Move/tilt the fixed asset (the hole).  Identical to the M3.12.1 collector."""
    import torch
    from isaaclab.utils import math as math_utils
    fixed = raw.scene["fixed_asset"]
    pb = fixed.data.root_pos_w[0].detach().clone()
    qb = fixed.data.root_quat_w[0].detach().clone()
    radius = float(xy_mm) / 1000.0
    if radius > 0:
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        off = np.array([radius * math.cos(ang), radius * math.sin(ang), 0.0])
    else:
        ang, off = 0.0, np.zeros(3)
    angle = math.radians(float(tilt_deg))
    if angle > 0:
        axis = rng.normal(size=3)
        axis[2] *= 0.2
        axis /= (np.linalg.norm(axis) + 1e-12)
        s = math.sin(0.5 * angle)
        dq = np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)])
    else:
        axis = np.array([0.0, 0.0, 1.0])
        dq = np.array(QUAT_IDENTITY)
    dev, dtp = pb.device, pb.dtype
    with torch.no_grad():
        newp = pb + torch.as_tensor(off, device=dev, dtype=dtp)
        qn = math_utils.quat_mul(torch.as_tensor(dq, device=dev, dtype=dtp).unsqueeze(0),
                                 qb.unsqueeze(0))
        qn = qn / torch.linalg.norm(qn, dim=-1, keepdim=True)
        fixed.write_root_pose_to_sim(torch.cat([newp, qn[0]], dim=0).unsqueeze(0))
        fixed.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=dtp))
    raw.step_sim_no_action()
    tip_local = float(raw.cfg_task.fixed_asset_cfg.height) + float(
        raw.cfg_task.fixed_asset_cfg.base_height)
    tl = torch.zeros((1, 3), device=raw.device)
    tl[:, 2] = tip_local
    iq = torch.tensor([QUAT_IDENTITY], device=raw.device, dtype=raw.fixed_pos.dtype)
    tip, _ = math_utils.combine_frame_transforms(raw.fixed_pos, raw.fixed_quat, tl, iq)
    raw.fixed_pos_obs_frame[:] = tip
    return raw._get_observations(), {"offset_vec_m": off.tolist(), "offset_dir_rad": ang,
                                     "tilt_axis": axis.tolist(), "tilt_deg": float(tilt_deg)}


def wrap_pi(x):
    return (np.asarray(x, float) + np.pi) % (2 * np.pi) - np.pi


def yaw_of(quat_xyzw):
    R = quat_to_rotmat(quat_xyzw)
    return float(math.atan2(R[1, 0], R[0, 0]))
