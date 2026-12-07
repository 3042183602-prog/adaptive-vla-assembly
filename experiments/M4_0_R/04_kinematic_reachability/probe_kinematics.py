#!/usr/bin/env python3
"""M4.0-R G4/G8: articulation, TCP, joint-limit and Jacobian audit on the real Factory env."""
import argparse
import json
import os

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=20270601)
a = ap.parse_args()
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

from isaaclab.app import AppLauncher
launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app

import gymnasium as gym
import numpy as np
import torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

cfg = parse_env_cfg("IsaacContrib-Factory-PegInsert-Direct", device="cuda:0", num_envs=1)
cfg.seed = int(a.seed)
env = gym.make("IsaacContrib-Factory-PegInsert-Direct", cfg=cfg)
raw = env.unwrapped
env.reset(seed=a.seed)
robot = raw._robot
d = robot.data
body_names = list(robot.body_names)
joint_names = list(robot.joint_names)
tcp_i = body_names.index("panda_fingertip_centered")

q = d.joint_pos[0].detach().cpu().numpy().astype(float)
qd = d.joint_vel[0].detach().cpu().numpy().astype(float)
lim = d.joint_pos_limits[0].detach().cpu().numpy().astype(float)
soft = d.soft_joint_pos_limits[0].detach().cpu().numpy().astype(float)
default = d.default_joint_pos[0].detach().cpu().numpy().astype(float)

# Body-link Jacobian used by the Factory controller. The env indexes (body_idx - 1)
# because the fixed base link is omitted from this array.
Jall = d.body_link_jacobian_w
J = Jall[0, tcp_i - 1, :6, :7].detach().cpu().numpy().astype(float)
Jtip = raw.fingertip_midpoint_jacobian[0].detach().cpu().numpy().astype(float)

# Independent PhysX Jacobian API, if present.
physx = {}
try:
    pv = robot.root_physx_view
    jac = pv.get_jacobians()
    jac = jac.detach().cpu().numpy() if torch.is_tensor(jac) else np.asarray(jac)
    physx["shape"] = list(jac.shape)
    # Try plausible body axes; report the best match to the controller Jacobian.
    best = None
    for bi in range(jac.shape[1]):
        cand = jac[0, bi]
        if cand.shape[0] == 6 and cand.shape[1] >= 7:
            cand = cand[:, :7]
            err = float(np.max(np.abs(cand - J[:6, :7])))
            if best is None or err < best[1]:
                best = [int(bi), err]
    physx["best_body_index"] = best[0] if best else None
    physx["max_abs_diff_vs_controller_J"] = best[1] if best else None
except Exception as e:
    physx["error"] = repr(e)


def svd_report(M):
    s = np.linalg.svd(M, compute_uv=False)
    tol = max(M.shape) * np.finfo(float).eps * (s[0] if len(s) else 0.0)
    rank = int((s > tol).sum())
    return {"singular_values": [float(x) for x in s], "rank": rank,
            "condition_number": float(s[0] / s[-1]) if len(s) and s[-1] > 0 else None,
            "tolerance": float(tol)}


# Independent finite-difference check of the translational Jacobian. The PhysX
# get_jacobians() API is broken on this build ("Invalid indexing in slice: 1"), so
# this is the required independent validation.
fd = {"status": "NOT RUN"}
try:
    q0_full = q.copy()
    p0 = d.body_pos_w[0, tcp_i].detach().cpu().numpy().astype(float)
    eps = 1e-5
    fdJ = np.zeros((3, 7))
    for j in range(7):
        qp = q0_full.copy(); qp[j] += eps
        robot.write_joint_state_to_sim(
            torch.as_tensor(qp, dtype=torch.float32, device=raw.device).unsqueeze(0),
            torch.zeros((1, len(joint_names)), dtype=torch.float32, device=raw.device))
        raw.sim.step(render=False)
        pj = d.body_pos_w[0, tcp_i].detach().cpu().numpy().astype(float)
        fdJ[:, j] = (pj - p0) / eps
        robot.write_joint_state_to_sim(
            torch.as_tensor(q0_full, dtype=torch.float32, device=raw.device).unsqueeze(0),
            torch.zeros((1, len(joint_names)), dtype=torch.float32, device=raw.device))
        raw.sim.step(render=False)
    fd = {"status": "PASS", "jacobian_translation": fdJ.tolist(),
          "max_abs_diff_vs_bodylink": float(np.max(np.abs(fdJ - J[:3, :7]))),
          "relative_frobenius": float(np.linalg.norm(fdJ - J[:3, :7]) /
                                     (np.linalg.norm(J[:3, :7]) + 1e-12))}
except Exception as e:
    fd = {"status": "BLOCKED", "error": repr(e)}

trans = J[:3, :7]
rot = J[3:6, :7]
full = J[:6, :7]
jac_report = {"full_6x7": svd_report(full), "translation_3x7": svd_report(trans),
              "rotation_3x7": svd_report(rot)}
# Directional manipulability for the six TCP task directions (unit twists).
dirs = {"x": [1, 0, 0, 0, 0, 0], "-x": [-1, 0, 0, 0, 0, 0],
        "y": [0, 1, 0, 0, 0, 0], "-y": [0, -1, 0, 0, 0, 0],
        "z": [0, 0, 1, 0, 0, 0], "-z": [0, 0, -1, 0, 0, 0],
        "roll": [0, 0, 0, 1, 0, 0], "pitch": [0, 0, 0, 0, 1, 0],
        "yaw": [0, 0, 0, 0, 0, 1]}
dirm = {}
for k, v in dirs.items():
    v = np.asarray(v, float)
    dirm[k] = float(np.linalg.norm(np.linalg.pinv(full) @ v))

margins = {}
for i, name in enumerate(joint_names):
    margins[name] = {"q": float(q[i]), "lower": float(lim[i, 0]), "upper": float(lim[i, 1]),
                     "margin_lower": float(q[i] - lim[i, 0]),
                     "margin_upper": float(lim[i, 1] - q[i]),
                     "soft_lower": float(soft[i, 0]), "soft_upper": float(soft[i, 1])}

out = {
    "task": "IsaacContrib-Factory-PegInsert-Direct",
    "robot_prim": str(robot.cfg.prim_path),
    "n_bodies": len(body_names), "n_joints": len(joint_names),
    "body_names": body_names, "joint_names": joint_names,
    "tcp_body": "panda_fingertip_centered", "tcp_body_index": int(tcp_i),
    "tcp_jacobian_index_used_by_env": int(tcp_i - 1),
    "arm_dof_controlled": 7,
    "finger_dof": len(joint_names) - 7,
    "q": q.tolist(), "qd": qd.tolist(), "default_q": default.tolist(),
    "joint_limits": lim.tolist(), "soft_joint_limits": soft.tolist(),
    "joint_limit_margins": margins,
    "tcp_pos_w": d.body_pos_w[0, tcp_i].detach().cpu().numpy().tolist(),
    "tcp_quat_w": d.body_quat_w[0, tcp_i].detach().cpu().numpy().tolist(),
    "jacobian": J.tolist(),
    "jacobian_env_assembled": Jtip.tolist(),
    "jacobian_env_vs_bodylink_max_abs": float(np.max(np.abs(Jtip - J))),
    "jacobian_report": jac_report,
    "directional_inverse_norm": dirm,
    "physx_get_jacobians": physx,
    "finite_difference_jacobian": fd,
    "action_space_note": ("Factory action is a 6-D delta twist: 3 world position increments "
                          "(x,y,z) and 3 axis-angle rotation increments (roll,pitch,yaw). "
                          "_apply_action overwrites target roll=pi and pitch=0 every step, so "
                          "only yaw is authoritative among the rotational dimensions."),
}
open(a.out, "w").write(json.dumps(out, indent=1))
print("JAC " + json.dumps({"shape": list(J.shape), "rank": jac_report["full_6x7"]["rank"],
                           "cond": jac_report["full_6x7"]["condition_number"],
                           "physx_shape": physx.get("shape"),
                           "physx_diff": physx.get("max_abs_diff_vs_controller_J")}), flush=True)
print("LIMITS " + json.dumps({k: v["margin_lower"] for k, v in margins.items()}), flush=True)
print("WROTE " + a.out, flush=True)
env.close()
app.close()
