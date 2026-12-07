"""Why does the peg stall 0.5-0.8 mm inside a bore that a free sphere passes through?

Runs the frozen policy on L700_S0, tracks the deepest frame, and dumps at that frame:
  * peg axis vs hole axis angle (tilt)
  * peg tip axial depth + lateral offset in the hole frame
  * peg-side contact patches: force, point, normal, separation
  * every robot link position vs the block top plane (is the gripper/palm hitting the block?)
"""
import json
import os

import numpy as np

DESIGN = json.load(open("/home/student4/experiments/pi05_belief_adapt/stage0/stage0_design.json",
                        encoding="utf-8"))
REG = json.load(open(os.path.join(DESIGN["server"]["results_dir"], "registry", "environments.json"),
                    encoding="utf-8"))
ROW = {r["env_id"]: r for r in REG["environments"]}["L700_S0"]
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"headless": True, "enable_cameras": False}).app
import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
import isaaclab_tasks  # noqa: E402,F401
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_rl.rl_games import RlGamesVecEnvWrapper  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402


def qrot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def as_np(t):
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.asarray(t)


cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
cfg.task.fixed_asset_cfg.usd_path = ROW["usd_path"]
cfg.task.fixed_asset.spawn.usd_path = ROW["usd_path"]
cfg.task.fixed_asset.spawn.activate_contact_sensors = True
cfg.task.held_asset.spawn.activate_contact_sensors = True
cfg.scene.held_contact = ContactSensorCfg(
    prim_path="/World/envs/env_.*/HeldAsset/" + DESIGN["peg"]["body_name"],
    filter_prim_paths_expr=["/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"],
    update_period=0.0, history_length=0, debug_vis=False, track_air_time=False,
    track_contact_points=True, max_contact_data_count_per_prim=1024, force_threshold=1e-9)
env = gym.make(DESIGN["task"], cfg=cfg)
raw = env.unwrapped
cs = raw.scene["held_contact"]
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
env.reset()
o = raw._get_observations()
while isinstance(o, dict):
    o = o["policy"] if "policy" in o else next(iter(o.values()))
try:
    player.reset()
except Exception:
    pass

robot = raw.scene["robot"]
best = None
for t in range(149):
    fp = as_np(raw.fixed_pos[0]).astype(float)
    fq = as_np(raw.fixed_quat[0]).astype(float)
    hp = as_np(raw.held_pos[0]).astype(float)
    hq = as_np(raw.held_quat[0]).astype(float)
    a_h = qrot(fq, [0, 0, 1.0]); a_h /= np.linalg.norm(a_h)
    a_p = qrot(hq, [0, 0, 1.0]); a_p /= np.linalg.norm(a_p)
    entrance = fp + 0.025 * a_h
    d = hp - entrance
    depth = -float(np.dot(d, a_h)) * 1000.0
    lat = float(np.linalg.norm(d - np.dot(d, a_h) * a_h)) * 1000.0
    tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1, 1))))
    if best is None or depth > best["depth"]:
        best = {"step": t, "depth": depth, "lat": lat, "tilt": tilt, "fp": fp, "fq": fq,
                "hp": hp, "hq": hq, "a_h": a_h, "a_p": a_p,
                "body_pos": as_np(robot.data.body_pos_w[0]).astype(float),
                "body_names": list(robot.data.body_names)}
    pol = player.get_action(o, is_deterministic=True)
    pol = torch.as_tensor(pol, dtype=torch.float32, device="cuda:0").reshape(1, 6)
    obs, rew, term, trunc, info = env.step(pol)
    o = obs
    while isinstance(o, dict):
        o = o["policy"] if "policy" in o else next(iter(o.values()))
    if bool(torch.as_tensor(term).reshape(-1)[0].item()):
        break

# contact patches at the deepest frame were not stored; re-run a short settle at that pose is not
# possible, so report the patch set of the LAST step together with the deepest-frame geometry.
try:
    forces, points, normals, distances, counts, starts = cs.contact_view.get_contact_data(
        dt=float(raw.physics_dt))
    f = as_np(forces).reshape(-1)
    p = as_np(points).reshape(-1, 3)
    n = as_np(normals).reshape(-1, 3)
    dd = as_np(distances).reshape(-1)
    c = as_np(counts).reshape(-1).astype(int)
    st = as_np(starts).reshape(-1).astype(int)
    patches = []
    for idx in np.flatnonzero(c > 0):
        for k in range(int(st[idx]), min(int(st[idx]) + int(c[idx]), len(f))):
            patches.append({"force_n": round(float(f[k]), 3),
                            "point_w": [round(float(v), 4) for v in p[k]],
                            "normal_w": [round(float(v), 3) for v in n[k]],
                            "separation_um": round(float(dd[k]) * 1e6, 2) if k < len(dd) else None})
    patches = sorted(patches, key=lambda r: -r["force_n"])[:6]
except Exception as e:  # noqa: BLE001
    patches = [{"error": repr(e)}]

top_plane_offset = (best["body_pos"] - best["fp"]) @ best["a_h"]
robot_above = float(top_plane_offset.min() - 0.025) * 1000.0
out = {"env": "L700_S0", "deepest": {k: (round(v, 4) if isinstance(v, float) else None)
                                     for k, v in best.items()
                                     if k in ("step", "depth", "lat", "tilt")},
       "peg_axis_vs_hole_axis_deg": round(best["tilt"], 3),
       "peg_lateral_offset_um": round(best["lat"], 2),
       "contact_patches_last_step": patches,
       "robot_links_closest_to_mouth_plane_mm": round(robot_above, 2),
       "peg_root_to_fingertip_mm": round(float(np.linalg.norm(
           as_np(raw.fingertip_midpoint_pos[0]).astype(float) - best["hp"])) * 1000.0, 2),
       "peg_root_z_vs_mouth_plane_um": round(float(np.dot(best["hp"] - (
           best["fp"] + 0.025 * best["a_h"]), best["a_h"])) * 1e6, 1),
       "peg_axis_world": [round(float(v), 4) for v in best["a_p"]],
       "hole_axis_world": [round(float(v), 4) for v in best["a_h"]],
       "robot_body_names": best["body_names"]}
print("DIAG " + json.dumps(out), flush=True)
app.close()
