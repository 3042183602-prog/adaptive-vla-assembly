"""Insertion reachability on the CHAMFERED assets (frozen policy, zero perturbation)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = json.load(open("/home/student4/experiments/pi05_belief_adapt/stage0/stage0_design.json",
                        encoding="utf-8"))
BUILT = json.load(open(os.path.join(HERE, "assets_chamfer", "built.json")))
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

for lvl in ("20", "70", "700"):
    usd = BUILT[lvl]
    cfg = parse_env_cfg(DESIGN["task"], device="cuda:0", num_envs=1)
    cfg.task.fixed_asset_cfg.usd_path = usd
    cfg.task.fixed_asset.spawn.usd_path = usd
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
    cs = raw.scene["held_contact"]
    for trial in range(2):
        env.reset()
        o = raw._get_observations()
        # unwrap any nesting: rl_games get_action needs a TENSOR, and a dict here fails deep inside
        # the model with "unsupported operand type(s) for -: 'dict' and 'Tensor'"
        depth = 0
        while isinstance(o, dict) and depth < 4:
            key = "policy" if "policy" in o else ("obs" if "obs" in o else next(iter(o)))
            o = o[key]
            depth += 1
        print("OBS type=%s shape=%s keys_depth=%d" % (type(o).__name__,
                                                      tuple(o.shape) if hasattr(o, "shape") else None,
                                                      depth), flush=True)
        try:
            player.reset()
        except Exception:
            pass
        dep, F = [], 0.0
        for t in range(149):
            fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
            fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
            hp = raw.held_pos[0].detach().cpu().numpy().astype(float)
            x, y, z, w = fq
            a_h = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
            a_h /= np.linalg.norm(a_h)
            dep.append(-float(np.dot(hp - (fp + 0.025 * a_h), a_h)) * 1000.0)
            fm = cs.data.force_matrix_w
            if fm is not None:
                F = max(F, float(np.linalg.norm(fm.detach().cpu().numpy().reshape(-1, 3),
                                                axis=1).max()))
            pol = player.get_action(o, is_deterministic=True)
            pol = torch.as_tensor(pol, dtype=torch.float32, device="cuda:0").reshape(1, 6)
            obs, rew, term, trunc, info = env.step(pol)
            o = obs
            d2 = 0
            while isinstance(o, dict) and d2 < 4:
                key = "policy" if "policy" in o else ("obs" if "obs" in o else next(iter(o)))
                o = o[key]
                d2 += 1
            if bool(torch.as_tensor(term).reshape(-1)[0].item()):
                break
        print("CHAMFER %s trial %d max_depth=%.2fmm maxF=%.2fN inserted=%s"
              % (lvl, trial, round(max(dep), 2), round(F, 2), bool(max(dep) > 20.0)), flush=True)
    env.close()
app.close()
