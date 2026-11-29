#!/usr/bin/env python3
"""M3.3.2 Task A: compare BC actions against the FROZEN PPO expert ON THE SAME STATE.

The closed-loop BC episodes store 30-D proprio and 24-D privileged (the last 3 dims are
fingertip_pos_rel_fixed). The official 19-D policy observation is exactly

    [rel_pos(3), fingertip_quat(4), ee_linvel(3), ee_angvel(3), prev_actions(6)]

so we can rebuild the expert's input from the recorded arrays and ask the frozen PPO
player what it *would* have done in the state BC actually visited. That is the only
legitimate way to attribute the difference to the policy (two diverged trajectories
cannot be compared step by step).

Usage:
  python scripts/m3_3_2_action_probe.py --out data/m3_3_2
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

ap = argparse.ArgumentParser()
ap.add_argument("--episodes-root", default=str(ROOT / "data" / "m3_3_1" / "raw"))
ap.add_argument("--ppo-ckpt", default=str(Path("~/IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth").expanduser()))
ap.add_argument("--agent-cfg", default=str(Path("~/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml").expanduser()))
ap.add_argument("--out", default=str(ROOT / "data" / "m3_3_2"))
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()

import yaml  # noqa: E402
from rl_games.common import env_configurations, vecenv  # noqa: E402
from rl_games.torch_runner import Runner  # noqa: E402

OUT = Path(a.out)
(OUT / "results").mkdir(parents=True, exist_ok=True)
(OUT / "plots").mkdir(parents=True, exist_ok=True)


def log(*xs):
    print(*xs, flush=True)


# ---- frozen PPO expert ------------------------------------------------------
import gymnasium as _gym

class _Dummy:
    """Minimal stand-in env: the rl_games player only needs shapes + a reset()."""
    num_envs = 1
    device = torch.device(a.device)
    observation_space = _gym.spaces.Box(low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32)
    action_space = _gym.spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
    max_episode_length = 150

    def reset(self):
        return None


cfg = yaml.safe_load(open(a.agent_cfg, encoding="utf-8"))
vecenv.register("IsaacRlgWrapper", lambda *args, **kw: _Dummy())
env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kw: _Dummy()})
runner = Runner()
runner.load(cfg)
runner.reset()
player = runner.create_player()
player.restore(a.ppo_ckpt)
player.is_deterministic = True
player.reset()
log("PPO_PLAYER_READY", a.ppo_ckpt)


def expert_action(obs19: np.ndarray) -> np.ndarray:
    obs = torch.as_tensor(obs19, dtype=torch.float32, device=a.device).reshape(1, 19)
    with torch.no_grad():
        act = player.get_action(obs, is_deterministic=True)
    if not torch.is_tensor(act):
        act = torch.as_tensor(act)
    return act.reshape(-1)[:6].detach().cpu().numpy().astype(np.float32)


def build_obs19(proprio: np.ndarray, rel_pos: np.ndarray) -> np.ndarray:
    T = proprio.shape[0]
    obs = np.zeros((T, 19), dtype=np.float32)
    obs[:, 0:3] = rel_pos
    obs[:, 3:7] = proprio[:, 14:18]
    obs[:, 7:10] = proprio[:, 18:21]
    obs[:, 10:13] = proprio[:, 21:24]
    obs[:, 13:19] = proprio[:, 24:30]
    return obs


BLOCKS = {"xy": slice(0, 2), "z": slice(2, 3), "rot": slice(3, 6)}

episodes = sorted(glob.glob(os.path.join(a.episodes_root, "bc", "*", "seed_*")))
log("EPISODES", len(episodes))
rows = []
for ep_dir in episodes:
    meta = json.load(open(os.path.join(ep_dir, "meta.json")))
    z = np.load(os.path.join(ep_dir, "arrays.npz"))
    proprio = np.asarray(z["proprio"], dtype=np.float32)
    priv = np.asarray(z["privileged"], dtype=np.float32)
    bc_action = np.asarray(z["action"], dtype=np.float32)
    rel = priv[:, 21:24]
    obs19 = build_obs19(proprio, rel)
    expert = np.stack([expert_action(o) for o in obs19], 0)
    T = min(len(expert), len(bc_action))
    expert, bc_action, rel = expert[:T], bc_action[:T], rel[:T]
    xy_err = np.linalg.norm(rel[:, 0:2], axis=1)
    near = xy_err < 0.005                     # precision phase: within 5 mm of the hole
    for tag, mask in (("all", np.ones(T, bool)), ("precision_lt5mm", near)):
        if mask.sum() == 0:
            continue
        e = expert[mask]
        b = bc_action[mask]
        cos = float(np.mean((e * b).sum(1) / (np.linalg.norm(e, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))
        row = {
            "episode": os.path.basename(os.path.dirname(ep_dir)) + "/" + os.path.basename(ep_dir),
            "seed": meta["seed"], "success": bool(meta["success"]), "phase": tag,
            "steps": int(mask.sum()),
            "cos_all": cos,
            "mag_ratio": float(np.linalg.norm(b, axis=1).mean() / (np.linalg.norm(e, axis=1).mean() + 1e-9)),
            "min_xy_mm": float(xy_err.min() * 1000.0),
        }
        for name, sl in BLOCKS.items():
            row["cos_" + name] = float(np.mean(
                (e[:, sl] * b[:, sl]).sum(1) /
                (np.linalg.norm(e[:, sl], axis=1) * np.linalg.norm(b[:, sl], axis=1) + 1e-9)))
            row["magratio_" + name] = float(np.linalg.norm(b[:, sl], axis=1).mean() /
                                            (np.linalg.norm(e[:, sl], axis=1).mean() + 1e-9))
            row["mae_" + name] = float(np.abs(b[:, sl] - e[:, sl]).mean())
        rows.append(row)
    log("PROBE seed=%d success=%s T=%d minXY=%.2fmm cos_all=%.3f |a|ratio=%.3f"
        % (meta["seed"], meta["success"], T, xy_err.min() * 1000.0,
           rows[-2]["cos_all"], rows[-2]["mag_ratio"]))

# aggregate by success / failure in the precision phase
summary = {}
for phase in ("precision_lt5mm", "all"):
    for label, keep in (("success", True), ("failure", False)):
        sub = [r for r in rows if r["phase"] == phase and r["success"] == keep]
        if not sub:
            continue
        summary["%s/%s" % (phase, label)] = {
            "episodes": len(sub),
            "cos_all": float(np.mean([s["cos_all"] for s in sub])),
            "cos_xy": float(np.mean([s["cos_xy"] for s in sub])),
            "cos_z": float(np.mean([s["cos_z"] for s in sub])),
            "cos_rot": float(np.mean([s["cos_rot"] for s in sub])),
            "magratio_all": float(np.mean([s["mag_ratio"] for s in sub])),
            "magratio_xy": float(np.mean([s["magratio_xy"] for s in sub])),
            "magratio_z": float(np.mean([s["magratio_z"] for s in sub])),
            "magratio_rot": float(np.mean([s["magratio_rot"] for s in sub])),
            "mae_xy": float(np.mean([s["mae_xy"] for s in sub])),
            "mae_z": float(np.mean([s["mae_z"] for s in sub])),
            "mae_rot": float(np.mean([s["mae_rot"] for s in sub])),
            "min_xy_mm": float(np.mean([s["min_xy_mm"] for s in sub])),
        }
        log("SUMMARY %-22s n=%d cos: all=%.3f xy=%.3f z=%.3f rot=%.3f | ratio: xy=%.3f z=%.3f rot=%.3f | mae xy=%.3f z=%.3f"
            % ("%s/%s" % (phase, label), len(sub), summary["%s/%s" % (phase, label)]["cos_all"],
               summary["%s/%s" % (phase, label)]["cos_xy"], summary["%s/%s" % (phase, label)]["cos_z"],
               summary["%s/%s" % (phase, label)]["cos_rot"], summary["%s/%s" % (phase, label)]["magratio_xy"],
               summary["%s/%s" % (phase, label)]["magratio_z"], summary["%s/%s" % (phase, label)]["magratio_rot"],
               summary["%s/%s" % (phase, label)]["mae_xy"], summary["%s/%s" % (phase, label)]["mae_z"]))

(OUT / "results" / "action_probe.json").write_text(json.dumps({"rows": rows, "summary": summary}, indent=1), encoding="utf-8")
log("ACTION_PROBE_DONE")
