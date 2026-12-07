#!/usr/bin/env python3
"""M4.1 Stage 2 / T4 - frozen-PPO smoke on derived friction variants.

Same startup/runner path as the historical evaluation (M4.0-R repro_ppo_steps.py):
frozen Factory.pth, rl_games player, num_envs=1, 149 steps, official success
(env._get_curr_successes(success_threshold) with the default check_rot=False).

Only the fixed-asset friction differs between runs; the asset is the frozen original hole.
The reset-noise configuration is NOT zeroed here: this is a real task rollout, and a fixed
cfg.seed makes the reset draw sequence identical across friction levels.

  python smoke_ppo.py --env-id FR0750_E00 --out-dir <results/M4_1/factory_variants> --episodes 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import variant_common as V  # noqa: E402


def unwrap_obs(obs):
    if isinstance(obs, dict):
        for key in ("policy", "obs"):
            if key in obs:
                return obs[key]
        return next(iter(obs.values()))
    return obs


def info_success(infos):
    import torch
    if not isinstance(infos, dict):
        return False
    for key in ("logs_rew_curr_success", "success"):
        if key in infos:
            try:
                return bool(float(torch.as_tensor(infos[key]).reshape(-1)[0].item()) > 0.0)
            except Exception:
                return False
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=149)
    ap.add_argument("--write-reference", action="store_true",
                    help="freeze episode-0 actions as the open-loop sequence replayed by friction_probe.py")
    ap.add_argument("--seed", type=int, default=None,
                    help="override the registry seed (used for the matched-seed paired analysis: "
                         "the same seed gives the same reset states across friction levels)")
    args = ap.parse_args()

    out = os.path.abspath(args.out_dir)
    reg = json.load(open(os.path.join(out, "registry.json"), encoding="utf-8"))
    envs = {e["env_id"]: e for e in reg["environments"]}
    env_row = dict(envs[args.env_id])
    if args.seed is not None:
        env_row["registry_seed"] = envs[args.env_id]["seed"]
        env_row["seed"] = int(args.seed)
    paths = V.design_paths()
    ckpt, cfg_path = paths["ppo_ckpt"], paths["ppo_cfg"]
    ckpt_sha = V.sha256_file(ckpt)

    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": True, "enable_cameras": False})
    app = launcher.app

    import gymnasium as gym
    import numpy as np
    import torch
    import yaml
    import isaaclab_tasks  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner

    T0 = time.time()
    cfg = parse_env_cfg(V.TASK, device="cuda:0", num_envs=1)
    cfg.seed = int(env_row["seed"])
    cfg.task.fixed_asset_cfg.usd_path = env_row["asset_usd"]
    cfg.task.fixed_asset.spawn.usd_path = env_row["asset_usd"]
    cfg.task.fixed_asset_cfg.friction = float(env_row["friction"])
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path=V.PEG_BODY, filter_prim_paths_expr=[V.HOLE_BODY], update_period=0.0,
        history_length=0, debug_vis=False, track_air_time=False, track_contact_points=False,
        force_threshold=1e-9, max_contact_data_count_per_prim=1024)
    env = gym.make(V.TASK, cfg=cfg)
    raw = env.unwrapped
    handle = {"env": env, "raw": raw, "cs": raw.scene["held_contact"]}
    print("BUILT %s friction=%.3f seed=%d" % (args.env_id, env_row["friction"],
                                               env_row["seed"]), flush=True)

    material = V.material_snapshot(handle)

    wenv = RlGamesVecEnvWrapper(env, "cuda:0", 100.0, 1.0)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper",
                                          "env_creator": lambda **kw: wenv})
    runner = Runner()
    runner.load(yaml.safe_load(open(cfg_path, encoding="utf-8")))
    runner.reset()
    player = runner.create_player()
    player.restore(ckpt)
    player.is_deterministic = True
    player.reset()

    outdir = os.path.join(out, "smoke_ppo")
    os.makedirs(outdir, exist_ok=True)

    summaries = []
    for ep in range(args.episodes):
        obs = unwrap_obs(wenv.reset())
        player.reset()
        rows = []
        for k in range(args.max_steps):
            pre = V.measure(handle)
            action = player.get_action(obs, is_deterministic=True)
            act = np.asarray(action.detach().cpu().reshape(-1), np.float32)[:6]
            obs_next, reward, dones, infos = wenv.step(action)
            post = V.measure(handle)
            succ_info = info_success(infos)
            try:
                succ_env_off = bool(raw._get_curr_successes(
                    float(raw.cfg_task.success_threshold))[0])
                succ_env_rot = bool(raw._get_curr_successes(
                    float(raw.cfg_task.success_threshold), check_rot=True)[0])
            except Exception:
                succ_env_off, succ_env_rot = False, False
            row = {"k": k, "episode": ep, "seed": env_row["seed"],
                   "friction": env_row["friction"], "pre": pre,
                   "policy_action_6": act.tolist(),
                   "reward": float(torch.as_tensor(reward).reshape(-1)[0]),
                   "success_info": bool(succ_info),
                   "success_official": bool(succ_env_off),
                   "success_with_check_rot_reference_only": bool(succ_env_rot),
                   "done": bool(torch.as_tensor(dones).reshape(-1)[0])}
            row.update(post)
            rows.append(row)
            obs = unwrap_obs(obs_next)
            if k % 10 == 0 or k == args.max_steps - 1:
                print("STEP " + json.dumps({kk: row[kk] for kk in (
                    "k", "depth_mm", "lateral_mm", "tilt_deg", "contact_force_n",
                    "success_official", "reward")}), flush=True)
            if row["done"]:
                break
        depths = [r["depth_mm"] for r in rows]
        lats = [r["lateral_mm"] for r in rows]
        forces = [r["contact_force_n"] for r in rows]
        imax = int(np.argmax(depths)) if depths else 0
        summary = {
            "env_id": args.env_id, "friction": env_row["friction"], "split": env_row["split"],
            "seed": env_row["seed"], "registry_seed": env_row.get("registry_seed"),
            "matched_seed_run": args.seed is not None,
            "episode": ep,
            "asset_usd": env_row["asset_usd"], "asset_sha256": env_row["asset_sha256"],
            "checkpoint": ckpt, "checkpoint_sha256": ckpt_sha,
            "steps": len(rows),
            "success_official": bool(any(r["success_official"] for r in rows)),
            "success_first_k": next((r["k"] for r in rows if r["success_official"]), None),
            "success_with_check_rot_reference_only": bool(
                any(r["success_with_check_rot_reference_only"] for r in rows)),
            "max_depth_mm": round(max(depths), 4) if depths else None,
            "lateral_at_max_depth_mm": round(lats[imax], 4) if lats else None,
            "min_lateral_mm": round(min(lats), 4) if lats else None,
            "final_depth_mm": depths[-1] if depths else None,
            "final_lateral_mm": lats[-1] if lats else None,
            "max_force_n": round(max(forces), 4) if forces else None,
            "n_contact_steps": int(sum(1 for r in rows if r["in_contact"])),
            "reward_sum": round(sum(r["reward"] for r in rows), 6),
            "wall_seconds": round(time.time() - T0, 2),
        }
        stem = "%s_ep%03d" % (args.env_id, ep)
        V.write_json(os.path.join(outdir, stem + ".json"),
                     {"summary": summary, "rows": rows, "material": material})
        if ep == 0 and args.write_reference:
            seq = [r["policy_action_6"] for r in rows]
            import hashlib
            body = json.dumps([[round(float(x), 6) for x in a] for a in seq],
                              separators=(",", ":"))
            V.write_json(os.path.join(out, "ppo_reference_actions.json"), {
                "schema": "m4_1.factory_variants.ppo_reference_actions.v1",
                "source_env_id": args.env_id,
                "friction": float(env_row["friction"]),
                "seed": int(env_row["seed"]),
                "episode": 0,
                "checkpoint": ckpt,
                "checkpoint_sha256": ckpt_sha,
                "n_steps": len(seq),
                "actions": seq,
                "initial_state": {kk: rows[0]["pre"][kk] for kk in (
                    "depth_mm", "lateral_mm", "joint_pos_7", "held_pos", "fixed_pos",
                    "hole_entrance", "contact_force_n")},
                "action_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                "note": ("Deterministic frozen-PPO action sequence recorded at the nominal friction "
                         "0.75; replayed verbatim (open loop) in every friction variant."),
            })
            print("REFERENCE_ACTIONS %d" % len(seq), flush=True)
        with open(os.path.join(outdir, stem + ".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, default=V.json_default) + "\n")
        summaries.append(summary)
        print("EPISODE " + json.dumps(summary), flush=True)

    V.write_json(os.path.join(outdir, args.env_id + "_index.json"),
                 {"env": env_row, "checkpoint": ckpt, "checkpoint_sha256": ckpt_sha,
                  "material": material, "episodes": summaries})
    try:
        app.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
