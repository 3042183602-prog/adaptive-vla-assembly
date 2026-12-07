#!/usr/bin/env python3
"""Real env.step test for the external ActionBridge (Isaac/PhysX, no JAX).

This is the second, separate test required by A2.  It does not use the pi0.5 server.  It loads
a real frozen-A1 decoded action row from the M3.13 30-step replay, passes it through the
bridge with delta=0, and compares:
  1. bridge final_action vs the direct decoded row (must be bitwise equal);
  2. env.actions after env.step(bridge) vs 0.2*final + 0.8*prev (the env EMA contract);
  3. a same-seed reset + env.step(direct) replay, for the physical state after the call.

Run (remote):
  /home/student4/IsaacLab/env_isaaclab/bin/python test_action_bridge_env.py \
      --out-dir /home/student4/results/M4_0/trackA/a2_bridge
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from action_bridge import ActionBridge  # noqa: E402

HOME = Path(os.path.expanduser("~"))
ROOT = HOME if (HOME / "experiments/pi05_belief_adapt").exists() else HERE.parents[2]
NORM_STATS = (HOME / "experiments/pi05_zerith_workspace/assets/pi05_belief_zerith/"
              "zerith_m3_11_0/norm_stats.json")
REAL_STEPS = (ROOT / "results/m3_13_vla_closed_loop/pi05_inference/closed_loop/"
              "pi05_closed_loop_main_steps.jsonl")
PEG_BODY = "/World/envs/env_.*/HeldAsset/forge_round_peg_8mm"
HOLE_BODY = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--seed", type=int, default=20270601)
ap.add_argument("--device", default="cuda:0")
args, _ = ap.parse_known_args()
OUT = Path(args.out_dir); OUT.mkdir(parents=True, exist_ok=True)


def main():
    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": True, "enable_cameras": False})
    app = launcher.app
    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg("IsaacContrib-Factory-PegInsert-Direct", device=args.device, num_envs=1)
    cfg.seed = args.seed
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path=PEG_BODY, filter_prim_paths_expr=[HOLE_BODY], update_period=0.0,
        history_length=0, debug_vis=False, track_air_time=False, track_contact_points=False,
        force_threshold=1e-9)
    env = gym.make("IsaacContrib-Factory-PegInsert-Direct", cfg=cfg)
    raw = env.unwrapped

    bridge = ActionBridge(NORM_STATS)
    rows = [json.loads(x) for x in REAL_STEPS.read_text(encoding="utf-8").splitlines() if x.strip()]
    raw32 = np.asarray(rows[0]["model_action_first_32"], dtype=np.float32)[None, None, :]
    direct_a6 = np.asarray(rows[0]["env_action_units_6"], dtype=np.float32)
    step = bridge.step_from_model(raw32, delta=None, row=0)
    final = np.asarray(step.final_action, dtype=np.float32).reshape(1, 6)
    identity = bool(np.array_equal(final[0], direct_a6))
    decode_diff = float(np.max(np.abs(final[0] - direct_a6)))

    def pose():
        tp = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
        tq = raw.fingertip_midpoint_quat[0].detach().cpu().numpy().astype(float)
        fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
        return tp.tolist(), tq.tolist(), fp.tolist()

    def run_once(action):
        env.reset(seed=args.seed)
        prev = raw.actions[0].detach().cpu().numpy().astype(np.float32).copy()
        p0 = pose()
        with torch.no_grad():
            env.step(torch.as_tensor(action, dtype=torch.float32, device=args.device).reshape(1, 6))
        ema = raw.actions[0].detach().cpu().numpy().astype(np.float32).copy()
        return {"prev_action": prev.tolist(), "ema_after": ema.tolist(),
                "pose_before": p0, "pose_after": pose(),
                "env_step_ok": True}

    t0 = time.time()
    bridge_run = run_once(final)
    direct_run = run_once(direct_a6[None, :])
    dt = time.time() - t0

    prev = np.asarray(bridge_run["prev_action"], np.float32)
    expected_ema = (np.float32(0.2) * final[0].astype(np.float32)
                    + np.float32(0.8) * prev.astype(np.float32)).astype(np.float32)
    ema_diff = float(np.max(np.abs(np.asarray(bridge_run["ema_after"], np.float32) - expected_ema)))
    def flat_pose(p):
        return np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in p])
    state_diff = float(np.max(np.abs(flat_pose(bridge_run["pose_after"])
                                      - flat_pose(direct_run["pose_after"]))))
    actions_diff = float(np.max(np.abs(np.asarray(bridge_run["ema_after"], np.float64)
                                       - np.asarray(direct_run["ema_after"], np.float64))))
    report = {
        "stage": "M4.0 A2 real env.step bridge equivalence",
        "device": args.device,
        "norm_stats": str(NORM_STATS),
        "action_source": str(REAL_STEPS) + " row 0",
        "bridge_provenance": bridge.provenance(),
        "base_action": step.base_action,
        "delta": step.delta,
        "final_action": step.final_action,
        "direct_decoded_action": direct_a6.tolist(),
        "bridge_equals_direct_bitwise": identity,
        "bridge_vs_direct_max_abs": decode_diff,
        "prev_action": bridge_run["prev_action"],
        "ema_expected": expected_ema.tolist(),
        "ema_observed": bridge_run["ema_after"],
        "ema_contract_max_abs": ema_diff,
        "bridge_run_pose_after": bridge_run["pose_after"],
        "direct_run_pose_after": direct_run["pose_after"],
        "same_seed_state_max_abs": state_diff,
        "same_seed_ema_max_abs": actions_diff,
        "elapsed_seconds": round(dt, 3),
        "tests": {
            "A_bridge_equals_direct": identity and decode_diff == 0.0,
            "B_env_ema_contract": ema_diff == 0.0,
            "C_same_seed_replay_state": state_diff == 0.0,
        },
    }
    report["all_pass"] = bool(all(report["tests"].values()))
    (OUT / "bridge_env_test.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("BRIDGE_ENV_TEST " + json.dumps(report["tests"]), flush=True)
    print("ALL_PASS " + str(report["all_pass"]), flush=True)
    try:
        app.close()
    except Exception:
        pass
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
