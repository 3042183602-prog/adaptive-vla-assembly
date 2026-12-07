#!/usr/bin/env python3
"""M4.1 Stage 2 / T2 - friction verification worker (one env per process; one Isaac app per process).

Two independent verifications on the SAME derived environment:

  A. RUNTIME MATERIAL READBACK
     read the live PhysX material of fixed / held / robot assets right after construction, after
     the rollout reset, and after sim steps; then sweep set_friction() live and read back every
     level; finally restore the configured value and re-read. Confirms the configured friction is
     the friction the solver holds, and that reset does not overwrite it.

  B. PHYSICAL RESPONSE under an IDENTICAL action sequence
     The frozen PPO (Factory.pth) is the diagnostic controller. Its deterministic action sequence
     is recorded once at the nominal friction 0.75 (smoke_ppo.py --write-reference) and REPLAYED
     verbatim in every friction variant. The probe deliberately uses the REFERENCE seed and the
     same rl_games runner construction, so the first reset state is the same one the reference
     sequence was recorded from: every variant differs only in the fixed-asset friction.
       P1_nominal_replay     : real reset state -> insertion contact force / depth / success.
                               At friction 0.75 this must reproduce the reference trajectory.
       P0_no_contact_control : hole mouth 20 mm below the peg, 6 gentle axial commands -> no
                               contact. Trajectories must be friction-independent (control).
       P2_flat_drag          : scripted press + lateral drag on the plate top face -> |Ft|/|Fn|.

Run (one process per env):
  python friction_probe.py --env-id FR0150_E00 --out-dir <results/M4_1/factory_variants>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import variant_common as V  # noqa: E402


def load_reference_actions(out_dir):
    path = os.path.join(out_dir, "ppo_reference_actions.json")
    if not os.path.isfile(path):
        raise SystemExit("missing %s - run smoke_ppo.py on the 0.75 reference env first" % path)
    with open(path, encoding="utf-8") as f:
        ref = json.load(f)
    return path, ref


def action_sha(seq):
    body = json.dumps([[round(float(x), 6) for x in a] for a in seq], separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def build_ppo_player_rng(env):
    """Replicate smoke_ppo.py's construction order so the first env.reset() sees the same RNG state."""
    import yaml
    from isaaclab_rl.rl_games import RlGamesVecEnvWrapper
    from rl_games.common import env_configurations, vecenv
    from rl_games.torch_runner import Runner

    paths = V.design_paths()
    wenv = RlGamesVecEnvWrapper(env, "cuda:0", 100.0, 1.0)
    vecenv.register("IsaacRlgWrapper", lambda config_name, num_actors, **kw: wenv)
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper",
                                          "env_creator": lambda **kw: wenv})
    runner = Runner()
    runner.load(yaml.safe_load(open(paths["ppo_cfg"], encoding="utf-8")))
    runner.reset()
    player = runner.create_player()
    player.restore(paths["ppo_ckpt"])
    player.is_deterministic = True
    player.reset()
    return wenv, player


def summarize_rows(rows, control_dt):
    depths = [r["post"]["depth_mm"] for r in rows]
    lats = [r["post"]["lateral_mm"] for r in rows]
    forces = [r["post"]["contact_force_n"] for r in rows]
    contact = [r for r in rows if r["post"]["in_contact"]]
    deep = [r for r in rows if r["post"]["depth_mm"] > 5.0]
    return {
        "n_steps": len(rows),
        "initial_depth_mm": rows[0]["pre"]["depth_mm"] if rows else None,
        "initial_lateral_mm": rows[0]["pre"]["lateral_mm"] if rows else None,
        "initial_joint_pos_7": rows[0]["pre"]["joint_pos_7"] if rows else None,
        "initial_held_pos": rows[0]["pre"]["held_pos"] if rows else None,
        "final_depth_mm": round(depths[-1], 5) if depths else None,
        "final_lateral_mm": round(lats[-1], 5) if lats else None,
        "max_depth_mm": round(max(depths), 5) if depths else None,
        "min_lateral_mm": round(min(lats), 5) if lats else None,
        "max_force_n": round(max(forces), 5) if forces else None,
        "mean_force_n": round(float(np.mean(forces)), 5) if forces else None,
        "force_integral_ns": round(float(np.sum(forces) * control_dt), 6),
        "n_contact_steps": len(contact),
        "first_contact_k": next((r["k"] for r in rows if r["post"]["in_contact"]), None),
        "mean_force_ratio_during_contact": (round(float(np.mean(
            [r["post"]["force_ratio_radial_over_axial"] for r in contact])), 5)
            if contact else None),
        "max_force_ratio_during_contact": (round(max(
            [r["post"]["force_ratio_radial_over_axial"] for r in contact]), 5)
            if contact else None),
        "mean_force_n_depth_gt_5mm": (round(float(np.mean(
            [r["post"]["contact_force_n"] for r in deep])), 5) if deep else None),
        "mean_force_ratio_depth_gt_5mm": (round(float(np.mean(
            [r["post"]["force_ratio_radial_over_axial"] for r in deep])), 5) if deep else None),
        "n_steps_depth_gt_5mm": len(deep),
        "success_official_any": bool(any(r["post"]["success_official"] for r in rows)),
        "success_first_k": next((r["k"] for r in rows if r["post"]["success_official"]), None),
    }


def replay(handle, actions):
    rows = []
    for k, act in enumerate(actions):
        pre = V.measure(handle)
        V.step(handle, act)
        post = V.measure(handle)
        rows.append({"k": k, "action": list(act), "pre": pre, "post": post})
    return rows


def scripted(handle, spec, actions):
    V.reset_matched(handle, spec)
    rows = []
    for k, act in enumerate(actions):
        pre = V.measure(handle)
        V.step(handle, act)
        post = V.measure(handle)
        rows.append({"k": k, "action": list(act), "pre": pre, "post": post})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = os.path.abspath(args.out_dir)
    reg = json.load(open(os.path.join(out, "registry.json"), encoding="utf-8"))
    envs = {e["env_id"]: e for e in reg["environments"]}
    if args.env_id not in envs:
        raise SystemExit("unknown env_id " + args.env_id)
    env = envs[args.env_id]
    levels = reg["variant_axis"]["levels"]

    ref_path, ref = load_reference_actions(out)
    ref_actions = [[float(x) for x in a] for a in ref["actions"]]
    ref_meta = {k: ref.get(k) for k in ("source_env_id", "friction", "seed", "episode",
                                        "checkpoint_sha256", "action_sha256", "n_steps")}
    probe_seed = int(ref["seed"])
    initial_state_ref = ref.get("initial_state")

    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": True, "enable_cameras": False})
    app = launcher.app

    T0 = time.time()
    handle = V.build_env(env["friction"], env["asset_usd"], seed=probe_seed, zero_noise=False)
    raw = handle["raw"]
    control_dt = float(raw.sim.cfg.dt) * int(raw.cfg.decimation)
    print("BUILT %s friction=%.3f probe_seed=%d control_dt=%.4f" % (
        args.env_id, env["friction"], probe_seed, control_dt), flush=True)

    mat_after_build = V.material_snapshot(handle)

    # ---- replicate the reference run's RNG consumption so the first reset state matches ----
    wenv, _player = build_ppo_player_rng(handle["env"])

    # ---------------------------------------------------------------- B1. P1 nominal replay
    print("PROBE P1_nominal_replay", flush=True)
    wenv.reset()
    rows1 = replay(handle, ref_actions)
    s1 = summarize_rows(rows1, control_dt)
    s1.update({"probe": "P1_nominal_replay", "kind": "ppo_sequence_replay",
               "purpose": "real reset state: insertion contact force / depth under identical actions",
               "env_id": args.env_id, "friction": float(env["friction"])})
    print("  max_depth=%.3f lat=%.3f F=%.3f ratio=%s success=%s" % (
        s1["max_depth_mm"], s1["final_lateral_mm"], s1["max_force_n"],
        s1["mean_force_ratio_depth_gt_5mm"], s1["success_official_any"]), flush=True)

    # ---------------------------------------------------------------- A. runtime material
    mat_after_reset = V.material_snapshot(handle)
    for _ in range(3):
        V.step(handle, [0.0] * 6)
    mat_after_steps = V.material_snapshot(handle)

    live_sweep = []
    for mu in levels:
        V.live_set_friction(handle, mu)
        live_sweep.append({"set_value": float(mu), "material": V.read_material(raw._fixed_asset)})
    V.live_set_friction(handle, env["friction"])
    mat_restored = V.material_snapshot(handle)

    def asset_values(snap, name):
        return [[u["static_friction"], u["dynamic_friction"]] for u in snap[name]["unique"]]

    cfg_mu = float(env["friction"])
    tol = 1e-6

    def matches(snap):
        vals = asset_values(snap, "fixed_asset")
        return bool(vals) and all(abs(v[0] - cfg_mu) <= tol and abs(v[1] - cfg_mu) <= tol
                                  for v in vals)

    held_mu = float(raw.cfg_task.held_asset_cfg.friction)
    robot_mu = float(raw.cfg_task.robot_cfg.friction)
    material_check = {
        "configured_friction": cfg_mu,
        "tolerance": tol,
        "observed_before_reset": asset_values(mat_after_build, "fixed_asset"),
        "observed_after_reset": asset_values(mat_after_reset, "fixed_asset"),
        "observed_after_steps": asset_values(mat_after_steps, "fixed_asset"),
        "observed_after_restore": asset_values(mat_restored, "fixed_asset"),
        "fixed_asset_shape_entries": mat_after_build["fixed_asset"]["n_shape_entries"],
        "held_asset_values": asset_values(mat_after_build, "held_asset"),
        "held_asset_expected": held_mu,
        "robot_values": asset_values(mat_after_build, "robot"),
        "robot_expected": robot_mu,
        "match_before_reset": matches(mat_after_build),
        "match_after_reset": matches(mat_after_reset),
        "match_after_steps": matches(mat_after_steps),
        "match_after_restore": matches(mat_restored),
        "live_sweep": live_sweep,
        "live_sweep_matches": all(
            bool(row["material"]["unique"])
            and all(abs(u["static_friction"] - row["set_value"]) <= tol
                    and abs(u["dynamic_friction"] - row["set_value"]) <= tol
                    for u in row["material"]["unique"])
            for row in live_sweep),
        "snapshot_before_reset": mat_after_build,
        "snapshot_after_reset": mat_after_reset,
        "snapshot_after_steps": mat_after_steps,
        "snapshot_after_restore": mat_restored,
    }
    material_check["PASS"] = bool(
        material_check["match_before_reset"] and material_check["match_after_reset"]
        and material_check["match_after_steps"] and material_check["match_after_restore"]
        and material_check["live_sweep_matches"]
        and all(abs(v[0] - held_mu) <= tol for v in material_check["held_asset_values"]))
    print("MATERIAL PASS=%s observed=%s" % (material_check["PASS"],
                                             material_check["observed_after_steps"]), flush=True)

    # ---------------------------------------------------------------- B0. no-contact control
    print("PROBE P0_no_contact_control", flush=True)
    control_actions = [[0.0, 0.0, -0.1, 0.0, 0.0, 0.0]] * 6
    rows0 = scripted(handle, {"lateral_um": 0.0, "azimuth_rad": 0.0, "tilt_deg": 0.0,
                              "gap_um": 20000.0}, control_actions)
    s0 = summarize_rows(rows0, control_dt)
    s0.update({"probe": "P0_no_contact_control", "kind": "scripted_diagnostic_controller",
               "purpose": ("negative control: hole mouth 20 mm below the peg, 6 gentle axial "
                           "commands -> no contact; trajectories must be friction-independent"),
               "spec": {"gap_um": 20000.0, "lateral_um": 0.0},
               "actions": control_actions,
               "env_id": args.env_id, "friction": float(env["friction"])})
    print("  max_depth=%.3f lat=%.3f F=%.3f ncontact=%d" % (
        s0["max_depth_mm"], s0["final_lateral_mm"], s0["max_force_n"],
        s0["n_contact_steps"]), flush=True)

    # ---------------------------------------------------------------- B2. scripted flat drag
    print("PROBE P2_flat_drag", flush=True)
    drag_actions = ([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]] * 3
                    + [[1.0, 0.0, -0.3, 0.0, 0.0, 0.0]] * 6)
    rows2 = scripted(handle, {"lateral_um": 12000.0, "azimuth_rad": 0.0, "tilt_deg": 0.0,
                              "gap_um": 50.0}, drag_actions)
    s2 = summarize_rows(rows2, control_dt)
    s2.update({"probe": "P2_flat_drag", "kind": "scripted_diagnostic_controller",
               "purpose": "press on the plate top face then drag +x: tangential/normal force ratio",
               "spec": {"lateral_um": 12000.0, "gap_um": 50.0},
               "actions": drag_actions, "env_id": args.env_id,
               "friction": float(env["friction"])})
    print("  F=%.3f ratio=%s" % (s2["max_force_n"],
                                  s2["mean_force_ratio_during_contact"]), flush=True)

    asset_sha_after = V.sha256_file(env["asset_usd"])
    result = {
        "schema": "m4_1.factory_variants.friction_probe.v1",
        "env_id": args.env_id,
        "friction": cfg_mu,
        "split": env["split"],
        "registry_seed": env["seed"],
        "probe_seed": probe_seed,
        "seed_note": ("the probe uses the reference seed for every friction level so that the only "
                      "difference between variants is the fixed-asset friction"),
        "asset_usd": env["asset_usd"],
        "asset_sha256_declared": env["asset_sha256"],
        "asset_sha256_after_run": asset_sha_after,
        "asset_unchanged": asset_sha_after == env["asset_sha256"],
        "build_seconds": handle["build_seconds"],
        "reset_randomization": "factory default noise, fixed probe_seed",
        "control_dt_s": control_dt,
        "reference_sequence": {"path": ref_path, "meta": ref_meta,
                               "action_sha256": action_sha(ref_actions),
                               "initial_state": initial_state_ref},
        "material_check": material_check,
        "probes": [
            {"summary": s1, "rows": rows1},
            {"summary": s0, "rows": rows0},
            {"summary": s2, "rows": rows2},
        ],
        "wall_seconds": round(time.time() - T0, 2),
        "generated_unix": time.time(),
    }
    V.write_json(os.path.join(out, "friction_verification", args.env_id + ".json"), result)
    print("RESULT " + json.dumps({"env_id": args.env_id,
                                  "material_PASS": material_check["PASS"],
                                  "P1_max_depth": s1["max_depth_mm"],
                                  "P1_max_force": s1["max_force_n"],
                                  "P0_max_depth": s0["max_depth_mm"],
                                  "P0_ncontact": s0["n_contact_steps"]}), flush=True)
    try:
        app.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
