#!/usr/bin/env python3
"""M4.1 G12 - friction identifiability probe (one Isaac process per friction level).

Same initial state + same fixed action sequence (the frozen PPO's recorded 149-step sequence),
different friction.  Per control step it records:

  1. PhysX runtime material (static / dynamic) and the USD material binding & combine mode;
  2. the raw contact force (world frame) plus its axial / radial projections;
  3. sliding displacement of the peg tip relative to the bore wall (axial slide + lateral slip);
  4. the contact-related part of the exact 77-D Stage-0 online feature vector
     (experiments/pi05_belief_adapt/m3_14/online_belief_features.py);
  5. the frozen Stage-0 ensemble belief outputs (mu_um clearance mean, sigma_um, contact_level).

The 77-D feature constructor and the ensemble are the *frozen* Stage-0 ones; nothing is
retrained or refitted here.  The Factory insertion protocol is not the Stage-0 radial-probing
protocol, so the belief is expected to be out of distribution; that is measured, not assumed
(within_train_range / n_out_of_range_dims / max_abs_z are recorded per step).

  python g12_probe.py --env-id FR0150_E00 --out-dir <results/M4_1/factory_variants>
"""
from __future__ import annotations

import argparse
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

BELIEF_MODULE_DIR = os.path.join(os.path.expanduser("~"), "experiments", "pi05_belief_adapt",
                                  "m3_14")
BELIEF_PKL = os.path.join(os.path.expanduser("~"), "results", "stage0", "belief",
                          "ensemble_C_plus_history_and_last_H.pkl")
BELIEF_DATASET = os.path.join(os.path.expanduser("~"), "results", "stage0", "belief",
                              "dataset.npz")
PROTOCOL_TIP_S_MM = 11.0   # Stage-0 protocol axial station (constant in the training data)


def load_reference_actions(out_dir):
    path = os.path.join(out_dir, "ppo_reference_actions.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_ppo_player_rng(env):
    """Replicate smoke_ppo.py's construction order so the first env.reset() matches."""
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
    return wenv


def read_material_bindings():
    """USD material binding + PhysX combine mode for the fixed / held assets (live stage)."""
    import omni.usd
    from pxr import UsdShade

    stage = omni.usd.get_context().get_stage()
    out = {"fixed_asset": [], "held_asset": [], "all_materials": []}
    seen = set()
    for prim in stage.Traverse():
        p = prim.GetPath().pathString
        key = None
        if p.startswith("/World/envs/env_0/FixedAsset"):
            key = "fixed_asset"
        elif p.startswith("/World/envs/env_0/HeldAsset"):
            key = "held_asset"
        if key is None:
            continue
        try:
            mat, _rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        except Exception:
            mat = None
        if not mat:
            continue
        mp = mat.GetPath().pathString
        if mp in seen:
            continue
        seen.add(mp)
        attrs = {}
        for a in mat.GetPrim().GetAttributes():
            try:
                attrs[a.GetName()] = str(a.Get())
            except Exception:
                pass
        rec = {"bound_prim": p, "material_prim": mp, "attributes": attrs}
        out[key].append(rec)
    for prim in stage.Traverse():
        if prim.GetTypeName() in ("Material", "PhysicsMaterial"):
            attrs = {}
            for a in prim.GetPrim().GetAttributes():
                try:
                    attrs[a.GetName()] = str(a.Get())
                except Exception:
                    pass
            out["all_materials"].append({"path": prim.GetPath().pathString,
                                         "type": prim.GetTypeName(), "attributes": attrs})
    return out


def combine_mode_of(bindings):
    modes = {}
    for rec in bindings:
        for k, v in rec["attributes"].items():
            if "combine" in k.lower():
                modes[k] = v
    fixed = [rec for rec in bindings if "FixedAsset" in rec["bound_prim"]]
    if not modes:
        return {"authored": False,
                "value": "unauthored -> PhysX SDK default (eFrictionCombineMode eAVERAGE)",
                "raw": {}}
    return {"authored": True, "value": modes, "raw": modes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = os.path.abspath(args.out_dir)
    reg = json.load(open(os.path.join(out, "registry.json"), encoding="utf-8"))
    env = {e["env_id"]: e for e in reg["environments"]}[args.env_id]
    ref = load_reference_actions(out)
    actions = [[float(x) for x in a] for a in ref["actions"]]

    sys.path.insert(0, BELIEF_MODULE_DIR)
    import online_belief_features as OBF  # noqa: E402

    belief = OBF.BeliefPredictor(BELIEF_PKL, BELIEF_DATASET)

    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": True, "enable_cameras": False})
    app = launcher.app

    T0 = time.time()
    handle = V.build_env(env["friction"], env["asset_usd"], seed=int(ref["seed"]),
                         zero_noise=False)
    raw = handle["raw"]
    mat_before = V.material_snapshot(handle)
    bindings = read_material_bindings()
    wenv = build_ppo_player_rng(handle["env"])

    wenv.reset()
    mat_after_reset = V.material_snapshot(handle)
    history = OBF.Stage0OnlineHistory(env_id=args.env_id)

    n = len(actions)
    depth = np.zeros(n)
    lat = np.zeros(n)
    lat_vec = np.zeros((n, 3))
    force = np.zeros((n, 3))
    f_ax = np.zeros(n)
    f_rad = np.zeros(n)
    f_norm = np.zeros(n)
    contact = np.zeros(n, dtype=bool)
    nrows = np.zeros(n, dtype=int)
    ema = np.zeros((n, 6))
    joint = np.zeros((n, 7))
    x77 = np.zeros((n, 77))
    mu_um = np.zeros(n)
    sigma_um = np.zeros(n)
    contact_level = np.zeros(n)
    within = np.zeros(n, dtype=bool)
    n_oor = np.zeros(n, dtype=int)
    max_z = np.zeros(n)
    d_depth = np.zeros(n)
    d_lat = np.zeros(n)
    slide_contact = np.zeros(n)
    step_rows = []

    for k, act in enumerate(actions):
        pre = V.measure(handle)
        V.step(handle, act)
        post = V.measure(handle)
        cs = handle["cs"]
        fm = cs.data.force_matrix_w
        rows = 0
        if fm is not None:
            arr = fm.detach().cpu().numpy().reshape(-1, 3)
            rows = int(np.sum(np.linalg.norm(arr, axis=1) > 1e-6))
        fv = np.asarray(post["contact_force"], float)
        f_now = float(np.linalg.norm(fv))
        depth[k] = post["depth_mm"]
        lat[k] = post["lateral_mm"]
        lat_vec[k] = post["lat_vec_mm"]
        force[k] = fv
        f_ax[k] = post["contact_force_axial_n"]
        f_rad[k] = post["contact_force_radial_n"]
        f_norm[k] = f_now
        contact[k] = f_now > 0.04
        nrows[k] = rows
        ema[k] = post["ema_action_6"]
        joint[k] = post["joint_pos_7"]
        if k > 0:
            d_depth[k] = depth[k] - depth[k - 1]
            d_lat[k] = float(np.linalg.norm(lat_vec[k] - lat_vec[k - 1]))
        slide_contact[k] = (abs(d_depth[k]) + d_lat[k]) if contact[k] else 0.0

        # ---- 77-D Stage-0 online features (frozen protocol mapping, documented in the report)
        act_um = float(lat[k] * 1000.0)
        cmd_xy_m = np.zeros(3)
        cmd_xy_m[:2] = 0.02 * np.asarray(ema[k][:2], float)   # same scale as the action contract
        tgt_um = float(np.linalg.norm((lat_vec[k] / 1000.0 + cmd_xy_m)[:2]) * 1000.0)
        step = {
            "target_offset_um": tgt_um,
            "steady_joint_pos_um": tgt_um,          # no slider joint exists in Factory
            "steady_actual_offset_um": act_um,
            "steady_force_n": f_now,
            "steady_radial_force_n": post["contact_force_radial_n"],
            "steady_axial_force_n": post["contact_force_axial_n"],
            "steady_force_vector_n": fv.tolist(),
            "peg_tilt_deg": post["tilt_deg"],
            "peg_tip_s_mm": PROTOCOL_TIP_S_MM,
            "hold_index": k,
            "n_contact_rows_last": rows,
            "penetration_mm": 0.0,                  # not measurable without the true clearance
        }
        x77[k] = np.asarray(history.add_executed_step(step)["x77"], float)
        b = belief.predict(x77[k])
        mu_um[k] = b["mu_um"]
        sigma_um[k] = b["sigma_um"]
        contact_level[k] = b["contact_level"]
        within[k] = bool(b["within_train_range"])
        n_oor[k] = int(b["n_out_of_range_dims"])
        max_z[k] = float(b["max_abs_z"])

        if k % 20 == 0 or k == n - 1:
            print("STEP %d depth=%.2f lat=%.2f F=%.2f rows=%d belief_mu=%.1f sigma=%.1f cl=%.2f"
                  % (k, depth[k], lat[k], f_now, rows, mu_um[k], sigma_um[k], contact_level[k]),
                  flush=True)

    mat_after = V.material_snapshot(handle)
    os.makedirs(os.path.join(out, "g12"), exist_ok=True)
    np.savez_compressed(
        os.path.join(out, "g12", args.env_id + ".npz"),
        depth_mm=depth, lateral_mm=lat, lat_vec_mm=lat_vec, force_w=force,
        f_axial=f_ax, f_radial=f_rad, f_norm=f_norm, contact=contact, n_contact_rows=nrows,
        ema_action=ema, joint_pos=joint, x77=x77, belief_mu_um=mu_um,
        belief_sigma_um=sigma_um, belief_contact_level=contact_level,
        belief_within_train_range=within, belief_n_out_of_range=n_oor,
        belief_max_abs_z=max_z, d_depth_mm=d_depth, d_lat_mm=d_lat,
        slide_contact_mm=slide_contact, actions=np.asarray(actions, float))

    ts = lambda a: {"mean": float(np.mean(a)), "std": float(np.std(a)),
                    "min": float(np.min(a)), "max": float(np.max(a))}
    cm = combine_mode_of(bindings["fixed_asset"])
    summary = {
        "schema": "m4_1.g12.identifiability_probe.v1",
        "env_id": args.env_id, "friction": float(env["friction"]), "split": env["split"],
        "probe_seed": int(ref["seed"]), "n_steps": n,
        "asset_usd": env["asset_usd"], "asset_sha256": env["asset_sha256"],
        "material": {
            "runtime_before": V.read_material(raw._fixed_asset),
            "runtime_after": V.read_material(raw._fixed_asset),
            "static_friction": float(V.read_material(raw._fixed_asset)["unique"][0]["static_friction"]),
            "dynamic_friction": float(V.read_material(raw._fixed_asset)["unique"][0]["dynamic_friction"]),
            "held_asset": V.read_material(raw._held_asset),
            "combine_mode": cm,
            "usd_bindings": bindings["fixed_asset"],
            "n_usd_materials": len(bindings["all_materials"]),
        },
        "contact": {
            "n_contact_steps": int(contact.sum()),
            "first_contact_k": int(np.argmax(contact)) if contact.any() else None,
            "f_norm_n": ts(f_norm),
            "f_axial_n": ts(f_ax),
            "f_radial_n": ts(f_rad),
            "n_contact_rows": ts(nrows.astype(float)),
        },
        "sliding": {
            "depth_mm": ts(depth), "lateral_mm": ts(lat),
            "d_depth_mm": ts(d_depth), "d_lat_mm": ts(d_lat),
            "contact_slide_total_mm": float(slide_contact.sum()),
            "contact_slide_per_contact_step_mm": (
                float(slide_contact.sum() / max(int(contact.sum()), 1))),
            "axial_slide_in_contact_mm": float(np.sum(np.abs(d_depth[contact]))),
            "lateral_slip_in_contact_mm": float(np.sum(d_lat[contact])),
            "max_depth_mm": float(depth.max()),
            "insertion_rate_mm_per_step": float((depth[17] - depth[12]) / 5.0),
        },
        "belief": {
            "mu_um": ts(mu_um), "sigma_um": ts(sigma_um),
            "contact_level": ts(contact_level),
            "within_train_range_fraction": float(within.mean()),
            "n_out_of_range_dims": ts(n_oor.astype(float)),
            "max_abs_z": ts(max_z),
            "contact_phase_mu_um": (ts(mu_um[contact]) if contact.any() else None),
            "contact_phase_sigma_um": (ts(sigma_um[contact]) if contact.any() else None),
            "contact_phase_contact_level": (ts(contact_level[contact]) if contact.any() else None),
        },
        "wall_seconds": round(time.time() - T0, 2),
    }
    V.write_json(os.path.join(out, "g12", args.env_id + ".json"), summary)
    print("G12_RESULT " + json.dumps({"env_id": args.env_id, "friction": env["friction"],
                                      "F_mean": summary["contact"]["f_norm_n"]["mean"],
                                      "slide": summary["sliding"]["contact_slide_total_mm"],
                                      "belief_mu": summary["belief"]["mu_um"]["mean"],
                                      "belief_cl": summary["belief"]["contact_level"]["mean"],
                                      "combine": cm["value"] if not cm["authored"] else cm["value"]}),
          flush=True)
    try:
        app.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
