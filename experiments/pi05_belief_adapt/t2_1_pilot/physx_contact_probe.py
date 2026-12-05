"""T2.1 Round 1 - PhysX contact validation of the three frozen hole assets.

Quasi-static insertion: the peg is moved down by small position increments at several lateral offsets,
inside the real Isaac Lab PegInsert environment.  Contact data comes from an Isaac Lab ContactSensor
added to the runtime instance (the frozen USD is never modified).
"""
import json, os, sys, math, traceback
os.environ.setdefault("ACCEPT_EULA", "Y")
import numpy as np

from isaaclab.app import AppLauncher
app = AppLauncher(headless=True, device="cuda:0", enable_cameras=False).app
import gymnasium as gym, torch
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.sensors import ContactSensorCfg

OUT = "/home/student4/results/t2_1_pilot"
ASSETS = "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets"
LEVELS = {"tight": 20e-6, "nominal": 57e-6, "loose": 150e-6}
PEG_R = 0.007986 / 2
rep = {"env": {}, "levels": {}}

def run_level(lvl, clearance):
    task = "IsaacContrib-Factory-PegInsert-Direct"
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    # discover the real asset-config holder instead of guessing the attribute path
    target = None
    for name in dir(cfg):
        if name.startswith("_"):
            continue
        try:
            v = getattr(cfg, name)
        except Exception:
            continue
        if hasattr(v, "fixed_asset_cfg"):
            target = v
            break
    if target is None:
        raise AttributeError("no attribute holding fixed_asset_cfg; cfg attrs=%s"
                             % [n for n in dir(cfg) if not n.startswith("_")][:40])
    target.fixed_asset_cfg.usd_path = os.path.join(ASSETS, "hole_pilot_%s.usd" % lvl)
    # the contact sensor needs a reporter on the asset: enable it on the SPAWN config (runtime only,
    # the frozen USD on disk is not touched)
    for holder in (target.fixed_asset_cfg, getattr(target, "held_asset_cfg", None)):
        if holder is not None and getattr(holder, "spawn", None) is not None:
            try:
                holder.spawn.activate_contact_sensors = True
            except Exception:
                pass
    cfg.scene.contact_sensor = ContactSensorCfg(
        prim_path="/World/envs/env_.*/FixedAsset/.*", update_period=0.0,
        debug_vis=False, track_air_time=False, history_length=0)
    env = gym.make(task, cfg=cfg)
    env.reset(seed=11)
    raw = env.unwrapped
    cs = raw.scene["contact_sensor"]
    # gemini/robot joint targets: drive the arm down with a small position step in world -Z
    info = {"asset": os.path.join(ASSETS, "hole_pilot_%s.usd" % lvl),
            "target_clearance_um": clearance * 1e6, "trials": []}
    # theoretical lateral contact threshold: peg touches wall when |offset| >= clearance
    offsets = [0.0, 0.5 * clearance, clearance, 2.0 * clearance, 4.0 * clearance]
    for off in offsets:
        o, _ = env.reset(seed=11)
        # place the peg: use the joint position action space (6-D task-space increments)
        n_contact = 0
        first = None
        max_force = 0.0
        contact_points = []
        for k in range(60):
            # small downward increment + lateral offset bias on the first steps
            a = torch.zeros((1, 6), device="cuda")
            a[0, 0] = float(off) / max(clearance, 1e-6) * 0.02    # lateral (x) in action units
            a[0, 2] = -0.2                                        # downward (z)
            o, rew, term, trunc, _ = env.step(a)
            f = cs.data.net_forces_w
            fmag = float(torch.linalg.norm(f[0]).item()) if f is not None else 0.0
            if fmag > 1e-6:
                n_contact += 1
                if first is None:
                    first = k
                    pos = cs.data.force_matrix_w if hasattr(cs.data, "force_matrix_w") else None
                    pp = raw.held_pos[0].detach().cpu().numpy().tolist()
                    contact_points.append({"step": k, "peg_pos": pp, "force_n": fmag})
                max_force = max(max_force, fmag)
            if term.any() or trunc.any():
                break
        w = raw.held_pos[0].detach().cpu().numpy()
        info["trials"].append({
            "lateral_offset_um": off * 1e6, "offset_over_clearance": (off / max(clearance, 1e-12)),
            "n_steps": int(k) + 1, "n_contact_steps": n_contact,
            "first_contact_step": first, "max_contact_force_n": max_force,
            "final_peg_pos": w.tolist(),
            "contact_samples": contact_points[:2],
            "contact_report_fields_available": [a for a in dir(cs.data) if not a.startswith("_")][:20]})
    env.close()
    return info

for lvl, cl in LEVELS.items():
    try:
        rep["levels"][lvl] = run_level(lvl, cl)
        print("OK", lvl, flush=True)
    except Exception as e:
        rep["levels"][lvl] = {"error": repr(e)[:600], "tb": traceback.format_exc()[-900:]}
        print("FAIL", lvl, repr(e)[:300], flush=True)

os.makedirs(OUT, exist_ok=True)
json.dump(rep, open(os.path.join(OUT, "physx_contact.json"), "w"), indent=1, default=str)
print("=== RESULT " + json.dumps({k: (v.get("error") if "error" in v else
      [{kk: t[kk] for kk in ("lateral_offset_um", "n_contact_steps", "first_contact_step",
                             "max_contact_force_n")} for t in v["trials"]]) for k, v in rep["levels"].items()},
      indent=1, default=str)[:3000])
sys.stdout.flush(); os._exit(0)
