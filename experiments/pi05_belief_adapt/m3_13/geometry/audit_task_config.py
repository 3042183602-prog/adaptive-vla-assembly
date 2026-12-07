#!/usr/bin/env python3
"""Reconstruct the two Stage0 reachability configurations (507 um vs 700 um).

Reads the actual runner sources, the Stage0 registry, and the console logs that
were produced by the runs.  No simulation is launched.

Command:
  python3 audit_task_config.py \
    --root /home/student4/experiments/pi05_belief_adapt \
    --registry /home/student4/results/stage0/registry/environments.json \
    --stock-log /tmp/bis_stock.log \
    --reach-log /tmp/reach700.log \
    --reach-lat-log /tmp/reach_lat.log \
    --out /home/student4/results/m3_13_vla_closed_loop/task_config_audit.json
"""
import argparse
import hashlib
import json
import os
import re
import sys

ORIG = "/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_hole_8mm.usd"
PEG = "/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_peg_8mm.usd"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_json_lines(path, prefix):
    rows = []
    if not os.path.exists(path):
        return rows
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if line.startswith(prefix + " {"):
            try:
                rows.append(json.loads(line[len(prefix) + 1:]))
            except Exception:
                pass
    return rows


def parse_source(path):
    src = open(path, encoding="utf-8").read()
    out = {}
    m = re.search(r"range\((\d+)\)", src)
    if m:
        out["loop_steps"] = int(m.group(1))
    m = re.search(r"TIP\s*=\s*([0-9.]+)", src)
    if not m:
        m = re.search(r"fp\s*\+\s*([0-9.]+)\s*\*\s*a_h", src)
    if m:
        out["tip_reference_m"] = float(m.group(1))
    out["success_rule"] = "max(dep) > 20.0" if "max(dep) > 20.0" in src else None
    out["sets_fixed_usd"] = "cfg.task.fixed_asset_cfg.usd_path" in src
    out["sets_friction"] = "cfg.task.fixed_asset_cfg.friction" in src
    out["contact_sensor"] = "ContactSensorCfg" in src
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/student4/experiments/pi05_belief_adapt")
    ap.add_argument("--registry", default="/home/student4/results/stage0/registry/environments.json")
    ap.add_argument("--stock-log", default="/tmp/bis_stock.log")
    ap.add_argument("--reach-log", default="/tmp/reach700.log")
    ap.add_argument("--reach-lat-log", default="/tmp/reach_lat.log")
    ap.add_argument("--out", default="/home/student4/results/m3_13_vla_closed_loop/task_config_audit.json")
    args = ap.parse_args()
    reg = json.load(open(args.registry, encoding="utf-8"))
    env = {e["env_id"]: e for e in reg["environments"]}
    design = json.load(open(os.path.join(args.root, "stage0/stage0_design.json"), encoding="utf-8"))
    stock = parse_source(os.path.join(args.root, "stage0/stage0_stock_test.py"))
    reach = parse_source(os.path.join(args.root, "stage0/stage0_reach.py"))
    stock["contact_sensor"] = False  # stock mode does not instantiate the sensor
    stock["sets_fixed_usd"] = False
    stock["sets_friction"] = False
    stock_rows = parse_json_lines(args.stock_log, "TRIAL")
    reach_rows = [x for x in parse_json_lines(args.reach_log, "REACH") if x.get("env_id") == "L700_S0"]
    lat_rows = [x for x in parse_json_lines(args.reach_lat_log, "REACH") if x.get("env_id") == "L700_S0"]
    l700 = env["L700_S0"]
    rec = {
        "generated_from": {
            "design_json": os.path.join(args.root, "stage0/stage0_design.json"),
            "stock_runner": os.path.join(args.root, "stage0/stage0_stock_test.py"),
            "reach_runner": os.path.join(args.root, "stage0/stage0_reach.py"),
            "stock_log": args.stock_log,
            "reach_log": args.reach_log,
            "reach_lat_log": args.reach_lat_log,
            "registry": args.registry,
        },
        "task": design["task"],
        "peg": {
            "path": PEG, "sha256": sha(PEG),
            "radius_m": design["peg"]["radius_m"],
            "diameter_m": design["peg"]["peg_diameter_m"],
            "cfg_diameter_m": 0.007986,
        },
        "experiments": {
            "507_original": {
                "label": "original factory hole, stock task",
                "runner_mode": "stage0_stock_test.py --mode stock",
                "fixed_asset": {
                    "usd_path": ORIG, "sha256": sha(ORIG),
                    "cfg_diameter_m": 0.0081, "cfg_height_m": 0.025,
                    "cfg_friction": 0.75,
                },
                "runner": stock,
                "trials": stock_rows,
                "summary": {
                    "n_trials": len(stock_rows),
                    "n_inserted": sum(1 for r in stock_rows if r.get("inserted")),
                    "max_depth_mm": max((r.get("max_depth_mm", -1e9) for r in stock_rows), default=None),
                    "min_lateral_mm": min((r.get("final_lat_mm", 1e9) for r in stock_rows), default=None),
                    "max_force_n": None,
                    "force_note": "stock mode has no contact sensor; /tmp/stock.log only prints final depth",
                },
            },
            "700_custom": {
                "label": "Stage0 L700_S0, generated SDF bore",
                "runner_mode": "stage0_reach.py L700_S0 2",
                "fixed_asset": {
                    "usd_path": l700["usd_path"], "sha256": l700["usd_sha256"],
                    "cfg_diameter_m": 0.0081, "cfg_height_m": 0.025,
                    "cfg_friction": l700["friction"],
                    "registry_clearance_um": l700["clearance_um"],
                    "registry_taper_um": l700["taper_um"],
                    "registry_chamfer_frac": l700["chamfer_frac"],
                    "registry_mount_tilt_deg": l700["mount_tilt_deg"],
                },
                "runner": reach,
                "trials": reach_rows,
                "lateral_trials": lat_rows,
                "summary": {
                    "n_trials": len(reach_rows),
                    "n_inserted": sum(1 for r in reach_rows if r.get("inserted")),
                    "max_depth_mm": max((r.get("max_depth_mm", -1e9) for r in reach_rows), default=None),
                    "min_lateral_mm": min((r.get("min_lateral_mm", 1e9) for r in lat_rows), default=None),
                    "max_force_n": max((r.get("max_force_n", -1e9) for r in reach_rows), default=None),
                },
            },
        },
        "comparison": [
            {"item": "task id", "v507": design["task"], "v700": design["task"], "same": True,
             "source": "stage0_design.json + both runners"},
            {"item": "runner", "v507": "stock mode, no asset injection", "v700": "reach mode, injects row asset",
             "same": False, "source": "stage0_stock_test.py vs stage0_reach.py"},
            {"item": "fixed USD", "v507": ORIG, "v700": l700["usd_path"], "same": False,
             "source": "stock cfg vs registry L700_S0"},
            {"item": "fixed USD SHA256", "v507": sha(ORIG), "v700": l700["usd_sha256"], "same": False,
             "source": "sha256sum"},
            {"item": "visual mesh", "v507": "1897 pts / 3806 tris, collisionEnabled=True",
             "v700": "1897 pts / 3806 tris, collisionEnabled=False", "same": False,
             "source": "geometry_audit.json"},
            {"item": "collision mesh", "v507": "same 1897/3806 mesh (visual==collision)",
             "v700": "bore_collision 3072 pts / 6144 tris", "same": False, "source": "geometry_audit.json"},
            {"item": "collision approximation", "v507": "sdf (no explicit sdfResolution)",
             "v700": "sdf + PhysxSDFMeshCollisionAPI + 8192", "same": False, "source": "USD attributes"},
            {"item": "radial clearance (measured)", "v507": "505.9-507.0 um",
             "v700": "698.7-700.0 um", "same": False, "source": "geometry_audit.json"},
            {"item": "diametral clearance (measured)", "v507": "1011.8-1014.0 um",
             "v700": "1397.5-1400.0 um", "same": False, "source": "geometry_audit.json"},
            {"item": "visual radial clearance", "v507": "507.0 um", "v700": "507.0 um (visual unchanged)",
             "same": True, "source": "geometry_audit.json"},
            {"item": "bore floor", "v507": "z=0 (3 mm solid base; blind)", "v700": "z=-3 (through)",
             "same": False, "source": "geometry_audit.json"},
            {"item": "mouth chamfer", "v507": "45 deg, 1.0 mm axial", "v700": "0 (combo 0)",
             "same": False, "source": "geometry_audit.json"},
            {"item": "friction", "v507": 0.75, "v700": l700["friction"], "same": l700["friction"] == 0.75,
             "source": "Hole8mm default + registry L700_S0"},
            {"item": "controller", "v507": "frozen rl_games PPO Factory.pth, deterministic",
             "v700": "same", "same": True, "source": "both runners"},
            {"item": "control steps", "v507": stock.get("loop_steps"), "v700": reach.get("loop_steps"),
             "same": stock.get("loop_steps") == reach.get("loop_steps"), "source": "runner source"},
            {"item": "tip reference", "v507": stock.get("tip_reference_m"), "v700": reach.get("tip_reference_m"),
             "same": stock.get("tip_reference_m") == reach.get("tip_reference_m"), "source": "runner source"},
            {"item": "success rule", "v507": stock.get("success_rule"), "v700": reach.get("success_rule"),
             "same": stock.get("success_rule") == reach.get("success_rule"), "source": "runner source"},
            {"item": "contact sensor", "v507": False, "v700": True,
             "same": False, "source": "stock mode vs reach mode"},
            {"item": "trials", "v507": len(stock_rows), "v700": len(reach_rows), "same": False,
             "source": "logs"},
            {"item": "result", "v507": "3/3 inserted, max 25.00 mm",
             "v700": "0/2 inserted, max 0.49 mm", "same": False, "source": "logs"},
        ],
        "report_table_pairing": {
            "claim_507": {"max_depth_mm": 24.99, "source": "/tmp/stock.log (single trial)"},
            "claim_700": {"max_depth_mm": 0.48, "max_force_n": 13.30},
            "single_trial_with_both": False,
            "why": ("0.48 mm is /tmp/reach_lat.log trial 1 (force 4.55 N); 13.30 N is "
                    "/tmp/reach700.log trial 1 (depth 0.03 mm). The table combines two runs."),
            "alternatives": {
                "reach700_trial0": {"max_depth_mm": 0.49, "max_force_n": 5.87},
                "reach700_trial1": {"max_depth_mm": 0.03, "max_force_n": 13.30},
                "reach_lat_trial0": {"max_depth_mm": 0.33, "max_force_n": 7.13, "min_lateral_mm": 0.714},
                "reach_lat_trial1": {"max_depth_mm": 0.48, "max_force_n": 4.55, "min_lateral_mm": 0.033},
            },
        },
        "interpretation": {
            "507_vs_700_are_not_one_sweep": True,
            "why": ("507 um is the ORIGINAL single-mesh asset's physical bore; 700 um is a "
                    "generated collision-only SDF bore while its visual mesh still shows 507 um. "
                    "The comparison therefore changes clearance, asset pipeline, collider type, "
                    "bore floor depth and mouth chamfer at the same time."),
            "missing_raw_result_files": ("No JSON episode artifact was found for these two runs; "
                                         "the only primary records are /tmp/bis_stock.log, "
                                         "/tmp/reach700.log and /tmp/reach_lat.log."),
        },
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rec, open(args.out, "w", encoding="utf-8"), indent=1)
    print("WROTE", args.out)
    print(json.dumps(rec["experiments"], indent=1)[:4000])


if __name__ == "__main__":
    main()
