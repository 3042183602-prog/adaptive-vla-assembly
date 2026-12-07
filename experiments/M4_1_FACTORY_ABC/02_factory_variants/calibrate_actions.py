#!/usr/bin/env python3
"""Calibration (not an artifact): how does the Factory OSC respond to a fixed action magnitude?

Used once to choose the fixed action sequences of the friction-response probe so that the
commanded motion dominates the controller's uncompensated gravity/nullspace drift.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import variant_common as V  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--env-id", default="FR0750_E00")
args = ap.parse_args()

reg = json.load(open(os.path.join(args.out_dir, "registry.json"), encoding="utf-8"))
env = {e["env_id"]: e for e in reg["environments"]}[args.env_id]

from isaaclab.app import AppLauncher
launcher = AppLauncher({"headless": True, "enable_cameras": False})
app = launcher.app

h = V.build_env(env["friction"], env["asset_usd"], seed=env["seed"], zero_noise=True)
raw = h["raw"]
print("BUILT", h["build_seconds"], "gravity", [float(x) for x in raw.sim.cfg.gravity],
      "dt", float(raw.sim.cfg.dt), "decim", int(raw.cfg.decimation), flush=True)

out = {"env": env["env_id"], "gravity": [float(x) for x in raw.sim.cfg.gravity],
       "sim_dt": float(raw.sim.cfg.dt), "decimation": int(raw.cfg.decimation),
       "free_space": [], "wedge": [], "flat": []}

for mag in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
    V.reset_matched(h, {"lateral_um": 0.0, "gap_um": 5000.0, "tilt_deg": 0.0})
    zs = []
    for k in range(4):
        V.step(h, [0.0, 0.0, -mag, 0.0, 0.0, 0.0])
        m = V.measure(h)
        zs.append({"depth_mm": m["depth_mm"], "held_z": m["held_pos"][2],
                   "lat_mm": m["lateral_mm"], "F": m["contact_force_n"]})
    out["free_space"].append({"mag": mag, "rows": zs})
    print("FREE mag %.2f depths %s lat %s" % (mag, [round(x["depth_mm"], 2) for x in zs],
                                              [round(x["lat_mm"], 2) for x in zs]), flush=True)

for mag in [0.05, 0.1, 0.2, 0.5, 1.0]:
    V.reset_matched(h, {"lateral_um": 800.0, "gap_um": 400.0, "tilt_deg": 0.0})
    zs = []
    for k in range(10):
        V.step(h, [0.0, 0.0, -mag, 0.0, 0.0, 0.0])
        m = V.measure(h)
        zs.append({"depth_mm": m["depth_mm"], "lat_mm": m["lateral_mm"],
                   "F": m["contact_force_n"], "ratio": m["force_ratio_radial_over_axial"]})
    out["wedge"].append({"mag": mag, "rows": zs})
    print("WEDGE mag %.2f depth %s" % (mag, [round(x["depth_mm"], 2) for x in zs]), flush=True)
    print("           lat %s" % [round(x["lat_mm"], 2) for x in zs], flush=True)
    print("           F %s" % [round(x["F"], 2) for x in zs], flush=True)

for mag in [0.1, 0.3, 0.5, 1.0]:
    V.reset_matched(h, {"lateral_um": 10000.0, "gap_um": 100.0, "tilt_deg": 0.0})
    zs = []
    for k in range(4):
        V.step(h, [0.0, 0.0, -mag, 0.0, 0.0, 0.0])
        m = V.measure(h)
        zs.append({"depth_mm": m["depth_mm"], "F": m["contact_force_n"]})
    for k in range(6):
        V.step(h, [mag, 0.0, -mag * 0.3, 0.0, 0.0, 0.0])
        m = V.measure(h)
        zs.append({"depth_mm": m["depth_mm"], "lat_mm": m["lateral_mm"],
                   "F": m["contact_force_n"], "Fax": m["contact_force_axial_n"],
                   "Frad": m["contact_force_radial_n"],
                   "ratio": m["force_ratio_radial_over_axial"]})
    out["flat"].append({"mag": mag, "rows": zs})
    print("FLAT mag %.2f F %s" % (mag, [round(x["F"], 2) for x in zs]), flush=True)
    print("           ratio %s" % [round(x.get("ratio", 0), 2) for x in zs], flush=True)

V.write_json(os.path.join(args.out_dir, "calibration", "action_calibration.json"), out)
print("DONE", flush=True)
try:
    app.close()
except Exception:
    pass
