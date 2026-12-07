#!/usr/bin/env python3
"""Calibration 2: is the zero-noise reset pose singular? Compare free-space tracking with and
without reset randomization (same fixed seed)."""
from __future__ import annotations

import argparse
import json
import os
import sys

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

h = V.build_env(env["friction"], env["asset_usd"], seed=env["seed"], zero_noise=False)
print("BUILT noise=on seed=%d" % env["seed"], flush=True)
for tag in ["noise", "noise"]:
    V.reset_env(h)
    m = V.measure(h)
    print(tag, "reset pose joints", [round(x, 3) for x in m["joint_pos_7"]], flush=True)
    # move the peg to free space above the hole, then push down hard
    V.reset_matched(h, {"lateral_um": 0.0, "gap_um": 5000.0, "tilt_deg": 0.0})
    for mag in [0.1, 0.5, 1.0]:
        V.reset_matched(h, {"lateral_um": 0.0, "gap_um": 5000.0, "tilt_deg": 0.0})
        rows = []
        for k in range(4):
            V.step(h, [0.0, 0.0, -mag, 0.0, 0.0, 0.0])
            mm = V.measure(h)
            rows.append((round(mm["depth_mm"], 2), round(mm["lateral_mm"], 2)))
        print("  free mag %.1f (depth,lat) %s" % (mag, rows), flush=True)
    print("  joints now", [round(x, 3) for x in V.measure(h)["joint_pos_7"]], flush=True)

V.reset_matched(h, {"lateral_um": 800.0, "gap_um": 400.0, "tilt_deg": 0.0})
for mag in [0.1, 0.5, 1.0]:
    V.reset_matched(h, {"lateral_um": 800.0, "gap_um": 400.0, "tilt_deg": 0.0})
    depths, lats, fs = [], [], []
    for k in range(12):
        V.step(h, [0.0, 0.0, -mag, 0.0, 0.0, 0.0])
        mm = V.measure(h)
        depths.append(round(mm["depth_mm"], 2)); lats.append(round(mm["lateral_mm"], 2))
        fs.append(round(mm["contact_force_n"], 2))
    print("WEDGE mag %.1f depth %s" % (mag, depths), flush=True)
    print("            lat %s" % lats, flush=True)
    print("            F %s" % fs, flush=True)
try:
    app.close()
except Exception:
    pass
