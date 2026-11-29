#!/usr/bin/env python3
"""Verify the locally synced M3.2.3 perturbation dataset without Isaac Sim."""
import glob
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "m3_2_3_perturb")

eps = sorted(glob.glob(os.path.join(root, "offset_*mm", "tilt_*deg", "ep_*")))
ok = 0
bad = []
frames_total = 0
groups = {}
for ep in eps:
    meta = json.load(open(os.path.join(ep, "meta.json"), encoding="utf-8"))
    frames = len(glob.glob(os.path.join(ep, "rgb", "*.jpg")))
    frames_total += frames
    group = meta["group"]
    g = groups.setdefault(group, {"n": 0, "success": 0})
    g["n"] += 1
    g["success"] += int(bool(meta["success"]))
    if meta["integrity"]["ok"] and frames == meta["steps"] == 149:
        ok += 1
    else:
        bad.append((ep, frames, meta["steps"], meta["integrity"].get("errors")))
print("episodes=%d fully_valid=%d bad=%d total_frames=%d" % (len(eps), ok, len(bad), frames_total))
for group in sorted(groups):
    g = groups[group]
    print("  %-22s n=%2d success=%2d rate=%.2f" % (group, g["n"], g["success"], g["success"] / g["n"]))
if bad:
    print("BAD:", bad[:3])
acc = json.load(open(os.path.join(root, "acceptance.json"), encoding="utf-8"))
print("acceptance overall=%s success=%s rate=%s" % (acc["episodes"], acc["success"], acc["success_rate"]))
d = acc["dataset"]
print("dataset len=%s episodes=%s proprio_dim=%s action_dim=%s" % (d["len"], d["num_episodes"], d["proprio_dim"], d["action_dim"]))
print("splits:", {k: len(acc["splits"][k]) for k in ("train", "val", "test")})
print("item keys:", d["item_keys"], "privileged leak:", d["privileged_leak_keys"])
