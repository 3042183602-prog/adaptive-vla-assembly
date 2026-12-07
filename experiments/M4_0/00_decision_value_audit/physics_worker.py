#!/usr/bin/env python3
"""One-environment worker for M4.0-0 Review 2.

Isaac Lab forbids two SimulationContexts in one process, so a physical pair is executed as two
sequential single-env worker processes.  The driver (run_physics_action.py) compares their JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from isaaclab.app import AppLauncher  # noqa: E402
_LAUNCHER = AppLauncher({"headless": True, "enable_cameras": False})
_APP = _LAUNCHER.app

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit_common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--row-file", required=True)
ap.add_argument("--states-file", required=True)
ap.add_argument("--replay-file", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--scan", action="store_true")
ap.add_argument("--scan-z-units", type=float, default=0.10)
ap.add_argument("--scan-steps", type=int, default=8)
args = ap.parse_args()


def log(*xs):
    print(*xs, flush=True)


def obs_delta(oa, ob):
    a = np.asarray(oa, np.float64).reshape(-1)
    b = np.asarray(ob, np.float64).reshape(-1)
    d = a - b
    return {"l2": float(np.linalg.norm(d)), "max_abs": float(np.max(np.abs(d))) if len(d) else 0.0,
            "corr": float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))}


def action_delta(da, db):
    a = np.asarray(da, np.float64).reshape(-1)
    b = np.asarray(db, np.float64).reshape(-1)
    d = a - b
    return {"l2": float(np.linalg.norm(d)), "per_dim": d.tolist(),
            "max_abs": float(np.max(np.abs(d))) if len(d) else 0.0,
            "corr": float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))}


def make_scan(z_units):
    deltas = [("x", -500), ("x", -300), ("x", -100), ("x", +100), ("x", +300), ("x", +500),
              ("y", -500), ("y", -300), ("y", -100), ("y", +100), ("y", +300), ("y", +500)]
    cands = [{"name": "base", "axis": "none", "um": 0.0,
              "action": [0.0, 0.0, -z_units, 0.0, 0.0, 0.0]}]
    for axis, um in deltas:
        a = [0.0, 0.0, -z_units, 0.0, 0.0, 0.0]
        a[0 if axis == "x" else 1] = um * 1e-6 / 0.02
        cands.append({"name": "%s%+dum" % (axis, um), "axis": axis, "um": float(um), "action": a})
    return cands


def run_policy_sequence(h, player, spec, steps):
    C.reset_matched(h, spec)
    try:
        player.reset()
    except Exception:
        pass
    rows = []
    for k in range(steps):
        a, op = C.ppo_action(player, h["raw"])
        pre = C.measure(h)
        C.step(h, a)
        post = C.measure(h)
        rows.append({"k": k, "action": a.tolist(), "obs_policy": op.tolist(),
                     "pre": pre, "post": post,
                     "force_n": post["contact_force_n"], "depth_mm": post["depth_mm"]})
    return rows


def run_replay(h, actions):
    rows = []
    for k, a in enumerate(actions):
        pre = C.measure(h)
        C.step(h, a)
        post = C.measure(h)
        rows.append({"k": k, "action": np.asarray(a, float).tolist(), "pre": pre, "post": post,
                     "force_n": post["contact_force_n"], "depth_mm": post["depth_mm"]})
    return rows


def run_scan(h, spec, cands, scan_steps=8):
    # The scan is a near-contact action-value test: put the peg tip exactly at the mouth plane.
    scan_spec = dict(spec)
    scan_spec["gap_um"] = 0.0
    scan_spec["name"] = str(spec.get("name", "state")) + "_at_mouth"
    out = []
    for cand in cands:
        C.reset_matched(h, scan_spec)
        pre = C.measure(h)
        fs, ds, ls = [], [], []
        for _ in range(int(scan_steps)):
            C.step(h, cand["action"])
            mm = C.measure(h)
            fs.append(mm["contact_force_n"]); ds.append(mm["depth_mm"]); ls.append(mm["lateral_mm"])
        post = C.measure(h)
        out.append({"candidate": cand["name"], "axis": cand["axis"], "um": cand["um"],
                    "action": cand["action"], "pre": pre, "post": post,
                    "force_n": post["contact_force_n"],
                    "peak_force_n": float(max(fs)), "mean_force_n": float(np.mean(fs)),
                    "depth_mm": post["depth_mm"], "max_depth_mm": float(max(ds)),
                    "force_series": fs, "depth_series": ds, "lateral_series": ls,
                    "entered_1mm": bool(max(ds) > 1.0), "success": post["success"]})
    fi = min(range(len(out)), key=lambda i: (out[i]["peak_force_n"], -out[i]["max_depth_mm"]))
    di = max(range(len(out)), key=lambda i: (out[i]["max_depth_mm"], -out[i]["peak_force_n"]))
    return {
        "scan_spec": scan_spec,
        "candidates": out,
        "best_force": {"index": fi, "candidate": out[fi]["candidate"],
                       "peak_force_n": out[fi]["peak_force_n"], "force_n": out[fi]["force_n"],
                       "depth_mm": out[fi]["depth_mm"], "max_depth_mm": out[fi]["max_depth_mm"],
                       "action": out[fi]["action"]},
        "best_depth": {"index": di, "candidate": out[di]["candidate"],
                       "peak_force_n": out[di]["peak_force_n"], "force_n": out[di]["force_n"],
                       "depth_mm": out[di]["depth_mm"], "max_depth_mm": out[di]["max_depth_mm"],
                       "action": out[di]["action"]},
        "force_order": [out[i]["candidate"] for i in
                        sorted(range(len(out)), key=lambda i: (out[i]["peak_force_n"], -out[i]["max_depth_mm"]))],
        "depth_order": [out[i]["candidate"] for i in
                        sorted(range(len(out)), key=lambda i: (-out[i]["max_depth_mm"], out[i]["peak_force_n"]))],
        "force_span_n": float(max(x["peak_force_n"] for x in out) - min(x["peak_force_n"] for x in out)),
        "depth_span_mm": float(max(x["max_depth_mm"] for x in out) - min(x["max_depth_mm"] for x in out)),
    }


def main():
    row = json.load(open(args.row_file, encoding="utf-8"))
    states = json.load(open(args.states_file, encoding="utf-8"))
    replay = (json.load(open(args.replay_file, encoding="utf-8"))
              if args.replay_file else None)
    h = C.build_env(row)
    log("BUILT %s in %.2fs" % (row["env_id"], h["build_seconds"]))
    player = C.make_ppo_player(h)
    result = {"env_spec": row, "build_seconds": h["build_seconds"], "states": []}
    for si, spec in enumerate(states):
        log("STATE " + spec["name"])
        pol_rows = run_policy_sequence(h, player, spec, args.steps)
        replay_actions = ([r["action"] for r in pol_rows] if replay is None else replay)
        C.reset_matched(h, spec)
        replay_rows = run_replay(h, replay_actions)
        rec = {"spec": spec, "policy_sequence": pol_rows,
               "replay_actions": replay_actions, "replay_sequence": replay_rows}
        if args.scan and si == 0:
            log("SCAN")
            rec["scan"] = run_scan(h, spec, make_scan(args.scan_z_units), args.scan_steps)
        result["states"].append(rec)
        C.write_json(args.out, result)
    result["status"] = "OK"
    C.write_json(args.out, result)
    log("WROTE " + args.out)
    try:
        _APP.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()