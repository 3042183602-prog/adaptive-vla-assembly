#!/usr/bin/env python3
"""M3.3.1 Task 5: minimal closed-loop re-validation for the repaired VLA-BC.

This is a thin, reproducible wrapper around the already-verified closed-loop
evaluator (scripts/m3_3_eval.py). It deliberately does NOT re-implement the
Isaac Lab interface: the camera injection, 30-D proprio construction, official
reward/success criterion, PPO player and fixed-asset perturbation all stay in one
place, so the base run and the M3.3 run are directly comparable.

Default gate (the engineering threshold of this round):
    policy PPO + VLA-BC, perturbation 0 mm / 0 deg, seeds 0..4, 5 episodes each
    accept if VLA-BC reaches >= 4 / 5 successes (not a statistical claim)

Usage:
    python scripts/m3_3_1_closed_loop.py                      # the 0mm/0deg gate
    python scripts/m3_3_1_closed_loop.py --seeds 0,1,2 --groups 3:3,3:5
    python scripts/m3_3_1_closed_loop.py --policies ppo,bc,adaptive
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--policies", default="ppo,bc")
ap.add_argument("--groups", default="0:0")
ap.add_argument("--seeds", default="0,1,2,3,4")
ap.add_argument("--tag", default="base_0mm_0deg")
ap.add_argument("--out", default=str(ROOT / "data" / "m3_3_1"))
ap.add_argument("--ckpt-dir", default=str(ROOT / "models" / "m3_3"))
ap.add_argument("--gate-success", type=int, default=4, help="engineering gate: successes out of --seeds")
ap.add_argument("--log", default="/tmp/m3_3_1_closed_loop.log")
a = ap.parse_args()

OUT = Path(a.out)
(OUT / "results").mkdir(parents=True, exist_ok=True)
(OUT / "raw").mkdir(parents=True, exist_ok=True)

cmd = [sys.executable, str(ROOT / "scripts" / "m3_3_eval.py"),
       "--policies", a.policies, "--groups", a.groups, "--seeds", a.seeds,
       "--tag", a.tag, "--ckpt-dir", a.ckpt_dir, "--out", str(OUT / "raw")]
print("RUN", " ".join(shlex.quote(c) for c in cmd), flush=True)
proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
Path(a.log).write_text(proc.stdout + chr(10) + "---STDERR---" + chr(10) + proc.stderr, encoding="utf-8")
if proc.returncode != 0:
    print(proc.stdout[-3000:], flush=True)
    print(proc.stderr[-3000:], flush=True)
    raise SystemExit("closed-loop evaluation failed (see %s)" % a.log)

summary_path = OUT / "raw" / "results" / ("summary_%s.json" % a.tag)
if not summary_path.is_file():
    raise SystemExit("missing summary: %s" % summary_path)
summary = json.loads(summary_path.read_text(encoding="utf-8"))

verdict = {"tag": a.tag, "policies": summary["policies"], "groups": summary["groups"],
           "seeds": summary["seeds"], "matching_ok": summary.get("matching_ok"),
           "per_policy": summary["per_policy"], "gate": {}}
bc = summary["per_policy"].get("bc")
if bc is not None:
    n_seeds = len(summary["seeds"])
    ok = int(bc["success"])
    verdict["gate"] = {
        "policy": "bc", "episodes": n_seeds, "success": ok,
        "threshold": a.gate_success, "passed": bool(ok >= a.gate_success),
        "note": "engineering gate for base competence, not a statistical claim",
    }
(OUT / "results" / ("closed_loop_%s.json" % a.tag)).write_text(json.dumps(verdict, indent=1), encoding="utf-8")
print("SUMMARY", json.dumps({p: {"success": v["success"], "episodes": v["episodes"],
                                 "rate": v["success_rate"], "mean_reward": round(v["mean_reward"], 2)}
                             for p, v in summary["per_policy"].items()}, ensure_ascii=False), flush=True)
print("GATE", json.dumps(verdict["gate"], ensure_ascii=False), flush=True)
print("M3_3_1_CLOSED_LOOP_DONE", a.tag, flush=True)
