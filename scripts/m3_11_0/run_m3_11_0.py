#!/usr/bin/env python3
"""M3.11.0 - stage orchestrator.

Runs the analysis chain in the order the report needs it, so the whole stage is reproducible
with one command:

    outcome dataset -> geometric observer -> world-model dataset -> world model -> evaluation
    -> residual analysis

Collection is NOT part of this script: it needs a free GPU and is deliberately run serially by
collect_rgbd.py so that only one Isaac instance is ever alive.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = Path(__file__).resolve().parent
PY = sys.executable

STAGES = [
    ("outcome_dataset", ["build_outcome_dataset.py", "--stage", "{stage}"]),
    ("observer_geometric", ["train_outcome_observer.py", "--stage", "{stage}"]),
    ("wm_dataset", ["build_world_model_dataset.py", "--stage", "{stage}"]),
    ("world_model", ["train_world_model.py", "--stage", "{stage}"]),
    ("wm_eval", ["evaluate_world_model.py", "--stage", "{stage}"]),
    ("residual", ["analyze_prediction_error.py", "--stage", "{stage}"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    log = []
    for name, cmd in STAGES:
        if a.only and name not in a.only:
            continue
        cmd = [c.format(stage=a.stage) for c in cmd]
        t0 = time.time()
        print("\n=== %s: %s" % (name, " ".join(cmd)), flush=True)
        r = subprocess.run([PY, "-u", str(HERE / cmd[0])] + cmd[1:], cwd=str(ROOT))
        log.append({"stage": name, "returncode": r.returncode,
                    "wall_s": round(time.time() - t0, 1)})
        if r.returncode != 0:
            print("STAGE FAILED:", name, flush=True)
            break
    out = ROOT / "data" / "m3_11_0" / "results" / ("run_log_%s.json" % a.stage)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(log, indent=1), encoding="utf-8")
    print("\nSTAGE LOG", json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
