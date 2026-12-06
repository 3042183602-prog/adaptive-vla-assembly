#!/usr/bin/env python3
"""T2.3 - one entry point: run both suites for real, write results/t2_3/summary.json + SHA256SUMS.txt.

    python -m t2_3_interface.run_tests [--max-episodes N] [--reuse-store]

The suites are executed in this process, in order, and every individual result file is written by the
suite itself. The summary never upgrades a FAIL into a pass: it counts what the files say.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

from . import _paths

RESULTS = _paths.RESULT_ROOT / "results" / "t2_3"
TESTS = RESULTS / "tests"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--reuse-store", action="store_true")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--skip-real", action="store_true")
    args = ap.parse_args(argv)

    rc = 0
    if not args.skip_synthetic:
        print("=== synthetic boundary tests ===", flush=True)
        p = subprocess.run([sys.executable, "-m", "t2_3_interface.tests_synthetic"],
                           cwd=str(_paths.ADAPT_ROOT))
        rc |= p.returncode
    if not args.skip_real:
        print("=== real data tests ===", flush=True)
        cmd = [sys.executable, "-m", "t2_3_interface.tests_real"]
        if args.max_episodes:
            cmd += ["--max-episodes", str(args.max_episodes)]
        if args.reuse_store:
            cmd += ["--reuse-store"]
        p = subprocess.run(cmd, cwd=str(_paths.ADAPT_ROOT))
        rc |= p.returncode

    print("=== summary ===", flush=True)
    from .write_summary import write_summary
    summary = write_summary()
    print(json.dumps({"n_tests": summary["tests"]["n_total"],
                      "n_pass": summary["tests"]["n_pass"],
                      "summary": str(RESULTS / "summary.json")}, indent=1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
