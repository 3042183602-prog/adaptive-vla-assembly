#!/usr/bin/env python3
"""Re-verify the unified interaction contract on one real episode before training.

Prints max-absolute residuals and writes contract_check.json.  This script reads
only deployable contract arrays; it never constructs model tensors.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

UNIFIED = os.path.expanduser("~/experiments/pi05_belief_adapt/unified")


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--unified", default=UNIFIED)
    p.add_argument("--episode", default="ep_000")
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "contract_check.json"))
    args = p.parse_args()

    path = os.path.join(args.unified, "episodes", args.episode + ".npz")
    z = np.load(path)
    p = z["proprio"]
    ae = z["action_ema"]
    a = z["action_applied"]
    nxt = z["next_proprio"]
    d = z["delta_proprio"]

    checks = {
        "action_applied[t] == action_ema[t+1]": {
            "residual": max_abs(a, ae[1:]),
            "compared_shape": list(a.shape),
        },
        "next_proprio[t] == proprio[t+1]": {
            "residual": max_abs(nxt, p[1:]),
            "compared_shape": list(nxt.shape),
        },
        "delta_proprio[t] == proprio[t+1] - proprio[t]": {
            "residual": max_abs(d, p[1:] - p[:-1]),
            "compared_shape": list(d.shape),
        },
        "proprio[24:30][t] == action_ema[t]": {
            "residual": max_abs(p[:, 24:30], ae),
            "compared_shape": list(p[:, 24:30].shape),
        },
        "action_applied[t] == next_proprio[t][24:30]": {
            "residual": max_abs(a, nxt[:, 24:30]),
            "compared_shape": list(a.shape),
        },
        "next_proprio[t] == proprio[t] + delta_proprio[t]": {
            "residual": max_abs(nxt, p[:-1] + d),
            "compared_shape": list(nxt.shape),
        },
    }
    tol = 1e-5
    ok = all(v["residual"] <= tol for v in checks.values())
    out = {
        "episode": args.episode,
        "npz": path,
        "tolerance": tol,
        "checks": checks,
        "passed": bool(ok),
        "shapes": {
            "proprio": list(p.shape),
            "action_ema": list(ae.shape),
            "action_applied": list(a.shape),
            "next_proprio": list(nxt.shape),
            "delta_proprio": list(d.shape),
        },
    }
    print("[contract] episode %s  %s" % (args.episode, path))
    for name, v in checks.items():
        print("[contract] %-52s max_abs_residual=%.9e  %s" %
              (name, v["residual"], "OK" if v["residual"] <= tol else "FAIL"))
    print("[contract] verdict: %s" % ("PASS" if ok else "FAIL"))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("[write] %s" % args.out)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
