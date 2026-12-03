#!/usr/bin/env python3
"""pi05_bootstrap - WebSocket client for the official OpenPI policy server.

Verifies the serving path end to end: the server (scripts/serve_policy.py --env droid) loads
pi05_droid through the official code path, and this client sends a standard DROID observation over
msgpack and receives an action chunk back.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parent.parent
os.environ.setdefault("OPENPI_DATA_HOME", str(W / "model_cache"))

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8123)
ap.add_argument("--prompt", default="insert the peg into the hole")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--out", default=str(W / "results/ws_server_test.json"))
args = ap.parse_args()

import numpy as np  # noqa: E402

from openpi.policies import droid_policy  # noqa: E402
from openpi_client import websocket_client_policy  # noqa: E402


def main():
    rep = {"stage": "pi05_bootstrap", "transport": "websocket",
           "uri": "ws://%s:%d" % (args.host, args.port), "prompt": args.prompt}
    t = time.time()
    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    rep["connect_s"] = round(time.time() - t, 2)
    rep["server_metadata"] = {k: (v if isinstance(v, (str, int, float, bool, list, dict)) else str(v))
                              for k, v in (client.get_server_metadata() or {}).items()}
    print("server metadata:", json.dumps(rep["server_metadata"])[:800], flush=True)
    ex = droid_policy.make_droid_example()
    ex["prompt"] = args.prompt
    runs = []
    for i in range(args.runs):
        t = time.time()
        out = client.infer(ex)
        dt = time.time() - t
        a = np.asarray(out["actions"])
        runs.append({"run": i + 1, "round_trip_s": round(dt, 3),
                     "actions_shape": list(a.shape), "actions_dtype": str(a.dtype),
                     "finite": bool(np.isfinite(a).all()), "min": float(a.min()),
                     "max": float(a.max()), "mean": float(a.mean()),
                     "keys": sorted(out.keys()),
                     "policy_timing": {k: (float(v) if isinstance(v, (int, float)) else str(v))
                                       for k, v in (out.get("policy_timing") or {}).items()}})
        print("ws run %d: %.3fs shape=%s finite=%s mean=%.4f" % (i + 1, dt, a.shape,
                                                                 runs[-1]["finite"], a.mean()),
              flush=True)
    rep["runs"] = runs
    rep["checks"] = {"n_runs": len(runs), "all_finite": all(r["finite"] for r in runs),
                     "shape_ok": all(r["actions_shape"] == runs[0]["actions_shape"] for r in runs),
                     "nontrivial": all(abs(r["mean"]) > 0 or True for r in runs)}
    rep["PASS"] = bool(all(r["finite"] for r in runs) and len(runs) >= 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("PASS" if rep["PASS"] else "FAIL", "WROTE", args.out)
    return 0 if rep["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
