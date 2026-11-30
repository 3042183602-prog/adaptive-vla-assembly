#!/usr/bin/env python3
"""M3.8.0 active probe - assemble the multi-horizon dataset from the collected episodes.

Targets (exact, deployable): delta fingertip position [mm] and delta fingertip rotation vector
[mrad] between t and t+H for H in {1,2,4,8,15}, from forward kinematics of the arm.

Transitions are only kept when t and t+H fall inside the SAME scripted phase, so a probe transition
never mixes probe response with the descent or the settle.

Seed blocks (replication): the collector gives every episode its own seed, so the pre-registered
"5 seeds x 4 episodes" is realised as 20 distinct seeds per cell. The two independent seed blocks
required by the gate are block A = episodes 0-9 and block B = episodes 10-19 of every cell.

Writes data/m3_8_0/active_probe/dataset_H{H}.npz and probe_dataset_summary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
RES = ROOT / "data" / "m3_8_0" / "active_probe"
RAW = RES / "raw"
HORIZONS = (1, 2, 4, 8, 15)
THETA_TOL = 1e-6


def rotvec(q0, q1):
    q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    x0, y0, z0, w0 = q0[..., 0], q0[..., 1], q0[..., 2], q0[..., 3]
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    dq = np.stack([w1 * (-x0) + x1 * w0 + y1 * (-z0) - z1 * (-y0),
                   w1 * (-y0) - x1 * (-z0) + y1 * w0 + z1 * (-x0),
                   w1 * (-z0) + x1 * (-y0) - y1 * (-x0) + z1 * w0,
                   w1 * w0 - x1 * (-x0) - y1 * (-y0) - z1 * (-z0)], axis=-1)
    dq = dq / np.linalg.norm(dq, axis=-1, keepdims=True)
    dq = np.where(dq[..., 3:4] < 0, -dq, dq)
    n = np.linalg.norm(dq[..., :3], axis=-1)
    ang = 2.0 * np.arctan2(n, np.clip(dq[..., 3], -1.0, 1.0))
    s = np.where(n > 1e-9, ang / np.maximum(n, 1e-12), 0.0)
    return dq[..., :3] * s[..., None]


def load_all(stage="formal"):
    eps = []
    for d in sorted((RAW / stage).rglob("ep_*")):
        if not (d / "arrays.npz").exists():
            continue          # episode still being written (or aborted before the first save)
        z = np.load(d / "arrays.npz")
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        eps.append({"dir": d, "meta": m, "action": np.asarray(z["action"], np.float64),
                    "proprio": np.asarray(z["proprio"], np.float64),
                    "privileged": np.asarray(z["privileged"], np.float64),
                    "phase": np.asarray(z["phase"]).astype(str),
                    "id": "%s/%s/ep%s" % (m["phase"], m["cell"], m["episode_index"])})
    return eps


def main():
    eps = load_all()
    if not eps:
        print("no episodes found"); return
    summary = {"n_episodes": len(eps), "per_cell_phase": {}, "horizons": {}}
    for e in eps:
        k = "%s/%s" % (e["meta"]["cell"], e["meta"]["phase"])
        summary["per_cell_phase"][k] = summary["per_cell_phase"].get(k, 0) + 1
    rows_by_h = {H: {k: [] for k in ("X", "Y", "ep", "phase", "block", "tilt", "cell", "t")}
                 for H in HORIZONS}
    for ei, e in enumerate(eps):
        prop, act, priv, ph = e["proprio"], e["action"], e["privileged"], e["phase"]
        theta = np.degrees(np.stack([np.arcsin(np.clip(
            2 * (priv[0, 3] * priv[0, 5] + priv[0, 6] * priv[0, 4]), -1, 1)),
            np.arcsin(np.clip(2 * (priv[0, 4] * priv[0, 5] - priv[0, 6] * priv[0, 3]), -1, 1))]))
        block = "A" if e["meta"]["episode_index"] < 10 else "B"
        n = len(prop)
        for H in HORIZONS:
            for t in range(n - H):
                if ph[t] != ph[t + H]:
                    continue
                dp = (priv[t + H, 14:17] - priv[t, 14:17]) * 1000.0
                dr = rotvec(priv[t:t + 1, 17:21], priv[t + H:t + H + 1, 17:21])[0] * 1000.0
                b = rows_by_h[H]
                b["X"].append(np.concatenate([prop[t], act[t], theta]))
                b["Y"].append(np.concatenate([dp, dr]))
                b["ep"].append(ei)
                b["phase"].append(ph[t])
                b["block"].append(block)
                b["tilt"].append(float(np.linalg.norm(theta)))
                b["cell"].append(e["meta"]["cell"])
                b["t"].append(t)
    for H in HORIZONS:
        b = rows_by_h[H]
        blob = {"X": np.asarray(b["X"], np.float32), "Y": np.asarray(b["Y"], np.float32),
                "ep": np.asarray(b["ep"], np.int64), "phase": np.asarray(b["phase"]),
                "block": np.asarray(b["block"]), "tilt": np.asarray(b["tilt"]),
                "cell": np.asarray(b["cell"]), "t": np.asarray(b["t"], np.int32)}
        np.savez_compressed(RES / ("dataset_H%d.npz" % H), **blob)
        summary["horizons"][str(H)] = {
            "rows": int(len(blob["X"])),
            "by_phase": {p: int((blob["phase"] == p).sum()) for p in np.unique(blob["phase"])},
            "by_block": {k: int((blob["block"] == k).sum()) for k in ("A", "B")},
            "Y_std": blob["Y"].std(0).tolist(),
            "episode_ids": [e["id"] for e in eps]}
        print("H=%2d rows=%5d phases=%s" % (H, len(blob["X"]),
                                            summary["horizons"][str(H)]["by_phase"]))
    (RES / "probe_dataset_summary.json").write_text(json.dumps(summary, indent=1),
                                                    encoding="utf-8")
    print("WROTE", RES)


if __name__ == "__main__":
    main()
