#!/usr/bin/env python3
"""M3.12.2 Task 0b - phase structure of the frozen policy, measured from the existing M3.12.1 data.

No new simulation: this reads the 96 formal M3.12.1 episodes and answers the question that decides
the M3.12.2 probe design - WHEN is the arm in contact AND quasi-stationary?  A stepped-sine probe
needs a window in which the task itself is not sweeping the tip through tens of millimetres,
otherwise the closed-loop task trajectory dominates every observable.

Reported per episode and aggregated: the insertion depth profile (along the bore axis), the
per-step tip speed, and the number of steps that are simultaneously (a) in contact and (b) slow
enough that a sub-millimetre probe is not buried under the task motion.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m3_11_0"))
import geometry as G  # noqa: E402

RAW = ROOT / "data" / "m3_12_1" / "raw"
OUT = ROOT / "data" / "m3_12_2" / "results"


def episode_depth(priv):
    a_h = G.quat_to_rotmat(priv[:, 3:7].astype(np.float64)) @ G.Z
    entrance = priv[:, 0:3].astype(np.float64) + G.H_HOLE * a_h
    tip = priv[:, 14:17].astype(np.float64)
    d = tip - entrance
    depth = -np.einsum("ij,ij->i", d, a_h)
    lat = np.linalg.norm(d - np.einsum("ij,ij->i", d, a_h)[:, None] * a_h, axis=1)
    return depth, lat, a_h


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "formal"
    man = json.loads((RAW / ("manifest_%s.json" % stage)).read_text())
    rows = []
    for pair in man["pairs"]:
        for member in ("baseline", "probe"):
            tag = pair[member]["tag"]
            f = RAW / stage / tag / "arrays.npz"
            if not f.is_file():
                continue
            A = np.load(f)
            priv = A["privileged"].astype(np.float64)
            # depth_mm / lateral_mm were computed by the M3.12.1 collector from held_pos, i.e. the
            # geometric base of the PEG (factory_utils.get_held_base_pos_local is zero for
            # peg_insert), which is exactly what the task's own success test uses.
            depth = A["depth_mm"].astype(np.float64) / 1000.0
            lat = A["lateral_mm"].astype(np.float64) / 1000.0
            tip = priv[:, 7:10]
            v = np.linalg.norm(np.diff(tip, axis=0), axis=1) * 1000.0     # mm per control step
            rows.append({"tag": tag, "pair": pair["pair_index"], "member": member,
                         "T": int(len(depth)), "tilt": pair.get("tilt_requested_deg",
                                                                       pair.get("tilt")),
                         "depth_mm": depth * 1000.0, "lat_mm": lat * 1000.0, "speed": v})
    print("episodes", len(rows))
    T = min(r["T"] for r in rows)
    Tm = 150
    n = min(T, Tm)
    D = np.stack([r["depth_mm"][:n] for r in rows if r["T"] >= n])
    V = np.stack([r["speed"][:n - 1] for r in rows if r["T"] >= n])
    L = np.stack([r["lat_mm"][:n] for r in rows if r["T"] >= n])
    tilt = np.array([r["tilt"] if r["tilt"] is not None else np.nan
                     for r in rows if r["T"] >= n], float)
    print("using %d episodes x %d steps" % (len(D), n))
    prof = {}
    for k in range(0, n, 5):
        prof[k] = {"depth_p50": float(np.median(D[:, k])), "depth_p90": float(np.percentile(D[:, k], 90)),
                   "speed_p50": float(np.median(V[:, k])), "speed_p90": float(np.percentile(V[:, k], 90)),
                   "lat_p50": float(np.median(L[:, k]))}
    print(" step  depth_p50  depth_p90  speed_p50  speed_p90  lat_p50   (mm, mm/step)")
    for k in sorted(prof):
        p = prof[k]
        print("%5d %10.3f %10.3f %10.4f %10.4f %8.3f"
              % (k, p["depth_p50"], p["depth_p90"], p["speed_p50"], p["speed_p90"], p["lat_p50"]))
    # where is the arm slow AND deep
    SLOW = 0.05          # mm per control step
    DEEP = 0.3           # mm of insertion along the bore axis
    slow = V < SLOW
    deep = D[:, :-1] > DEEP
    ok = slow & deep
    first = [int(np.argmax(o)) if o.any() else -1 for o in ok]
    counts = ok.sum(1)
    rep = {"n_episodes": int(len(D)), "n_steps": int(n),
           "criteria": {"slow_mm_per_step": SLOW, "deep_mm": DEEP},
           "contact_and_slow_steps": {"mean": float(counts.mean()), "p10": float(np.percentile(counts, 10)),
                                      "p50": float(np.median(counts)), "p90": float(np.percentile(counts, 90)),
                                      "min": int(counts.min()), "max": int(counts.max())},
           "first_contact_slow_step": (lambda ff: {"p10": float(np.percentile(ff, 10)),
                                                   "p50": float(np.median(ff)),
                                                   "p90": float(np.percentile(ff, 90)),
                                                   "n_found": int(len(ff))})(
               [f for f in first if f >= 0] or [-1]),
           "depth_max_mm": {"p50": float(np.median(D.max(1))), "p90": float(np.percentile(D.max(1), 90)),
                            "max": float(D.max())},
           "depth_by_tilt": {},
           "profile": prof,
           "speed_all": {"p50": float(np.median(V)), "p25": float(np.percentile(V, 25)),
                         "p75": float(np.percentile(V, 75))}}
    for lo, hi in ((0.0, 1.5), (1.5, 3.0), (3.0, 5.0)):
        m = np.isfinite(tilt) & (tilt >= lo) & (tilt < hi)
        if m.any():
            rep["depth_by_tilt"]["%.1f-%.1f" % (lo, hi)] = {
                "n": int(m.sum()), "depth_max_p50": float(np.median(D[m].max(1))),
                "contact_slow_steps_p50": float(np.median(counts[m])),
                "speed_p50": float(np.median(V[m]))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase_structure.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("contact_and_slow_steps", "first_contact_slow_step",
                                          "depth_max_mm", "depth_by_tilt", "speed_all")}, indent=1))
    print("WROTE", OUT / "phase_structure.json")


if __name__ == "__main__":
    main()
