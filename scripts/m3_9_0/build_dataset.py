#!/usr/bin/env python3
"""M3.9.0 - build the sustained-contact multi-horizon dataset.

Targets (exact, deployable): delta fingertip position [mm] and delta fingertip rotation vector
[mrad] over H steps, from the arm's forward kinematics. Transitions are kept only when t and t+H lie
inside the SAME scripted phase, so a contact-probe transition never mixes probe response with the
descent.

Candidate environment hypotheses: theta_h in {(0,0), (3,0), (5,0)} degrees of yaw-free hole tilt
magnitude with zero azimuth, i.e. a fixed 3-candidate hypothesis set that is defined WITHOUT looking
at any episode's true tilt. The true per-episode tilt is stored as a label only.

Seed blocks: A = episodes 0-9 of every cell, B = episodes 10-19.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
RES = ROOT / "data" / "m3_9_0"
RAW = RES / "raw"
HORIZONS = (1, 2, 4, 8, 15)
PHASES_OF_INTEREST = ("contact_", "descend", "settle")
CANDIDATE_TILT_DEG = (0.0, 3.0, 5.0)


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


def load_episodes(stage="formal"):
    eps = []
    for d in sorted((RAW / stage).rglob("ep_*")):
        if not (d / "arrays.npz").exists():
            continue
        z = np.load(d / "arrays.npz")
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        eps.append({"id": "%s/ep%03d" % (m["cell"], m["episode_index"]), "meta": m,
                    "proprio": np.asarray(z["proprio"], np.float64),
                    "action": np.asarray(z["action"], np.float64),
                    "privileged": np.asarray(z["privileged"], np.float64),
                    "phase": np.asarray(z["phase"]).astype(str)})
    return eps


def phase_group(label):
    if label.startswith("contact"):
        return "contact"
    return label


def main():
    eps = load_episodes()
    if not eps:
        print("no episodes"); return
    summary = {"n_episodes": len(eps), "candidates_tilt_deg": list(CANDIDATE_TILT_DEG),
               "horizons": {},
               "per_cell": {}}
    for e in eps:
        c = e["meta"]["cell"]
        summary["per_cell"][c] = summary["per_cell"].get(c, 0) + 1
    # candidate hypotheses: 3 tilt magnitudes with zero azimuth, plus (for the strict test) the true
    # per-episode theta stored separately
    for H in HORIZONS:
        rows = {k: [] for k in ("X", "Y", "ep", "phase", "block", "tilt_true", "theta_true",
                                "cand", "t")}
        for ei, e in enumerate(eps):
            prop, act, priv, ph = e["proprio"], e["action"], e["privileged"], e["phase"]
            theta = np.asarray(e["meta"]["theta_true_alpha_deg"], float)
            mag = float(np.linalg.norm(theta))
            block = "A" if e["meta"]["episode_index"] < 10 else "B"
            n = len(prop)
            for t in range(n - H):
                if phase_group(ph[t]) != phase_group(ph[t + H]):
                    continue
                dp = (priv[t + H, 14:17] - priv[t, 14:17]) * 1000.0
                dr = rotvec(priv[t:t + 1, 17:21], priv[t + H:t + H + 1, 17:21])[0] * 1000.0
                base = np.concatenate([prop[t], act[t]])
                for ci, cand in enumerate(CANDIDATE_TILT_DEG):
                    rows["X"].append(np.concatenate([base, [cand, 0.0]]))
                    rows["Y"].append(np.concatenate([dp, dr]))
                    rows["ep"].append(ei)
                    rows["phase"].append(phase_group(ph[t]))
                    rows["block"].append(block)
                    rows["tilt_true"].append(mag)
                    rows["theta_true"].append(theta)
                    rows["cand"].append(ci)
                    rows["t"].append(t)
        blob = {k: np.asarray(v) for k, v in rows.items()}
        np.savez_compressed(RES / ("dataset_H%d.npz" % H), **blob)
        # ---- de-duplicated view with the TRUE per-episode tilt, used ONLY for the information
        # budget (Delta R2). The 3x candidate expansion makes theta statistically independent of the
        # realised response by construction (the same transition is relabelled with three thetas
        # while its outcome stays identical), so Delta R2 must be computed on this view instead.
        keep = blob["cand"] == 0
        true_theta = np.stack([blob["theta_true"][keep][:, 0],
                               blob["theta_true"][keep][:, 1]], 1)
        np.savez_compressed(
            RES / ("dataset_true_H%d.npz" % H),
            X=np.concatenate([blob["X"][keep][:, 0:36], true_theta], 1).astype(np.float32),
            Y=blob["Y"][keep].astype(np.float32), ep=blob["ep"][keep],
            phase=blob["phase"][keep], block=blob["block"][keep],
            tilt=blob["tilt_true"][keep].astype(np.float32), t=blob["t"][keep])
        # ---- de-duplicated view with the TRUE per-episode tilt, used ONLY for the information
        # budget (Delta R2). Keeping the 3x candidate expansion would make theta statistically
        # independent of the realised response by construction, because the same transition is
        # relabelled with three different thetas while its outcome stays the same.
        keep = blob["cand"] == 0                     # one copy of every transition
        true_theta = np.stack([blob["theta_true"][keep][:, 0], blob["theta_true"][keep][:, 1]], 1)
        np.savez_compressed(RES / ("dataset_true_H%d.npz" % H),
                            X=np.concatenate([blob["X"][keep][:, 0:36], true_theta], 1).astype(np.float32),
                            Y=blob["Y"][keep].astype(np.float32), ep=blob["ep"][keep],
                            phase=blob["phase"][keep], block=blob["block"][keep],
                            tilt=blob["tilt_true"][keep].astype(np.float32),
                            t=blob["t"][keep])
        summary["horizons"][str(H)] = {
            "rows_total": int(len(blob["X"])),
            "rows_per_candidate": int(len(blob["X"]) / len(CANDIDATE_TILT_DEG)),
            "by_phase": {p: int((blob["phase"] == p).sum() / len(CANDIDATE_TILT_DEG))
                         for p in np.unique(blob["phase"])},
            "by_block": {b: int((blob["block"] == b).sum() / len(CANDIDATE_TILT_DEG))
                         for b in ("A", "B")},
            "Y_std": blob["Y"].std(0).tolist()}
        print("H=%2d rows/episodes-candidate=%5d phases=%s"
              % (H, len(blob["X"]) // len(CANDIDATE_TILT_DEG),
                 summary["horizons"][str(H)]["by_phase"]))
    (RES / "dataset_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("WROTE", RES)


if __name__ == "__main__":
    main()
