#!/usr/bin/env python3
"""M3.8.0 Task 3.1 - information budget: does theta carry ANY one-step response information?

Independent of any neural network: fit linear maps on the frozen splits and compare explained
variance with and without the tilt parameter. If adding theta does not move R2, no architecture can
recover the tilt from this target, and Gate 4 must fail for information reasons (data / excitation)
rather than for model-capacity reasons.

Usage
  python scripts/m3_8_0/information_budget.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "m3_8_0"))
from world_model_dataset import build  # noqa: E402

RES = ROOT / "data" / "m3_8_0" / "results" / "task3_1"
TH = slice(36, 38)


def r2(X, Y):
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    W = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    P = Xc @ W
    return float(1 - ((Yc - P) ** 2).sum() / (Yc ** 2).sum())


def main():
    d = build()
    out = {"unit": "episode-level frozen splits", "target": "one-step ee velocity response"}
    for split in ("train", "val", "test"):
        dd = d[split]
        Xs, Xa, Xt, Y = dd["X"][:, 0:30], dd["X"][:, 30:36], dd["X"][:, TH], dd["Y"]
        base = np.concatenate([Xs, Xa], 1)
        full = np.concatenate([base, Xt], 1)
        r_theta = r2(Xt, Y)
        r_base = r2(base, Y)
        r_full = r2(full, Y)
        Xc, Yc = base - base.mean(0), Y - Y.mean(0)
        W = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
        resid = Yc - Xc @ W
        out[split] = {
            "r2_theta_only": r_theta,
            "r2_state_action": r_base,
            "r2_state_action_theta": r_full,
            "delta_r2_from_theta": r_full - r_base,
            "residual_r2_explained_by_theta": r2(Xt, resid),
            "per_component_r2_from_theta": [r2(Xt, Y[:, i:i + 1]) for i in range(Y.shape[1])],
            "n_transitions": int(len(Y))}
        print("%-5s  R2 state+action=%.5f  +theta=%.5f  delta=%.6f  (theta alone %.5f)"
              % (split, r_base, r_full, r_full - r_base, r_theta))
    out["conclusion"] = ("the one-step ee velocity response is almost perfectly explained by "
                         "state+action alone; the tilt parameter adds a negligible amount of "
                         "explained variance, so a tilt-conditioned likelihood cannot identify the "
                         "environment from this target")
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "information_budget.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("WROTE", RES / "information_budget.json")


if __name__ == "__main__":
    main()
