#!/usr/bin/env python3
"""B3a - policy-data adaptation path (runs only when Track A data exists).

This script is deliberately conservative:

* It never writes to Stage 0.  The adapted ensemble is a NEW file under Track B.
* It refuses to train if the policy dataset has no finite supervision for a target.
* It reports friction / taper / chamfer (and full policy success) as
  NOT IDENTIFIABLE unless a direct label exists.  Those quantities are not
  targets of the Stage-0 ensemble and cannot be recovered from its 77 features.

If no policy dataset is present, it writes a NOT_RUN report with the exact
blocker and an identifiability table.  That is the expected state until Track A
publishes pi0.5 Shadow Mode trajectories.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4_common as C  # noqa: E402

CLEARANCE_UM = 300.0
TARGET_NAMES = ("clearance", "tilt", "contact")
PHYSICAL_QUANTITIES = ("gap", "clearance", "tilt", "contact", "friction", "taper", "chamfer")


def identifiability():
    return {
        "gap": {"status": "IDENTIFIABLE", "reason": "gap is the radial clearance label y_clearance"},
        "clearance": {"status": "IDENTIFIABLE", "reason": "y_clearance exists in Stage 0 and policy GT"},
        "tilt": {"status": "IDENTIFIABLE", "reason": "y_tilt exists in Stage 0 and policy GT"},
        "contact": {"status": "IDENTIFIABLE", "reason": "y_contact is derived from measured force"},
        "friction": {"status": "NOT_IDENTIFIABLE",
                     "reason": "no friction label in Stage 0; force response is confounded by clearance/taper"},
        "taper": {"status": "NOT_IDENTIFIABLE",
                  "reason": "taper is not a Stage-0 target and is not observable in the 77 features"},
        "chamfer": {"status": "NOT_IDENTIFIABLE",
                    "reason": "chamfer is not a Stage-0 target and is not observable in the 77 features"},
    }


def load_policy(path):
    if not os.path.exists(path):
        return None
    d = np.load(path, allow_pickle=True)
    if "x_cur" not in d.files:
        return None
    X = np.concatenate([d["x_cur"], d["x_hist"], d["x_seq"]], axis=1).astype(np.float64)
    Y = np.stack([d["y_clearance"], d["y_tilt"], d["y_contact"]], axis=1).astype(np.float64)
    split = d["split"].astype(str)
    env = d["env_id"].astype(str)
    return {"d": d, "X": X, "Y": Y, "split": split, "env": env}


def fit_adapted(base_obj, X, Y):
    from sklearn.neural_network import MLPRegressor
    members = []
    for m in base_obj["members"]:
        mu = np.asarray(m["mu"], np.float32)
        sd = np.asarray(m["sd"], np.float32)
        model = m["model"]
        # Continue the existing optimizer state on the policy train rows; the
        # Stage-0 file itself is untouched.
        model.warm_start = True
        model.max_iter = 400
        model.fit((X - mu) / sd, Y)
        members.append({"model": model, "mu": mu, "sd": sd})
    return {"members": members, "hidden": base_obj.get("hidden", (64, 64))}


def predict(obj, X):
    preds = []
    for m in obj["members"]:
        z = (np.asarray(X, np.float32) - np.asarray(m["mu"], np.float32)) / np.asarray(m["sd"], np.float32)
        preds.append(m["model"].predict(z))
    preds = np.stack(preds, 0)
    return preds.mean(0), preds.std(0)


def metrics(base_obj, adapt_obj, pol, mask):
    out = {}
    for name, obj in (("stage0_before", base_obj), ("adapted", adapt_obj)):
        mu, sd = predict(obj, pol["X"][mask])
        Y = pol["Y"][mask]
        err_c = mu[:, 0] * CLEARANCE_UM - Y[:, 0] * CLEARANCE_UM
        out[name] = {
            "n": int(mask.sum()),
            "clearance_mae_um": float(np.mean(np.abs(err_c))),
            "clearance_rmse_um": float(np.sqrt(np.mean(err_c ** 2))),
            "clearance_bias_um": float(np.mean(err_c)),
            "tilt_mae_deg": float(np.mean(np.abs(mu[:, 1] - Y[:, 1]))),
            "contact_mae": float(np.mean(np.abs(np.clip(mu[:, 2], 0, 1) * 2.0 - Y[:, 2] * 2.0))),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy-data", default=os.path.join(C.POLICY_DIR, "dataset.npz"))
    ap.add_argument("--out", default=os.path.join(C.TRACKB, "adaptation.json"))
    args = ap.parse_args()
    C.ensure_trackb()
    ident = identifiability()
    pol = load_policy(args.policy_data)
    base = C.load_ensemble()
    report = {
        "schema": "m4.trackb.b3a_adaptation.v1",
        "stage": "M4.0-TrackB",
        "status": "NOT_RUN",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy_data": os.path.relpath(args.policy_data, C.REPO),
        "policy_data_exists": pol is not None,
        "identifiability": ident,
        "stage0_checkpoint": {"path": os.path.relpath(C.ENSEMBLE_C, C.REPO),
                              "sha256": C.sha256_file(C.ENSEMBLE_C),
                              "preserved": True},
        "required_physical_quantities": list(PHYSICAL_QUANTITIES),
        "reason": None,
    }
    if pol is None:
        report["reason"] = ("Track A pi0.5 Shadow Mode policy dataset is absent; "
                            "B3a cannot be evaluated without deployment-policy supervision. "
                            "B3b protocol alignment was run instead.")
        C.write_json(args.out, report)
        print(json.dumps(report, indent=1)[:4000])
        return
    tr = pol["split"] == "train"
    va = pol["split"] == "val"
    if not tr.any() or not va.any():
        report["reason"] = "policy dataset needs both split=train and split=val rows"
        C.write_json(args.out, report)
        print(json.dumps(report, indent=1)[:4000])
        return
    finite = np.all(np.isfinite(pol["Y"]), axis=1)
    tr = tr & finite
    va = va & finite
    if tr.sum() < 20 or va.sum() < 10:
        report["reason"] = ("insufficient finite supervision: train=%d val=%d; "
                            "refusing to fabricate adaptation" % (tr.sum(), va.sum()))
        C.write_json(args.out, report)
        print(json.dumps(report, indent=1)[:4000])
        return
    # Test rows are never used.
    adapt = fit_adapted(base, pol["X"][tr], pol["Y"][tr])
    with open(os.path.join(C.TRACKB, "ensemble_C_policy_adapted.pkl"), "wb") as f:
        pickle.dump(adapt, f)
    report["status"] = "PASS"
    report["metrics_val"] = metrics(base, adapt, pol, va)
    report["metrics_train"] = metrics(base, adapt, pol, tr)
    report["identifiability"]["friction"] = {
        "status": "NOT_IDENTIFIABLE",
        "reason": "no friction label; do not infer from force alone",
    }
    report["identifiability"]["taper"] = {
        "status": "NOT_IDENTIFIABLE",
        "reason": "no taper label; do not infer from force alone",
    }
    report["identifiability"]["chamfer"] = {
        "status": "NOT_IDENTIFIABLE",
        "reason": "no chamfer label; do not infer from force alone",
    }
    C.write_json(args.out, report)
    print(json.dumps(report, indent=1)[:6000])


if __name__ == "__main__":
    main()
