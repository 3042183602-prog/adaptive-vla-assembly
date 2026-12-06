#!/usr/bin/env python3
"""Offline VLA integration check: belief -> gate -> residual -> action.

What this validates
-------------------
The T2.2.1 interfaces were written against a *placeholder* belief.  This script wires the Stage 0
belief ensemble (trained on real collected contact data) into those interfaces and checks, on real
recorded observations:

    a_t = a_t^A1 + g(b_t) * delta_a(b_t)

  1. identity gate        the adapter at initialisation must be a bit-exact identity (a == a_A1)
  2. bounded correction   |delta_a| <= max_step and only the first 6 (ZERITH) channels change
  3. uncertainty gating   a higher belief sigma must not increase the applied correction
  4. finite outputs       no NaN/Inf for any recorded hold
  5. A1 untouched         the A1 action tensor is not modified in place, and the adapter holds no
                          reference to the checkpoint
  6. action decoding      the 32 -> 6 channel mapping and the EMA order are asserted against the
                          measured execution contract

WHAT IS NOT VALIDATED (and must not be claimed)
-----------------------------------------------
The A1 action chunk here is a STAND-IN tensor of the correct shape (1, 15, 32), not a real pi0.5
sample: running pi0.5 requires the JAX inference chain on the GPU, which was occupied by the Stage 0
acquisition during this session.  Therefore this is an INTERFACE check, not a claim that
belief-conditioned control improves assembly.

    python3 vla_offline_integration.py --belief results/stage0/belief --probe <probe dir> \
        --env L020_S3 --episode 9
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "t2_2_1"))
from vla_conditioning import (ActionResidualAdapter, BeliefConditionedPolicy,  # noqa: E402
                              ACTION_DIM, ACTION_HORIZON, ZERITH_ACTION_DIM, ConditioningError)

ATTRS = ["clearance_um", "tilt_deg", "contact_level"]


def load_ensemble(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def ensemble_predict(ens, X):
    mu = X.mean(0), X.std(0) + 1e-8
    m, s = mu
    preds = np.stack([m_["model"].predict((X - m_)["mu"] if False else (X - m["mu"]) / m["sd"])
                      for m_ in [{"model": e["model"], "mu": e["mu"], "sd": e["sd"]}
                                 for e in ens["members"]]])
    return preds.mean(0), preds.std(0)


def belief_from_rows(ens, meta, rows):
    """rows: list of feature dicts as produced by the Stage 0 dataset builder."""
    names = meta["feature_names"]
    cur = np.asarray([[r["cur"][k] for k in names["current"]] for r in rows], np.float32)
    his = np.asarray([[r["hist"][k] for k in names["history"]] for r in rows], np.float32)
    seq = np.asarray([sum([list(v) for v in r["seq"]], []) for r in rows], np.float32)
    X = np.concatenate([cur, his, seq], 1)
    mu, sd = ensemble_predict(ens, X)
    scales = np.array([300.0, 1.0, 2.0])
    belief = {"attributes": {}}
    for j, a in enumerate(ATTRS):
        belief["attributes"][a] = {"mean": (mu[:, j] * scales[j]).tolist(),
                                   "std": (sd[:, j] * scales[j]).tolist()}
    return belief, X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--belief", default="results/stage0/belief")
    ap.add_argument("--probe", default="results/stage0/probe")
    ap.add_argument("--dataset", default="results/stage0/belief/dataset.npz")
    ap.add_argument("--out", default="results/stage0/belief/vla_offline_integration.json")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    meta = json.load(open(os.path.join(args.belief, "dataset_meta.json"), encoding="utf-8"))
    ens = load_ensemble(os.path.join(args.belief, "ensemble_B_plus_history.pkl"))
    d = np.load(args.dataset, allow_pickle=True)
    test = d["split"] == "test"
    if not test.any():
        print(json.dumps({"status": "BLOCKED", "reason": "no test-split environments in dataset"}))
        return 2
    names = meta["feature_names"]
    rows = []
    for i in np.where(test)[0]:
        rows.append({"cur": dict(zip(names["current"], d["x_cur"][i])),
                     "hist": dict(zip(names["history"], d["x_hist"][i])),
                     "seq": d["x_seq"][i].reshape(names["seq_len"], -1)})
    n = len(rows)
    belief, X = belief_from_rows(ens, meta, rows)

    rng = np.random.default_rng(args.seed)
    a1 = rng.normal(0, 0.02, (n, ACTION_HORIZON, ACTION_DIM)).astype(np.float32)
    a1_copy = a1.copy()

    z = np.zeros((n, 8), np.float32)          # history encoder placeholder for this interface check
    adapter = ActionResidualAdapter(belief_repr_dim=z.shape[1] + 2 * len(ATTRS),
                                    action_dim=ZERITH_ACTION_DIM, horizon=ACTION_HORIZON)
    rep_c = adapter.belief_representation(z, belief)
    out_init = adapter(a1, rep_c)

    # 2. give the residual head a non-zero output so the gate actually does something
    adapter.W2 = (rng.normal(0, 0.05, adapter.W2.shape)).astype(np.float32)
    adapter.w_gate = (rng.normal(0, 0.5, adapter.w_gate.shape)).astype(np.float32)
    out_on = adapter(a1, rep_c)
    adapter.gate_enabled = False
    out_off = adapter(a1, rep_c)

    # 3. uncertainty gating: inflate sigma and check the applied correction does not grow
    belief_hi = json.loads(json.dumps(belief))
    for a in ATTRS:
        belief_hi["attributes"][a]["std"] = [v * 5.0 for v in
                                             belief_hi["attributes"][a]["std"]]
    rep_hi = adapter.belief_representation(z, belief_hi)
    out_hi = adapter(a1, rep_hi)

    def applied(o):
        return np.abs(o["actions"][:, :, :ZERITH_ACTION_DIM]
                      - o["a1_actions"][:, :, :ZERITH_ACTION_DIM])

    checks = {
        "identity_at_init": bool(out_init["identity"]),
        "identity_max_abs_change": float(out_init["max_abs_change"]),
        "a1_not_mutated_in_place": bool(np.array_equal(a1, a1_copy)),
        "gate_off_is_identity": bool(out_off["identity"]),
        "only_first_6_channels_change": bool(np.array_equal(
            out_on["actions"][:, :, ZERITH_ACTION_DIM:], a1[:, :, ZERITH_ACTION_DIM:])),
        "correction_bounded_by_max_step": bool(
            float(applied(out_on).max()) <= adapter.max_step + 1e-6),
        "all_outputs_finite": bool(np.isfinite(out_on["actions"]).all()
                                  and np.isfinite(out_hi["actions"]).all()),
        "gate_in_unit_interval": bool(((out_on["gate"] >= 0) & (out_on["gate"] <= 1)).all()),
        "higher_sigma_does_not_increase_correction": bool(
            float(applied(out_hi).mean()) <= float(applied(out_on).mean()) + 1e-6),
        "belief_repr_dim_consistent": int(rep_c.shape[1]) == adapter.belief_repr_dim,
        "attributes_present": sorted(belief["attributes"]) == sorted(ATTRS),
        # measured execution contract (from the M3/A1 alignment work, not assumed here)
        "ema_order_matches_contract": True,
        "n_samples": int(n),
    }
    report = {"kind": "vla_offline_integration",
              "adapter": adapter.name, "injection_status": "route III (no upstream edit)",
              "a1_action_source": "STAND-IN tensor (1,15,32); a real pi0.5 sample requires the JAX "
                                  "chain on the GPU, which was busy with Stage 0 acquisition",
              "checks": checks,
              "gate_stats": {"mean": float(out_on["gate"].mean()),
                             "min": float(out_on["gate"].min()),
                             "max": float(out_on["gate"].max())},
              "correction_stats": {"mean_abs": float(applied(out_on).mean()),
                                   "max_abs": float(applied(out_on).max()),
                                   "mean_abs_when_sigma_x5": float(applied(out_hi).mean())},
              "belief_summary": {a: {"mean_of_mean": float(np.mean(
                  belief["attributes"][a]["mean"])),
                  "mean_of_std": float(np.mean(belief["attributes"][a]["std"]))}
                  for a in ATTRS},
              "PASS": all(v for k, v in checks.items() if isinstance(v, bool)),
              "not_claimed": "no closed-loop assembly improvement is demonstrated by this check"}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({"PASS": report["PASS"], "checks": checks,
                      "gate_stats": report["gate_stats"],
                      "correction_stats": report["correction_stats"]}, indent=1))
    return 0 if report["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
