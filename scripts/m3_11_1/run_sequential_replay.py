#!/usr/bin/env python3
"""M3.11.1 Task 5 - strict online-order causal replay of the belief updater.

Each test episode is replayed in temporal order.  At every step the updater may only see what
already happened: the observation obtained at or before t, the innovations whose prediction was
made at t-h with h <= t, and the belief state carried from t-1.  Nothing is smoothed, nothing is
looked up from the future, and the privileged angle is carried alongside purely to score the
replay afterwards.

The records written here are what generate_plots.py and verify_gate.py consume.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import belief_lib as L

RES = L.RES
UPD_THRESHOLD_DEG = 0.01     # a posterior move smaller than this is not a real update
METHODS = ("C_history", "D_innovation", "G_full_innovation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=str(RES / "predictions" / "belief_predictions.npz"))
    ap.add_argument("--out", default=str(RES / "results" / "sequential_replay.json"))
    ap.add_argument("--rec", default=str(RES / "predictions" / "replay_records.npz"))
    a = ap.parse_args()
    P = np.load(a.pred, allow_pickle=True)
    rep = {"per_direction": {}, "update_threshold_deg": UPD_THRESHOLD_DEG}
    rec_store = {}
    for direction in ("A_to_B", "B_to_A"):
        lens = P["%s|seqlen" % direction]
        gt = P["%s|theta_gt_seq" % direction]
        scale = dict(zip(("C_history", "D_innovation", "G_full_innovation"),
                         P["%s|cal_scale" % direction]))
        obs = P["%s|theta_obs" % direction]
        S0 = P["%s|S0" % direction]
        n_ep = len(lens)
        d = {"n_episodes": int(n_ep), "methods": {}}
        # Observer reference: the belief never moves after initialisation
        moved_obs = np.zeros(n_ep, int)
        d["methods"]["B_observer"] = {
            "steps_with_valid_evidence": 0,
            "steps_with_no_evidence": int(n_ep),
            "steps_with_posterior_move": 0,
            "fraction_steps_moved": 0.0,
            "mean_posterior_step_deg": 0.0,
            "mean_longest_static_run": float(np.mean(lens) - 1),
            "cov90_trajectory": None,
            "entropy_trajectory": None,
            "gate_mean": 0.0,
        }
        rec_store["%s|B_observer|mu" % direction] = np.repeat(
            obs[:, None, :], int(np.max(lens)), 1).astype(np.float32)
        for m in METHODS:
            mu = P["%s|%s|test_mu" % (direction, m)]
            fac = float(np.sqrt(scale[m]))
            s0 = np.maximum(P["%s|%s|test_s0_raw" % (direction, m)] * fac, 0.02)
            s1 = np.maximum(P["%s|%s|test_s1_raw" % (direction, m)] * fac, 0.02)
            rho = P["%s|%s|test_rho_raw" % (direction, m)]
            gate = P["%s|%s|test_gate" % (direction, m)]
            step_moves, cov90_t, ent_t, gate_t = [], [], [], []
            moved = np.zeros(n_ep, int)
            static_runs = []
            for i in range(n_ep):
                T = int(lens[i])
                dmu = np.linalg.norm(np.diff(mu[i, :T], axis=0), axis=1)
                step_moves.append(float(np.mean(dmu)))
                mv = (dmu > UPD_THRESHOLD_DEG).sum()
                moved[i] = mv
                run, best = 0, 0
                for k, v in enumerate(dmu):
                    if v <= UPD_THRESHOLD_DEG:
                        run += 1; best = max(best, run)
                    else:
                        run = 0
                static_runs.append(best + 1)
                S = L.cov_mat(s0[i, :T], s1[i, :T], rho[i, :T])
                cv = L.interior_coverage(mu[i, :T], S, gt[i, :T], 0.90)
                cov90_t.append(cv["joint"])
                sign, logdet = np.linalg.slogdet(S)
                ent_t.append(float(np.mean(0.5 * logdet + np.log(2 * np.pi * np.e))))
                gate_t.append(float(np.mean(gate[i, :T])))
            d["methods"][m] = {
                "steps_with_valid_evidence": int(lens.sum() - n_ep),
                "mean_posterior_step_deg": float(np.mean(step_moves)),
                "steps_with_posterior_move": int(moved.sum()),
                "fraction_steps_moved": float(moved.sum() / (lens.sum() - n_ep)),
                "mean_longest_static_run": float(np.mean(static_runs)),
                "cov90_trajectory": cov90_t,
                "entropy_trajectory": ent_t,
                "gate_mean": float(np.mean(gate_t)),
            }
            rec_store["%s|%s|mu" % (direction, m)] = mu.astype(np.float32)
            rec_store["%s|%s|s0" % (direction, m)] = s0.astype(np.float32)
            rec_store["%s|%s|s1" % (direction, m)] = s1.astype(np.float32)
            rec_store["%s|%s|rho" % (direction, m)] = rho.astype(np.float32)
            rec_store["%s|%s|gate" % (direction, m)] = gate.astype(np.float32)
        rec_store["%s|theta_gt_seq" % direction] = gt.astype(np.float32)
        rec_store["%s|theta_obs" % direction] = obs.astype(np.float32)
        rec_store["%s|length" % direction] = lens
        rec_store["%s|episode" % direction] = P["%s|episode" % direction]
        # how much of the trajectory carries new evidence at all (information, not just steps)
        d["evidence_events"] = {
            "note": "one contiguous evidence block per episode; the innovations are a single "
                    "strongly autocorrelated measurement, not repeated independent observations",
            "mean_static_run_observer": float(np.mean([int(x) - 1 for x in lens])),
        }
        rep["per_direction"][direction] = d
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    np.savez_compressed(a.rec, **rec_store)
    for direction, d in rep["per_direction"].items():
        print(direction)
        for m, v in d["methods"].items():
            print("  %-20s moves=%6d (%.3f)  mean steps/dir %.5f deg  static-run %.1f"
                  % (m, v["steps_with_posterior_move"], v["fraction_steps_moved"],
                     v["mean_posterior_step_deg"], v["mean_longest_static_run"]))
    print("WROTE", out, "and", a.rec)


if __name__ == "__main__":
    main()
