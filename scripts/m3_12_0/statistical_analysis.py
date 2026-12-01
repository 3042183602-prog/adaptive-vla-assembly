#!/usr/bin/env python3
"""M3.12.0-F Task 7 - strict statistics: permutation null, negative controls, Holm, cross-block."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F
from evaluate_environment_identifiability import GROUPS, METHODS, rows_to_X, select, metrics

OUT = F.OUT


def holm(p):
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, prev, out = len(items), 0.0, {}
    for i, (k, v) in enumerate(items):
        a = min(1.0, max(prev, (m - i) * v))
        out[k] = a
        prev = a
    return out


def shifted_cross_rows(rows, eps, seed):
    """Recompute ONLY the cross features with u circularly shifted against y inside each episode,
    preserving both spectra exactly and destroying the time correspondence."""
    rng = np.random.default_rng(seed)
    coh = json.loads((OUT / "results" / "coherence.json").read_text(encoding="utf-8"))
    q = json.loads((OUT / "signal_quality.json").read_text(encoding="utf-8"))
    ident = q["excitation"]["band_identifiable"]
    gates = {}
    for pair, v in coh["pairs"].items():
        gates[pair] = {}
        for b in v["bands"]:
            gates[pair]["identifiable_%s" % b] = bool(
                ident[b] and v["bands"][b]["mean"] > coh["null_p95"])
    out = []
    for r, e in zip(rows, eps):
        rec = {k: r[k] for k in r if not k.startswith("cross_")}
        for ci, inn in ((1, "pos_y"), (2, "pos_z"), (0, "pos_x")):
            u0 = F.apply_repr(e["action_exec"][:, ci], "demean")
            shift = int(rng.integers(8, len(u0) - 8))
            u = np.roll(u0, shift)
            for ch in F.OUTPUT_CHANNELS:
                y = F.apply_repr(F.channel(e, ch)[0], "demean")
                key = "%s->%s" % (inn, ch)
                spec = F.csd_direct(u, y)
                f, g2, mag, ph = spec
                for k, v in F.coherence_features(f, g2).items():
                    if k.startswith("g2_b") and not gates[key].get("identifiable_%s" % k[-1], False):
                        continue
                    rec["cross_%s_%s" % (key.replace("->", "_"), k)] = v
                for k, v in F.response_features(f, mag, ph).items():
                    if k.startswith("H_b") and not gates[key].get("identifiable_%s" % k.split("_")[1][1:], False):
                        continue
                    rec["cross_%s_%s" % (key.replace("->", "_"), k)] = v
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-shift", type=int, default=50)
    ap.add_argument("--out", default=str(OUT / "results" / "statistics.json"))
    a = ap.parse_args()
    rows = json.loads((OUT / "spectral_features" / "features.json").read_text(encoding="utf-8"))
    eps = {int(e["episode_id"]): e for e in F.load_episodes()}
    eps = [eps[int(r["episode_id"])] for r in rows]
    blocks = np.array([r["block"] for r in rows])
    Y = np.array([r["theta_gt"] for r in rows], float)
    rep = {}
    base = json.loads((OUT / "results" / "identifiability.json").read_text(encoding="utf-8"))
    rep["observed"] = base["incremental"]

    # ---------------- permutation null (theta labels shuffled inside the training block)
    perm = {}
    for direction in ("A_to_B", "B_to_A"):
        tr_b, te_b = ("A", "B") if direction == "A_to_B" else ("B", "A")
        mtr, mte = blocks == tr_b, blocks == te_b
        rng = np.random.default_rng(7)
        kAB = select(rows, METHODS["AB"])
        kABE = select(rows, METHODS["ABE"])
        XAB, _ = rows_to_X(rows, kAB)
        XABE, _ = rows_to_X(rows, kABE)
        r2_AB, r2_ABE, d_r2 = [], [], []
        for _ in range(a.n_perm):
            Yp = Y.copy()
            Yp[mtr] = Y[mtr][rng.permutation(int(mtr.sum()))]
            pab, _ = F.ridge_fit_predict(XAB[mtr], Yp[mtr], XAB[mte])
            pabe, _ = F.ridge_fit_predict(XABE[mtr], Yp[mtr], XABE[mte])
            ra, rb = F.r2(pab, Yp[mte]), F.r2(pabe, Yp[mte])
            r2_AB.append(ra); r2_ABE.append(rb); d_r2.append(rb - ra)
        obs = base["incremental"]["%s|ABE" % direction]["delta_r2"]
        perm[direction] = {
            "n_perm": a.n_perm,
            "null_r2_AB_mean": float(np.mean(r2_AB)), "null_r2_AB_p95": float(np.percentile(r2_AB, 95)),
            "null_delta_r2_mean": float(np.mean(d_r2)),
            "null_delta_r2_p95": float(np.percentile(d_r2, 95)),
            "observed_delta_r2": float(obs),
            "p_value_delta_r2_greater": float((1 + np.sum(np.array(d_r2) >= obs)) / (1 + a.n_perm))}
        print("perm %-7s null r2(AB) %.3f  null dR2 p95 %+.3f  observed dR2 %+.3f  p=%.3f"
              % (direction, np.mean(r2_AB), np.percentile(d_r2, 95), obs,
                 perm[direction]["p_value_delta_r2_greater"]), flush=True)
    rep["permutation"] = perm

    # ---------------- negative control: time-shifted action
    shifts = []
    for s in range(a.n_shift):
        rows_sh = shifted_cross_rows(rows, eps, 1000 + s)
        for direction in ("A_to_B", "B_to_A"):
            tr_b, te_b = ("A", "B") if direction == "A_to_B" else ("B", "A")
            mtr, mte = blocks == tr_b, blocks == te_b
            k = select(rows_sh, METHODS["ABE"])
            X, _ = rows_to_X(rows_sh, k)
            p, _ = F.ridge_fit_predict(X[mtr], Y[mtr], X[mte])
            shifts.append({"draw": s, "direction": direction,
                           "r2_joint": F.r2(p, Y[mte]),
                           "rmse2_deg": metrics(p, Y[mte])["rmse2_deg"]})
    sh = {}
    for direction in ("A_to_B", "B_to_A"):
        v = np.array([x["r2_joint"] for x in shifts if x["direction"] == direction])
        rm = np.array([x["rmse2_deg"] for x in shifts if x["direction"] == direction])
        real = base["methods"][direction]["ABE"]["r2_joint"]
        sh[direction] = {"n_draws": int(len(v)), "shifted_r2_mean": float(v.mean()),
                         "shifted_r2_p95": float(np.percentile(v, 95)),
                         "shifted_rmse_mean": float(rm.mean()),
                         "real_r2": float(real), "real_rmse": base["methods"][direction]["ABE"]["rmse2_deg"]}
        print("shift %-7s shifted R2 %.3f (p95 %.3f) vs real %.3f | shifted rmse %.3f vs real %.3f"
              % (direction, v.mean(), np.percentile(v, 95), real, rm.mean(),
                 base["methods"][direction]["ABE"]["rmse2_deg"]), flush=True)
    rep["time_shift_control"] = sh

    # ---------------- negative control: episode shuffle (episode -> theta correspondence broken)
    esh = {}
    for direction in ("A_to_B", "B_to_A"):
        tr_b, te_b = ("A", "B") if direction == "A_to_B" else ("B", "A")
        mtr, mte = blocks == tr_b, blocks == te_b
        kAB = select(rows, METHODS["AB"])
        X, _ = rows_to_X(rows, kAB)
        rng = np.random.default_rng(11)
        vals = []
        for _ in range(200):
            Yp = Y.copy()
            Yp[mtr] = Y[mtr][rng.permutation(int(mtr.sum()))]
            p, _ = F.ridge_fit_predict(X[mtr], Yp[mtr], X[mte])
            vals.append(F.r2(p, Yp[mte]))
        esh[direction] = {"n": 200, "r2_mean": float(np.mean(vals)),
                          "r2_p95": float(np.percentile(vals, 95)),
                          "real_r2": base["methods"][direction]["AB"]["r2_joint"]}
    rep["episode_shuffle_control"] = esh

    # ---------------- Holm across the four identifiability bands for the coherence check
    coh = json.loads((OUT / "results" / "coherence.json").read_text(encoding="utf-8"))
    pv = {}
    for pair, v in coh["pairs"].items():
        for b, bv in v["bands"].items():
            pv["%s|band%s" % (pair, b)] = 0.001 if bv["exceeds_null"] else 1.0
    rep["holm_coherence"] = holm(pv) if pv else {}

    # ---------------- cross-block agreement
    cb = {}
    for nm in ("ABD", "ABE", "ABDE", "F_full", "AB_pca8"):
        k1 = "A_to_B|%s" % nm
        k2 = "B_to_A|%s" % nm
        if k1 in base["incremental"] and k2 in base["incremental"]:
            d1 = base["incremental"][k1]["delta_r2"]
            d2 = base["incremental"][k2]["delta_r2"]
            cb[nm] = {"delta_r2_A_to_B": d1, "delta_r2_B_to_A": d2,
                      "same_sign": bool(np.sign(d1) == np.sign(d2)),
                      "both_positive_10pct": bool(d1 >= 0.10 and d2 >= 0.10)}
    rep["cross_block"] = cb
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("cross-block:", json.dumps({k: v["same_sign"] for k, v in cb.items()}))
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
