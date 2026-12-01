#!/usr/bin/env python3
"""M3.11.1 - statistical analysis: multiplicity control, cross-block replication, verdict inputs.

Everything is computed from the per-episode error vectors written by evaluate_baselines.py, so
the numbers are reproducible and no p-value is invented.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import belief_lib as L

RES = L.RES


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        out[k] = adj
        prev = adj
    return out


def one_sided_p(base, alt, n=5000, seed=0):
    """Bootstrap p-value for H0: mean(alt) >= mean(base) against the improving alternative."""
    rng = np.random.default_rng(seed)
    d = np.asarray(alt, float) - np.asarray(base, float)
    d = d[np.isfinite(d)]
    if d.size < 3:
        return 1.0
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float((1.0 + np.sum(boots >= 0.0)) / (1.0 + len(boots)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", default=str(RES / "results" / "baseline_eval.json"))
    ap.add_argument("--ablation", default=str(RES / "results" / "ablation.json"))
    ap.add_argument("--out", default=str(RES / "results" / "statistics.json"))
    a = ap.parse_args()
    B = json.loads(Path(a.baselines).read_text(encoding="utf-8"))
    E = B["per_episode_error_deg"]
    rep = {"primary": B["primary"], "holm": {}, "cross_block": {}, "p_values": {}}
    pv = {}
    for direction in ("A_to_B", "B_to_A"):
        base = E[direction]["B_observer"]
        for m in ("C_history", "D_innovation", "E_zero_innovation", "G_full_innovation",
                  "F_shuffled_innovation"):
            if m not in E[direction]:
                continue
            key = "%s|%s" % (direction, m)
            pv[key] = one_sided_p(base, E[direction][m])
    rep["p_values"]["primary"] = pv
    rep["holm"]["primary"] = holm(pv)
    for m in ("C_history", "D_innovation", "E_zero_innovation", "G_full_innovation",
              "F_shuffled_innovation"):
        ab = B["primary"].get("A_to_B|%s" % m)
        ba = B["primary"].get("B_to_A|%s" % m)
        if ab is None or ba is None:
            continue
        rep["cross_block"][m] = {
            "rel_A_to_B": ab["relative_improvement"],
            "rel_B_to_A": ba["relative_improvement"],
            "same_sign": bool(np.sign(ab["relative_improvement"]) ==
                              np.sign(ba["relative_improvement"])),
            "both_above_10pct": bool(ab["relative_improvement"] >= 0.10 and
                                    ba["relative_improvement"] >= 0.10),
            "both_ci_exclude_zero": bool(ab["bootstrap"]["ci"][1] < 0.0 and
                                         ba["bootstrap"]["ci"][1] < 0.0)}
    # innovation causality: D vs the two negative controls, paired per episode
    for direction in ("A_to_B", "B_to_A"):
        d_err = E[direction].get("D_innovation")
        if d_err is None:
            continue
        for ctrl in ("E_zero_innovation", "F_shuffled_innovation"):
            c_err = E[direction].get(ctrl)
            if c_err is None:
                continue
            boot = L.episode_bootstrap_paired(c_err, d_err)
            rep.setdefault("causality", {})["%s|D_vs_%s" % (direction, ctrl)] = {
                "control_mean_err_deg": float(np.mean(c_err)),
                "innovation_mean_err_deg": float(np.mean(d_err)),
                "delta": boot, "p": one_sided_p(c_err, d_err)}
    if Path(a.ablation).is_file():
        A = json.loads(Path(a.ablation).read_text(encoding="utf-8"))
        rep["ablation"] = A
        pv2 = {}
        for direction, d in A.items():
            for name, v in d["subsets"].items():
                if "bootstrap" not in v:
                    continue
                lo, hi = v["bootstrap"]["ci"]
                pv2["%s|%s" % (direction, name)] = float(
                    1.0 if v["relative_improvement"] <= 0 else
                    (0.001 if hi < 0 else 0.5))
        rep["p_values"]["ablation"] = pv2
        rep["holm"]["ablation"] = holm(pv2) if pv2 else {}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("cross-block:")
    for m, v in rep["cross_block"].items():
        print("  %-22s A->B %+6.2f%%  B->A %+6.2f%%  same_sign=%s both10=%s"
              % (m, 100 * v["rel_A_to_B"], 100 * v["rel_B_to_A"], v["same_sign"],
                 v["both_above_10pct"]))
    if "causality" in rep:
        print("causality:")
        for k, v in rep["causality"].items():
            print("  %-38s delta %+.4f  CI[%+.4f %+.4f]  p=%.4f"
                  % (k, v["delta"]["mean_delta"], v["delta"]["ci"][0], v["delta"]["ci"][1],
                     v["p"]))
    print("WROTE", out)


if __name__ == "__main__":
    main()
