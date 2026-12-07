#!/usr/bin/env python3
"""M4.1 G12 - aggregate the identifiability probes into two SEPARATE verdicts.

  1. physical_response_distinguishable : is the same action sequence under different friction
     physically separable (wrench, sliding), with effect sizes and dispersions?
  2. belief_identifiable              : do the FROZEN Stage-0 belief outputs (mu_um clearance,
     sigma_um, contact_level) separate the friction levels?  The belief has no friction output
     channel, so the expected answer is FAIL - this script measures it instead of assuming it.

Everything is computed from the frozen-ensemble outputs recorded by g12_probe.py; nothing is
trained or fitted (the only "read-out" used is a leave-one-level-out nearest-centroid, reported
as a separability diagnostic, not as a trained model).

  python g12_aggregate.py --out-dir <results/M4_1/factory_variants>
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

import variant_common as V

K_LO, K_HI = 11, 30          # fixed control-step window used for every level
PHYS_FEATS = ["f_norm", "f_axial", "f_radial", "d_depth_mm", "d_lat_mm", "depth_mm", "lateral_mm"]
BELIEF_FEATS = ["mu_um", "sigma_um", "contact_level"]
N_PERM = 4000


def cohen_d(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp <= 0:
        return None if np.allclose(a.mean(), b.mean()) else float(np.sign(b.mean() - a.mean()) * 1e3)
    return float((b.mean() - a.mean()) / sp)


def eta_squared(groups):
    allv = np.concatenate(groups)
    gm = allv.mean()
    ss_tot = float(np.sum((allv - gm) ** 2))
    if ss_tot <= 0:
        return 0.0
    ss_b = float(sum(len(g) * (g.mean() - gm) ** 2 for g in groups))
    return ss_b / ss_tot


def perm_test(groups, n_perm=N_PERM, seed=7):
    rng = np.random.default_rng(seed)
    obs = eta_squared(groups)
    allv = np.concatenate(groups)
    sizes = [len(g) for g in groups]
    cnt = 0
    for _ in range(n_perm):
        idx = rng.permutation(len(allv))
        pos = 0
        gs = []
        for s in sizes:
            gs.append(allv[idx[pos:pos + s]])
            pos += s
        if eta_squared(gs) >= obs:
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)


def loo_sample_nearest_centroid(X, y):
    """Leave-ONE-SAMPLE-out nearest centroid (separability diagnostic, not a trained model).

    Samples of one level are consecutive control steps and therefore strongly autocorrelated,
    so this is an optimistic upper bound on separability, not a generalisation estimate.
    """
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    levels = sorted(set(y))
    n = len(y)
    correct = 0
    for i in range(n):
        cents = {lv: Z[(y == lv) & (np.arange(n) != i)].mean(axis=0) for lv in levels}
        d = {lv: float(np.linalg.norm(Z[i] - c)) for lv, c in cents.items()}
        pred = min(d, key=d.get)
        correct += int(pred == y[i])
    return correct / n if n else None


def linear_readout(X, y, train_levels=(0.30, 0.50, 0.75)):
    """Least-squares friction read-out on standardised features.

    Fit ONLY on the training-split friction levels, evaluate on the held-out val/test levels.
    This is a feasibility diagnostic (a 1-D linear read-out, no model/head is trained or saved);
    it answers "is friction decodable from these features at all, and would it transfer to
    levels that were never seen".
    """
    tr = np.isin(y, list(train_levels))
    if tr.sum() < 4:
        return {"mae": None, "held_out": {}, "note": "not enough training-level samples"}
    mu = X[tr].mean(axis=0)
    sd = X[tr].std(axis=0) + 1e-9
    Z = (X - mu) / sd
    A = np.column_stack([np.ones(int(tr.sum())), Z[tr]])
    coef, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
    held = {}
    for lv in sorted(set(y) - set(train_levels)):
        m = y == lv
        pred = np.column_stack([np.ones(int(m.sum())), Z[m]]) @ coef
        held[str(lv)] = {"true_mu": float(lv),
                         "pred_mu_mean": round(float(pred.mean()), 4),
                         "pred_mu_std": round(float(pred.std()), 4),
                         "abs_error": round(abs(float(pred.mean()) - float(lv)), 4)}
    mae = float(np.mean([v["abs_error"] for v in held.values()])) if held else None
    return {"mae": None if mae is None else round(mae, 4), "held_out": held,
            "train_levels": list(train_levels),
            "note": "1-D linear least-squares read-out, fitted on train levels only, no model "
                    "training and nothing is deployed"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    reg = json.load(open(os.path.join(out, "registry.json"), encoding="utf-8"))
    levels = reg["variant_axis"]["levels"]

    data = {}
    for f in sorted(glob.glob(os.path.join(out, "g12", "FR*.npz"))):
        eid = os.path.basename(f)[:-4]
        d = np.load(f)
        data[eid] = d
    rep = {}
    for e in reg["environments"]:
        rep.setdefault(e["friction"], e["env_id"])
    used = [mu for mu in levels if rep[mu] in data]
    report = {"schema": "m4_1.g12.identifiability.v1", "generated_unix": V.time.time(),
              "levels": used, "window_k": [K_LO, K_HI],
              "envs": {str(mu): rep[mu] for mu in used}, "gates": {}, "tables": {}}
    if len(used) < 2:
        report["overall_status"] = "BLOCKED"
        V.write_json(os.path.join(out, "g12_identifiability.json"), report)
        print("BLOCKED: need at least two levels")
        return

    def win(d, name):
        return np.asarray(d[name][K_LO:K_HI + 1], float)

    # ------------------------------------------------------------- physical response table
    phys = []
    for mu in used:
        d = data[rep[mu]]
        rec = {"friction": mu, "env_id": rep[mu]}
        for name in ("f_norm", "f_axial", "f_radial", "depth_mm", "lateral_mm",
                     "d_depth_mm", "d_lat_mm"):
            x = win(d, name)
            rec[name] = {"mean": round(float(x.mean()), 5), "std": round(float(x.std()), 5)}
        rec["contact_slide_total_mm"] = round(
            float(np.asarray(d["slide_contact_mm"], float).sum()), 5)
        rec["peak_force_n"] = round(float(np.max(np.asarray(d["f_norm"], float))), 5)
        rec["n_contact_steps"] = int(np.asarray(d["contact"], bool).sum())
        rec["belief_mu_um_mean"] = round(float(win(d, "belief_mu_um").mean()), 4)
        rec["belief_sigma_um_mean"] = round(float(win(d, "belief_sigma_um").mean()), 4)
        rec["belief_contact_level_mean"] = round(float(win(d, "belief_contact_level").mean()), 4)
        rec["belief_within_range_frac"] = round(
            float(np.asarray(d["belief_within_train_range"], bool).mean()), 4)
        rec["belief_n_out_of_range_mean"] = round(
            float(np.asarray(d["belief_n_out_of_range"], float).mean()), 3)
        rec["belief_max_abs_z_max"] = round(float(np.max(np.asarray(d["belief_max_abs_z"], float))), 2)
        phys.append(rec)
    report["tables"]["per_level"] = phys

    # ------------------------------------------------------------- separability statistics
    def build_matrix(feats, kind):
        rows, labels = [], []
        for mu in used:
            d = data[rep[mu]]
            if kind == "physical":
                for k in range(K_LO, K_HI + 1):
                    rows.append([float(d["f_norm"][k]), float(d["f_axial"][k]),
                                 float(d["f_radial"][k]), float(d["d_depth_mm"][k]),
                                 float(d["d_lat_mm"][k]), float(d["depth_mm"][k]),
                                 float(d["lateral_mm"][k])])
                    labels.append(mu)
            else:
                for k in range(K_LO, K_HI + 1):
                    rows.append([float(d["belief_mu_um"][k]), float(d["belief_sigma_um"][k]),
                                 float(d["belief_contact_level"][k])])
                    labels.append(mu)
        return np.asarray(rows, float), np.asarray(labels, float)

    def stats_block(X, labels, names, kind):
        groups = [X[labels == mu] for mu in used]
        per = {}
        lo, hi = min(used), max(used)
        for j, nm in enumerate(names):
            a = X[labels == lo][:, j]
            b = X[labels == hi][:, j]
            d = cohen_d(a, b)
            eta, p = perm_test([g[:, j] for g in groups])
            per[nm] = {"cohen_d_lo_vs_hi": None if d is None else round(d, 4),
                       "mean_lo": round(float(a.mean()), 5), "mean_hi": round(float(b.mean()), 5),
                       "sd_lo": round(float(a.std()), 5), "sd_hi": round(float(b.std()), 5),
                       "eta_squared": round(eta, 5), "perm_p": p}
        acc = loo_sample_nearest_centroid(X, labels)
        readout = linear_readout(X, labels)
        return {"per_feature": per, "loo_sample_accuracy": acc,
                "loo_sample_note": "leave-one-sample-out nearest centroid; samples within a level "
                                   "are autocorrelated, so this is an optimistic separability "
                                   "bound, not a generalisation estimate",
                "linear_readout": readout,
                "n_samples": int(len(labels)), "n_levels": len(used), "chance": 1.0 / len(used)}

    Xp, yp = build_matrix(PHYS_FEATS, "physical")
    phys_stats = stats_block(Xp, yp, PHYS_FEATS, "physical")
    report["tables"]["physical_separability"] = phys_stats

    Xb, yb = build_matrix(BELIEF_FEATS, "belief")
    belief_stats = stats_block(Xb, yb, BELIEF_FEATS, "belief")
    report["tables"]["belief_separability"] = belief_stats

    # ------------------------------------------------------------- verdicts
    def summarise_gate(stats, label):
        dmax = max((abs(v["cohen_d_lo_vs_hi"]) for v in stats["per_feature"].values()
                    if v["cohen_d_lo_vs_hi"] is not None), default=0.0)
        pmin = min(v["perm_p"] for v in stats["per_feature"].values())
        mae = stats["linear_readout"]["mae"]
        ok = bool(dmax >= 1.0 and pmin < 0.01 and mae is not None and mae <= 0.2)
        return {"PASS": ok, "max_abs_cohen_d": round(dmax, 4), "min_perm_p": pmin,
                "linear_readout_mae_mu": mae,
                "loo_sample_accuracy": stats["loo_sample_accuracy"],
                "chance": stats["chance"],
                "criterion": "max |Cohen d| (min vs max level) >= 1.0 AND permutation p < 0.01 "
                             "AND held-out-level linear friction read-out MAE <= 0.2 (mu units)"}

    phys_gate = summarise_gate(phys_stats, "physical")
    report["gates"]["physical_response_distinguishable"] = phys_gate
    phys_pass = phys_gate["PASS"]

    belief_gate = summarise_gate(belief_stats, "belief")
    belief_pass = belief_gate["PASS"]
    report["gates"]["belief_identifiable"] = {
        **belief_gate,
        "contact_level_used_as_friction": False,
        "note": ("contact_level is a contact STATE output and is never interpreted as a friction "
                 "estimate; it participates only as one of the three belief outputs in the "
                 "separability test."),
    }

    # ------------------------------------------------------------- feasibility (no training)
    report["tables"]["friction_head_feasibility"] = {
        "protocol": ("1-D linear least-squares read-out of the friction coefficient from each "
                     "feature set, fitted ONLY on the training friction levels (0.30/0.50/0.75) "
                     "and evaluated on the never-seen val/test levels (0.15/1.00/1.25). This is a "
                     "feasibility judgement, not a trained head and nothing is deployed; the "
                     "actual limited adaptation needs the main controller's approval."),
        "physical_wrench_slide": phys_stats["linear_readout"],
        "belief_outputs": belief_stats["linear_readout"],
        "conclusion": ("physical features decode friction on unseen levels; the frozen belief "
                       "outputs do not"
                       if (phys_stats["linear_readout"]["mae"] is not None
                           and phys_stats["linear_readout"]["mae"] <= 0.2
                           and (belief_stats["linear_readout"]["mae"] is None
                                or belief_stats["linear_readout"]["mae"] > 0.2))
                       else "see the two read-out blocks"),
    }

    belief_ok = report["gates"]["belief_identifiable"]["PASS"]
    report["c_group_decision"] = {
        "status": "ALLOWED_TO_PROCEED" if (phys_pass and belief_ok) else "BLOCKED",
        "reason": ("physical response is separable but the frozen belief cannot identify friction"
                   if (phys_pass and not belief_ok) else
                   "physical response not separable" if not phys_pass else
                   "belief outputs separate friction levels"),
        "minimum_missing_capabilities": [
            "a friction output channel in the physical belief (current outputs: clearance_um, "
            "tilt_deg, contact_level - none is a friction coefficient)",
            "friction supervision labels collected in our own friction-known Factory variants "
            "(the 30 environments of this registry provide the labels)",
            "one limited adaptation pass on the training-split friction levels (0.30/0.50/0.75) "
            "with evaluation on the disjoint val (1.00) and test (0.15/1.25) levels "
            "(the only adaptation path allowed by the inventory; NOT performed here)",
        ],
    }
    report["overall_status"] = ("PASS" if (phys_pass and belief_ok) else
                                "FAIL" if not phys_pass else
                                "C_BLOCKED")
    V.write_json(os.path.join(out, "g12_identifiability.json"), report)
    print("PHYS " + json.dumps(report["gates"]["physical_response_distinguishable"], indent=1))
    print("BELIEF " + json.dumps(report["gates"]["belief_identifiable"], indent=1))
    print("C_GROUP " + json.dumps(report["c_group_decision"], indent=1))
    print("OVERALL " + report["overall_status"])


if __name__ == "__main__":
    main()
