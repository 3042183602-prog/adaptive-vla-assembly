#!/usr/bin/env python3
"""M4.1 G12 - aggregate the identifiability probes into two SEPARATE verdicts.

  1. physical_response_distinguishable : is the same action sequence under different friction
     physically separable (wrench, sliding), with effect sizes and dispersions?
  2. belief_identifiable              : can the FROZEN Stage-0 belief outputs (mu_um clearance
     mean, sigma_um, contact_level) identify the friction level?  The belief has no friction
     output channel, so the expected answer is FAIL - this script measures it.

Nothing is trained.  The only decoder used is a 1-D least-squares read-out fitted on the
training-split friction levels (0.30/0.50/0.75) and evaluated on the never-seen val/test levels
(0.15/1.00/1.25); it is a feasibility estimate, not a model and nothing is deployed.

  python g12_aggregate.py --out-dir <results/M4_1/factory_variants>
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

import variant_common as V

K_LO, K_HI = 11, 17          # slide-in window: first contact for every level is k=11
TRAIN_LEVELS = (0.30, 0.50, 0.75)
PHYS_FEATS = ["f_norm", "f_axial", "f_radial", "depth_mm", "lateral_mm", "d_depth_mm",
              "d_lat_mm"]
BELIEF_FEATS = ["belief_mu_um", "belief_sigma_um", "belief_contact_level"]
N_PERM = 4000
PHYS_MAE_MAX = 0.25          # mu units; a quarter of the 0.15..1.25 span
BELIEF_MU_VALID_UM = (0.0, 1000.0)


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
    return float(sum(len(g) * (g.mean() - gm) ** 2 for g in groups)) / ss_tot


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


def spearman(xs, ys):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    if len(xs) < 3 or np.allclose(xs, xs[0]) or np.allclose(ys, ys[0]):
        return None
    rx = np.argsort(np.argsort(xs)).astype(float) - (len(xs) - 1) / 2.0
    ry = np.argsort(np.argsort(ys)).astype(float) - (len(ys) - 1) / 2.0
    den = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / den) if den > 0 else None


def readout_1d(values, levels):
    """Least-squares mu = a + b*x fitted on TRAIN_LEVELS, evaluated on held-out levels."""
    x = np.asarray(values, float)
    y = np.asarray(levels, float)
    tr = np.isin(y, list(TRAIN_LEVELS))
    ho = ~tr
    if tr.sum() < 2 or ho.sum() < 1:
        return {"mae": None, "held_out": {}, "fit": None}
    A = np.column_stack([np.ones(int(tr.sum())), x[tr]])
    coef, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
    out = {}
    for lv in sorted(set(y[ho])):
        m = y == lv
        pred = coef[0] + coef[1] * x[m]
        out[str(lv)] = {"true_mu": float(lv), "pred_mu": round(float(pred.mean()), 4),
                        "abs_error": round(abs(float(pred.mean()) - float(lv)), 4)}
    mae = float(np.mean([v["abs_error"] for v in out.values()]))
    return {"mae": round(mae, 4), "held_out": out,
            "fit": {"intercept": round(float(coef[0]), 6), "slope": round(float(coef[1]), 6)},
            "train_levels": list(TRAIN_LEVELS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    reg = json.load(open(os.path.join(out, "registry.json"), encoding="utf-8"))
    levels = reg["variant_axis"]["levels"]
    rep = {}
    for e in reg["environments"]:
        rep.setdefault(e["friction"], e["env_id"])

    data = {}
    for f in sorted(glob.glob(os.path.join(out, "g12", "FR*.npz"))):
        data[os.path.basename(f)[:-4]] = np.load(f)
    used = [mu for mu in levels if rep[mu] in data]
    report = {"schema": "m4_1.g12.identifiability.v1", "generated_unix": V.time.time(),
              "levels": used, "slide_window_k": [K_LO, K_HI],
              "envs": {str(mu): rep[mu] for mu in used}, "gates": {}, "tables": {}}
    if len(used) < 2:
        report["overall_status"] = "BLOCKED"
        V.write_json(os.path.join(out, "g12_identifiability.json"), report)
        print("BLOCKED: need at least two levels")
        return

    # ------------------------------------------------------------------ per-level table
    table = []
    for mu in used:
        d = data[rep[mu]]
        w = lambda name: np.asarray(d[name][K_LO:K_HI + 1], float)
        contact = np.asarray(d["contact"], bool)
        depth_all = np.asarray(d["depth_mm"], float)
        lat_all = np.asarray(d["lateral_mm"], float)
        fn_all = np.asarray(d["f_norm"], float)
        mu_all = np.asarray(d["belief_mu_um"], float)
        fc = int(np.argmax(contact)) if contact.any() else None
        table.append({
            "friction": float(mu), "env_id": rep[mu],
            "n_contact_steps": int(contact.sum()), "first_contact_k": fc,
            "f_norm": {"mean": round(float(w("f_norm").mean()), 4), "std": round(float(w("f_norm").std()), 4)},
            "f_axial": {"mean": round(float(w("f_axial").mean()), 4), "std": round(float(w("f_axial").std()), 4)},
            "f_radial": {"mean": round(float(w("f_radial").mean()), 4), "std": round(float(w("f_radial").std()), 4)},
            "depth_mm": {"mean": round(float(w("depth_mm").mean()), 4), "std": round(float(w("depth_mm").std()), 4)},
            "lateral_mm": {"mean": round(float(w("lateral_mm").mean()), 4), "std": round(float(w("lateral_mm").std()), 4)},
            "d_depth_mm": {"mean": round(float(w("d_depth_mm").mean()), 4), "std": round(float(w("d_depth_mm").std()), 4)},
            "d_lat_mm": {"mean": round(float(w("d_lat_mm").mean()), 4), "std": round(float(w("d_lat_mm").std()), 4)},
            "contact_slide_total_mm": round(float(np.asarray(d["slide_contact_mm"], float).sum()), 4),
            "peak_force_n": round(float(fn_all.max()), 4),
            "max_depth_mm": round(float(depth_all.max()), 4),
            "min_lateral_mm": round(float(lat_all.min()), 4),
            "belief_mu_um": {"mean": round(float(w("belief_mu_um").mean()), 2),
                             "std": round(float(w("belief_mu_um").std()), 2)},
            "belief_sigma_um": {"mean": round(float(w("belief_sigma_um").mean()), 2),
                                "std": round(float(w("belief_sigma_um").std()), 2)},
            "belief_contact_level": {"mean": round(float(w("belief_contact_level").mean()), 4),
                                     "std": round(float(w("belief_contact_level").std()), 4)},
            "belief_within_train_range_fraction": round(
                float(np.asarray(d["belief_within_train_range"], bool).mean()), 4),
            "belief_mu_in_physical_range_fraction": round(
                float(np.mean((mu_all >= BELIEF_MU_VALID_UM[0]) & (mu_all <= BELIEF_MU_VALID_UM[1]))), 4),
            "belief_max_abs_z_max": round(float(np.max(np.asarray(d["belief_max_abs_z"], float))), 2),
        })
    report["tables"]["per_level"] = table

    # ------------------------------------------------------------------ step-level separability
    def step_matrix(feats):
        rows, labels = [], []
        for mu in used:
            d = data[rep[mu]]
            for k in range(K_LO, K_HI + 1):
                rows.append([float(d[f][k]) for f in feats])
                labels.append(float(mu))
        return np.asarray(rows, float), np.asarray(labels, float)

    def step_stats(X, y, names):
        groups = [X[y == mu] for mu in used]
        per = {}
        lo, hi = min(used), max(used)
        for j, nm in enumerate(names):
            a, b = X[y == lo][:, j], X[y == hi][:, j]
            dlt = cohen_d(a, b)
            eta, p = perm_test([g[:, j] for g in groups])
            per[nm] = {"cohen_d_lo_vs_hi": None if dlt is None else round(dlt, 4),
                       "mean_lo": round(float(a.mean()), 5), "mean_hi": round(float(b.mean()), 5),
                       "sd_lo": round(float(a.std()), 5), "sd_hi": round(float(b.std()), 5),
                       "eta_squared": round(eta, 5), "perm_p": p}
        return per

    Xp, yp = step_matrix(PHYS_FEATS)
    phys_step = step_stats(Xp, yp, PHYS_FEATS)
    Xb, yb = step_matrix(BELIEF_FEATS)
    belief_step = step_stats(Xb, yb, BELIEF_FEATS)
    report["tables"]["step_level"] = {"physical": phys_step, "belief": belief_step,
                                      "n_samples_per_level": K_HI - K_LO + 1,
                                      "note": "consecutive control steps are autocorrelated; the "
                                              "permutation p is a within-trajectory diagnostic"}

    # ------------------------------------------------------------------ level-level read-out
    phys_scalars = {
        "insertion_rate_fc_to_fc6_mm_per_step": [
            (float(np.asarray(data[rep[mu]]["depth_mm"], float)[17]
                   - np.asarray(data[rep[mu]]["depth_mm"], float)[12]) / 5.0) for mu in used],
        "depth_at_fc_plus_3_mm": [float(np.asarray(data[rep[mu]]["depth_mm"], float)[14]) for mu in used],
        "mouth_contact_force_n": [
            float(max(np.asarray(data[rep[mu]]["f_norm"], float)[11],
                      np.asarray(data[rep[mu]]["f_norm"], float)[12])) for mu in used],
        "mean_force_slide_n": [float(np.mean(np.asarray(data[rep[mu]]["f_norm"], float)[K_LO:K_HI + 1]))
                               for mu in used],
        "contact_slide_total_mm": [float(np.asarray(data[rep[mu]]["slide_contact_mm"], float).sum())
                                   for mu in used],
        "peak_force_n": [float(np.max(np.asarray(data[rep[mu]]["f_norm"], float))) for mu in used],
    }
    belief_scalars = {
        "belief_mu_um_mean_slide": [float(np.mean(np.asarray(data[rep[mu]]["belief_mu_um"], float)[K_LO:K_HI + 1]))
                                    for mu in used],
        "belief_sigma_um_mean_slide": [float(np.mean(np.asarray(data[rep[mu]]["belief_sigma_um"], float)[K_LO:K_HI + 1]))
                                       for mu in used],
        "belief_mu_um_at_fc_plus_3": [float(np.asarray(data[rep[mu]]["belief_mu_um"], float)[14])
                                      for mu in used],
    }
    read_phys = {k: readout_1d(v, used) for k, v in phys_scalars.items()}
    read_belief = {k: readout_1d(v, used) for k, v in belief_scalars.items()}
    for k, v in phys_scalars.items():
        read_phys[k]["spearman_mu_vs_value"] = (
            None if spearman(used, v) is None else round(spearman(used, v), 4))
    for k, v in belief_scalars.items():
        read_belief[k]["spearman_mu_vs_value"] = (
            None if spearman(used, v) is None else round(spearman(used, v), 4))
    report["tables"]["level_scalars"] = {
        "values": {"physical": {k: [round(x, 6) for x in v] for k, v in phys_scalars.items()},
                   "belief": {k: [round(x, 3) for x in v] for k, v in belief_scalars.items()}},
        "readout_1d": {"physical": read_phys, "belief": read_belief},
    }

    # ------------------------------------------------------------------ verdicts
    dmax = max((abs(v["cohen_d_lo_vs_hi"]) for v in phys_step.values()
                if v["cohen_d_lo_vs_hi"] is not None), default=0.0)
    pmin = min(v["perm_p"] for v in phys_step.values())
    best_phys_mae = min((v["mae"] for v in read_phys.values() if v["mae"] is not None), default=None)
    best_phys_rho = max((abs(v["spearman_mu_vs_value"]) for v in read_phys.values()
                         if v["spearman_mu_vs_value"] is not None), default=0.0)
    phys_pass = bool(best_phys_mae is not None and best_phys_mae <= PHYS_MAE_MAX
                     and best_phys_rho >= 0.9)
    report["gates"]["physical_response_distinguishable"] = {
        "PASS": phys_pass,
        "best_held_out_readout_mae_mu": best_phys_mae, "mae_threshold": PHYS_MAE_MAX,
        "best_abs_spearman_mu_vs_scalar": round(best_phys_rho, 4),
        "carried_by": [k for k, v in read_phys.items()
                       if v["mae"] is not None and v["mae"] <= PHYS_MAE_MAX],
        "max_abs_cohen_d_step_level": round(dmax, 4), "min_perm_p_step_level": pmin,
        "step_level_note": ("the 7-step slide window is averaged over a large depth range, so the "
                            "6-group permutation test is underpowered there; the level-level "
                            "scalars (insertion rate, depth at a fixed control step) carry the "
                            "separation"),
        "criterion": ("a monotone friction relation over all six levels (|Spearman| >= 0.9) AND a "
                      "1-D friction read-out fitted on the training levels reaches held-out MAE "
                      "<= %.2f mu" % PHYS_MAE_MAX),
    }

    valid_frac = min(t["belief_mu_in_physical_range_fraction"] for t in table)
    cl_std = max(t["belief_contact_level"]["std"] for t in table)
    best_belief_mae = min((v["mae"] for v in read_belief.values() if v["mae"] is not None),
                          default=None)
    best_belief_rho = max((abs(v["spearman_mu_vs_value"]) for v in read_belief.values()
                           if v["spearman_mu_vs_value"] is not None), default=0.0)
    belief_pass = bool(best_belief_mae is not None and best_belief_mae <= PHYS_MAE_MAX
                       and best_belief_rho >= 0.9 and valid_frac >= 0.5 and cl_std > 0.0)
    report["gates"]["belief_identifiable"] = {
        "PASS": belief_pass,
        "best_held_out_readout_mae_mu": best_belief_mae, "mae_threshold": PHYS_MAE_MAX,
        "best_abs_spearman_mu_vs_output": round(best_belief_rho, 4),
        "output_in_physical_range_fraction_min": valid_frac,
        "contact_level_std_max": round(cl_std, 5),
        "criterion": ("a 1-D friction read-out from the belief outputs fitted on train levels must "
                      "reach held-out MAE <= %.2f mu, the belief mu must stay in a physically "
                      "meaningful clearance range (0..1000 um) for >= 50%% of steps, "
                      "contact_level must not be constant, and the output must be monotone in "
                      "friction (|Spearman| >= 0.9)" % PHYS_MAE_MAX),
        "contact_level_used_as_friction": False,
        "note": ("contact_level is a contact STATE output and is never interpreted as a friction "
                 "estimate."),
    }

    # ------------------------------------------------------------------ feasibility note
    report["tables"]["friction_head_feasibility"] = {
        "protocol": ("1-D least-squares friction read-out fitted on the training levels "
                     "(0.30/0.50/0.75) and evaluated on the never-seen levels (0.15/1.00/1.25). "
                     "Feasibility judgement only: no head is trained, nothing is deployed, and the "
                     "real adaptation needs the main controller's approval."),
        "physical_best": {"scalar": min(read_phys, key=lambda k: (read_phys[k]["mae"] is None,
                                                                  read_phys[k]["mae"] or 9e9)),
                          "readout": min((v for v in read_phys.values() if v["mae"] is not None),
                                         key=lambda v: v["mae"])},
        "belief_best": {"scalar": min(read_belief, key=lambda k: (read_belief[k]["mae"] is None,
                                                                  read_belief[k]["mae"] or 9e9)),
                        "readout": min((v for v in read_belief.values() if v["mae"] is not None),
                                       key=lambda v: v["mae"])},
        "conclusion": ("physical wrench/slide features carry decodable friction information on "
                       "unseen levels; the frozen belief outputs do not (and are out of their "
                       "physical range), so a friction head would have to be added, not read out"
                       if phys_pass and not belief_pass else "see the two readout blocks"),
    }

    belief_ok = belief_pass
    report["c_group_decision"] = {
        "status": "ALLOWED_TO_PROCEED" if (phys_pass and belief_ok) else "BLOCKED",
        "reason": ("physical response is separable but the frozen belief cannot identify friction"
                   if (phys_pass and not belief_ok) else
                   "physical response not separable" if not phys_pass else
                   "belief outputs identify friction"),
        "minimum_missing_capabilities": [
            "a friction output channel in the physical belief (current outputs: clearance_um, "
            "tilt_deg, contact_level - none is a friction coefficient)",
            "friction supervision labels from our friction-known Factory variants (the 30 "
            "environments of this registry provide them)",
            "one limited adaptation pass on the training-split friction levels (0.30/0.50/0.75) "
            "with evaluation on the disjoint val (1.00) and test (0.15/1.25) levels (the only "
            "adaptation path allowed by the inventory; NOT performed here)",
        ],
    }
    report["overall_status"] = ("PASS" if (phys_pass and belief_ok) else
                                "FAIL" if not phys_pass else "C_BLOCKED")
    V.write_json(os.path.join(out, "g12_identifiability.json"), report)
    print("PHYS " + json.dumps(report["gates"]["physical_response_distinguishable"], indent=1))
    print("BELIEF " + json.dumps(report["gates"]["belief_identifiable"], indent=1))
    print("FEAS " + json.dumps(report["tables"]["friction_head_feasibility"], indent=1))
    print("C_GROUP " + json.dumps(report["c_group_decision"], indent=1))
    print("OVERALL " + report["overall_status"])


if __name__ == "__main__":
    main()
