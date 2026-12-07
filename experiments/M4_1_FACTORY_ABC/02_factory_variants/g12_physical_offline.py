#!/usr/bin/env python3
"""M4.1 G12 - physical-response separability, computed OFFLINE from the recorded probes.

Why this file exists
--------------------
g12_probe.py records, inside one Isaac process per friction level, five things at once:
material, wrench, sliding, the 77-D online features, and the frozen belief outputs.
The FIRST three are already in the recorded probe files
(results/M4_1/factory_variants/friction_verification/FR*.json -> probes[0].rows[k].post),
which are exactly the G12 setting: same seed, same initial state, same 149-step frozen-PPO
action sequence, only the fixed-asset friction differs.

So the *physical* half of G12 is computable here without a simulator.  The *belief* half is
NOT: it needs online_belief_features.py + the frozen Stage-0 ensemble in a live Isaac process,
and this machine has no Isaac.  This script therefore emits ONLY the physical verdict and
explicitly leaves the belief verdict to g12_probe.py/g12_aggregate.py.

Statistics are copied verbatim from g12_aggregate.py (same Cohen d, same eta^2 permutation
test, same leave-one-sample-out nearest centroid, same held-out linear read-out, same PASS
criterion) so that the offline number is directly comparable to the in-sim number.

  python g12_physical_offline.py --out-dir <results/M4_1/factory_variants>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

K_LO, K_HI = 11, 30                    # same fixed control-step window as g12_aggregate.py
PHYS_FEATS = ["f_norm", "f_axial", "f_radial", "d_depth_mm", "d_lat_mm", "depth_mm", "lateral_mm"]
TRAIN_LEVELS = (0.30, 0.50, 0.75)
N_PERM = 4000


def cohen_d(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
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
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    levels = sorted(set(y))
    n = len(y)
    correct = 0
    for i in range(n):
        cents = {lv: Z[(y == lv) & (np.arange(n) != i)].mean(axis=0) for lv in levels}
        d = {lv: float(np.linalg.norm(Z[i] - c)) for lv, c in cents.items()}
        correct += int(min(d, key=d.get) == y[i])
    return correct / n if n else None


def linear_readout(X, y, train_levels=TRAIN_LEVELS):
    tr = np.isin(y, list(train_levels))
    if tr.sum() < 4:
        return {"mae": None, "held_out": {}, "note": "not enough training-level samples"}
    mu = X[tr].mean(axis=0); sd = X[tr].std(axis=0) + 1e-9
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
            "train_levels": list(train_levels)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    vdir = os.path.join(out, "friction_verification")

    # ---------------------------------------------------------------- load the recorded probes
    probes = {}
    for f in sorted(glob.glob(os.path.join(vdir, "FR*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        probes[d["env_id"]] = d
    if not probes:
        raise SystemExit("no FR*.json under " + vdir)

    per_env = {}
    for eid, d in probes.items():
        rows = d["probes"][0]["rows"]          # probe 0 = fixed open-loop reference replay
        n = len(rows)
        f_norm = np.zeros(n); f_ax = np.zeros(n); f_rad = np.zeros(n)
        depth = np.zeros(n); lat = np.zeros(n)
        lat_vec = np.zeros((n, 3)); contact = np.zeros(n, dtype=bool)
        for k, row in enumerate(rows):
            p = row["post"]
            f_norm[k] = p["contact_force_n"]; f_ax[k] = p["contact_force_axial_n"]
            f_rad[k] = p["contact_force_radial_n"]
            depth[k] = p["depth_mm"]; lat[k] = p["lateral_mm"]
            lat_vec[k] = p["lat_vec_mm"]; contact[k] = p["in_contact"]
        d_depth = np.zeros(n); d_lat = np.zeros(n)
        d_depth[1:] = depth[1:] - depth[:-1]
        d_lat[1:] = np.linalg.norm(lat_vec[1:] - lat_vec[:-1], axis=1)
        per_env[eid] = {
            "friction": float(d["friction"]), "split": d["split"],
            "f_norm": f_norm, "f_axial": f_ax, "f_radial": f_rad,
            "d_depth_mm": d_depth, "d_lat_mm": d_lat, "depth_mm": depth, "lateral_mm": lat,
            "contact": contact,
            "initial_state": d["reference_sequence"]["initial_state"],
            "action_sha256": d["reference_sequence"]["action_sha256"],
            "registry_seed": d.get("registry_seed"), "probe_seed": d.get("probe_seed"),
        }

    # ---------------------------------------------------------------- preconditions for the G12 claim
    action_shas = {v["action_sha256"] for v in per_env.values()}
    probe_seeds = {v["probe_seed"] for v in per_env.values()}
    registry_seeds = {(eid, v["registry_seed"]) for eid, v in per_env.items()}
    init_depths = [v["initial_state"]["depth_mm"] for v in per_env.values()]
    init_lats = [v["initial_state"]["lateral_mm"] for v in per_env.values()]
    init_holds = {tuple(np.round(v["initial_state"]["held_pos"], 9)) for v in per_env.values()}
    preconditions = {
        "same_action_sequence": {"n_distinct_action_sha256": len(action_shas),
                                 "pass": len(action_shas) == 1,
                                 "action_sha256": None if len(action_shas) > 1 else next(iter(action_shas))},
        "same_reset_seed": {
            "n_distinct_probe_seed": len(probe_seeds), "pass": len(probe_seeds) == 1,
            "probe_seed": None if len(probe_seeds) > 1 else next(iter(probe_seeds)),
            "note": ("probe_seed is the seed that drives the reset and is identical everywhere; "
                     "registry_seed is a per-environment identity field (G13) and is NOT expected to "
                     "match, so it is recorded separately below"),
            "registry_seeds_by_env": {eid: s for eid, s in sorted(registry_seeds)},
        },
        "matched_initial_state": {
            "depth_mm_spread": round(float(max(init_depths) - min(init_depths)), 9),
            "lateral_mm_spread": round(float(max(init_lats) - min(init_lats)), 9),
            "held_pos_bitwise_identical": len(init_holds) == 1,
            "pass": (max(init_depths) - min(init_depths) < 1e-6
                     and max(init_lats) - min(init_lats) < 1e-6 and len(init_holds) == 1),
        },
    }
    preconditions["all_pass"] = all(v["pass"] for k, v in preconditions.items() if isinstance(v, dict) and "pass" in v)

    # ---------------------------------------------------------------- one representative env per level
    rep = {}
    for eid, v in sorted(per_env.items()):
        rep.setdefault(v["friction"], eid)
    levels = sorted(rep)

    def win(env_rec, name):
        return np.asarray(env_rec[name][K_LO:K_HI + 1], float)

    # ---------------------------------------------------------------- per-level table
    per_level = []
    for mu in levels:
        v = per_env[rep[mu]]
        rec = {"friction": mu, "env_id": rep[mu], "split": v["split"]}
        for name in PHYS_FEATS:
            x = win(v, name)
            rec[name] = {"mean": round(float(x.mean()), 6), "std": round(float(x.std()), 6)}
        fwin = win(v, "f_norm")
        rec["peak_force_n"] = round(float(np.max(np.asarray(v["f_norm"], float))), 5)
        rec["peak_force_step"] = int(np.argmax(np.asarray(v["f_norm"], float)))
        rec["n_contact_steps_all"] = int(np.asarray(v["contact"], bool).sum())
        rec["n_contact_steps_window"] = int(np.asarray(win(v, "d_depth_mm") * 0 + v["contact"][K_LO:K_HI + 1], bool).sum())
        rec["contact_slide_total_mm"] = round(float(np.sum(v["d_depth_mm"][np.asarray(v["contact"], bool)])
                                                    + np.sum(v["d_lat_mm"][np.asarray(v["contact"], bool)])), 5)
        rec["max_depth_mm"] = round(float(np.max(v["depth_mm"])), 4)
        rec["min_lateral_mm"] = round(float(np.min(v["lateral_mm"])), 4)
        rec["final_depth_mm"] = round(float(v["depth_mm"][-1]), 4)
        per_level.append(rec)

    # ---------------------------------------------------------------- separability statistics
    def spearman(xs, ys):
        """Spearman rho with average ranks, no scipy."""
        def ranks(v):
            v = np.asarray(v, float)
            order = np.argsort(v, kind="mergesort")
            r = np.empty(len(v), float)
            i = 0
            while i < len(v):
                j = i
                while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                    j += 1
                r[order[i:j + 1]] = (i + j) / 2.0
                i = j + 1
            return r
        rx, ry = ranks(xs), ranks(ys)
        if rx.std() == 0 or ry.std() == 0:
            return None
        return float(np.corrcoef(rx, ry)[0, 1])

    def eval_window(lo_k, hi_k, label, note):
        """Apply g12_aggregate.py's exact criterion inside an arbitrary step window."""
        rx, ry = [], []
        for mu in levels:
            v = per_env[rep[mu]]
            for k in range(lo_k, hi_k + 1):
                rx.append([float(v[nm][k]) for nm in PHYS_FEATS])
                ry.append(mu)
        Xw = np.asarray(rx, float); yw = np.asarray(ry, float)
        gws = [Xw[yw == mu] for mu in levels]
        lo, hi = min(levels), max(levels)
        pf = {}
        for j, nm in enumerate(PHYS_FEATS):
            a = Xw[yw == lo][:, j]; b = Xw[yw == hi][:, j]
            d = cohen_d(a, b)
            eta, p = perm_test([g[:, j] for g in gws])
            pf[nm] = {"cohen_d_lo_vs_hi": None if d is None else round(d, 4),
                      "mean_lo": round(float(a.mean()), 6), "mean_hi": round(float(b.mean()), 6),
                      "sd_lo": round(float(a.std()), 6), "sd_hi": round(float(b.std()), 6),
                      "eta_squared": round(eta, 5), "perm_p": p}
        st = {"per_feature": pf,
              "loo_sample_accuracy": loo_sample_nearest_centroid(Xw, yw),
              "linear_readout": linear_readout(Xw, yw),
              "n_samples": int(len(yw)), "n_levels": len(levels), "chance": 1.0 / len(levels)}
        dmax = max((abs(v["cohen_d_lo_vs_hi"]) for v in pf.values()
                    if v["cohen_d_lo_vs_hi"] is not None), default=0.0)
        pmin = min(v["perm_p"] for v in pf.values())
        mae = st["linear_readout"]["mae"]
        gate = {"PASS": bool(dmax >= 1.0 and pmin < 0.01 and mae is not None and mae <= 0.2),
                "max_abs_cohen_d": round(dmax, 4), "min_perm_p": pmin,
                "linear_readout_mae_mu": mae,
                "loo_sample_accuracy": st["loo_sample_accuracy"], "chance": st["chance"]}
        # monotonic-trend view (this is the Stage-2 B2 claim, not the G12 criterion)
        depth_means = [float(np.mean(v["depth_mm"][lo_k:hi_k + 1])) for v in
                       (per_env[rep[mu]] for mu in levels)]
        rate = []
        for mu in levels:
            v = per_env[rep[mu]]
            k0 = max(lo_k, 1)
            rate.append(float((v["depth_mm"][hi_k] - v["depth_mm"][k0 - 1]) / (hi_k - k0 + 1)))
        st["monotonic_trend"] = {
            "spearman_mu_vs_mean_depth": spearman(levels, depth_means),
            "spearman_mu_vs_insertion_rate": spearman(levels, rate),
            "mean_depth_by_level": [round(x, 4) for x in depth_means],
            "insertion_rate_by_level": [round(x, 4) for x in rate],
            "note": ("monotonic ORDERING is a weaker requirement than G12's criterion; it is reported "
                     "to reconcile with STAGE2 B2, not to satisfy the gate"),
        }
        return {"window": [lo_k, hi_k], "label": label, "note": note, "gate": gate, "stats": st}

    # the prespecified gate window (g12_aggregate.py K_LO..K_HI)
    primary = eval_window(K_LO, K_HI, "g12_prespecified",
                          "K_LO..K_HI of g12_aggregate.py, fixed for every level")
    per_feature = primary["stats"]["per_feature"]
    stats = {"per_feature": per_feature,
             "loo_sample_accuracy": primary["stats"]["loo_sample_accuracy"],
             "loo_sample_note": ("leave-one-sample-out nearest centroid; samples within a level are "
                                 "autocorrelated, so this is an optimistic separability bound, not a "
                                 "generalisation estimate"),
             "linear_readout": primary["stats"]["linear_readout"],
             "n_samples": primary["stats"]["n_samples"], "n_levels": len(levels),
             "chance": primary["stats"]["chance"],
             "monotonic_trend": primary["stats"]["monotonic_trend"]}

    gate = dict(primary["gate"])
    gate["criterion"] = ("max |Cohen d| (min vs max level) >= 1.0 AND permutation p < 0.01 AND "
                         "held-out-level linear friction read-out MAE <= 0.2 (mu units)")

    # ---------------------------------------------------------------- window sensitivity
    # The gate window and the Stage-2 B1/B2 window are NOT the same window; quantify both so the
    # verdict cannot be mistaken for a window artefact (or hidden by one).
    first_contact = min(int(np.argmax(np.asarray(per_env[rep[mu]]["contact"], bool)))
                        for mu in levels) if any(per_env[rep[mu]]["contact"].any() for mu in levels) else 11
    windows = [
        (K_LO, K_HI, "g12_prespecified", "K_LO..K_HI of g12_aggregate.py, fixed for every level"),
        (11, 17, "stage2_sliding", "the narrow k=11..17 window STAGE2 B1/B2 quotes as 'the sliding period'"),
        (first_contact, first_contact + 6, "contact_onset",
         "contact onset .. +6 steps, anchored on the first step any level is in contact"),
        (20, 60, "insertion_and_bottom",
         "after the chamfer entry, through wall sliding and the blind-hole bottom impact"),
    ]
    window_sens = {}
    for lo_k, hi_k, label, note in windows:
        if label == "g12_prespecified":
            window_sens[label] = primary
        else:
            window_sens[label] = eval_window(lo_k, hi_k, label, note)
    sens_summary = {
        label: {"window": w["window"], "PASS": w["gate"]["PASS"],
                "max_abs_cohen_d": w["gate"]["max_abs_cohen_d"],
                "min_perm_p": w["gate"]["min_perm_p"],
                "linear_readout_mae_mu": w["gate"]["linear_readout_mae_mu"],
                "spearman_mu_vs_depth": w["stats"]["monotonic_trend"]["spearman_mu_vs_mean_depth"],
                "spearman_mu_vs_rate": w["stats"]["monotonic_trend"]["spearman_mu_vs_insertion_rate"]}
        for label, w in window_sens.items()
    }

    # ---------------------------------------------------------------- same-level replication check
    repl = {}
    by_level = {}
    for eid, v in per_env.items():
        by_level.setdefault(v["friction"], []).append(eid)
    for mu, ids in sorted(by_level.items()):
        if len(ids) < 2:
            continue
        a, b = sorted(ids)[0], sorted(ids)[1]
        va, vb = per_env[a], per_env[b]
        repl[str(mu)] = {
            "env_a": a, "env_b": b,
            "max_abs_diff_f_norm_n": round(float(np.max(np.abs(va["f_norm"] - vb["f_norm"]))), 9),
            "max_abs_diff_depth_mm": round(float(np.max(np.abs(va["depth_mm"] - vb["depth_mm"]))), 9),
            "max_abs_diff_lateral_mm": round(float(np.max(np.abs(va["lateral_mm"] - vb["lateral_mm"]))), 9),
            "note": ("same friction, different env instance: any difference is env-instance identity "
                     "(G13: same friction != different physical environment)"),
        }

    report = {
        "schema": "m4_1.g12.physical_offline.v1",
        "generated_unix": time.time(),
        "source": ("recomputed offline from results/M4_1/factory_variants/friction_verification/FR*.json "
                   "probes[0] (fixed open-loop reference replay); no simulator, no new rollout, no "
                   "change to the frozen policy/asset/success criterion"),
        "window_k": [K_LO, K_HI],
        "levels": levels,
        "envs": {str(mu): rep[mu] for mu in levels},
        "preconditions": preconditions,
        "tables": {"per_level": per_level, "physical_separability": stats,
                   "same_level_replication": repl,
                   "window_sensitivity": window_sens, "window_sensitivity_summary": sens_summary},
        "gates": {"physical_response_distinguishable": gate},
        "belief_identifiable": {
            "status": "NOT RUN (cannot be computed offline)",
            "reason": ("the frozen Stage-0 belief outputs (mu_um / sigma_um / contact_level) were never "
                       "recorded by the friction probes: g12_probe.py, which instantiates "
                       "online_belief_features.py + the Stage-0 ensemble inside the Isaac process, is the "
                       "only recorder of them and it has not been run (no Isaac on this machine; the "
                       "remote simulator host m361-lab is not configured in this session)"),
            "consequence": ("G12 can therefore NOT be declared PASS. Per GATES_G11_G12_G13.md, C group stays "
                            "BLOCKED and contact_level must not be read as a friction estimate."),
        },
        "physical_half_status": "PASS" if gate["PASS"] else "FAIL",
    }
    V_write = os.path.join(out, "g12_physical_offline.json")
    with open(V_write, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("PRECONDITIONS " + json.dumps(preconditions, indent=1))
    print("PHYS_GATE " + json.dumps(gate, indent=1))
    print("PER_FEATURE " + json.dumps(per_feature, indent=1))
    print("READOUT " + json.dumps(stats["linear_readout"], indent=1))
    print("WINDOW_SENSITIVITY " + json.dumps(sens_summary, indent=1))
    print("MONOTONIC_TREND_PRIMARY " + json.dumps(stats["monotonic_trend"], indent=1))
    print("REPLICATION " + json.dumps(repl, indent=1))
    print("WROTE " + V_write)


if __name__ == "__main__":
    main()
