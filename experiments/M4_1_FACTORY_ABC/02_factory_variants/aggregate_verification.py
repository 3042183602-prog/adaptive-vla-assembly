#!/usr/bin/env python3
"""M4.1 Stage 2 / T2 - aggregate the per-env friction verification into one PASS/FAIL record.

Reads results/M4_1/factory_variants/friction_verification/*.json and writes
results/M4_1/factory_variants/friction_verification.json.

Gates (declared here, applied uniformly to every friction level):
  A  RUNTIME MATERIAL: static == dynamic == configured value (1e-6) before reset, after the
     rollout reset, after sim steps, and after the live sweep is restored; the live
     set_friction() sweep reproduces every level; the held asset keeps its 0.75.
  A2 MATCHED INITIAL STATE: same probe seed + same reset path -> initial depth/lateral of the
     replayed episode agree across all levels within 1e-3 mm (only friction differs).
  A3 REPLAY SELF-CONSISTENCY: at the nominal friction 0.75 the recorded-sequence replay must
     reproduce the closed-loop reference episode (<= 0.05 mm / 0.05 N per step).
  B0 NO-CONTACT CONTROL: 6 identical gentle axial commands 20 mm above the plate -> depth and
     lateral trajectories agree across levels within 0.05 mm (no numerical drift masquerading
     as a friction effect).
  B1 RESPONSE CONTRAST: |metric(1.25) - metric(0.15)| exceeds the metric's threshold on at
     least one SLIDING-phase metric.
  B2 RESPONSE TREND: |Spearman(friction, metric)| >= 0.8 on at least one sliding-phase metric.
  PASS = A and A2 and A3 and B0 and B1 and B2.

The sliding-phase metrics are the physically meaningful ones for this task: the peg enters the
bore, rubs the mouth/wall and slides down, so friction resists the slide. Peak contact force is
also reported but it is dominated by the blind-hole floor impact transient and is explicitly NOT
used for the gate (see M4.1 report, "metric choice" note).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

import variant_common as V

METRICS = [
    # name, unit, contrast threshold, expected sign with friction
    ("mouth_contact_force_n", "N", 0.5, "+"),
    ("depth_at_fc_plus_3_mm", "mm", 0.5, "-"),
    ("insertion_rate_fc_to_fc6_mm_per_step", "mm/step", 0.05, "-"),
    ("mean_force_fc_to_fc6_n", "N", 0.1, "+"),
]
SECONDARY = ["max_force_n", "max_depth_mm", "force_integral_ns", "n_steps_depth_gt_5mm",
             "mean_force_ratio_depth_gt_5mm"]


def spearman(xs, ys):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    if len(xs) < 3 or np.allclose(xs, xs[0]) or np.allclose(ys, ys[0]):
        return None
    rx = np.argsort(np.argsort(xs)).astype(float)
    ry = np.argsort(np.argsort(ys)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = math.sqrt(float(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / den) if den > 0 else None


def sliding_metrics(rows):
    """Metrics over the slide-in window of the replayed episode (identical action sequence)."""
    fc = next((r["k"] for r in rows if r["post"]["in_contact"]), None)
    if fc is None:
        return {"first_contact_k": None}
    def at(k):
        return rows[k]["post"] if 0 <= k < len(rows) else None
    mouth = max((at(fc + i) or {"contact_force_n": 0.0})["contact_force_n"] for i in (0, 1))
    d3 = (at(fc + 3) or {}).get("depth_mm")
    w0, w1 = fc, min(fc + 6, len(rows) - 1)
    d_rate = ((at(w1)["depth_mm"] - at(w0)["depth_mm"]) / float(w1 - w0)) if w1 > w0 else None
    mean_f = float(np.mean([rows[k]["post"]["contact_force_n"] for k in range(fc, w1 + 1)]))
    return {"first_contact_k": fc,
            "mouth_contact_force_n": round(mouth, 5),
            "depth_at_fc_plus_3_mm": None if d3 is None else round(d3, 5),
            "insertion_rate_fc_to_fc6_mm_per_step": None if d_rate is None else round(d_rate, 6),
            "mean_force_fc_to_fc6_n": round(mean_f, 5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    reg = json.load(open(os.path.join(out, "registry.json"), encoding="utf-8"))
    levels_all = reg["variant_axis"]["levels"]

    records = {}
    for f in sorted(glob.glob(os.path.join(out, "friction_verification", "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        records[d["env_id"]] = d

    rep = {}
    for e in reg["environments"]:
        rep.setdefault(e["friction"], e["env_id"])
    levels = [mu for mu in levels_all if mu in rep and rep[mu] in records]
    missing = [mu for mu in levels_all if mu not in levels]

    report = {
        "schema": "m4_1.factory_variants.friction_verification.v1",
        "generated_unix": V.time.time(),
        "verified_env_ids": sorted(records),
        "friction_levels_verified": levels,
        "friction_levels_missing": missing,
        "n_envs_in_registry": reg["env_count"],
        "note": ("Material readback + live set_friction sweep is verified on every distinct friction "
                 "level; instances of one level share the physical parameter and differ only by the "
                 "reset seed, so the per-level result covers the whole level."),
        "gates": {}, "metrics": {}, "overall_status": None,
    }
    if not levels:
        report["overall_status"] = "BLOCKED"
        V.write_json(os.path.join(out, "friction_verification.json"), report)
        print("BLOCKED: no probe records")
        return

    def probe_of(env_id, name):
        for p in records[env_id]["probes"]:
            if p["summary"]["probe"] == name:
                return p
        return None

    nominal = 0.75 if 0.75 in levels else levels[0]

    # ------------------------------------------------------------ GATE A: runtime material
    mat_rows = []
    for mu in levels:
        mc = records[rep[mu]]["material_check"]
        mat_rows.append({
            "friction": mu, "env_id": rep[mu],
            "configured": mc["configured_friction"],
            "observed_before_reset": mc["observed_before_reset"],
            "observed_after_reset": mc["observed_after_reset"],
            "observed_after_steps": mc["observed_after_steps"],
            "observed_after_restore": mc["observed_after_restore"],
            "live_sweep_ok": mc["live_sweep_matches"],
            "held_asset_values": mc["held_asset_values"],
            "PASS": mc["PASS"],
        })
    gate_a = all(r["PASS"] for r in mat_rows) and not missing
    report["gates"]["A_runtime_material"] = {"PASS": bool(gate_a), "rows": mat_rows,
                                             "live_sweep": records[rep[levels[0]]]["material_check"]["live_sweep"]}

    # ------------------------------------------------------------ GATE A2: matched initial state
    init_d = []
    init_l = []
    for mu in levels:
        s = probe_of(rep[mu], "P1_nominal_replay")["summary"]
        init_d.append(s["initial_depth_mm"])
        init_l.append(s["initial_lateral_mm"])
    sd = max(init_d) - min(init_d)
    sl = max(init_l) - min(init_l)
    gate_a2 = bool(sd <= 1e-3 and sl <= 1e-3)
    report["gates"]["A2_identical_initial_task_state"] = {
        "PASS": gate_a2, "depth_spread_mm": round(sd, 6), "lateral_spread_mm": round(sl, 6),
        "tolerance_mm": 1e-3,
        "initial_depth_mm": {str(mu): init_d[i] for i, mu in enumerate(levels)},
        "initial_lateral_mm": {str(mu): init_l[i] for i, mu in enumerate(levels)},
        "note": "same probe seed + same reset path -> only the fixed-asset friction differs",
    }

    # ------------------------------------------------------------ GATE A3: replay self-consistency
    gate_a3 = {"PASS": None, "note": "reference episode not found"}
    smoke_path = os.path.join(out, "smoke_ppo", "%s_ep000.json" % rep.get(nominal, "none"))
    if os.path.isfile(smoke_path):
        sm = json.load(open(smoke_path, encoding="utf-8"))
        srows = sm["rows"]
        prows = probe_of(rep[nominal], "P1_nominal_replay")["rows"]
        n = min(len(srows), len(prows))
        # The final control step triggers the episode auto-reset; the post-reset initial pose is
        # not part of the replayed trajectory, so it is excluded from the comparison.
        m = max(n - 1, 1)
        dd = max(abs(srows[k]["depth_mm"] - prows[k]["post"]["depth_mm"]) for k in range(m))
        df = max(abs(srows[k]["contact_force_n"] - prows[k]["post"]["contact_force_n"])
                 for k in range(m))
        gate_a3 = {"PASS": bool(dd <= 0.05 and df <= 0.05),
                   "reference_file": smoke_path, "n_steps_compared": m,
                   "excluded_final_reset_step": True,
                   "max_depth_delta_mm": round(dd, 6), "max_force_delta_n": round(df, 6),
                   "tolerance": {"depth_mm": 0.05, "force_n": 0.05},
                   "note": ("at the nominal friction the open-loop replay must reproduce the "
                            "closed-loop reference episode; otherwise the matched-state claim fails")}
    report["gates"]["A3_replay_self_consistency_at_0.75"] = gate_a3

    # ------------------------------------------------------------ GATE B0: no-contact control
    ctrl_depths = {}
    ctrl_lats = {}
    n_steps = min(len(probe_of(rep[mu], "P0_no_contact_control")["rows"]) for mu in levels)
    for mu in levels:
        rows = probe_of(rep[mu], "P0_no_contact_control")["rows"]
        ctrl_depths[mu] = [rows[k]["post"]["depth_mm"] for k in range(n_steps)]
        ctrl_lats[mu] = [rows[k]["post"]["lateral_mm"] for k in range(n_steps)]
    max_dd = max(max(ctrl_depths[mu][k] for mu in levels) - min(ctrl_depths[mu][k] for mu in levels)
                 for k in range(n_steps))
    max_dl = max(max(ctrl_lats[mu][k] for mu in levels) - min(ctrl_lats[mu][k] for mu in levels)
                 for k in range(n_steps))
    gate_b0 = bool(max_dd <= 0.05 and max_dl <= 0.05)
    report["gates"]["B0_no_contact_control"] = {
        "PASS": gate_b0, "max_depth_spread_mm": round(max_dd, 6),
        "max_lateral_spread_mm": round(max_dl, 6), "tolerance_mm": 0.05,
        "per_level_final_depth_mm": {str(mu): round(ctrl_depths[mu][-1], 5) for mu in levels},
        "per_level_contact_steps": {str(mu): probe_of(rep[mu], "P0_no_contact_control")["summary"]["n_contact_steps"] for mu in levels},
    }

    # ------------------------------------------------------------ GATE B1/B2: sliding metrics
    def guarded_ratio(r):
        fax = r["post"]["contact_force_axial_n"]
        frad = r["post"]["contact_force_radial_n"]
        return (frad / abs(fax)) if abs(fax) >= 0.1 else None

    table = []
    for mu in levels:
        p1 = probe_of(rep[mu], "P1_nominal_replay")
        s = p1["summary"]
        rows = p1["rows"]
        deep = [r for r in rows if r["post"]["depth_mm"] > 5.0]
        deep_ratio = [x for x in (guarded_ratio(r) for r in deep) if x is not None]
        all_ratio = [x for x in (guarded_ratio(r) for r in rows) if x is not None]
        row = {"friction": mu, "env_id": rep[mu]}
        row.update(sliding_metrics(rows))
        row.update({
            "max_force_n": s["max_force_n"], "max_depth_mm": s["max_depth_mm"],
            "force_integral_ns": s["force_integral_ns"],
            "n_contact_steps": s["n_contact_steps"],
            "n_steps_depth_gt_5mm": s["n_steps_depth_gt_5mm"],
            "mean_force_n_depth_gt_5mm": s.get("mean_force_n_depth_gt_5mm"),
            "mean_force_ratio_depth_gt_5mm": (round(float(np.mean(deep_ratio)), 5)
                                              if deep_ratio else None),
            "median_force_ratio_depth_gt_5mm": (round(float(np.median(deep_ratio)), 5)
                                                if deep_ratio else None),
            "max_force_ratio_during_contact": (round(float(max(all_ratio)), 5)
                                              if all_ratio else None),
            "success_official_any": s["success_official_any"],
            "success_first_k": s["success_first_k"],
            "final_lateral_mm": s["final_lateral_mm"],
        })
        table.append(row)
    report["metrics"]["P1_nominal_replay_table"] = table
    report["metrics"]["secondary_metrics_not_used_for_gate"] = {
        "note": "peak force is the blind-hole floor impact transient and is not a friction gate",
        "values": {r["env_id"]: {k: r[k] for k in SECONDARY} for r in table},
    }

    lo, hi = min(levels), max(levels)
    by = {r["friction"]: r for r in table}
    contrast = {}
    for key, unit, thr, sign in METRICS:
        a, b = by[lo].get(key), by[hi].get(key)
        ok = a is not None and b is not None
        delta = abs(float(b) - float(a)) if ok else None
        contrast[key] = {"unit": unit, "value_lo": a, "value_hi": b,
                         "delta": None if delta is None else round(delta, 6),
                         "threshold": thr, "expected_sign": sign,
                         "sign_matches": (None if not ok else ((b - a) > 0) == (sign == "+")),
                         "PASS": bool(ok and delta >= thr and ((b - a) > 0) == (sign == "+"))}
    b1 = any(v["PASS"] for v in contrast.values())
    report["gates"]["B1_response_contrast"] = {"PASS": bool(b1), "lo": lo, "hi": hi,
                                               "contrast": contrast}

    trends = {}
    for key, unit, thr, sign in METRICS:
        ys = [r.get(key) for r in table]
        if any(y is None for y in ys):
            trends[key] = {"spearman": None, "PASS": False}
            continue
        rho = spearman([r["friction"] for r in table], ys)
        trends[key] = {"spearman": None if rho is None else round(rho, 4),
                       "expected_sign": sign,
                       "sign_matches": (rho is not None and ((rho > 0) == (sign == "+"))),
                       "PASS": bool(rho is not None and abs(rho) >= 0.8
                                    and ((rho > 0) == (sign == "+")))}
    b2 = any(v["PASS"] for v in trends.values())
    report["gates"]["B2_response_trend"] = {"PASS": bool(b2), "spearman": trends,
                                            "criterion": "|rho| >= 0.8 with the expected sign"}

    overall = bool(gate_a and gate_a2 and gate_b0 and b1 and b2 and gate_a3["PASS"] is True)
    report["overall_status"] = "PASS" if overall else "FAIL"
    report["summary"] = {
        "material_levels_ok": sum(1 for r in mat_rows if r["PASS"]),
        "material_levels_total": len(mat_rows),
        "initial_state_spread_mm": [round(sd, 6), round(sl, 6)],
        "replay_self_consistency": {"max_depth_delta_mm": gate_a3.get("max_depth_delta_mm"),
                                    "max_force_delta_n": gate_a3.get("max_force_delta_n")},
        "no_contact_spread_mm": round(max_dd, 6),
        "contrast_lo_hi": [lo, hi],
        "contrast_passed_metrics": [k for k, v in contrast.items() if v["PASS"]],
        "trend_passed_metrics": [k for k, v in trends.items() if v["PASS"]],
        "max_pairwise_force_delta_n": None,
    }
    pair_rows = []
    nom_rows = probe_of(rep[nominal], "P1_nominal_replay")["rows"]
    for mu in levels:
        rows = probe_of(rep[mu], "P1_nominal_replay")["rows"]
        n = min(len(rows), len(nom_rows))
        df = [abs(rows[k]["post"]["contact_force_n"] - nom_rows[k]["post"]["contact_force_n"])
              for k in range(n)]
        dd = [abs(rows[k]["post"]["depth_mm"] - nom_rows[k]["post"]["depth_mm"]) for k in range(n)]
        pair_rows.append({"friction": mu, "vs_nominal": nominal,
                          "max_abs_force_delta_n": round(max(df), 5),
                          "max_abs_depth_delta_mm": round(max(dd), 5)})
    report["metrics"]["pairwise_vs_nominal"] = pair_rows
    report["summary"]["max_pairwise_force_delta_n"] = max(r["max_abs_force_delta_n"] for r in pair_rows)

    V.write_json(os.path.join(out, "friction_verification.json"), report)
    print("GATES " + json.dumps({k: v["PASS"] for k, v in report["gates"].items()}, indent=1))
    print("SUMMARY " + json.dumps(report["summary"], indent=1))
    print("OVERALL " + report["overall_status"])


if __name__ == "__main__":
    main()
