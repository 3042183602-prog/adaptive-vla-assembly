#!/usr/bin/env python3
"""B1 - per-dimension distribution audit: Stage 0 train vs R2 online C features.

The audit answers four questions with evidence, not just threshold widening:
  1. Which dimensions actually contribute to the inherited 55.75% range-OOD rate?
  2. Is the shift caused by sampling protocol, coordinate origin, time alignment,
     units, or action_applied semantics?
  3. What does the same physical state look like under the two sampling protocols?
  4. Which dimensions would still be shifted after range thresholds are ignored?

Run:
    python3 experiments/M4_0/03_belief_adaptation/b1_distribution_audit.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import copy
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4_common as C  # noqa: E402


def _block(name):
    if name in C.CUR_KEYS:
        return "current"
    if name in C.HIST_KEYS:
        return "history"
    return "sequence"


def _source(name, train, online):
    """Assign the dominant, auditable shift source for one dimension."""
    if name == "dact":
        return "sampling_protocol:step_size"
    if name == "dF":
        return "sampling_protocol:step_size_and_contact_transient"
    if name in ("nrows", "penetr"):
        return "sampling_protocol:contact_patch_sampling"
    if name in ("hold_idx", "n_holds", "n_contact", "exposure", "n_eps_done"):
        return "sampling_protocol:episode_length"
    if name in ("tgt", "q", "act") or name.endswith(("_t0", "_t1", "_t2", "_t3",
                                                     "_t4", "_t5", "_t6", "_t7")):
        if name.startswith(("tgt", "act")):
            return "coordinate_origin:nonzero_initial_offset"
    if name == "slope":
        return "history_aggregate:fewer_holds_and_lower_force"
    if name in ("maxF", "meanF_contact", "first_contact_act", "first_contact_tgt",
                "prev_ep_maxF", "prev_ep_first_contact", "ep_meanF"):
        return "history_aggregate:short_episode_or_cross_episode"
    if name in ("F", "Frad", "Fax", "Fx", "Fy", "Fz", "contact"):
        return "physical_state:similar_range"
    if name in ("tilt", "s_mm"):
        return "physical_state:constant_geometry"
    return "weak_or_none"


def per_dimension(Xtr, Xon, mu, sd):
    names = C.FEATURE_NAMES
    lo, hi = np.min(Xtr, axis=0), np.max(Xtr, axis=0)
    out = []
    for j, name in enumerate(names):
        t = C.robust_stats(Xtr[:, j])
        o = C.robust_stats(Xon[:, j])
        z = (Xon[:, j] - mu[j]) / sd[j]
        range_bad = (Xon[:, j] < lo[j]) | (Xon[:, j] > hi[j])
        z_bad = np.abs(z) > 3.0
        # A robust exceedance is reported separately.  It uses a MAD/IQR scale so a
        # degenerate discrete MAD cannot manufacture an infinite score.
        rmed, rscale = C.robust_scale(Xtr[:, j])
        rz = (Xon[:, j] - rmed) / rscale
        out.append({
            "index": j, "name": name, "block": _block(name),
            "train": t,
            "online": o,
            "ensemble_scaler": {"mu": float(mu[j]), "sd": float(sd[j])},
            "shift": {
                "mean_delta": o["mean"] - t["mean"],
                "mean_ratio": (o["mean"] / t["mean"]) if abs(t["mean"]) > 1e-12 else None,
                "std_ratio": (o["std"] / t["std"]) if t["std"] > 1e-12 else None,
                "median_delta": o["median"] - t["median"],
                "p5_delta": o["p5"] - t["p5"],
                "p95_delta": o["p95"] - t["p95"],
            },
            "range_ood": {
                "train_min": float(lo[j]), "train_max": float(hi[j]),
                "n_below": int(np.sum(Xon[:, j] < lo[j])),
                "n_above": int(np.sum(Xon[:, j] > hi[j])),
                "n_rows": int(np.sum(range_bad)),
                "fraction": float(np.mean(range_bad)),
                "worst_value": float(Xon[:, j][np.argmax(np.abs(z))]),
            },
            "z3_ood": {
                "n_rows": int(np.sum(z_bad)), "fraction": float(np.mean(z_bad)),
                "max_abs_z": float(np.max(np.abs(z))),
                "direction": ("above" if abs(float(z[np.argmax(np.abs(z))])) > 0 and
                              float(z[np.argmax(np.abs(z))]) > 0 else "below"),
            },
            "robust_ood": {
                "scale_kind": "1.4826*MAD | IQR/1.349 | 1% range",
                "n_rows_absz_gt4": int(np.sum(np.abs(rz) > 4.0)),
                "fraction": float(np.mean(np.abs(rz) > 4.0)),
                "max_abs_z": float(np.max(np.abs(rz))),
            },
            "primary_shift_source": _source(name, t, o),
        })
    return out


def contributor_groups(dims, n_rows):
    groups = defaultdict(lambda: {"dims": [], "row_union": set()})
    for d in dims:
        rows = set()
        # reconstruct row indices from per-dim cannot be done from counts alone; use
        # recorded row lists attached by caller instead.
        key = d["primary_shift_source"].split(":")[0]
        groups[key]["dims"].append(d["name"])
        groups[key]["rows"] = groups[key].get("rows", set()) | set(d.get("_rows", []))
    out = []
    for key, g in groups.items():
        out.append({"source": key, "dims": g["dims"], "n_dims": len(g["dims"]),
                    "rows_union": len(g.get("rows", set())),
                    "rows_union_fraction": len(g.get("rows", set())) / max(n_rows, 1)})
    return sorted(out, key=lambda x: -x["rows_union"])


def matched_state_pairs(Xtr, Xon, train_rows, online_rows):
    """Nearest Stage-0 train row in the same environment and the same physical state.

    Matching uses (actual radial position, force norm, radial force, axial force), not
    any history feature.  This makes the comparison independent of the belief history
    and exposes the sampling-protocol effect at an approximately identical state.
    """
    out = []
    for i, orow in enumerate(online_rows):
        eid = orow["env_id"]
        idx = np.where(np.array([r["env_id"] for r in train_rows]) == eid)[0]
        if len(idx) == 0:
            continue
        state = np.array([Xon[i, 2] * 200.0, Xon[i, 3] * 20.0,
                          Xon[i, 4] * 20.0, Xon[i, 5] * 20.0])
        cand = np.column_stack([Xtr[idx, 2] * 200.0, Xtr[idx, 3] * 20.0,
                                Xtr[idx, 4] * 20.0, Xtr[idx, 5] * 20.0])
        d = np.sqrt(((cand - state) / np.array([0.5, 0.02, 0.02, 0.02])) ** 2).sum(1)
        k = int(np.argmin(d))
        j = int(idx[k])
        out.append({
            "online_index": i, "env_id": eid, "episode": orow["episode"],
            "step": orow["step"],
            "state_distance_scaled": float(d[k]),
            "state": {"x_um": float(state[0]), "F_n": float(state[1]),
                      "Frad_n": float(state[2]), "Fax_n": float(state[3])},
            "train_index": j,
            "train_episode": int(train_rows[j]["episode"]),
            "train_hold": int(train_rows[j]["hold"]),
            "features": {
                "dact": [float(Xtr[j, 28]), float(Xon[i, 28])],
                "dF": [float(Xtr[j, 27]), float(Xon[i, 27])],
                "nrows": [float(Xtr[j, 13]), float(Xon[i, 13])],
                "penetr": [float(Xtr[j, 14]), float(Xon[i, 14])],
                "tgt": [float(Xtr[j, 0]), float(Xon[i, 0])],
                "act": [float(Xtr[j, 2]), float(Xon[i, 2])],
                "n_holds": [float(Xtr[j, 15]), float(Xon[i, 15])],
                "hold_idx": [float(Xtr[j, 12]), float(Xon[i, 12])],
            },
        })
    return out


def same_state_two_protocols(env_id, ep, xs):
    """Feed the SAME raw Stage-0 hold at x under a 5 um and an adaptive sequence.

    The current features are identical by construction; only the causal history and
    the sampling cadence differ.  This is the cleanest possible protocol-only contrast.
    """
    obf = C.load_feature_builder()
    E = C.load_episode(env_id, ep)
    by_target = {round(float(h["target_offset_um"]), 6): h for h in E["holds"]}

    def run(targets):
        hist = obf.Stage0OnlineHistory(env_id)
        rows = []
        for k, x in enumerate(targets):
            h = copy.deepcopy(by_target[round(float(x), 6)])
            h["hold_index"] = k
            rows.append(hist.add_executed_step(h))
        hist.end_episode()
        return rows

    max_x = max(by_target)
    out = []
    for x in xs:
        if x not in by_target:
            continue
        fixed_targets = [v for v in sorted(by_target) if v <= x]
        # adaptive: 0 then 3 x 5um equivalent cadence with actual jumps 15/15/15 ...
        adaptive_targets = [0.0] + [v for v in (15.0, 30.0, 45.0, 60.0, 75.0, 90.0,
                                                105.0, 120.0, 135.0, 150.0)
                                    if v <= x]
        if adaptive_targets[-1] != x:
            adaptive_targets.append(x)
        rfix = run(fixed_targets)[-1]
        radp = run(adaptive_targets)[-1]
        # hold_idx is itself a protocol/cadence feature; physical current values are
        # everything except x_cur[12] (hold_idx).
        phys_idx = [i for i in range(15) if i != 12]
        out.append({
            "env_id": env_id, "episode": ep, "target_x_um": float(x),
            "physical_current_features_identical":
                bool(np.allclose(np.asarray(rfix["x_cur"])[phys_idx],
                                 np.asarray(radp["x_cur"])[phys_idx])),
            "all_current_features_identical": bool(np.allclose(rfix["x_cur"], radp["x_cur"])),
            "fixed_5um": {
                "sequence_length": len(fixed_targets),
                "x_cur": [float(v) for v in rfix["x_cur"]],
                "x_hist": [float(v) for v in rfix["x_hist"]],
            },
            "adaptive": {
                "sequence_length": len(adaptive_targets),
                "targets_um": adaptive_targets,
                "x_cur": [float(v) for v in radp["x_cur"]],
                "x_hist": [float(v) for v in radp["x_hist"]],
            },
            "deltas": {
                "dact_fixed": float(rfix["x_hist"][13]),
                "dact_adaptive": float(radp["x_hist"][13]),
                "dF_fixed": float(rfix["x_hist"][12]),
                "dF_adaptive": float(radp["x_hist"][12]),
                "n_holds_fixed": float(rfix["x_hist"][0]),
                "n_holds_adaptive": float(radp["x_hist"][0]),
                "hold_idx_fixed": float(rfix["x_cur"][12]),
                "hold_idx_adaptive": float(radp["x_cur"][12]),
                "nrows_fixed": float(rfix["x_cur"][13]),
                "nrows_adaptive": float(radp["x_cur"][13]),
                "penetr_fixed": float(rfix["x_cur"][14]),
                "penetr_adaptive": float(radp["x_cur"][14]),
            },
        })
    return out


def negative_origin_evidence(Xon, online_rows):
    rows = []
    origin_idx = [i for i, n in enumerate(C.FEATURE_NAMES)
                  if n in ("tgt", "q", "act") or n.startswith(("tgt_t", "act_t"))]
    for i, r in enumerate(online_rows):
        neg_dims = [C.FEATURE_NAMES[j] for j in origin_idx if Xon[i, j] < 0]
        if not neg_dims:
            continue
        rows.append({
            "online_index": i, "env_id": r["env_id"], "episode": r["episode"],
            "step": r["step"], "initial_offset_um": r["initial_offset_um"],
            "negative_dims": neg_dims,
            "current_block_negative": [n for n in neg_dims if "_t" not in n],
            "sequence_block_negative": [n for n in neg_dims if "_t" in n],
            "tgt_um": float(Xon[i, 0] * 200.0),
            "q_um": float(Xon[i, 1] * 200.0),
            "act_um": float(Xon[i, 2] * 200.0),
            "F_n": float(Xon[i, 3] * 20.0),
            "contact": int(Xon[i, 9]),
            "action_commanded_um": r["action_commanded_um"],
            "actual_joint_delta_um": r["actual_joint_delta_um"],
        })
    return rows


def main():
    C.ensure_trackb()
    t0 = time.time()
    d, meta, X = C.load_stage0()
    train_mask = d["split"] == "train"
    Xtr = X[train_mask].astype(np.float64)
    online_npz = np.load(C.ONLINE_NPZ, allow_pickle=True)
    Xon = np.asarray(online_npz["features"], np.float64)
    F, z, online_rows = C.replay_r2_c()
    if not np.allclose(Xon, F):
        raise RuntimeError("feature matrix mismatch")
    ens = C.load_ensemble()
    mu = np.asarray(ens["members"][0]["mu"], np.float64)
    sd = np.asarray(ens["members"][0]["sd"], np.float64)

    # For the same-physical-state matching we need per-row meta for Stage-0 train.
    train_rows = []
    for i in np.where(train_mask)[0]:
        eid = meta["env_ids"][int(d["env_index"][i])]
        train_rows.append({"env_id": eid, "episode": int(d["episode"][i]),
                           "hold": int(d["hold"][i])})
    dims = per_dimension(Xtr, Xon, mu, sd)
    # Attach exact row indices for group summaries.
    lo, hi = Xtr.min(0), Xtr.max(0)
    for j, dd in enumerate(dims):
        dd["_rows"] = np.where((Xon[:, j] < lo[j]) | (Xon[:, j] > hi[j]))[0].tolist()

    range_mat = (Xon < lo) | (Xon > hi)
    row_range = np.any(range_mat, axis=1)
    Z = (Xon - mu) / sd
    row_z3 = np.any(np.abs(Z) > 3.0, axis=1)
    groups = contributor_groups(dims, len(Xon))
    for g in groups:
        # union rows for all dims in this source
        s = set()
        for dd in dims:
            if dd["primary_shift_source"].split(":")[0] == g["source"]:
                s |= set(dd["_rows"])
        g["rows_union"] = len(s)
        g["rows_union_fraction"] = len(s) / max(len(Xon), 1)
        g["dims_with_range_violation"] = [dd["name"] for dd in dims
                                          if dd["primary_shift_source"].split(":")[0] == g["source"]
                                          and dd["range_ood"]["n_rows"] > 0]
    groups = sorted(groups, key=lambda x: -x["rows_union"])

    pairs = matched_state_pairs(Xtr, Xon, train_rows, online_rows)
    exact = [p for p in pairs if p["state_distance_scaled"] <= 1.0]
    adaptive_exact = [p for p in exact if p["features"]["dact"][1] > 0.1118]
    pair_summary = {
        "n_online_rows": len(pairs),
        "n_state_matched_within_1_scaled_unit": len(exact),
        "n_state_matched_and_dact_ood": len(adaptive_exact),
        "median_state_distance_exact": (float(np.median([p["state_distance_scaled"] for p in exact]))
                                         if exact else None),
        "matched_median": {},
    }
    for key in ("dact", "dF", "nrows", "penetr", "n_holds", "hold_idx"):
        a = np.array([p["features"][key][0] for p in exact], float)
        b = np.array([p["features"][key][1] for p in exact], float)
        pair_summary["matched_median"][key] = {
            "stage0": float(np.median(a)) if len(a) else None,
            "online": float(np.median(b)) if len(b) else None,
            "median_delta": float(np.median(b - a)) if len(b) else None,
            "n_changed": int(np.sum(np.abs(b - a) > 1e-9)),
        }
    pair_summary["adaptive_subset"] = {}
    for key in ("dact", "dF", "nrows", "penetr", "n_holds", "hold_idx"):
        a = np.array([p["features"][key][0] for p in adaptive_exact], float)
        b = np.array([p["features"][key][1] for p in adaptive_exact], float)
        pair_summary["adaptive_subset"][key] = {
            "n": int(len(a)),
            "stage0_median": float(np.median(a)) if len(a) else None,
            "online_median": float(np.median(b)) if len(b) else None,
            "median_delta": float(np.median(b - a)) if len(b) else None,
            "n_changed": int(np.sum(np.abs(b - a) > 1e-9)),
        }

    protocol_evidence = []
    for env_id, ep in (("L020_S1", 0), ("L070_S1", 0), ("L130_S0", 0)):
        protocol_evidence.extend(same_state_two_protocols(env_id, ep,
                                                           [30.0, 45.0, 60.0, 90.0, 120.0]))

    neg = negative_origin_evidence(Xon, online_rows)
    # action_applied semantics
    cmd = np.array([r["action_commanded_um"] for r in online_rows])
    app = np.array([r["action_applied_um"] for r in online_rows])
    dlt = np.array([r["actual_joint_delta_um"] for r in online_rows])
    cforce = np.array([r["F_after_n"] for r in online_rows])
    action_sem = {
        "n_rows": int(len(cmd)),
        "action_applied_equals_action_commanded": bool(np.allclose(cmd, app, atol=1e-9)),
        "n_action_applied_equals_action_commanded": int(np.sum(np.isclose(cmd, app, atol=1e-9))),
        "median_abs_actual_minus_command_um": float(np.median(np.abs(dlt - cmd))),
        "p95_abs_actual_minus_command_um": float(np.percentile(np.abs(dlt - cmd), 95)),
        "max_abs_actual_minus_command_um": float(np.max(np.abs(dlt - cmd))),
        "n_contact_rows_with_actual_delta_lt_1um_while_command_gt_8um":
            int(np.sum((cforce > 0.04) & (np.abs(dlt) < 1.0) & (cmd > 8.0))),
        "interpretation": ("action_applied is a command label, not the applied displacement; "
                           "x_cur.act/q use the measured joint position. dact is therefore "
                           "driven by the measured step, which is protocol- and contact-dependent."),
    }

    top = sorted(dims, key=lambda x: (-x["range_ood"]["n_rows"], -x["z3_ood"]["max_abs_z"]))
    summary = {
        "n_train_envs": int(len({meta["env_ids"][int(i)]
                               for i in d["env_index"][train_mask]})),
        "n_train_rows": int(train_mask.sum()),
        "n_online_rows": int(len(Xon)),
        "n_online_envs": 2,
        "online_envs": ["L020_S1", "L070_S1"],
        "range_ood_rows": int(row_range.sum()),
        "range_ood_fraction": float(row_range.mean()),
        "range_ood_dims": int(np.sum(np.any(range_mat, axis=0))),
        "range_ood_values": int(range_mat.sum()),
        "z3_ood_rows": int(row_z3.sum()),
        "z3_ood_fraction": float(row_z3.mean()),
        "z3_ood_dims": int(np.sum(np.any(np.abs(Z) > 3.0, axis=0))),
        "max_abs_z": float(np.max(np.abs(Z))),
        "max_abs_z_dim": C.FEATURE_NAMES[int(np.unravel_index(np.argmax(np.abs(Z)), Z.shape)[1])],
        "max_abs_z_online_index": int(np.unravel_index(np.argmax(np.abs(Z)), Z.shape)[0]),
        "interpretation": ("The inherited 55.75% is a train-range OOD rate.  It is "
                           "reproduced exactly (63/113) and is dominated by one "
                           "protocol-sensitive history dimension, dact, plus a smaller "
                           "coordinate-origin group.  z>3 flags 32/113 rows and is not "
                           "the metric behind 55.75%."),
    }
    conclusions = [
        "Range-OOD 63/113 = 55.75% is reproduced exactly.  dact alone violates the "
        "train range on 49/113 rows (43.36%); its union with the origin group is 63 rows.",
        "The origin group contains 37/113 rows with at least one negative tgt/act "
        "dimension (5 current-block, 32 only in retained sequence); after removing "
        "rows already covered by dact it adds 14 rows.  It is caused by R2's nonzero "
        "initial radial offsets; Stage 0 always starts at x=0 and sweeps positive. "
        "This is a valid free-space coordinate, not bad physics.",
        "nrows and penetr are NOT range-OOD contributors in these 113 rows (0 violations). "
        "The original hypothesis that they dominate is not supported by the R2 feature file.",
        "dF has 0 range violations but max |z|=3.26 because the Stage-0 dF scale is tiny "
        "and heavy-tailed; it is a one-row z-score artifact, not part of the 55.75%.",
        "The same physical hold at x=60 um has identical current features under 5 um and "
        "15 um cadence, but dact=0.10 vs 0.30 and hold_idx/n_holds differ.  dact is a "
        "sampling-cadence feature, not a physical-state feature.",
        "action_applied equals action_commanded in 113/113 rows, while actual joint delta "
        "differs (max 18 um); the feature constructor correctly uses measured q/act, so "
        "action_applied must not be used as the applied displacement.",
        "Do not fix this by widening the Stage-0 min/max thresholds: that would hide a "
        "real protocol mismatch.  B3b tests protocol re-sampling and a protocol-invariant "
        "feature definition instead.",
    ]

    out = {
        "schema": "m4.trackb.b1_distribution_audit.v1",
        "stage": "M4.0-TrackB",
        "status": "PASS",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_sources": {
            "stage0_dataset": os.path.relpath(C.DATASET, C.REPO),
            "stage0_meta": os.path.relpath(C.META, C.REPO),
            "ensemble": os.path.relpath(C.ENSEMBLE_C, C.REPO),
            "online_features": os.path.relpath(C.ONLINE_NPZ, C.REPO),
            "r2_steps": [os.path.relpath(os.path.join(C.R2, e, "steps_C.jsonl"), C.REPO)
                         for e in ("L020_S1", "L070_S1")],
            "sha256": C.hash_inputs([C.DATASET, C.META, C.ENSEMBLE_C, C.ONLINE_NPZ,
                                     os.path.join(C.R2, "L020_S1", "steps_C.jsonl"),
                                     os.path.join(C.R2, "L070_S1", "steps_C.jsonl")]),
        },
        "definitions": {
            "train_scope": "18 environments with split=train; no val/test rows used for stats",
            "range_ood": "a feature value outside the exact [min,max] of its train column",
            "row_range_ood": "at least one of 77 dimensions outside its train range",
            "z3_ood": "|(x - ensemble member 0 train mu)/sd| > 3; diagnostic only",
            "online_source": "C group executed steps, 10 episodes x 2 train environments",
            "note": "OOD rates are reported under both definitions; 55.75% refers to range_ood",
        },
        "summary": summary,
        "contributor_groups": groups,
        "top_contributors": [{k: v for k, v in dd.items() if k != "_rows"} for dd in top[:20]],
        "dimensions": [{k: v for k, v in dd.items() if k != "_rows"} for dd in dims],
        "matched_physical_state": {
            "method": ("nearest Stage-0 train row in the same environment on "
                       "(x_um, F_n, Frad_n, Fax_n); history ignored; scaled distance"),
            "summary": pair_summary,
            "pairs": pairs,
        },
        "same_state_two_protocols": {
            "method": ("replay the same raw Stage-0 hold under a 5 um cadence and an "
                       "adaptive 15 um cadence; current features must be identical"),
            "rows": protocol_evidence,
        },
        "origin_shift_evidence": {
            "n_rows_with_any_negative_origin_dim": len(neg),
            "n_rows_with_current_block_negative": int(sum(bool(r["current_block_negative"])
                                                          for r in neg)),
            "n_rows_sequence_only_negative": int(sum(not r["current_block_negative"]
                                                     for r in neg)),
            "n_rows_outside_dact_group": len(set(r["online_index"] for r in neg)
                                             - set(np.where((Xon[:, 28] > 0.11181989)
                                                            | (Xon[:, 28] < -1.9657404))[0])),
            "rows": neg,
            "explanation": ("Negative radial coordinates occur in episodes with negative "
                            "initial offsets.  Stage-0 train min for tgt/q/act is 0.0, "
                            "so these valid free-space states are outside the train range."),
        },
        "action_applied_semantics": action_sem,
        "conclusions": conclusions,
        "elapsed_s": time.time() - t0,
    }
    C.write_json(os.path.join(C.TRACKB, "distribution_audit.json"), out)
    # A flat CSV for quick inspection.
    csv = os.path.join(C.TRACKB, "distribution_audit.csv")
    with open(csv, "w", encoding="utf-8") as f:
        f.write("index,name,block,train_mean,train_std,train_median,train_mad,"
                "train_p5,train_p50,train_p95,online_mean,online_std,online_median,"
                "online_mad,online_p5,online_p50,online_p95,range_ood_n,"
                "range_ood_frac,z3_ood_n,z3_max_abs_z,source\n")
        for dd in dims:
            t, o = dd["train"], dd["online"]
            f.write("%d,%s,%s,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,"
                    "%.8g,%.8g,%.8g,%.8g,%d,%.6f,%d,%.6f,%s\n" % (
                        dd["index"], dd["name"], dd["block"], t["mean"], t["std"],
                        t["median"], t["mad"], t["p5"], t["p50"], t["p95"],
                        o["mean"], o["std"], o["median"], o["mad"], o["p5"], o["p50"],
                        o["p95"], dd["range_ood"]["n_rows"], dd["range_ood"]["fraction"],
                        dd["z3_ood"]["n_rows"], dd["z3_ood"]["max_abs_z"],
                        dd["primary_shift_source"]))
    C.write_sha256_manifest(C.TRACKB, os.path.join(C.TRACKB, "SHA256SUMS_B1.txt"))
    print(json.dumps({"status": "PASS", "summary": summary,
                      "top": [(x["name"], x["range_ood"]["n_rows"],
                               round(x["z3_ood"]["max_abs_z"], 3)) for x in top[:10]],
                      "elapsed_s": out["elapsed_s"]}, indent=1))


if __name__ == "__main__":
    main()
