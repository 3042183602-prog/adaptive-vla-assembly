#!/usr/bin/env python3
"""B5 - belief stability experiments.

Four required experiments, all independent of pi0.5 data:
  1. static: repeat inference on the same 77-D state (checkpoint reload too)
  2. sequential: continuous hold updates along Stage-0 episodes
  3. environment switching: A -> B with history reset (main) vs persistent (control)
  4. history reset / permutation: clear or permute past holds; verify causality

Main convention: history is reset at every episode.  Cross-episode persistent
history is a separate control and is never mixed into the main metrics.

Only split=train and split=val environments are used.  The 6 test environments
are never loaded.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "03_belief_adaptation"))
import m4_common as C  # noqa: E402


def episode_rows(eid, ep, predictor, reset=True, hist=None):
    obf = C.load_feature_builder()
    E = C.load_episode(eid, ep)
    if hist is None:
        hist = obf.Stage0OnlineHistory(eid)
    rows = []
    for h in E["holds"]:
        out = hist.add_executed_step(h)
        p = predictor.predict(out["x77"])
        rows.append({
            "env_id": eid, "episode": int(ep), "hold": int(h["hold_index"]),
            "x77": np.asarray(out["x77"], np.float64),
            "mu_um": float(p["mu_um"]), "sigma_um": float(p["sigma_um"]),
            "truth_um": float(E["physical_ground_truth"]["clearance_um"]),
            "F_n": float(h["steady_force_n"]),
            "x_um": float(h["steady_actual_offset_um"]),
            "contact": bool(float(h["steady_force_n"]) > 0.04),
            "raw": copy.deepcopy(h),
        })
    if reset and hist is not None and False:
        pass
    return rows, hist, E


def build_reset(env_ids, predictor):
    all_rows = []
    per_env = {}
    for eid in sorted(env_ids):
        _, eps = C.episode_paths(eid)
        per_env[eid] = []
        for ep in eps:
            rows, _, _ = episode_rows(eid, ep, predictor, reset=True)
            per_env[eid].append(rows)
            all_rows.extend(rows)
    return all_rows, per_env


def build_persistent(env_ids, predictor):
    obf = C.load_feature_builder()
    all_rows = []
    per_env = {}
    for eid in sorted(env_ids):
        _, eps = C.episode_paths(eid)
        hist = obf.Stage0OnlineHistory(eid)
        per_env[eid] = []
        for ep in eps:
            rows, hist, _ = episode_rows(eid, ep, predictor, reset=False, hist=hist)
            hist.end_episode()
            per_env[eid].append(rows)
            all_rows.extend(rows)
    return all_rows, per_env


def first_contact(rows):
    for r in rows:
        if r["contact"]:
            return r
    return None


def static_test(rows, predictor, n_states=120, repeats=50, seed=20261207):
    rng = np.random.default_rng(seed)
    by_env = {}
    for r in rows:
        by_env.setdefault(r["env_id"], []).append(r)
    chosen = []
    for eid in sorted(by_env):
        idx = rng.choice(len(by_env[eid]), size=min(4, len(by_env[eid])), replace=False)
        chosen.extend(by_env[eid][int(i)] for i in idx)
    chosen = chosen[:n_states]
    max_drift = 0.0
    max_sigma_drift = 0.0
    per_state = []
    for r in chosen:
        base = predictor.predict(r["x77"])
        mus = []
        sigs = []
        for _ in range(repeats):
            p = predictor.predict(r["x77"])
            mus.append(p["mu_um"])
            sigs.append(p["sigma_um"])
        d = float(np.max(np.abs(np.asarray(mus) - base["mu_um"])))
        ds = float(np.max(np.abs(np.asarray(sigs) - base["sigma_um"])))
        max_drift = max(max_drift, d)
        max_sigma_drift = max(max_sigma_drift, ds)
        per_state.append({"env_id": r["env_id"], "episode": r["episode"],
                          "hold": r["hold"], "mu_um": base["mu_um"],
                          "max_drift_um": d, "max_sigma_drift_um": ds})
    # Reload checkpoint and compare on the same states.
    pred2 = C.EnsemblePredictor(C.load_ensemble())
    reload_diff = 0.0
    for r in chosen:
        reload_diff = max(reload_diff, abs(pred2.predict(r["x77"])["mu_um"] -
                                           predictor.predict(r["x77"])["mu_um"]))
    status = "PASS" if max_drift <= 1e-9 and reload_diff <= 1e-9 else "FAIL"
    return {
        "status": status,
        "n_states": len(chosen), "repeats": repeats,
        "max_abs_mu_drift_um": max_drift,
        "max_abs_sigma_drift_um": max_sigma_drift,
        "checkpoint_reload_max_abs_diff_um": reload_diff,
        "acceptance": "max repeated-inference drift <= 1e-9 um and reload diff <= 1e-9",
        "per_state": per_state,
    }


def sequential_test(per_env, split_by_env, main_reset=True):
    eps = []
    for eid, eps_list in per_env.items():
        for rows in eps_list:
            fc = first_contact(rows)
            if fc is None:
                continue
            i0 = rows.index(fc)
            post = rows[i0:]
            err = np.array([r["mu_um"] - r["truth_um"] for r in post])
            dmu = np.diff([r["mu_um"] for r in post])
            slope = 0.0
            if len(err) >= 3:
                x = np.arange(len(err), dtype=float)
                slope = float(np.polyfit(x, err, 1)[0])
            eps.append({
                "env_id": eid, "episode": rows[0]["episode"], "split": split_by_env[eid],
                "n_post_contact": len(post),
                "first_contact_mu_um": float(fc["mu_um"]),
                "truth_um": float(fc["truth_um"]),
                "first_contact_abs_error_um": float(abs(fc["mu_um"] - fc["truth_um"])),
                "final_abs_error_um": float(abs(post[-1]["mu_um"] - post[-1]["truth_um"])),
                "median_abs_error_um": float(np.median(np.abs(err))),
                "max_abs_error_um": float(np.max(np.abs(err))),
                "mean_delta_mu_um": float(np.mean(np.abs(dmu))) if len(dmu) else 0.0,
                "max_delta_mu_um": float(np.max(np.abs(dmu))) if len(dmu) else 0.0,
                "bias_slope_um_per_hold": slope,
                "finite": bool(np.all(np.isfinite([r["mu_um"] for r in post]))),
            })
    def agg(key):
        a = np.array([e[key] for e in eps], float)
        return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)),
                "max": float(np.max(a)), "mean": float(np.mean(a))}
    finite = all(e["finite"] for e in eps)
    med_final = np.median([e["final_abs_error_um"] for e in eps])
    med_first = np.median([e["first_contact_abs_error_um"] for e in eps])
    status = "PASS" if finite and med_final <= 60.0 and med_first <= 60.0 else "FAIL"
    return {
        "status": status,
        "history_protocol": "reset per episode" if main_reset else "persistent",
        "n_episodes": len(eps),
        "by_split": {s: int(sum(1 for e in eps if e["split"] == s))
                     for s in sorted({e["split"] for e in eps})},
        "first_contact_abs_error_um": agg("first_contact_abs_error_um"),
        "final_abs_error_um": agg("final_abs_error_um"),
        "median_abs_error_um": agg("median_abs_error_um"),
        "max_abs_error_um": agg("max_abs_error_um"),
        "max_delta_mu_um": agg("max_delta_mu_um"),
        "bias_slope_um_per_hold": agg("bias_slope_um_per_hold"),
        "acceptance": "finite and median first-contact/final absolute error <= 60 um",
        "episodes": eps,
    }


def switching_test(eid_a, eid_b, predictor, ep=0):
    rows_a, _, Ea = episode_rows(eid_a, ep, predictor, reset=True)
    rows_b, _, Eb = episode_rows(eid_b, ep, predictor, reset=True)
    # reset: A episode then B episode with a fresh history
    rows_b2, _, _ = episode_rows(eid_b, ep, predictor, reset=True)
    fca = first_contact(rows_a)
    fcb = first_contact(rows_b)
    fcb2 = first_contact(rows_b2)
    # persistent: one history across A then B
    obf = C.load_feature_builder()
    hist = obf.Stage0OnlineHistory(eid_a)
    rows_ap, hist, _ = episode_rows(eid_a, ep, predictor, reset=False, hist=hist)
    hist.end_episode()
    rows_bp, hist, _ = episode_rows(eid_b, ep, predictor, reset=False, hist=hist)
    fcbp = first_contact(rows_bp)
    return {
        "pair": [eid_a, eid_b],
        "truth_a_um": float(Ea["physical_ground_truth"]["clearance_um"]),
        "truth_b_um": float(Eb["physical_ground_truth"]["clearance_um"]),
        "reset_first_contact_mu_um": None if fcb2 is None else float(fcb2["mu_um"]),
        "reset_first_contact_abs_error_um": None if fcb2 is None else float(abs(fcb2["mu_um"] - fcb2["truth_um"])),
        "persistent_first_contact_mu_um": None if fcbp is None else float(fcbp["mu_um"]),
        "persistent_first_contact_abs_error_um": None if fcbp is None else float(abs(fcbp["mu_um"] - fcbp["truth_um"])),
        "standalone_first_contact_mu_um": None if fcb is None else float(fcb["mu_um"]),
        "reset_equals_standalone": bool(
            fcb2 is not None and fcb is not None and
            abs(fcb2["mu_um"] - fcb["mu_um"]) <= 1e-9),
        "mu_jump_a_last_to_b_first_um": (
            None if fca is None or fcb2 is None else float(abs(fcb2["mu_um"] - rows_a[-1]["mu_um"]))),
        "reset_final_abs_error_um": float(abs(rows_b2[-1]["mu_um"] - rows_b2[-1]["truth_um"])),
        "persistent_final_abs_error_um": float(abs(rows_bp[-1]["mu_um"] - rows_bp[-1]["truth_um"])),
        "reset_reconverged_30um": bool(abs(rows_b2[-1]["mu_um"] - rows_b2[-1]["truth_um"]) <= 30.0),
        "persistent_reconverged_30um": bool(abs(rows_bp[-1]["mu_um"] - rows_bp[-1]["truth_um"]) <= 30.0),
        "note": "main = reset; persistent is a separate control, not mixed into main",
    }


def history_test(rows, predictor, n_targets=100, seed=20261207):
    rng = np.random.default_rng(seed)
    chosen = [r for r in rows if r["hold"] >= 2]
    if len(chosen) > n_targets:
        chosen = [chosen[i] for i in rng.choice(len(chosen), n_targets, replace=False)]
    out = []
    # cache episode raw holds
    cache = {}
    for r in chosen:
        key = (r["env_id"], r["episode"])
        if key not in cache:
            cache[key] = C.load_episode(*key)["holds"]
        holds = cache[key]
        cur = r["raw"]
        upto = [h for h in holds if int(h["hold_index"]) <= int(cur["hold_index"])]
        if not upto:
            continue
        # baseline replay (same as main reset)
        base_hist = C.load_feature_builder().Stage0OnlineHistory(r["env_id"])
        base_row = None
        for h in upto:
            base_row = base_hist.add_executed_step(h)
        base_pred = predictor.predict(base_row["x77"])["mu_um"]
        # reset: only current hold, hold_index=0
        h0 = copy.deepcopy(cur)
        h0["hold_index"] = 0
        hist0 = C.load_feature_builder().Stage0OnlineHistory(r["env_id"])
        r0 = hist0.add_executed_step(h0)
        reset_pred = predictor.predict(r0["x77"])["mu_um"]
        # permutation: permute all past holds, keep current last
        prior = [copy.deepcopy(h) for h in upto[:-1]]
        order = rng.permutation(len(prior)) if prior else np.array([], int)
        perm = [prior[int(i)] for i in order] + [copy.deepcopy(cur)]
        histp = C.load_feature_builder().Stage0OnlineHistory(r["env_id"])
        rp = None
        for h in perm:
            rp = histp.add_executed_step(h)
        perm_pred = predictor.predict(rp["x77"])["mu_um"]
        # future perturbation: alter holds strictly after current, replay up to current
        fut = copy.deepcopy(holds)
        for h in fut:
            if int(h["hold_index"]) > int(cur["hold_index"]):
                h["steady_force_n"] = 0.0
                h["steady_actual_offset_um"] = 0.0
                h["target_offset_um"] = 0.0
        histf = C.load_feature_builder().Stage0OnlineHistory(r["env_id"])
        rf = None
        for h in fut:
            if int(h["hold_index"]) > int(cur["hold_index"]):
                break
            rf = histf.add_executed_step(h)
        future_pred = predictor.predict(rf["x77"])["mu_um"]
        out.append({
            "env_id": r["env_id"], "episode": r["episode"], "hold": r["hold"],
            "baseline_mu_um": float(base_pred),
            "reset_mu_um": float(reset_pred),
            "permuted_mu_um": float(perm_pred),
            "future_perturbed_mu_um": float(future_pred),
            "reset_changed": bool(abs(reset_pred - base_pred) > 1e-9),
            "permutation_changed": bool(abs(perm_pred - base_pred) > 1e-9),
            "future_invariance": bool(abs(future_pred - base_pred) <= 1e-9),
            "finite": bool(np.all(np.isfinite([base_pred, reset_pred, perm_pred, future_pred]))),
        })
    n = len(out)
    status = "PASS" if n > 0 and all(o["finite"] for o in out) and all(o["future_invariance"] for o in out) else "FAIL"
    return {
        "status": status,
        "n_targets": n,
        "n_reset_changed": int(sum(o["reset_changed"] for o in out)),
        "n_permutation_changed": int(sum(o["permutation_changed"] for o in out)),
        "n_future_invariance": int(sum(o["future_invariance"] for o in out)),
        "max_abs_reset_change_um": float(max((abs(o["reset_mu_um"] - o["baseline_mu_um"]) for o in out), default=0.0)),
        "max_abs_permutation_change_um": float(max((abs(o["permuted_mu_um"] - o["baseline_mu_um"]) for o in out), default=0.0)),
        "future_perturbation_max_abs_diff_um": float(max((abs(o["future_perturbed_mu_um"] - o["baseline_mu_um"]) for o in out), default=0.0)),
        "acceptance": ("all predictions finite; future perturbation exactly invariant; "
                       "reset/permutation may legitimately change predictions"),
        "targets": out,
    }


def main():
    C.ensure_trackb()
    t0 = time.time()
    pred = C.EnsemblePredictor(C.load_ensemble())
    _, envs = C.load_registry()
    train_envs = sorted(e for e, r in envs.items() if r["split"] == "train")
    val_envs = sorted(e for e, r in envs.items() if r["split"] == "val")
    rows_reset, per_env_reset = build_reset(train_envs + val_envs, pred)
    rows_persist, per_env_persist = build_persistent(train_envs + val_envs, pred)
    split_by_env = {e: envs[e]["split"] for e in envs}

    static = static_test([r for r in rows_reset if split_by_env[r["env_id"]] == "train"],
                         pred)
    seq_main = sequential_test(per_env_reset, split_by_env, main_reset=True)
    seq_persist = sequential_test(per_env_persist, split_by_env, main_reset=False)
    # Only pairs where BOTH episodes make contact are usable for a first-contact
    # comparison.  L260_S0/L700_S0 have no contact in the Stage-0 probe, so they are
    # not valid switching targets (L260_S2 is the contact-capable L260 train env).
    pairs = [("L020_S0", "L070_S0"), ("L070_S0", "L130_S0"),
             ("L130_S0", "L260_S2"), ("L020_S3", "L070_S3"),
             ("L040_S0", "L130_S0")]
    switching = [switching_test(a, b, pred) for a, b in pairs]
    applicable = [x for x in switching
                  if x["reset_first_contact_mu_um"] is not None]
    switching_ok = bool(applicable) and all(x["reset_equals_standalone"] for x in applicable)
    switch_status = "PASS" if switching_ok else "FAIL"
    hist = history_test([r for r in rows_reset if split_by_env[r["env_id"]] == "train"],
                        pred)
    statuses = [static["status"], seq_main["status"], switch_status, hist["status"]]
    out = {
        "schema": "m4.trackb.b5_belief_stability.v1",
        "stage": "M4.0-TrackB",
        "status": "PASS" if all(s == "PASS" for s in statuses) else "FAIL",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_scope": {
            "train_envs": len(train_envs), "val_envs": len(val_envs),
            "test_envs_loaded": False,
            "main_history_protocol": "reset per episode",
            "cross_episode_persistent_control": "reported separately, not in main",
        },
        "experiments": {
            "static": static,
            "sequential": seq_main,
            "environment_switching": {
                "status": switch_status,
                "main": "reset history per episode",
                "persistent_control": "one history across A->B; reported separately",
                "pairs": switching,
            },
            "history_reset_permutation": hist,
            "cross_episode_persistent_control": seq_persist,
        },
        "summary": {
            "static_max_drift_um": static["max_abs_mu_drift_um"],
            "sequential_median_first_contact_error_um":
                seq_main["first_contact_abs_error_um"]["median"],
            "sequential_median_final_error_um": seq_main["final_abs_error_um"]["median"],
            "persistent_median_final_error_um":
                seq_persist["final_abs_error_um"]["median"],
            "switching_reset_all_equal_standalone": switching_ok,
            "switching_reset_reconverged_pairs": int(sum(
                1 for x in applicable if x["reset_reconverged_30um"])),
            "switching_applicable_pairs": len(applicable),
            "history_future_invariance": hist["n_future_invariance"] == hist["n_targets"],
            "status_by_experiment": {
                "static": static["status"], "sequential": seq_main["status"],
                "environment_switching": switch_status,
                "history_reset_permutation": hist["status"],
            },
        },
        "elapsed_s": time.time() - t0,
    }
    C.write_json(os.path.join(C.TRACKB, "stability.json"), out)
    C.write_sha256_manifest(C.TRACKB, os.path.join(C.TRACKB, "SHA256SUMS_B5.txt"))
    print(json.dumps({"status": out["status"], "summary": out["summary"],
                      "switching": switching, "elapsed_s": out["elapsed_s"]},
                     indent=1)[:9000])


if __name__ == "__main__":
    main()
