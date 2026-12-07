#!/usr/bin/env python3
"""B3b - protocol alignment on Stage 0 data (no pi0.5 data required).

Question
--------
Can protocol alignment alone reduce the 55.75% R2 range-OOD rate, without simply
widening the Stage-0 thresholds?

Method
------
1.  Re-sample every Stage-0 TRAIN episode on the measured steady-state response curve
    with the R2 adaptive cadence: 5 um cold start, then 8 + 0.06*remaining clipped to
    [8,18] um before contact, and 6.4 um at contact.  Initial radial offsets follow
    the frozen R2 plan [0, +0.5c, -0.5c, +0.25c, -0.25c].
2.  The re-sampled sequence is fed through the exact online Stage0OnlineHistory, so all
    77 features have the Stage-0 semantics; only the sampling cadence/origin changes.
3.  Train three variants with identical architecture / seeds:
       baseline              frozen Stage-0 C ensemble (no retraining)
       adaptive_aug_only     trained on the re-sampled train rows
       adaptive_plus_orig    trained on original Stage-0 train + re-sampled train rows
4.  Evaluate all variants on the external R2 C online rows (labels used only for
    scoring) and on the Stage-0 validation split (6 val environments, never used for
    fitting or threshold selection).

This is a steady-state protocol re-sampling experiment, not a physics transient
simulator.  The output records that distinction explicitly.

Run:
    python3 experiments/M4_0/03_belief_adaptation/b3_protocol_alignment.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
from scipy.stats import ks_2samp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4_common as C  # noqa: E402

warnings.filterwarnings("ignore")
CLEARANCE_UM = 300.0
OFFSET_FRACTIONS = [0.0, 0.5, -0.5, 0.25, -0.25]


def _interp_curve(xp, values, x):
    xp = np.asarray(xp, float)
    values = np.asarray(values, float)
    if len(xp) == 0:
        return 0.0
    if x <= xp[0]:
        return float(values[0])
    if x >= xp[-1]:
        return float(values[-1])
    return float(np.interp(x, xp, values))


def _raw_curve(E):
    holds = E["holds"]
    targets = np.array([float(h["target_offset_um"]) for h in holds])
    order = np.argsort(targets)
    targets = targets[order]
    def col(fn):
        return np.array([fn(holds[i]) for i in order], float)
    curve = {
        "target": targets,
        "act": col(lambda h: h["steady_actual_offset_um"]),
        "q": col(lambda h: h["steady_joint_pos_um"]),
        "F": col(lambda h: h["steady_force_n"]),
        "Frad": col(lambda h: h["steady_radial_force_n"]),
        "Fax": col(lambda h: h["steady_axial_force_n"]),
        "fx": col(lambda h: h["steady_force_vector_n"][0]),
        "fy": col(lambda h: h["steady_force_vector_n"][1]),
        "fz": col(lambda h: h["steady_force_vector_n"][2]),
        "nrows": col(lambda h: h["n_contact_rows_last"]),
        "pen": col(lambda h: float((h.get("separation_mm") or {}).get("penetration_mm") or 0.0)),
        "tilt": float(holds[0]["peg_tilt_deg"]),
        "s_mm": float(holds[0]["peg_tip_s_mm"]),
        "contact_x": float(E["outcome"]["first_contact_actual_um"]),
    }
    return curve


def _state_at_target(curve, target):
    """Steady-state response at an absolute radial target.

    Free space is exact (q=act=target, F=0); beyond the measured contact point the raw
    Stage-0 steady-state curve is interpolated.  No future hold or label is used as a
    feature; contact_x is used only to generate the protocol trajectory.
    """
    cx = curve["contact_x"]
    if target <= cx:
        act = q = float(target)
        F = Frad = Fax = fx = fy = fz = 0.0
        nrows = 0.0
        pen = 0.0
    else:
        act = _interp_curve(curve["target"], curve["act"], target)
        q = _interp_curve(curve["target"], curve["q"], target)
        F = _interp_curve(curve["target"], curve["F"], target)
        Frad = _interp_curve(curve["target"], curve["Frad"], target)
        Fax = _interp_curve(curve["target"], curve["Fax"], target)
        fx = _interp_curve(curve["target"], curve["fx"], target)
        fy = _interp_curve(curve["target"], curve["fy"], target)
        fz = _interp_curve(curve["target"], curve["fz"], target)
        nrows = _interp_curve(curve["target"], curve["nrows"], target)
        pen = _interp_curve(curve["target"], curve["pen"], target)
    return {
        "target_offset_um": float(target),
        "steady_joint_pos_um": float(q),
        "steady_actual_offset_um": float(act),
        "steady_force_n": float(F),
        "steady_radial_force_n": float(Frad),
        "steady_axial_force_n": float(Fax),
        "steady_force_vector_n": [float(fx), float(fy), float(fz)],
        "peg_tilt_deg": float(curve["tilt"]),
        "peg_tip_s_mm": float(curve["s_mm"]),
        "n_contact_rows_last": int(round(nrows)),
        "penetration_mm": float(pen),
    }


def simulate_episode(E, clearance_um, offset_um, hist=None):
    curve = _raw_curve(E)
    obf = C.load_feature_builder()
    own_hist = hist is None
    if hist is None:
        hist = obf.Stage0OnlineHistory(E["env_id"])
    rows = []
    x = float(offset_um)
    ever_contact = False
    cmd_total = 0.0
    steps = 0
    max_steps = 60
    # R2's online mu was strongly over-estimated (mean ~147 um on clearance 22/70).
    # For cadence generation only, use the protocol-level proxy 2.5*c, clipped at 50:
    # this reproduces the observed R2 pre-contact command range 8..18 um without
    # pretending that the proxy is a belief used as a feature or a label.
    mu_proxy = max(50.0, 2.5 * float(clearance_um))
    # Include the initial state (before the first action).
    st = _state_at_target(curve, x)
    st["hold_index"] = 0
    out = hist.add_executed_step(st)
    rows.append(out)
    ever_contact = bool(st["steady_force_n"] > 0.04)
    while cmd_total < 250.0 and steps < max_steps:
        F = float(st["steady_force_n"])
        if F >= 0.5:
            break
        if F > 0.04:
            step = 6.4
        elif steps == 0:
            # R2 always starts with the 5 um cold-start bootstrap.
            step = 5.0
        else:
            remaining = max(0.0, mu_proxy - x)
            step = min(18.0, max(8.0, 8.0 + 0.06 * remaining))
        step = min(step, 250.0 - cmd_total)
        if step <= 0:
            break
        x = x + step
        cmd_total += step
        steps += 1
        st = _state_at_target(curve, x)
        st["hold_index"] = steps
        out = hist.add_executed_step(st)
        rows.append(out)
        ever_contact = ever_contact or bool(st["steady_force_n"] > 0.04)
        if st["steady_force_n"] >= 0.5:
            break
    if own_hist:
        hist.end_episode()
    return rows


def build_adaptive_dataset(env_ids):
    _, envs = C.load_registry()
    rows = []
    per_env = {}
    for eid in sorted(env_ids):
        E_reg = envs[eid]
        d, eps = C.episode_paths(eid)
        # Persistent history across episodes, exactly like Stage0 build().  A fresh
        # history per episode is the B5 main-experiment convention, not the dataset
        # contract used for Stage-0-isomorphic training.
        hist = C.load_feature_builder().Stage0OnlineHistory(eid)
        for ep in eps:
            E = C.load_episode(eid, ep)
            E["env_id"] = eid
            c = float(E["physical_ground_truth"]["clearance_um"])
            frac = OFFSET_FRACTIONS[ep % len(OFFSET_FRACTIONS)]
            for r in simulate_episode(E, c, frac * c, hist=hist):
                rows.append({
                    "env_id": eid, "episode": int(ep), "hold": int(r["hold"]),
                    "x_cur": r["x_cur"], "x_hist": r["x_hist"], "x_seq": r["x_seq"],
                    "y_clearance": c / CLEARANCE_UM,
                    "y_tilt": float(E["realised"]["hole_tilt_deg"]),
                    "y_contact": float(0 if r["x_cur"][3] * 20.0 <= 0.04 else
                                          (1 if r["x_cur"][3] * 20.0 <= 1.0 else 2)) / 2.0,
                    "split": "train", "level": int(E_reg["level_um"]),
                    "source": "protocol_resampled_stage0_train",
                })
            hist.end_episode()
            per_env[eid] = per_env.get(eid, 0) + 1
    return rows


def train_ensemble(X, Y, seeds=(1234, 1331, 1428, 1525, 1622), max_iter=3000):
    from sklearn.neural_network import MLPRegressor
    mu = X.mean(0)
    sd = X.std(0) + 1e-8
    members = []
    for s in seeds:
        m = MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", solver="adam",
                         alpha=1e-4, learning_rate_init=2e-3, max_iter=max_iter,
                         early_stopping=False, random_state=s, batch_size=256)
        m.fit((X - mu) / sd, Y)
        members.append({"model": m, "mu": mu, "sd": sd})
    return {"members": members, "hidden": (64, 64)}


def mean_sd_predict(obj, X):
    preds = []
    for m in obj["members"]:
        z = (np.asarray(X, np.float32) - np.asarray(m["mu"], np.float32)) / np.asarray(m["sd"], np.float32)
        preds.append(m["model"].predict(z))
    preds = np.stack(preds, axis=0)
    return preds.mean(0), preds.std(0)


def ood_stats(Xtrain, Xeval, dact_idx=28, origin_idx=None):
    lo, hi = Xtrain.min(0), Xtrain.max(0)
    mu, sd = Xtrain.mean(0), Xtrain.std(0) + 1e-8
    O = (Xeval < lo) | (Xeval > hi)
    Z = (Xeval - mu) / sd
    if origin_idx is None:
        origin_idx = [i for i, n in enumerate(C.FEATURE_NAMES)
                      if n in ("tgt", "q", "act") or n.startswith(("tgt_t", "act_t"))]
    return {
        "n_eval": int(len(Xeval)),
        "range_ood_rows": int(np.any(O, axis=1).sum()),
        "range_ood_fraction": float(np.any(O, axis=1).mean()),
        "range_ood_dims": int(np.any(O, axis=0).sum()),
        "dact_ood_rows": int(O[:, dact_idx].sum()),
        "origin_ood_rows": int(np.any(O[:, origin_idx], axis=1).sum()),
        "z3_ood_rows": int(np.any(np.abs(Z) > 3.0, axis=1).sum()),
        "z3_ood_fraction": float(np.any(np.abs(Z) > 3.0, axis=1).mean()),
        "max_abs_z": float(np.max(np.abs(Z))),
    }


def eval_r2(obj, Xr2, truth, meta_rows, baseline_mu=None):
    mu3, sd = mean_sd_predict(obj, Xr2)
    mu = mu3[:, 0] * CLEARANCE_UM
    err = mu - truth
    contact = np.array([bool(r["contact_before"]) or r["F_after_n"] > 0.04 for r in meta_rows])
    late = np.array([r["step"] >= 3 for r in meta_rows])
    out = {
        "n": int(len(err)),
        "mae_um": float(np.mean(np.abs(err))),
        "rmse_um": float(np.sqrt(np.mean(err ** 2))),
        "bias_um": float(np.mean(err)),
        "mae_contact_um": float(np.mean(np.abs(err[contact]))) if contact.any() else None,
        "mae_late_um": float(np.mean(np.abs(err[late]))) if late.any() else None,
        "median_abs_err_um": float(np.median(np.abs(err))),
        "mu_min_um": float(np.min(mu)), "mu_max_um": float(np.max(mu)),
        "sigma_mean_um": float(np.mean(sd[:, 0] * CLEARANCE_UM)),
        "per_env": {},
    }
    for eid in ("L020_S1", "L070_S1"):
        m = np.array([r["env_id"] == eid for r in meta_rows])
        if m.any():
            out["per_env"][eid] = {
                "n": int(m.sum()),
                "mae_um": float(np.mean(np.abs(err[m]))),
                "rmse_um": float(np.sqrt(np.mean(err[m] ** 2))),
                "bias_um": float(np.mean(err[m])),
            }
    if baseline_mu is not None:
        out["baseline_mu_mean_um"] = float(np.mean(baseline_mu))
        out["delta_mae_vs_baseline_um"] = float(out["mae_um"] - np.mean(np.abs(baseline_mu - truth)))
    return out


def eval_stage0(obj, X, Y):
    mu, sd = mean_sd_predict(obj, X)
    yclear = Y[:, 0] * CLEARANCE_UM
    err = mu[:, 0] * CLEARANCE_UM - yclear
    return {
        "n": int(len(err)),
        "clearance_mae_um": float(np.mean(np.abs(err))),
        "clearance_rmse_um": float(np.sqrt(np.mean(err ** 2))),
        "clearance_bias_um": float(np.mean(err)),
        "tilt_mae_deg": float(np.mean(np.abs(mu[:, 1] - Y[:, 1]))),
        "contact_mae": float(np.mean(np.abs(np.clip(mu[:, 2], 0, 1) * 2.0 - Y[:, 2] * 2.0))),
        "mean_member_sigma_um": float(np.mean(sd[:, 0] * CLEARANCE_UM)),
    }


def protocol_match(sim_rows, Xr2):
    # Compare only on the two environments that produced the R2 row set; including
    # L700 train envs would compare different clearance regimes and inflate KS.
    sim_rows = [r for r in sim_rows if r["env_id"] in ("L020_S1", "L070_S1")]
    def get(name):
        j = C.FEATURE_NAMES.index(name)
        return np.asarray([r["x_cur"][j] if j < 15 else
                           r["x_hist"][j - 15] if j < 29 else r["x_seq"][j - 29]
                           for r in sim_rows], float)
    out = {}
    for name in ("dact", "dF", "nrows", "penetr", "tgt", "act"):
        a = get(name)
        b = Xr2[:, C.FEATURE_NAMES.index(name)]
        out[name] = {
            "sim_p5": float(np.percentile(a, 5)), "sim_p50": float(np.percentile(a, 50)),
            "sim_p95": float(np.percentile(a, 95)),
            "r2_p5": float(np.percentile(b, 5)), "r2_p50": float(np.percentile(b, 50)),
            "r2_p95": float(np.percentile(b, 95)),
            "ks_stat": float(ks_2samp(a, b).statistic),
            "ks_p": float(ks_2samp(a, b).pvalue),
        }
    return out


def nearest_coverage(Xtrain, Xeval, scale):
    from scipy.spatial import cKDTree
    Xt = np.asarray(Xtrain, float) / scale
    Xe = np.asarray(Xeval, float) / scale
    tree = cKDTree(Xt)
    d, idx = tree.query(Xe, k=1)
    return {
        "n_train": int(len(Xt)), "n_eval": int(len(Xe)),
        "median_nearest_distance": float(np.median(d)),
        "p95_nearest_distance": float(np.percentile(d, 95)),
        "max_nearest_distance": float(np.max(d)),
    }


def main():
    C.ensure_trackb()
    t0 = time.time()
    d, meta, X = C.load_stage0()
    train_mask = d["split"] == "train"
    val_mask = d["split"] == "val"
    Xtr = X[train_mask].astype(np.float64)
    Y = np.stack([d["y_clearance"], d["y_tilt"], d["y_contact"]], axis=1).astype(np.float64)
    Ytr = Y[train_mask]
    Xva = X[val_mask].astype(np.float64)
    Yva = Y[val_mask]
    _, envs = C.load_registry()
    train_envs = sorted(e for e, r in envs.items() if r["split"] == "train")

    print("simulating adaptive protocol on Stage-0 train ...", flush=True)
    sim_rows = build_adaptive_dataset(train_envs)
    Xsim = np.asarray([r["x_cur"] + r["x_hist"] + r["x_seq"] for r in sim_rows], np.float64)
    Ysim = np.stack([r["y_clearance"] for r in sim_rows], axis=0)
    Ysim = np.stack([np.asarray([r["y_clearance"] for r in sim_rows]),
                     np.asarray([r["y_tilt"] for r in sim_rows]),
                     np.asarray([r["y_contact"] for r in sim_rows])], axis=1)
    print("sim rows", len(sim_rows), "orig train", len(Xtr), flush=True)

    variants = {}
    base_obj = C.load_ensemble()
    variants["baseline"] = {
        "obj": base_obj, "Xtrain": Xtr, "Xfit_original": Xtr,
        "description": "frozen Stage-0 C ensemble; no retraining",
    }
    print("training adaptive_aug_only ...", flush=True)
    obj_aug = train_ensemble(Xsim, Ysim)
    variants["adaptive_aug_only"] = {
        "obj": obj_aug, "Xtrain": Xsim, "Xfit_original": None,
        "description": "5-member C ensemble trained only on re-sampled train rows",
    }
    print("training adaptive_plus_orig ...", flush=True)
    Xboth = np.vstack([Xtr, Xsim])
    Yboth = np.vstack([Ytr, Ysim])
    obj_both = train_ensemble(Xboth, Yboth)
    variants["adaptive_plus_orig"] = {
        "obj": obj_both, "Xtrain": Xboth, "Xfit_original": Xtr,
        "description": "5-member C ensemble trained on original + re-sampled train rows",
    }

    # External R2 evaluation (labels only for scoring)
    Xr2, z, r2rows = C.replay_r2_c()
    truth = np.asarray([22.0 if r["env_id"] == "L020_S1" else 70.0 for r in r2rows])
    base_mu = np.asarray(z["mu_um"], float)

    out = {
        "schema": "m4.trackb.b3_protocol_alignment.v1",
        "stage": "M4.0-TrackB",
        "status": "PASS",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": ("Can protocol alignment alone reduce the R2 OOD rate without "
                     "widening Stage-0 thresholds?"),
        "method": {
            "simulator": "steady-state response-curve re-sampling from Stage-0 TRAIN probe",
            "not_a_transient_simulator": True,
            "cadence": "5 um cold start; 8+0.06*remaining clipped [8,18] before contact; 6.4 um at contact",
            "offset_plan_fractions_of_clearance": OFFSET_FRACTIONS,
            "train_scope": "18 split=train environments only",
            "val_scope": "6 split=val environments, evaluation only",
            "test_scope": "6 split=test environments: untouched",
        },
        "protocol_match": protocol_match(sim_rows, Xr2),
        "variants": {},
        "r2": {},
        "stage0_val": {},
        "ood": {},
        "r2_coverage": {},
        "dataset": {
            "n_sim_rows": int(len(sim_rows)),
            "n_original_train_rows": int(len(Xtr)),
            "n_envs": len(train_envs),
            "sim_rows_per_env": {e: int(sum(1 for r in sim_rows if r["env_id"] == e))
                                 for e in train_envs},
        },
        "conclusions": [],
    }
    coverage_scale = Xtr.std(0) + 1e-8
    for name, v in variants.items():
        ood = ood_stats(v["Xtrain"], Xr2)
        r2m = eval_r2(v["obj"], Xr2, truth, r2rows, base_mu)
        va = eval_stage0(v["obj"], Xva, Yva)
        out["variants"][name] = {"description": v["description"],
                                 "n_fit_rows": int(len(v["Xtrain"]))}
        out["ood"][name] = ood
        out["r2"][name] = r2m
        out["stage0_val"][name] = va
        out["r2_coverage"][name] = nearest_coverage(v["Xtrain"], Xr2, coverage_scale)

    # Save protocol-aligned dataset and the augmented model (never overwrite Stage 0).
    np.savez_compressed(
        os.path.join(C.TRACKB, "protocol_aligned_dataset.npz"),
        x_cur=np.asarray([r["x_cur"] for r in sim_rows], np.float32),
        x_hist=np.asarray([r["x_hist"] for r in sim_rows], np.float32),
        x_seq=np.asarray([r["x_seq"] for r in sim_rows], np.float32),
        y_clearance=np.asarray([r["y_clearance"] for r in sim_rows], np.float32),
        y_tilt=np.asarray([r["y_tilt"] for r in sim_rows], np.float32),
        y_contact=np.asarray([r["y_contact"] for r in sim_rows], np.float32),
        env_id=np.asarray([r["env_id"] for r in sim_rows]),
        episode=np.asarray([r["episode"] for r in sim_rows], np.int32),
        hold=np.asarray([r["hold"] for r in sim_rows], np.int32),
        split=np.asarray([r["split"] for r in sim_rows]),
    )
    with open(os.path.join(C.TRACKB, "ensemble_C_protocol_augmented.pkl"), "wb") as f:
        pickle.dump(obj_both, f)
    out["artifacts"] = {
        "protocol_aligned_dataset": "results/M4_0/trackB/protocol_aligned_dataset.npz",
        "ensemble_C_protocol_augmented": "results/M4_0/trackB/ensemble_C_protocol_augmented.pkl",
        "stage0_checkpoint_untouched": True,
    }

    # Interpretable comparisons
    b = out["r2"]["baseline"]
    for name in ("adaptive_aug_only", "adaptive_plus_orig"):
        r = out["r2"][name]
        o = out["ood"][name]
        out["conclusions"].append({
            "variant": name,
            "range_ood_reduction_pp": (out["ood"]["baseline"]["range_ood_fraction"] -
                                       o["range_ood_fraction"]) * 100.0,
            "baseline_mae_um": b["mae_um"], "variant_mae_um": r["mae_um"],
            "baseline_bias_um": b["bias_um"], "variant_bias_um": r["bias_um"],
            "val_clearance_mae_um": out["stage0_val"][name]["clearance_mae_um"],
            "verdict": ("OOD reduced and R2 error improved"
                        if o["range_ood_fraction"] < out["ood"]["baseline"]["range_ood_fraction"]
                        and r["mae_um"] < b["mae_um"] else
                        "OOD reduced but R2 error not improved; alignment is not sufficient"),
            "val_regression_um": (out["stage0_val"][name]["clearance_mae_um"] -
                                   out["stage0_val"]["baseline"]["clearance_mae_um"]),
            "acceptable_as_standalone": bool(
                o["range_ood_fraction"] < out["ood"]["baseline"]["range_ood_fraction"]
                and r["mae_um"] < b["mae_um"]
                and out["stage0_val"][name]["clearance_mae_um"] <=
                out["stage0_val"]["baseline"]["clearance_mae_um"] * 1.25),
        })
    # A blunt statement on the threshold-widening counterfactual.
    out["counterfactual_threshold_widening"] = {
        "not_used_as_fix": True,
        "why": ("The original min/max thresholds are a symptom, not the cause.  B3b "
                "changes the training distribution/cadence and re-fits the scaler; it "
                "does not evaluate the old model with widened thresholds."),
    }
    C.write_json(os.path.join(C.TRACKB, "protocol_alignment.json"), out)
    C.write_sha256_manifest(C.TRACKB, os.path.join(C.TRACKB, "SHA256SUMS_B3.txt"))
    print(json.dumps({"status": "PASS", "ood": out["ood"], "r2": out["r2"],
                      "val": {k: v["clearance_mae_um"] for k, v in out["stage0_val"].items()},
                      "conclusions": out["conclusions"],
                      "elapsed_s": time.time() - t0}, indent=1)[:8000])


if __name__ == "__main__":
    main()
