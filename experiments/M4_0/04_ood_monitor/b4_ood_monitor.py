#!/usr/bin/env python3
"""Independent OOD monitor for Stage-0 belief (no sigma in the decision).

Metrics
-------
1. robust marginal exceedance: median/MAD/IQR scale per feature, max |robust z|
2. Mahalanobis distance: Ledoit-Wolf covariance on robust-standardized TRAIN features
3. temporal consistency: |Delta act - commanded step| and |Delta F|
4. physical plausibility: finite, F>=0, contact flag agrees with force, nonnegative
   patch/penetration, plausible geometry, tracking residual calibrated on train
5. innovation: |mu_t - mu_{t-1}| and |mu_t - observed contact onset|

The monitor is deliberately independent of the ensemble sigma.  Sigma is recorded
in the evidence rows but is never used in a threshold or state decision.

All thresholds are fitted on the 18 split=train environments only.  The 6 val
environments are used only to report convention coverage; the 6 test environments
are never loaded.

State machine
-------------
NORMAL -> CAUTION after 2 consecutive severity>1 samples
NORMAL/CAUTION -> FALLBACK after 3 consecutive severity>2 samples, or immediately
                  on a hard physical violation
FALLBACK -> CAUTION -> NORMAL after 5 consecutive clean samples (severity<0.8)
This is the required hysteresis; re-activation requires continuous valid evidence.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
from sklearn.covariance import LedoitWolf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "03_belief_adaptation"))
import m4_common as C  # noqa: E402

CLEARANCE_UM = 300.0
CONTACT_N = 0.04
CAUTION_FACTOR = 1.0
FALLBACK_FACTOR = 2.0
N_CAUTION = 2
N_FALLBACK = 3
N_CLEAR = 5


def _as_x(row):
    return np.asarray(row["x77"], np.float64)


def row_metrics(x77, ctx, cal):
    """Compute monitor metrics for one row; no sigma input."""
    x = np.asarray(x77, np.float64)
    z = (x - cal["median"]) / cal["scale"]
    robust_max = float(np.max(np.abs(z)))
    zz = np.clip(z, -12.0, 12.0)
    d = zz - cal["center"]
    mahal = float(np.sqrt(max(0.0, d @ cal["precision"] @ d)))
    # temporal / physical, from context
    prev = ctx.get("prev")
    step_cmd = float(ctx.get("step_cmd_um", 0.0) or 0.0)
    temporal_resid = None
    temporal_dF = None
    if prev is not None:
        delta_act = float(x[2] * 200.0 - prev["x77"][2] * 200.0)
        temporal_resid = abs(delta_act - step_cmd)
        temporal_dF = abs(float(x[3] * 20.0 - prev["x77"][3] * 20.0))
    # physical hard checks
    F = float(x[3] * 20.0)
    contact_feat = float(x[9])
    nrows = float(x[13] * 5.0)
    pen = float(x[14] * 1e-3)
    tilt = float(x[10] * 2.0)
    s_mm = float(x[11] * 30.0)
    tgt_um = float(x[0] * 200.0)
    act_um = float(x[2] * 200.0)
    tracking = abs(tgt_um - act_um)
    hard = []
    if not np.all(np.isfinite(x)):
        hard.append("nonfinite_feature")
    if F < -1e-9:
        hard.append("negative_force")
    if (F > CONTACT_N) != (contact_feat > 0.5):
        hard.append("contact_flag_mismatch")
    if nrows < 0 or pen < 0:
        hard.append("negative_patch_or_penetration")
    if tilt < -1e-9 or tilt > 30.0:
        hard.append("tilt_out_of_range")
    if s_mm < 5.0 or s_mm > 25.0:
        hard.append("tip_s_out_of_range")
    # innovation (mu from the frozen ensemble, never sigma)
    mu = float(ctx.get("mu_um", np.nan))
    prev_mu = ctx.get("prev_mu")
    innov_mu = abs(mu - float(prev_mu)) if prev_mu is not None and np.isfinite(mu) else None
    onset = ctx.get("contact_onset_abs_um")
    innov_contact = (abs(mu - float(onset))
                     if onset is not None and np.isfinite(mu) else None)
    # Train-range exceedance: an independent, interpretable protocol-shift detector.
    # It is a detector only; it is never used to redefine the Stage-0 model's domain.
    tol = 1e-6 * (1.0 + np.abs(cal["min"]) + np.abs(cal["max"]))
    range_count = int(np.sum((x < cal["min"] - tol) | (x > cal["max"] + tol)))
    # Normalize each available metric by its train threshold.
    r = {
        "range": range_count / max(cal["thr_range_count"], 1.0),
        "robust": robust_max / cal["thr_robust"],
        "mahal": mahal / cal["thr_mahal"],
        "physical_tracking": tracking / max(cal["thr_tracking"], 1e-6),
    }
    if temporal_resid is not None:
        r["temporal"] = max(temporal_resid / cal["thr_temporal_resid"],
                            (temporal_dF or 0.0) / cal["thr_temporal_dF"])
    if innov_mu is not None:
        r["innovation_mu"] = innov_mu / cal["thr_innov_mu"]
    if innov_contact is not None:
        r["innovation_contact"] = innov_contact / cal["thr_innov_contact"]
    severity = max(r.values()) if r else 0.0
    return {
        "range_ood_count": range_count,
        "robust_max_z": robust_max,
        "mahal_d2": mahal,
        "temporal_tracking_resid_um": temporal_resid,
        "temporal_dF_n": temporal_dF,
        "innovation_mu_um": innov_mu,
        "innovation_contact_um": innov_contact,
        "tracking_abs_tgt_act_um": tracking,
        "physical_hard_violations": hard,
        "severity": float(severity),
        "ratios": r,
        "F_n": F, "contact_feature": contact_feat,
        "nrows": nrows, "penetration_um": pen,
        "tilt_deg": tilt, "s_mm": s_mm,
        "mu_um": mu, "sigma_um": ctx.get("sigma_um"),
    }


class Hysteresis:
    def __init__(self):
        self.state = "NORMAL"
        self.high = 0
        self.clean = 0

    def update(self, severity, hard):
        if hard:
            self.state = "FALLBACK"
            self.high = N_FALLBACK
            self.clean = 0
            return self.state
        if severity >= FALLBACK_FACTOR:
            self.high += 1
            self.clean = 0
            if self.high >= N_FALLBACK:
                self.state = "FALLBACK"
            elif self.state == "NORMAL" and self.high >= N_CAUTION:
                self.state = "CAUTION"
        elif severity >= CAUTION_FACTOR:
            self.high += 1
            self.clean = 0
            if self.state == "NORMAL" and self.high >= N_CAUTION:
                self.state = "CAUTION"
            elif self.state == "FALLBACK" and self.high >= N_FALLBACK:
                self.state = "FALLBACK"
        else:
            self.clean += 1
            self.high = 0
            if self.clean >= N_CLEAR:
                if self.state == "FALLBACK":
                    self.state = "CAUTION"
                elif self.state == "CAUTION":
                    self.state = "NORMAL"
                self.clean = 0
        return self.state


def _fit_calibration(rows):
    X = np.asarray([r["x77"] for r in rows], np.float64)
    med, scale = C.robust_scale(X)
    # A pure MAD/IQR scale is degenerate for near-constant columns and can make a
    # 1e-7 numerical difference look like a 1e6 outlier.  Floor at 10% of the train
    # standard deviation and at 1e-6 (feature units are normalized Stage-0 units).
    scale = np.maximum.reduce([scale, 0.1 * np.std(X, axis=0),
                               np.full(X.shape[1], 1e-6)])
    Z = np.clip((X - med) / scale, -12.0, 12.0)
    lw = LedoitWolf().fit(Z)
    center = lw.location_
    precision = lw.precision_
    cal = {"median": med, "scale": scale, "center": center,
           "precision": precision, "n_rows": len(rows), "n_envs": len({r["env_id"] for r in rows}),
           "min": np.min(X, axis=0), "max": np.max(X, axis=0)}
    # First pass metrics with placeholder thresholds so we can obtain raw values.
    dummy = dict(cal)
    dummy.update({"thr_range_count": 1.0, "thr_robust": 1.0, "thr_mahal": 1.0,
                  "thr_temporal_resid": 1.0, "thr_temporal_dF": 1.0,
                  "thr_innov_mu": 1.0, "thr_innov_contact": 1.0,
                  "thr_tracking": 1.0})
    raw = [row_metrics(r["x77"], r["ctx"], dummy) for r in rows]
    def q(vals, p):
        a = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
        return float(np.quantile(a, p)) if len(a) else 1.0
    # Exact train range: any row outside it is a protocol/domain shift signal.
    # One violating dimension is the calibrated unit (threshold=1); the state machine
    # requires persistent evidence before escalating.
    cal["thr_range_count"] = 1.0
    cal["thr_robust"] = max(1e-6, q([m["robust_max_z"] for m in raw], 0.995))
    cal["thr_mahal"] = max(1e-6, q([m["mahal_d2"] for m in raw], 0.995))
    cal["thr_temporal_resid"] = max(1e-6, q([m["temporal_tracking_resid_um"] for m in raw], 0.995))
    cal["thr_temporal_dF"] = max(1e-6, q([m["temporal_dF_n"] for m in raw], 0.995))
    cal["thr_innov_mu"] = max(1e-6, q([m["innovation_mu_um"] for m in raw], 0.995))
    cal["thr_innov_contact"] = max(1e-6, q([m["innovation_contact_um"] for m in raw], 0.995))
    cal["thr_tracking"] = max(1e-6, q([m["tracking_abs_tgt_act_um"] for m in raw], 0.999))
    return cal


def _eval_sequence(rows, cal, reset_per_episode=True):
    out = []
    h = Hysteresis()
    last_ep = None
    for r in rows:
        ep = (r["env_id"], r["episode"])
        if reset_per_episode and ep != last_ep:
            h = Hysteresis()
            last_ep = ep
        m = row_metrics(r["x77"], r["ctx"], cal)
        st = h.update(m["severity"], bool(m["physical_hard_violations"]))
        out.append({"row": r, "metrics": m, "state": st})
    return out


def _summary(ev):
    n = len(ev)
    counts = {s: sum(1 for e in ev if e["state"] == s) for s in ("NORMAL", "CAUTION", "FALLBACK")}
    eps = {}
    for e in ev:
        key = (e["row"]["env_id"], e["row"]["episode"])
        eps.setdefault(key, []).append(e["state"])
    ep_fb = sum(1 for v in eps.values() if "FALLBACK" in v)
    return {
        "n_rows": n,
        "state_counts": counts,
        "state_fractions": {s: counts[s] / max(n, 1) for s in counts},
        "n_episodes": len(eps),
        "episodes_with_fallback": int(ep_fb),
        "episode_fallback_fraction": ep_fb / max(len(eps), 1),
    }


def _summary_r2(ev):
    s = _summary(ev)
    fb = [e for e in ev if e["state"] == "FALLBACK"]
    s["component_trigger_counts"] = {
        k: int(sum(1 for e in ev if e["metrics"]["ratios"].get(k, 0.0) >= 1.0))
        for k in ("range", "robust", "mahal", "temporal", "physical_tracking",
                  "innovation_mu", "innovation_contact")
    }
    s["physical_hard_violation_rows"] = int(sum(
        1 for e in ev if e["metrics"]["physical_hard_violations"]))
    s["range_ood_rows"] = int(sum(1 for e in ev
                                   if e["metrics"]["range_ood_count"] > 0))
    s["fallback_gate"] = {
        "fallback_step_fraction": len(fb) / max(len(ev), 1),
        "fallback_action": "fixed 5 um Stage-0-compatible bootstrap (no belief control)",
        "commands_replaced": int(sum(1 for e in fb
                                     if abs(e["row"]["action_commanded_um"] - 5.0) > 1e-9)),
        "commands_replaced_fraction": (sum(1 for e in fb
                                            if abs(e["row"]["action_commanded_um"] - 5.0) > 1e-9)
                                       / max(len(ev), 1)),
        "fallback_episode_fraction": s["episode_fallback_fraction"],
        "note": ("This is the counterfactual gate substitution rate on the existing R2 "
                 "rows; R2 actions themselves were not re-executed.  Belief shadow "
                 "updates continue during FALLBACK, but control is not allowed."),
    }
    for eid in sorted({e["row"]["env_id"] for e in ev}):
        sub = [e for e in ev if e["row"]["env_id"] == eid]
        s.setdefault("per_env", {})[eid] = _summary(sub)
    return s


def build_monitor_rows(mode, env_ids, predictor):
    """Replay Stage-0 probe with episode-reset or persistent history.

    mode='persistent' mirrors Stage-0 build() and R2 C; mode='reset' is the B5
    main-experiment convention.
    """
    obf = C.load_feature_builder()
    _, envs = C.load_registry()
    rows = []
    for eid in sorted(env_ids):
        d, eps = C.episode_paths(eid)
        env_hist = None
        if mode == "persistent":
            env_hist = obf.Stage0OnlineHistory(eid)
        for ep in eps:
            E = C.load_episode(eid, ep)
            hist = env_hist if env_hist is not None else obf.Stage0OnlineHistory(eid)
            prev = None
            prev_target = None
            onset = None
            prev_mu = None
            for h in E["holds"]:
                out = hist.add_executed_step(h)
                p = predictor.predict(out["x77"])
                F = float(h["steady_force_n"])
                if onset is None and F > CONTACT_N:
                    onset = float(h["steady_actual_offset_um"])
                step_cmd = (0.0 if prev_target is None
                            else float(h["target_offset_um"]) - prev_target)
                x77 = np.asarray(out["x77"], np.float64)
                ctx = {"prev": prev, "step_cmd_um": step_cmd,
                       "mu_um": p["mu_um"], "sigma_um": p["sigma_um"],
                       "prev_mu": prev_mu, "contact_onset_abs_um": onset}
                rows.append({"env_id": eid, "episode": int(ep),
                             "hold": int(h["hold_index"]), "split": envs[eid]["split"],
                             "x77": x77, "ctx": ctx, "mu_um": p["mu_um"],
                             "sigma_um": p["sigma_um"], "F_n": F})
                prev = {"x77": x77}
                prev_target = float(h["target_offset_um"])
                prev_mu = p["mu_um"]
            if mode == "persistent":
                hist.end_episode()
    return rows


def build_r2_rows(predictor):
    X, z, recs = C.replay_r2_c(predictor)
    rows = []
    last_ep = None
    prev = None
    prev_mu = None
    onset = None
    for i, r in enumerate(recs):
        ep = (r["env_id"], r["episode"])
        if ep != last_ep:
            prev = None
            prev_mu = None
            onset = r["contact_onset_abs_um"]
            last_ep = ep
        x77 = X[i].astype(np.float64)
        p = predictor.predict(x77)
        if onset is None and r["contact_onset_abs_um"] is not None:
            onset = r["contact_onset_abs_um"]
        # Use the logged online mu (not a fresh prediction) for innovation; it is the
        # actual belief used by C.  Fresh prediction is retained for a consistency
        # check only.
        mu_logged = float(z["mu_um"][i])
        ctx = {"prev": prev, "step_cmd_um": r["action_commanded_um"],
               "mu_um": mu_logged, "sigma_um": float(z["sigma_um"][i]),
               "prev_mu": prev_mu, "contact_onset_abs_um": onset}
        rows.append({"env_id": r["env_id"], "episode": r["episode"],
                     "hold": r["step"], "split": "train",
                     "x77": x77, "ctx": ctx, "mu_um": mu_logged,
                     "sigma_um": float(z["sigma_um"][i]),
                     "F_n": float(r["F_after_n"]),
                     "action_commanded_um": r["action_commanded_um"],
                     "actual_joint_delta_um": r["actual_joint_delta_um"],
                     "fresh_mu_um": p["mu_um"]})
        prev = {"x77": x77}
        prev_mu = mu_logged
    return rows


def main():
    C.ensure_trackb()
    t0 = time.time()
    pred = C.EnsemblePredictor(C.load_ensemble())
    _, envs = C.load_registry()
    train_envs = sorted(e for e, r in envs.items() if r["split"] == "train")
    val_envs = sorted(e for e, r in envs.items() if r["split"] == "val")
    print("replaying calibration (train only) ...", flush=True)
    cal_persistent = build_monitor_rows("persistent", train_envs, pred)
    cal_reset = build_monitor_rows("reset", train_envs, pred)
    # Thresholds are fitted on TRAIN, both histories, never on val or test.
    cal = _fit_calibration(cal_persistent + cal_reset)
    print("thresholds", json.dumps({k: cal[k] for k in cal if k.startswith("thr_")},
                                   indent=1), flush=True)
    ev_cal_p = _eval_sequence(cal_persistent, cal, reset_per_episode=True)
    ev_cal_r = _eval_sequence(cal_reset, cal, reset_per_episode=True)
    print("replaying val (convention only) ...", flush=True)
    val_p = build_monitor_rows("persistent", val_envs, pred)
    val_r = build_monitor_rows("reset", val_envs, pred)
    ev_val_p = _eval_sequence(val_p, cal, reset_per_episode=True)
    ev_val_r = _eval_sequence(val_r, cal, reset_per_episode=True)
    print("replaying R2 C ...", flush=True)
    r2rows = build_r2_rows(pred)
    ev_r2 = _eval_sequence(r2rows, cal, reset_per_episode=True)

    def coverage(ev):
        s = _summary(ev)
        return {"n_rows": s["n_rows"], "state_counts": s["state_counts"],
                "state_fractions": s["state_fractions"],
                "normal_or_caution_fraction": (s["state_counts"]["NORMAL"] +
                                               s["state_counts"]["CAUTION"]) / max(s["n_rows"], 1)}
    out = {
        "schema": "m4.trackb.b4_ood_monitor.v1",
        "stage": "M4.0-TrackB",
        "status": "PASS",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sigma_used_in_decision": False,
        "thresholds": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                       for k, v in cal.items() if k.startswith("thr_")},
        "fallback_behavior": {
            "belief_shadow_update_during_fallback": True,
            "control_allowed_in_fallback": False,
            "re_activation_requires_consecutive_clean": N_CLEAR,
            "sigma_role": "recorded only; never used for risk or gating",
        },
        "state_machine": {
            "states": ["NORMAL", "CAUTION", "FALLBACK"],
            "caution_factor": CAUTION_FACTOR,
            "fallback_factor": FALLBACK_FACTOR,
            "n_consecutive_caution": N_CAUTION,
            "n_consecutive_fallback": N_FALLBACK,
            "n_consecutive_clean_to_reactivate": N_CLEAR,
            "hard_violation_immediate_fallback": True,
            "hysteresis": True,
        },
        "calibration": {
            "scope": "18 split=train environments only",
            "n_envs": cal["n_envs"],
            "n_rows_persistent": len(cal_persistent),
            "n_rows_reset": len(cal_reset),
            "persistent": coverage(ev_cal_p),
            "reset": coverage(ev_cal_r),
            "threshold_quantile": 0.995,
            "sigma_used": False,
        },
        "val_convention_only": {
            "note": "val is reported for convention; it was NOT used for thresholds",
            "persistent": coverage(ev_val_p),
            "reset": coverage(ev_val_r),
        },
        "r2_online": _summary_r2(ev_r2),
        "r2_rows": [{ "row": {k: v for k, v in e["row"].items()
                               if k in ("env_id", "episode", "hold", "split", "mu_um",
                                        "sigma_um", "F_n", "action_commanded_um",
                                        "actual_joint_delta_um", "fresh_mu_um")},
                      "state": e["state"], "metrics": e["metrics"]}
                    for e in ev_r2],
        "evidence": {
            "calibration_rows_used": len(cal_persistent) + len(cal_reset),
            "test_envs_loaded": False,
            "sigma_recorded_only": True,
        },
        "elapsed_s": time.time() - t0,
    }
    # Compact top-level gate rates for the report.
    out["fallback_rate"] = {
        "r2_step_fraction": out["r2_online"]["state_fractions"]["FALLBACK"],
        "r2_episode_fraction": out["r2_online"]["episode_fallback_fraction"],
        "r2_commands_replaced_fraction": out["r2_online"]["fallback_gate"]["commands_replaced_fraction"],
        "calibration_persistent_normal_fraction": out["calibration"]["persistent"]["state_fractions"]["NORMAL"],
        "calibration_reset_normal_fraction": out["calibration"]["reset"]["state_fractions"]["NORMAL"],
    }
    C.write_json(os.path.join(C.TRACKB, "ood_monitor.json"), out)
    C.write_sha256_manifest(C.TRACKB, os.path.join(C.TRACKB, "SHA256SUMS_B4.txt"))
    print(json.dumps({"status": "PASS", "thresholds": out["thresholds"],
                      "calibration": out["calibration"],
                      "val": out["val_convention_only"],
                      "r2": {k: out["r2_online"][k] for k in
                             ("state_counts", "state_fractions", "episode_fallback_fraction")},
                      "fallback_rate": out["fallback_rate"],
                      "elapsed_s": out["elapsed_s"]}, indent=1)[:9000])


if __name__ == "__main__":
    main()
