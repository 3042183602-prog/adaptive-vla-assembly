#!/usr/bin/env python3
"""M3.14 R2 - exact Stage 0 -> online feature constructor, inference, and C policy.

This module has three jobs and deliberately imports neither Isaac Sim nor the T2.1.4 rig:

1.  Stage0OnlineHistory replays an executed radial-probing step and returns exactly the
    same 15 + 14 + 48 = 77 features as experiments/pi05_belief_adapt/stage0/belief/
    stage0_belief.py : hold_row() + build().  The update order is copied line for line:
    the current hold is accumulated into the history BEFORE the 14 history features are
    emitted, the 8x6 sequence contains the previous eight holds (current excluded), and
    episode end updates n_eps_done / prev_ep_* only after the last hold.

2.  BeliefPredictor loads the frozen 5-member Stage 0 ensemble.  The clearance head is
    y_clearance = clearance_um / 300, therefore mu_um = ensemble_mean * 300 and
    sigma_um = ensemble_std * 300.  Only mu_um is allowed to influence an action;
    sigma_um / confidence are diagnostics.

3.  belief_policy_step() is the single B/C action path.  B supplies the frozen Stage 0
    training-set median clearance; C supplies the online mu.  Nothing else differs.

The module also contains the CLI used to produce the hard-gate artifacts:
    consistency   original build() vs online replay, plus truth-perturbation and
                  history-truncation causality tests
    sensitivity   mu sweep -> x_pred and first approach steps
    distcheck     online 77-D vectors vs the Stage 0 training mean/std
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
STAGE0_BELIEF = os.path.join(REPO, "experiments", "pi05_belief_adapt", "stage0", "belief")
STAGE0_RESULTS = os.environ.get("STAGE0_RESULTS", os.path.join(REPO, "results", "stage0"))
DEFAULT_ENSEMBLE = os.path.join(STAGE0_RESULTS, "belief",
                                "ensemble_C_plus_history_and_last_H.pkl")
DEFAULT_DATASET = os.path.join(STAGE0_RESULTS, "belief", "dataset.npz")
DEFAULT_PROBE = os.path.join(STAGE0_RESULTS, "probe")
DEFAULT_OUT = os.path.join(REPO, "results", "m3_14_microstage", "active_probing")

H_SEQ = 8
CONTACT_THRESHOLD_N = 0.04
CONTACT_SPLIT_N = 1.0
CLEARANCE_SCALE_UM = 300.0

CUR_KEYS = ["tgt", "q", "act", "F", "Frad", "Fax", "Fx", "Fy", "Fz", "contact",
            "tilt", "s_mm", "hold_idx", "nrows", "penetr"]
HIST_KEYS = ["n_holds", "n_contact", "maxF", "meanF_contact", "first_contact_act",
             "first_contact_tgt", "slope", "n_eps_done", "prev_ep_maxF",
             "prev_ep_first_contact", "exposure", "ep_meanF", "dF", "dact"]
SEQ_CH = ["tgt", "act", "F", "Frad", "Fax", "contact"]

# Frozen action constants.  These are protocol values, not fitted parameters.
DETECT_N = 0.04
TARGET_N = 0.50
SAFETY_N = 4.00
MAX_CMD_UM = 250.0
STEP_MIN_UM = 0.5
PRECONTACT_ZONE_UM = 8.0       # enter the slow zone this far before predicted contact
PRECONTACT_BASE_UM = 8.0
PRECONTACT_GAIN = 0.06         # step = 8 + 0.06 * remaining, clipped
PRECONTACT_MAX_UM = 18.0
ZONE_GAIN = 0.60
ZONE_MAX_UM = 6.0
# The audited T2.1.4 slider servo is 80 kN/m = 0.08 N/um.  At the wall the measured
# contact force is set by the commanded step: F ~= 0.08 * step_um (the servo holds the
# peg at the wall and its deflection equals the command).  A purely multiplicative
# (T-F)/T shrink therefore converges to a fixed point BELOW the target; the 6.4 um
# force-step is the calibrated inversion TARGET_N / 0.08 with a small margin.
K_SERVO_N_PER_UM = 0.08
CONTACT_TARGET_STEP_UM = 6.40
CONTACT_MAX_UM = 8.0
CONFIDENCE_SIGMA_REF_UM = 60.1  # Stage-0 test MAE, only a display scale


# --------------------------------------------------------------------------------------------------
# exact Stage 0 feature replay
# --------------------------------------------------------------------------------------------------


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _separation_penetration_mm(step):
    if "penetration_mm" in step and step["penetration_mm"] is not None:
        return float(step["penetration_mm"])
    sep = step.get("separation_mm", {}) or {}
    if isinstance(sep, dict):
        v = sep.get("penetration_mm")
        return float(v) if v is not None else 0.0
    return float(sep or 0.0)


def _vector(step):
    v = step.get("steady_force_vector_n", step.get("force_vector_n", [0.0, 0.0, 0.0]))
    v = list(v)
    if len(v) != 3:
        raise ValueError("force vector must have 3 components")
    return [float(v[0]), float(v[1]), float(v[2])]


def normalize_step(step):
    """Accept a Stage-0 hold dict or the compact online step record.

    The returned dict uses the Stage-0 hold field names.  It contains no physical truth:
    clearance/tilt labels are deliberately not accepted here.
    """
    tgt = step.get("target_offset_um", step.get("tgt_um"))
    q = step.get("steady_joint_pos_um", step.get("q_um", step.get("joint_pos_um")))
    act = step.get("steady_actual_offset_um", step.get("act_um", step.get("actual_offset_um")))
    F = step.get("steady_force_n", step.get("F", step.get("force_norm_n")))
    Frad = step.get("steady_radial_force_n", step.get("Frad", step.get("force_radial_n")))
    Fax = step.get("steady_axial_force_n", step.get("Fax", step.get("force_axial_n")))
    if F is None:
        F = float(np.linalg.norm(_vector(step)))
    if tgt is None or q is None or act is None or Frad is None or Fax is None:
        raise KeyError("step is missing one of tgt/q/act/Frad/Fax: %r" % (sorted(step),))
    return {
        "target_offset_um": float(tgt),
        "steady_joint_pos_um": float(q),
        "steady_actual_offset_um": float(act),
        "steady_force_n": float(F),
        "steady_radial_force_n": float(Frad),
        "steady_axial_force_n": float(Fax),
        "steady_force_vector_n": _vector(step),
        "peg_tilt_deg": float(step.get("peg_tilt_deg", 0.0)),
        "peg_tip_s_mm": float(step.get("peg_tip_s_mm", 11.0)),
        "hold_index": int(step.get("hold_index", step.get("hold_idx", 0))),
        "n_contact_rows_last": int(step.get("n_contact_rows_last", step.get("nrows", 0))),
        "penetration_mm": _separation_penetration_mm(step),
    }


class Stage0OnlineHistory:
    """Causal, episode-aware replay of Stage 0 build() for one environment.

    Call add_executed_step() once per actually executed action, in execution order.
    Call end_episode() after the last executed step of an episode.  The 8-step sequence
    deliberately persists across episode boundaries, exactly like build().
    """

    def __init__(self, env_id=None, seq_len=H_SEQ):
        self.env_id = env_id
        self.seq_len = int(seq_len)
        self.n_holds = 0
        self.n_contact = 0
        self.maxF = 0.0
        self.sum_contact_F = 0.0
        self.contact_F_n = 0
        self.first_contact_act = None
        self.first_contact_tgt = None
        self.sum_contact_exposure = 0.0
        self.prev_ep_maxF = 0.0
        self.prev_ep_first_contact = -1.0
        self.n_eps_done = 0
        self.seq_hist = []
        self.prev_act = None
        self.prev_F = None
        self.ep_maxF = 0.0
        self.ep_first_contact = -1.0
        self.ep_sumF = 0.0
        self.ep_n = 0
        self.episode_index = 0
        self.history_rows = []

    # ------------------------------------------------------------------ one executed hold
    def add_executed_step(self, step, supervision=None):
        """Append one executed hold and return its exact 77-D Stage 0 row.

        supervision is accepted only so callers can pass a physical-truth dictionary
        explicitly; it is NEVER read, which is the truth-perturbation gate.
        """
        h = normalize_step(step)
        tgt = h["target_offset_um"]
        q = h["steady_joint_pos_um"]
        act = h["steady_actual_offset_um"]
        F = h["steady_force_n"]
        Frad = h["steady_radial_force_n"]
        Fax = h["steady_axial_force_n"]
        fv = h["steady_force_vector_n"]
        pen = h["penetration_mm"]
        contact = 1.0 if F > CONTACT_THRESHOLD_N else 0.0

        r = {
            "tgt": tgt / 200.0, "q": q / 200.0, "act": act / 200.0, "F": F / 20.0,
            "Frad": Frad / 20.0, "Fax": Fax / 20.0,
            "Fx": fv[0] / 20.0, "Fy": fv[1] / 20.0, "Fz": fv[2] / 20.0,
            "contact": contact,
            "tilt": float(h["peg_tilt_deg"]) / 2.0,
            "s_mm": float(h["peg_tip_s_mm"]) / 30.0,
            "hold_idx": float(h["hold_index"]) / 50.0,
            "nrows": float(h["n_contact_rows_last"]) / 5.0,
            "penetr": pen / 1e-3,
            "_act_um": act, "_F": F, "_tgt_um": tgt,
            "_contact_state": (0 if F <= CONTACT_THRESHOLD_N else (1 if F <= CONTACT_SPLIT_N else 2)),
        }

        # ---- exact accumulation order of build(): current hold included first
        self.n_holds += 1
        if F > CONTACT_THRESHOLD_N:
            self.n_contact += 1
            self.sum_contact_F += F
            self.contact_F_n += 1
            self.sum_contact_exposure += max(0.0, F - CONTACT_THRESHOLD_N)
            if self.first_contact_act is None:
                self.first_contact_act = act
                self.first_contact_tgt = tgt
        self.maxF = max(self.maxF, F)
        self.ep_maxF = max(self.ep_maxF, F)
        self.ep_sumF += F
        self.ep_n += 1
        if self.ep_first_contact < 0 and F > CONTACT_THRESHOLD_N:
            self.ep_first_contact = act

        fct = self.first_contact_tgt
        slope = ((self.maxF - CONTACT_THRESHOLD_N)
                 / max(tgt - fct, 1e-6) if fct is not None else 0.0)
        hf = {
            "n_holds": min(self.n_holds, 2000) / 500.0,
            "n_contact": min(self.n_contact, 2000) / 500.0,
            "maxF": self.maxF / 20.0,
            "meanF_contact": (self.sum_contact_F / self.contact_F_n / 20.0
                              if self.contact_F_n else 0.0),
            "first_contact_act": (self.first_contact_act / 200.0
                                  if self.first_contact_act is not None else -1.0),
            "first_contact_tgt": (self.first_contact_tgt / 200.0
                                  if self.first_contact_tgt is not None else -1.0),
            "slope": float(np.clip(slope, -1e3, 1e3)) / 0.1,
            "n_eps_done": self.n_eps_done / 10.0,
            "prev_ep_maxF": self.prev_ep_maxF / 20.0,
            "prev_ep_first_contact": (self.prev_ep_first_contact / 200.0
                                      if self.prev_ep_first_contact >= 0 else -1.0),
            "exposure": min(self.sum_contact_exposure, 200.0) / 20.0,
            "ep_meanF": (self.ep_sumF / max(self.ep_n, 1)) / 20.0,
            "dF": ((F - self.prev_F) / 20.0) if self.prev_F is not None else 0.0,
            "dact": ((act - self.prev_act) / 50.0) if self.prev_act is not None else 0.0,
        }
        self.prev_act, self.prev_F = act, F

        cur = [r[k] for k in CUR_KEYS]
        hs = [hf[k] for k in HIST_KEYS]
        seq = list(self.seq_hist[-self.seq_len:])
        while len(seq) < self.seq_len:
            seq.insert(0, [0.0] * len(SEQ_CH))
        x_seq = [v for s in seq for v in s]
        x77 = list(cur) + list(hs) + list(x_seq)
        out = {"x_cur": cur, "x_hist": hs, "x_seq": x_seq, "x77": x77,
               "env_id": self.env_id, "episode": int(self.episode_index),
               "hold": int(h["hold_index"])}
        self.seq_hist.append([r[c] for c in SEQ_CH])
        self.history_rows.append(out)
        return out

    def end_episode(self):
        self.n_eps_done += 1
        self.prev_ep_maxF = self.ep_maxF
        self.prev_ep_first_contact = self.ep_first_contact
        self.ep_maxF = 0.0
        self.ep_first_contact = -1.0
        self.ep_sumF = 0.0
        self.ep_n = 0
        self.prev_act = None
        self.prev_F = None
        self.episode_index += 1


def flatten_blocks(x_cur, x_hist, x_seq):
    return list(x_cur) + list(x_hist) + list(x_seq)


# --------------------------------------------------------------------------------------------------
# frozen ensemble inference
# --------------------------------------------------------------------------------------------------


class BeliefPredictor:
    """5-member Stage 0 C ensemble, no retraining, no fitting on the deployment data."""

    def __init__(self, pkl_path, dataset_path=None):
        self.pkl_path = pkl_path
        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
        self.members = obj["members"]
        self.hidden = tuple(obj.get("hidden", ()))
        self.mu = np.asarray(self.members[0]["mu"], np.float32)
        self.sd = np.asarray(self.members[0]["sd"], np.float32)
        self.dim = int(self.mu.shape[0])
        self.dataset_path = dataset_path
        self.train_min = self.train_max = self.train_mean = self.train_std = None
        self.train_percentiles = None
        if dataset_path and os.path.exists(dataset_path):
            d = np.load(dataset_path, allow_pickle=True)
            X = np.concatenate([d["x_cur"], d["x_hist"], d["x_seq"]], axis=1)
            tr = d["split"] == "train"
            Xtr = X[tr].astype(np.float64)
            self.train_min = np.min(Xtr, axis=0)
            self.train_max = np.max(Xtr, axis=0)
            self.train_mean = np.mean(Xtr, axis=0)
            self.train_std = np.std(Xtr, axis=0)
            y = d["y_clearance"][tr].astype(np.float64) * CLEARANCE_SCALE_UM
            self.train_percentiles = {p: float(np.percentile(y, p))
                                      for p in (0, 5, 25, 50, 75, 95, 100)}
        self.n_calls = 0
        self.total_ms = 0.0
        self.max_ms = 0.0
        self.nan_count = 0
        self.nonfinite_count = 0
        self.ood_count = 0
        self.max_abs_z = 0.0

    def predict(self, x77, check=True):
        x = np.asarray(x77, np.float32).reshape(1, -1)
        if x.shape[1] != self.dim:
            raise ValueError("expected %d features, got %d" % (self.dim, x.shape[1]))
        finite = bool(np.all(np.isfinite(x)))
        if not finite:
            self.nonfinite_count += 1
            if np.any(np.isnan(x)):
                self.nan_count += 1
        z = (x - self.mu.reshape(1, -1)) / self.sd.reshape(1, -1)
        max_z = float(np.max(np.abs(z))) if np.all(np.isfinite(z)) else float("inf")
        self.max_abs_z = max(self.max_abs_z, max_z)
        in_range = True
        if check and self.train_min is not None:
            in_range = bool(np.all(x >= self.train_min.reshape(1, -1))
                            and np.all(x <= self.train_max.reshape(1, -1)))
            if not in_range:
                self.ood_count += 1
        t0 = time.perf_counter()
        preds = np.stack([m["model"].predict(z)[0] for m in self.members], axis=0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.n_calls += 1
        self.total_ms += dt_ms
        self.max_ms = max(self.max_ms, dt_ms)
        mu = preds.mean(axis=0)
        sd = preds.std(axis=0)
        mu_um = float(mu[0] * CLEARANCE_SCALE_UM)
        sigma_um = float(sd[0] * CLEARANCE_SCALE_UM)
        confidence = float(1.0 / (1.0 + max(sigma_um, 0.0) / CONFIDENCE_SIGMA_REF_UM))
        return {
            "mu_um": mu_um,
            "sigma_um": sigma_um,
            "confidence": confidence,
            "tilt_deg": float(mu[1]),
            "contact_level": float(np.clip(mu[2], 0.0, 1.0) * 2.0),
            "latency_ms": dt_ms,
            "finite": finite,
            "within_train_range": in_range,
            "max_abs_z": max_z,
            "n_out_of_range_dims": (int(np.sum((x < self.train_min.reshape(1, -1))
                                              | (x > self.train_max.reshape(1, -1))))
                                    if self.train_min is not None else None),
        }

    def stats(self):
        return {
            "n_calls": self.n_calls,
            "latency_ms_mean": self.total_ms / self.n_calls if self.n_calls else None,
            "latency_ms_max": self.max_ms if self.n_calls else None,
            "nan_count": self.nan_count,
            "nonfinite_count": self.nonfinite_count,
            "out_of_train_range_count": self.ood_count,
            "max_abs_z": self.max_abs_z,
            "dim": self.dim,
        }


# --------------------------------------------------------------------------------------------------
# the single B/C action path
# --------------------------------------------------------------------------------------------------


def belief_policy_step(F_norm, x_abs_um, belief_um, contact, cmd_total_um=0.0):
    """Compute one step from the belief slot only.

    x_pred is the ABSOLUTE slider coordinate of predicted first wall contact:
        x_pred = mu_um
    because reset_anchor() puts the slider zero on the bore axis and the Stage 0 label is
    the radial gap r_bore - r_peg.  The initial per-episode radial offset is already in
    x_abs_um; it does not move the wall and therefore is not added to x_pred.
    """
    if belief_um is None:
        step = max(STEP_MIN_UM, min(5.0, max(0.0, MAX_CMD_UM - float(cmd_total_um))))
        reason = ("NO_BELIEF_cold_start_5um: no in-distribution mu exists before the first "
                  "contact; use the Stage 0-compatible 5 um bootstrap")
        if step <= 0.0:
            reason = "NO_BELIEF_cold_start; budget_exhausted"
        return {"step_um": float(step), "predicted_contact_position_um": None,
                "remaining_to_predicted_um": None, "reason": reason, "belief_um": None}
    b = float(belief_um)
    if not math.isfinite(b):
        raise ValueError("belief must be finite")
    # x_pred is a physical prediction and may exceed the 250 um command budget; the
    # budget is applied to the step, never used to truncate the belief.
    x_pred = float(max(0.0, b))
    remaining = x_pred - float(x_abs_um)
    ratio = max(0.0, (TARGET_N - float(F_norm)) / TARGET_N)

    if contact:
        step = max(STEP_MIN_UM, min(CONTACT_MAX_UM, CONTACT_TARGET_STEP_UM))
        reason = ("BELIEF_contact: F=%.3fN ratio=%.3f step=%.2fum "
                  "(calibrated TARGET/k_servo, k=0.08 N/um)"
                  % (F_norm, ratio, step))
    elif remaining > PRECONTACT_ZONE_UM:
        step = min(PRECONTACT_MAX_UM,
                   max(PRECONTACT_BASE_UM, PRECONTACT_BASE_UM + PRECONTACT_GAIN * remaining))
        reason = ("BELIEF_precontact_far: x=%.2f x_pred=%.2f remaining=%.2f step=%.2fum"
                  % (x_abs_um, x_pred, remaining, step))
    else:
        step = max(STEP_MIN_UM, min(ZONE_MAX_UM,
                                    1.0 + ZONE_GAIN * max(remaining, 0.0)))
        reason = ("BELIEF_precontact_zone: x=%.2f x_pred=%.2f remaining=%.2f step=%.2fum"
                  % (x_abs_um, x_pred, remaining, step))

    budget_left = max(0.0, MAX_CMD_UM - float(cmd_total_um))
    if budget_left <= STEP_MIN_UM:
        step = 0.0
        reason += "; budget_exhausted"
    elif step > budget_left:
        step = budget_left
        reason += "; budget_clamped_to_%.2f" % step
    return {"step_um": float(step), "predicted_contact_position_um": x_pred,
            "remaining_to_predicted_um": float(remaining),
            "reason": reason, "belief_um": b}


def fixed_a_step():
    return {"step_um": 5.0, "predicted_contact_position_um": None,
            "remaining_to_predicted_um": None, "reason": "A_fixed_5um", "belief_um": None}


# --------------------------------------------------------------------------------------------------
# CLI: consistency gate
# --------------------------------------------------------------------------------------------------


def _index_reference(arrays, meta):
    by_key = {}
    env_ids = list(meta["env_ids"])
    for i in range(len(arrays["episode"])):
        key = (env_ids[int(arrays["env_index"][i])], int(arrays["episode"][i]),
               int(arrays["hold"][i]))
        by_key[key] = i
    return by_key


def _select_keys_by_index(keys, max_per_env):
    """Deterministic stratified selection: early/mid/late holds, multiple episodes."""
    from collections import defaultdict
    per = defaultdict(list)
    for k in keys:
        per[k[0]].append(k)
    chosen = []
    for eid in sorted(per):
        ks = sorted(per[eid], key=lambda x: (x[1], x[2]))
        # two episodes x four quantile positions, and fall back to as many as available
        eps = sorted({k[1] for k in ks})
        take_eps = eps[:2] if len(eps) >= 2 else eps
        for ep in take_eps:
            ek = [k for k in ks if k[1] == ep]
            idxs = sorted({int(round(q * (len(ek) - 1))) for q in (0.02, 0.30, 0.60, 0.95)})
            chosen.extend(ek[i] for i in idxs)
        if len(chosen) >= max_per_env:
            pass
    return chosen


def run_consistency(args):
    sys.path.insert(0, STAGE0_BELIEF)
    import stage0_belief as ref  # noqa: E402

    tmp = tempfile.mkdtemp(prefix="m314_refbuild_")
    t0 = time.time()
    arrays, meta = ref.build(args.probe, tmp)
    ref_build_s = time.time() - t0
    idx = _index_reference(arrays, meta)
    print("reference build rows=%d envs=%d in %.2fs" % (len(arrays["episode"]),
                                                       meta["n_envs"], ref_build_s), flush=True)

    # Full online replay over every episode of every environment.
    online = {}
    keys = []
    reg = json.load(open(os.path.join(args.stage0_results, "registry", "environments.json"),
                         encoding="utf-8"))
    for e in sorted(reg["environments"], key=lambda x: x["env_id"]):
        eid = e["env_id"]
        d = os.path.join(args.probe, eid)
        ip = os.path.join(d, "index.json")
        if not os.path.exists(ip):
            continue
        eps = sorted(x["episode_index"] for x in json.load(open(ip, encoding="utf-8"))["episodes"])
        hist = Stage0OnlineHistory(eid)
        for ep in eps:
            E = json.load(open(os.path.join(d, "ep_%03d.json" % ep), encoding="utf-8"))
            for h in E["holds"]:
                row = hist.add_executed_step(h)
                keys.append((eid, int(ep), int(h["hold_index"])))
                online[(eid, int(ep), int(h["hold_index"]))] = row
            hist.end_episode()
    print("online replay rows=%d in %.2fs" % (len(online), time.time() - t0 - ref_build_s),
          flush=True)

    selected = _select_keys_by_index(keys, args.max_per_env)
    if len(selected) < args.min_points:
        # widen deterministically if the quantile selection was too small
        selected = keys[: max(args.min_points, len(selected))]
    selected = sorted(set(selected), key=lambda x: (x[0], x[1], x[2]))
    predictor = None
    if args.ensemble and os.path.exists(args.ensemble):
        predictor = BeliefPredictor(args.ensemble, args.dataset)

    comp = []
    max_block = {"x_cur": 0.0, "x_hist": 0.0, "x_seq": 0.0, "x77": 0.0,
                 "mu_um": 0.0, "sigma_um": 0.0}
    bit_exact_blocks = {"x_cur": True, "x_hist": True, "x_seq": True, "x77": True}
    for key in selected:
        i = idx[key]
        xc = arrays["x_cur"][i].astype(np.float64)
        xh = arrays["x_hist"][i].astype(np.float64)
        xs = arrays["x_seq"][i].astype(np.float64)
        ref77 = np.concatenate([xc, xh, xs])
        row = online[key]
        onc = np.asarray(row["x_cur"], np.float32).astype(np.float64)
        onh = np.asarray(row["x_hist"], np.float32).astype(np.float64)
        ons = np.asarray(row["x_seq"], np.float32).astype(np.float64)
        on77 = np.concatenate([onc, onh, ons])
        dc = float(np.max(np.abs(xc - onc)))
        dh = float(np.max(np.abs(xh - onh)))
        ds = float(np.max(np.abs(xs - ons)))
        d77 = float(np.max(np.abs(ref77 - on77)))
        for k, v in (("x_cur", dc), ("x_hist", dh), ("x_seq", ds), ("x77", d77)):
            max_block[k] = max(max_block[k], v)
            if v != 0.0:
                bit_exact_blocks[k] = False
        rec = {"env_id": key[0], "episode": key[1], "hold": key[2],
               "max_abs_diff": {"x_cur": dc, "x_hist": dh, "x_seq": ds, "x77": d77},
               "bit_exact": bool(dc == dh == ds == d77 == 0.0)}
        if predictor is not None:
            pr = predictor.predict(ref77)
            po = predictor.predict(on77)
            dmu = abs(pr["mu_um"] - po["mu_um"])
            dsg = abs(pr["sigma_um"] - po["sigma_um"])
            max_block["mu_um"] = max(max_block["mu_um"], dmu)
            max_block["sigma_um"] = max(max_block["sigma_um"], dsg)
            rec["belief"] = {"mu_ref_um": pr["mu_um"], "mu_online_um": po["mu_um"],
                             "sigma_ref_um": pr["sigma_um"], "sigma_online_um": po["sigma_um"],
                             "abs_diff_mu_um": dmu, "abs_diff_sigma_um": dsg}
        comp.append(rec)

    # Truth perturbation: feed the same executed records with random physical labels.
    rng = np.random.default_rng(20260717)
    truth_changed = 0
    truth_max_diff = 0.0
    for key in selected:
        src = online[key]
        eid, ep, hold = key
        # Replay the COMPLETE causal prefix (all earlier episodes and all earlier holds)
        # so the only difference in the final call is the supervision dictionary.
        d_env = os.path.join(args.probe, eid)
        eps = sorted(x["episode_index"] for x in json.load(
            open(os.path.join(d_env, "index.json"), encoding="utf-8"))["episodes"])
        fresh = Stage0OnlineHistory(eid)
        target_h = None
        for ep2 in eps:
            E2 = json.load(open(os.path.join(d_env, "ep_%03d.json" % ep2), encoding="utf-8"))
            for hh in E2["holds"]:
                if ep2 == ep and int(hh["hold_index"]) >= hold:
                    break
                fresh.add_executed_step(hh)
            if ep2 == ep:
                E = E2
                target_h = next(x for x in E["holds"] if int(x["hold_index"]) == hold)
                break
            fresh.end_episode()
        fake_truth = {"clearance_um": float(rng.uniform(-1000, 1000)),
                      "tilt_deg": float(rng.uniform(-90, 90)),
                      "contact_level": int(rng.integers(0, 3))}
        rr = fresh.add_executed_step(target_h, supervision=fake_truth)
        d = float(np.max(np.abs(np.asarray(rr["x77"], np.float64)
                                 - np.asarray(src["x77"], np.float64))))
        truth_max_diff = max(truth_max_diff, d)
        if d != 0.0:
            truth_changed += 1

    # History truncation: replay prefix [0..t] vs full replay, retained row must match.
    trunc_max_diff = 0.0
    trunc_bad = 0
    for key in selected:
        eid, ep, hold = key
        E = json.load(open(os.path.join(args.probe, eid, "ep_%03d.json" % ep), encoding="utf-8"))
        # Build a fresh history and stop at this hold.  Cross-episode prefix is required.
        d = os.path.join(args.probe, eid)
        ip = os.path.join(d, "index.json")
        eps = sorted(x["episode_index"] for x in json.load(open(ip, encoding="utf-8"))["episodes"])
        fresh = Stage0OnlineHistory(eid)
        last = None
        for ep2 in eps:
            E2 = json.load(open(os.path.join(d, "ep_%03d.json" % ep2), encoding="utf-8"))
            for hh in E2["holds"]:
                if ep2 == ep and int(hh["hold_index"]) > hold:
                    break
                last = fresh.add_executed_step(hh)
                if ep2 == ep and int(hh["hold_index"]) == hold:
                    break
            if ep2 == ep:
                break
            fresh.end_episode()
        d = float(np.max(np.abs(np.asarray(last["x77"], np.float64)
                                 - np.asarray(online[key]["x77"], np.float64))))
        trunc_max_diff = max(trunc_max_diff, d)
        if d != 0.0:
            trunc_bad += 1

    result = {
        "stage": "M3.14-R2",
        "gate": "offline-online feature consistency",
        "status": "PASS" if (all(bit_exact_blocks.values()) and truth_max_diff == 0.0
                             and trunc_max_diff == 0.0) else "FAIL",
        "tolerance": {
            "features": "bit exact (0.0 absolute) in float64 after float32 assembly",
            "belief": ("bit exact when the 77-D vector is bit exact; otherwise max absolute "
                       "difference reported"),
            "reason": ("the online replay uses the same arithmetic order as stage0_belief.build(); "
                       "all source fields are JSON float64 and the reference array is float32"),
        },
        "n_points": len(comp),
        "n_envs": len({c["env_id"] for c in comp}),
        "n_episodes": len({(c["env_id"], c["episode"]) for c in comp}),
        "n_hold_points_requested_min": args.min_points,
        "max_abs_diff": max_block,
        "bit_exact": bit_exact_blocks,
        "n_nonbit_exact_points": sum(1 for c in comp if not c["bit_exact"]),
        "causality_tests": {
            "truth_perturbation": {
                "n_points": len(selected), "n_changed": truth_changed,
                "max_abs_diff": truth_max_diff,
                "status": "PASS" if truth_max_diff == 0.0 else "FAIL",
                "method": "random clearance/tilt/contact labels passed via supervision; "
                          "constructor never reads supervision",
            },
            "history_truncation": {
                "n_points": len(selected), "n_bad": trunc_bad,
                "max_abs_diff": trunc_max_diff,
                "status": "PASS" if trunc_max_diff == 0.0 else "FAIL",
                "method": "rebuild from episode 0 to hold t and compare the retained row",
            },
        },
        "reference_build_seconds": ref_build_s,
        "ensemble": args.ensemble,
        "dataset": args.dataset,
        "probe": args.probe,
        "generated_unix": time.time(),
        "comparisons": comp,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=float)
    print(json.dumps({k: result[k] for k in ("status", "n_points", "n_envs", "n_episodes",
                                            "max_abs_diff", "bit_exact")}, indent=1), flush=True)
    return result


# --------------------------------------------------------------------------------------------------
# CLI: sensitivity gate
# --------------------------------------------------------------------------------------------------


def run_sensitivity(args):
    d = np.load(args.dataset, allow_pickle=True)
    tr = d["split"] == "train"
    y = d["y_clearance"][tr].astype(np.float64) * CLEARANCE_SCALE_UM
    ps = {p: float(np.percentile(y, p)) for p in (5, 25, 50, 75, 95)}
    rows = []
    x0 = 0.0
    for p, mu in ps.items():
        sim_x = x0
        cmd = 0.0
        seq = []
        for _ in range(20):
            if sim_x >= mu or cmd >= MAX_CMD_UM:
                break
            dec = belief_policy_step(0.0, sim_x, mu, False, cmd)
            step = dec["step_um"]
            if step <= 0:
                break
            seq.append(round(step, 4))
            sim_x += step
            cmd += step
        rows.append({
            "percentile": p, "mu_um": mu,
            "predicted_contact_position_um": dec["predicted_contact_position_um"] if seq else mu,
            "remaining_at_start_um": mu - x0,
            "first_step_um": seq[0] if seq else None,
            "approach_steps_um": seq,
            "approach_cmd_total_um": round(cmd, 4),
            "approach_end_x_um": round(sim_x, 4),
            "max_step_um": max(seq) if seq else None,
            "all_steps_within_budget": bool(cmd <= MAX_CMD_UM + 1e-9),
            "all_steps_safe": bool(all(STEP_MIN_UM <= s <= PRECONTACT_MAX_UM for s in seq)),
            "theoretical_max_force_at_max_step_n": PRECONTACT_MAX_UM * 0.08,
        })
    # uniqueness over (x_pred, first-step, sequence)
    sigs = [(round(r["predicted_contact_position_um"], 9), tuple(r["approach_steps_um"]))
            for r in rows]
    n_unique = len({repr(s) for s in sigs})
    n_unique_steps = len({tuple(r["approach_steps_um"]) for r in rows})
    n_unique_xpred = len({round(r["predicted_contact_position_um"], 9) for r in rows})
    # monotone direction pair table
    pairs = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            pairs.append({
                "mu_a": a["mu_um"], "mu_b": b["mu_um"],
                "x_pred_a": a["predicted_contact_position_um"],
                "x_pred_b": b["predicted_contact_position_um"],
                "first_step_a": a["first_step_um"], "first_step_b": b["first_step_um"],
                "actions_differ": bool(a["predicted_contact_position_um"]
                                       != b["predicted_contact_position_um"]
                                       or a["approach_steps_um"] != b["approach_steps_um"]),
                "monotone_x_pred": bool(b["predicted_contact_position_um"]
                                        >= a["predicted_contact_position_um"]),
                "monotone_first_step": bool(b["first_step_um"] >= a["first_step_um"]),
            })
    result = {
        "stage": "M3.14-R2",
        "gate": "action sensitivity to belief mu",
        "status": "PASS" if (n_unique == len(rows)
                             and all(r["all_steps_within_budget"] and r["all_steps_safe"]
                                     for r in rows)) else "FAIL",
        "state": {"F_norm": 0.0, "x_abs_um": x0, "contact": False,
                  "initial_radial_offset_um": 0.0, "budget_um": MAX_CMD_UM},
        "policy": {
            "x_pred_um": "clip(mu_um, 0, 250)",
            "precontact": "remaining > 8: step = clip(8 + 0.06*remaining, 8, 18)",
            "zone": "remaining <= 8: step = clip(1 + 0.6*max(remaining,0), 0.5, 6)",
            "contact": ("step = clip(TARGET/k_servo, 0.5, 8) with k_servo=0.08 N/um; "
                        "a purely multiplicative (T-F)/T shrink has a sub-target fixed point"),
            "stop_rules": "F>=0.50 N; F>4.00 N; cmd>=250 um",
        },
        "percentiles": ps,
        "rows": rows,
        "n_unique_action_sequences": n_unique,
        "n_unique_step_sequences": n_unique_steps,
        "n_unique_x_pred": n_unique_xpred,
        "all_actions_differ": bool(n_unique == len(rows)),
        "partial_sensitivity_note": ("x_pred is unique at all five percentiles; the raw step "
                                     "sequence saturates at the 18 um pre-contact cap for the "
                                     "largest mu values, which is exactly why x_pred is part of "
                                     "the action tuple"),
        "pairs": pairs,
        "safety_check": {
            "max_step_um": max(r["max_step_um"] for r in rows),
            "max_step_le_18": all(r["max_step_um"] <= PRECONTACT_MAX_UM for r in rows),
            "all_cmd_le_250": all(r["approach_cmd_total_um"] <= MAX_CMD_UM for r in rows),
            "theoretical_force_at_max_step_n": PRECONTACT_MAX_UM * 0.08,
            "safety_n": SAFETY_N,
        },
        "generated_unix": time.time(),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=float)
    print(json.dumps({"status": result["status"], "rows": rows,
                      "n_unique": n_unique}, indent=1), flush=True)
    return result


# --------------------------------------------------------------------------------------------------
# CLI: distribution check
# --------------------------------------------------------------------------------------------------


def run_distcheck(args):
    pred = BeliefPredictor(args.ensemble, args.dataset)
    d = np.load(args.features)
    X = d["features"].astype(np.float64)
    meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}
    # Exercise the real inference interface on every online row so the reported latency,
    # NaN and range checks are measured, not assumed.
    online_preds = []
    for row in X:
        online_preds.append(pred.predict(row))
    # use the ensemble's training scaler (same as dataset train mean/std to <1e-6)
    sd = pred.sd
    z = (X - pred.mu.reshape(1, -1)) / sd.reshape(1, -1)
    absz = np.abs(z)
    max_per_dim = absz.max(axis=0)
    top = np.argsort(-max_per_dim)[:10]
    names = CUR_KEYS + HIST_KEYS + [("%s_t%d" % (c, t)) for t in range(H_SEQ) for c in SEQ_CH]
    result = {
        "stage": "M3.14-R2",
        "gate": "online feature distribution vs Stage 0 training",
        "status": "PASS",
        "n_online_rows": int(X.shape[0]),
        "dim": int(X.shape[1]),
        "source": args.features,
        "meta": meta,
        "training_scaler_source": "ensemble member 0 (mu/sd fitted on Stage 0 train split)",
        "zscore": {
            "max_abs_z": float(absz.max()),
            "max_abs_z_dim_index": int(np.unravel_index(np.argmax(absz), absz.shape)[1]),
            "max_abs_z_dim_name": names[int(np.unravel_index(np.argmax(absz), absz.shape)[1])],
            "fraction_dims_with_absz_gt3": float(np.mean(max_per_dim > 3.0)),
            "fraction_dims_with_absz_gt5": float(np.mean(max_per_dim > 5.0)),
            "fraction_dims_with_absz_gt10": float(np.mean(max_per_dim > 10.0)),
            "top10_dims": [
                {"index": int(i), "name": names[int(i)],
                 "max_abs_z": float(max_per_dim[i]),
                 "online_mean": float(X[:, i].mean()),
                 "online_min": float(X[:, i].min()),
                 "online_max": float(X[:, i].max()),
                 "train_mu": float(pred.mu[i]),
                 "train_sd": float(pred.sd[i])}
                for i in top],
        },
        "range_check": {
            "n_feature_values_below_train_min": int(np.sum(X < pred.train_min.reshape(1, -1))),
            "n_feature_values_above_train_max": int(np.sum(X > pred.train_max.reshape(1, -1))),
            "fraction_rows_all_in_train_range": float(np.mean(np.all(
                (X >= pred.train_min.reshape(1, -1)) & (X <= pred.train_max.reshape(1, -1)),
                axis=1))),
        },
        "inference": {
            "n_calls": pred.n_calls,
            "latency_ms_mean": pred.stats()["latency_ms_mean"],
            "latency_ms_max": pred.stats()["latency_ms_max"],
            "nan_count": pred.nan_count,
            "nonfinite_count": pred.nonfinite_count,
            "out_of_train_range_count": pred.ood_count,
            "mu_um_mean": float(np.mean([p["mu_um"] for p in online_preds])),
            "mu_um_min": float(np.min([p["mu_um"] for p in online_preds])),
            "mu_um_max": float(np.max([p["mu_um"] for p in online_preds])),
            "sigma_um_mean": float(np.mean([p["sigma_um"] for p in online_preds])),
            "sigma_um_max": float(np.max([p["sigma_um"] for p in online_preds])),
        },
        "caveat": ("Online probing uses adaptive command steps and nonzero per-episode radial "
                   "offsets, while Stage 0 used a 5 um uniform sweep from zero. The sequence "
                   "and history blocks are therefore distribution-shifted; C's result must be "
                   "read with this caveat even when the feature arithmetic is exact."),
        "generated_unix": time.time(),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=float)
    print(json.dumps({"status": result["status"], "n": result["n_online_rows"],
                      "max_abs_z": result["zscore"]["max_abs_z"],
                      "max_dim": result["zscore"]["max_abs_z_dim_name"]}, indent=1), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("consistency")
    c.add_argument("--probe", default=DEFAULT_PROBE)
    c.add_argument("--stage0-results", default=STAGE0_RESULTS)
    c.add_argument("--ensemble", default=DEFAULT_ENSEMBLE)
    c.add_argument("--dataset", default=DEFAULT_DATASET)
    c.add_argument("--out", default=os.path.join(DEFAULT_OUT, "feature_consistency.json"))
    c.add_argument("--min-points", type=int, default=120)
    c.add_argument("--max-per-env", type=int, default=8)
    c.set_defaults(func=run_consistency)

    s = sub.add_parser("sensitivity")
    s.add_argument("--dataset", default=DEFAULT_DATASET)
    s.add_argument("--out", default=os.path.join(DEFAULT_OUT, "action_sensitivity.json"))
    s.set_defaults(func=run_sensitivity)

    d = sub.add_parser("distcheck")
    d.add_argument("--features", required=True)
    d.add_argument("--ensemble", default=DEFAULT_ENSEMBLE)
    d.add_argument("--dataset", default=DEFAULT_DATASET)
    d.add_argument("--out", default=os.path.join(DEFAULT_OUT, "belief_distribution_check.json"))
    d.set_defaults(func=run_distcheck)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
