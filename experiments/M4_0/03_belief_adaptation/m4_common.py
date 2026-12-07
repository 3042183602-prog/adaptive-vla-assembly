#!/usr/bin/env python3
"""Shared, dependency-light utilities for M4.0 Track B.

Only numpy/scipy/sklearn are used.  No Isaac Sim, no torch.  Every path is resolved
relative to the repository so the scripts are runnable from any cwd.

Protected inputs are opened read-only.  This module never writes outside
results/M4_0/trackB.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
STAGE0 = os.path.join(REPO, "results", "stage0")
STAGE0_BELIEF = os.path.join(STAGE0, "belief")
STAGE0_PROBE = os.path.join(STAGE0, "probe")
REGISTRY = os.path.join(STAGE0, "registry", "environments.json")
R2 = os.path.join(REPO, "results", "m3_14_microstage", "active_probing")
TRACKB = os.path.join(REPO, "results", "M4_0", "trackB")
POLICY_DIR = os.path.join(TRACKB, "policy_distribution")
ENSEMBLE_C = os.path.join(STAGE0_BELIEF, "ensemble_C_plus_history_and_last_H.pkl")
DATASET = os.path.join(STAGE0_BELIEF, "dataset.npz")
META = os.path.join(STAGE0_BELIEF, "dataset_meta.json")
ONLINE_NPZ = os.path.join(R2, "online_features.npz")

CUR_KEYS = ["tgt", "q", "act", "F", "Frad", "Fax", "Fx", "Fy", "Fz", "contact",
            "tilt", "s_mm", "hold_idx", "nrows", "penetr"]
HIST_KEYS = ["n_holds", "n_contact", "maxF", "meanF_contact", "first_contact_act",
             "first_contact_tgt", "slope", "n_eps_done", "prev_ep_maxF",
             "prev_ep_first_contact", "exposure", "ep_meanF", "dF", "dact"]
SEQ_CH = ["tgt", "act", "F", "Frad", "Fax", "contact"]
FEATURE_NAMES = CUR_KEYS + HIST_KEYS + [
    f"{c}_t{i}" for i in range(8) for c in SEQ_CH
]
assert len(FEATURE_NAMES) == 77

CLEARANCE_SCALE_UM = 300.0
CONTACT_THRESHOLD_N = 0.04
CONTACT_SPLIT_N = 1.0

# Protocol-sensitive / origin-sensitive dimensions, fixed a priori from the data
# contract (not from looking at R2 outcomes):
PROTOCOL_DIMS = ["dact", "dF", "nrows", "penetr", "hold_idx", "n_holds",
                 "n_contact", "exposure"]
ORIGIN_DIMS = ["tgt", "q", "act"] + [f"{c}_t{i}" for i in range(8)
                                     for c in ("tgt", "act")]


def ensure_trackb():
    os.makedirs(TRACKB, exist_ok=True)
    os.makedirs(POLICY_DIR, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
        f.write("\n")


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_registry():
    reg = load_json(REGISTRY)
    envs = {e["env_id"]: e for e in reg["environments"]}
    return reg, envs


def load_stage0():
    d = np.load(DATASET, allow_pickle=True)
    meta = load_json(META)
    X = np.concatenate([d["x_cur"], d["x_hist"], d["x_seq"]], axis=1).astype(np.float64)
    return d, meta, X


def load_ensemble(path=ENSEMBLE_C):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj


class EnsemblePredictor:
    """Deterministic 5-member Stage 0 C ensemble predictor.

    The implementation intentionally mirrors online_belief_features.BeliefPredictor:
    z-score with each member's own Stage-0 train scaler, member mean/std, clearance
    scaled by 300, tilt in degrees, contact level 0..2.
    """

    def __init__(self, obj):
        self.obj = obj
        self.members = obj["members"]
        self.mu = np.asarray(self.members[0]["mu"], np.float32)
        self.sd = np.asarray(self.members[0]["sd"], np.float32)
        self.dim = int(self.mu.shape[0])
        self.n_calls = 0

    def predict(self, x77):
        # float32 is deliberate: it reproduces online_belief_features.BeliefPredictor
        # and the frozen R2 online_features.npz bit-for-bit.
        x = np.asarray(x77, np.float32).reshape(1, -1)
        if x.shape[1] != self.dim:
            raise ValueError("expected %d features, got %d" % (self.dim, x.shape[1]))
        preds = []
        for m in self.members:
            z = (x - np.asarray(m["mu"], np.float32)) / np.asarray(m["sd"], np.float32)
            preds.append(m["model"].predict(z)[0])
        preds = np.stack(preds, axis=0)
        mu, sd = preds.mean(0), preds.std(0)
        self.n_calls += 1
        return {
            "mu_um": float(mu[0] * CLEARANCE_SCALE_UM),
            "sigma_um": float(sd[0] * CLEARANCE_SCALE_UM),
            "tilt_deg": float(mu[1]),
            "contact_level": float(np.clip(mu[2], 0.0, 1.0) * 2.0),
            "member_mu_um": [float(v[0] * CLEARANCE_SCALE_UM) for v in preds],
            "finite": bool(np.all(np.isfinite(x))),
        }

    def predict_batch(self, X):
        X = np.asarray(X, np.float32)
        preds = []
        for m in self.members:
            z = (X - np.asarray(m["mu"], np.float32)) / np.asarray(m["sd"], np.float32)
            preds.append(m["model"].predict(z))
        preds = np.stack(preds, axis=0)
        mu, sd = preds.mean(0), preds.std(0)
        return {"mu_um": mu[:, 0] * CLEARANCE_SCALE_UM,
                "sigma_um": sd[:, 0] * CLEARANCE_SCALE_UM,
                "tilt_deg": mu[:, 1], "contact_level": np.clip(mu[:, 2], 0, 1) * 2.0,
                "member_mu_um": preds[:, :, 0] * CLEARANCE_SCALE_UM}


def load_feature_builder():
    """Import the frozen online feature constructor without importing Isaac."""
    path = os.path.join(REPO, "experiments", "pi05_belief_adapt", "m3_14",
                        "online_belief_features.py")
    spec = importlib.util.spec_from_file_location("m4_obf", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def episode_paths(env_id):
    d = os.path.join(STAGE0_PROBE, env_id)
    idx = load_json(os.path.join(d, "index.json"))
    eps = sorted(int(e["episode_index"]) for e in idx["episodes"])
    return d, eps


def load_episode(env_id, ep):
    d, _ = episode_paths(env_id)
    return load_json(os.path.join(d, "ep_%03d.json" % ep))


def replay_stage0_sequences(env_ids=None, predictor=None, include_arrays=True):
    """Replay Stage 0 probe through the exact online constructor + frozen ensemble.

    Returns a dict of per-row arrays plus a list of per-row metadata.  The sequence
    and history persist across episodes exactly like Stage0 build(); callers that
    want an episode reset can build a new Stage0OnlineHistory per episode.
    """
    obf = load_feature_builder()
    pred = predictor or EnsemblePredictor(load_ensemble())
    _, envs = load_registry()
    if env_ids is None:
        env_ids = sorted(e for e, r in envs.items() if r["split"] in ("train", "val"))
    rows = []
    seq_rows = []
    for eid in sorted(env_ids):
        d, eps = episode_paths(eid)
        hist = obf.Stage0OnlineHistory(eid)
        for ep in eps:
            E = load_episode(eid, ep)
            gt = E["physical_ground_truth"]
            tilt_gt = float(E["realised"]["hole_tilt_deg"])
            for h in E["holds"]:
                out = hist.add_executed_step(h)
                p = pred.predict(out["x77"])
                rec = {
                    "env_id": eid, "episode": int(ep), "hold": int(h["hold_index"]),
                    "split": envs[eid]["split"], "clearance_um": float(gt["clearance_um"]),
                    "tilt_deg": tilt_gt, "friction": float(gt["friction"]),
                    "taper_um": float(gt.get("taper_um", 0.0)),
                    "chamfer_um": float(gt.get("chamfer_um", 0.0)),
                    "contact_level": float(out["_contact_state"] if "_contact_state" in out
                                           else (0 if h["steady_force_n"] <= 0.04 else
                                                 (1 if h["steady_force_n"] <= 1.0 else 2))),
                    "x_abs_um": float(h["steady_actual_offset_um"]),
                    "F_norm": float(h["steady_force_n"]),
                    "contact": bool(float(h["steady_force_n"]) > 0.04),
                    "mu_um": p["mu_um"], "sigma_um": p["sigma_um"],
                    "tilt_pred": p["tilt_deg"], "contact_pred": p["contact_level"],
                    "max_abs_z": float(np.max(np.abs((np.asarray(out["x77"]) - pred.mu)
                                                     / pred.sd))),
                }
                rows.append(rec)
                seq_rows.append(np.asarray(out["x77"], np.float64))
            hist.end_episode()
    out = {"rows": rows}
    if include_arrays:
        out["X"] = np.vstack(seq_rows) if seq_rows else np.zeros((0, 77))
    return out


def replay_r2_c(predictor=None):
    """Reconstruct the 113 C-group online rows with their step records.

    The NPZ stores features in env-sorted, episode-sorted, executed-step order.  This
    function verifies that order against the R2 JSONL logs and attaches the raw step
    record (including action_commanded / actual_joint_delta) to each row.
    """
    z = np.load(ONLINE_NPZ, allow_pickle=True)
    F = np.asarray(z["features"], np.float64)
    mu = np.asarray(z["mu_um"], np.float64)
    sig = np.asarray(z["sigma_um"], np.float64)
    records = []
    for env in ("L020_S1", "L070_S1"):
        src = os.path.join(R2, env, "steps_C.jsonl")
        with open(src, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        by_ep = defaultdict(list)
        for r in recs:
            by_ep[int(r["episode"])].append(r)
        for ep in sorted(by_ep):
            for r in by_ep[ep]:
                records.append((env, ep, r))
    if len(records) != len(F):
        raise RuntimeError("R2 row count mismatch: %d records vs %d features"
                           % (len(records), len(F)))
    rows = []
    for i, ((env, ep, r), x, m, s) in enumerate(zip(records, F, mu, sig)):
        x2 = float(r["current_state"]["x_abs_um"]) + float(r["actual_joint_delta"])
        if abs(x[2] * 200.0 - x2) > 0.02:
            raise RuntimeError("R2 feature/row misalignment at %d: %.4f vs %.4f"
                               % (i, x[2] * 200.0, x2))
        rows.append({
            "index": i, "env_id": env, "episode": int(ep), "step": int(r["step"]),
            "initial_offset_um": float(r["initial_offset_um"]),
            "x_before_um": float(r["current_state"]["x_abs_um"]),
            "x_after_um": x2, "F_after_n": float(r["contact_force"]),
            "contact_before": bool(r["current_state"]["contact"]),
            "action_commanded_um": float(r["action_commanded"]),
            "action_applied_um": float(r["action_applied"]),
            "actual_joint_delta_um": float(r["actual_joint_delta"]),
            "belief_mu_um": float(m), "belief_sigma_um": float(s),
            "belief_used_um": (None if r.get("belief_mu") is None
                               else float(r["belief_mu"])),
            "belief_source": r.get("belief_source"),
            "contact_onset_abs_um": (None if r["current_state"].get("contact_onset_abs_um") is None
                                      else float(r["current_state"]["contact_onset_abs_um"])),
            "record": r,
        })
    return F, z, rows


def robust_scale(x, axis=0):
    """MAD scale with IQR and range fallbacks; never returns zero."""
    x = np.asarray(x, np.float64)
    med = np.median(x, axis=axis)
    mad = np.median(np.abs(x - med), axis=axis)
    q25, q75 = np.percentile(x, [25, 75], axis=axis)
    iqr = q75 - q25
    rg = np.ptp(x, axis=axis)
    scale = np.maximum.reduce([1.4826 * mad, iqr / 1.349,
                               0.01 * rg, np.full_like(med, 1e-9)])
    return med, scale


def robust_stats(x):
    x = np.asarray(x, np.float64)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    q25, q50, q75 = [float(v) for v in np.percentile(x, [25, 50, 75])]
    return {
        "mean": float(np.mean(x)), "std": float(np.std(x)),
        "median": med, "mad": mad, "iqr": float(q75 - q25),
        "p5": float(np.percentile(x, 5)), "p50": q50,
        "p95": float(np.percentile(x, 95)),
        "min": float(np.min(x)), "max": float(np.max(x)),
        "n": int(len(x)),
    }


def quantile_threshold(values, q=0.995):
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    return float(np.quantile(v, q))


def hash_inputs(paths):
    return {os.path.relpath(p, REPO): sha256_file(p) for p in paths if os.path.exists(p)}


def write_sha256_manifest(root, out_path, exclude=None):
    """Write a stable sha256 manifest for every regular file under root."""
    exclude = set(exclude or [])
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root)
            if rel in exclude or fn.endswith(".pyc"):
                continue
            rows.append((rel, sha256_file(p), os.path.getsize(p)))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rel, h, n in rows:
            f.write("%s  %s  %d\n" % (h, rel, n))
    return rows
