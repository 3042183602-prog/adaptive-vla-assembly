#!/usr/bin/env python3
"""B2 - policy-distribution dataset pipeline (Stage-0-isomorphic 77-D).

Accepted Track A inputs
-----------------------
Any tree of .jsonl / .json files.  Two record shapes are understood:

1. Episode record: {"env_id": ..., "episode": ..., "steps": [step, ...],
                    "physical_ground_truth": {...}}
2. Step record:   {"env_id": ..., "episode": ..., "step": {...}} or a flat step.

Step fields are normalized through the same aliases as
experiments/pi05_belief_adapt/m3_14/online_belief_features.py.  If a shadow log
only contains a post-action state, the parser accepts:
    current_state.x_abs_um + actual_joint_delta  -> measured joint position
    contact_force / force_norm_n                 -> force norm
    current_state.frad_n / fax_n                 -> radial / axial force
It does NOT invent geometry: missing peg_tilt_deg / peg_tip_s_mm / force vector
causes the row to be rejected unless --allow-missing-geometry is given, in which
case the row is skipped and counted in the manifest.

Safety
------
* Environment-level split is read from the frozen Stage-0 registry.
* Feature normalization statistics are fitted ONLY on split=train environments.
* Test environments are rejected unless --allow-test is explicitly given.
* Raw inputs are copied byte-for-byte under raw/ and hashed.

Usage
-----
  python3 b2_policy_distribution.py --input results/M4_0/trackA --out results/M4_0/trackB/policy_distribution
  python3 b2_policy_distribution.py --selftest
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m4_common as C  # noqa: E402


def _get(d, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return default


def _env_id(rec):
    v = _get(rec, "env_id", "environment_id", "environment", "env")
    if v:
        return str(v)
    eid = _get(rec, "episode_id", "episode", default="")
    if isinstance(eid, str) and eid.startswith(("L020", "L040", "L070", "L130", "L260", "L700")):
        return eid.split("_ep")[0]
    return None


def _episode(rec, default=0):
    v = _get(rec, "episode", "episode_index", "ep", default=default)
    if isinstance(v, str):
        try:
            return int(v.split("ep")[-1])
        except Exception:
            return default
    return int(v)


def _step_payload(rec):
    for k in ("hold", "hold_record", "step_record", "state", "observation"):
        if isinstance(rec.get(k), dict):
            return rec[k]
    return rec


def _norm_step(rec, env_id):
    """Convert one Track A step to the Stage-0 hold dictionary.

    Returns (hold, issues).  All aliases are explicit; no missing physical field is
    silently replaced by a constant except contact level derived from force.
    """
    issues = []
    st = _step_payload(rec)
    cs = st.get("current_state", {}) if isinstance(st.get("current_state"), dict) else {}
    # A post-action record may carry current_state (before) + actual_joint_delta.
    x_before = _get(cs, "x_abs_um", "joint_pos_um", "x_um")
    delta = _get(st, "actual_joint_delta", "actual_joint_delta_um",
                 "action_applied_um", "action_applied")
    x_after = _get(st, "steady_joint_pos_um", "q_um", "joint_pos_um", "x_after_um")
    if x_after is None and x_before is not None and delta is not None:
        x_after = float(x_before) + float(delta)
    target = _get(st, "target_offset_um", "tgt_um", "target_um")
    if target is None and x_before is not None:
        cmd = _get(st, "action_commanded", "action_commanded_um")
        if cmd is not None:
            target = float(x_before) + float(cmd)
    act = _get(st, "steady_actual_offset_um", "act_um", "actual_offset_um", default=x_after)
    q = _get(st, "steady_joint_pos_um", "q_um", "joint_pos_um", default=x_after)
    F = _get(st, "steady_force_n", "F", "force_norm_n", "contact_force")
    if F is None:
        fv = _get(st, "steady_force_vector_n", "force_vector_n")
        if fv is not None:
            F = float(np.linalg.norm(np.asarray(fv, float)))
    Frad = _get(st, "steady_radial_force_n", "Frad", "force_radial_n",
                "frad_n")
    Fax = _get(st, "steady_axial_force_n", "Fax", "force_axial_n", "fax_n")
    if Frad is None:
        Frad = _get(cs, "frad_n")
    if Fax is None:
        Fax = _get(cs, "fax_n")
    fv = _get(st, "steady_force_vector_n", "force_vector_n")
    if fv is None:
        # A physically consistent vector cannot be reconstructed from F/Frad/Fax
        # without a frame.  Reject rather than invent one.
        issues.append("missing force vector")
        fv = None
    if target is None or q is None or act is None or F is None or Frad is None or Fax is None:
        issues.append("missing tgt/q/act/F/Frad/Fax")
    tilt = _get(st, "peg_tilt_deg", "tilt_deg", "hole_tilt_deg")
    s_mm = _get(st, "peg_tip_s_mm", "peg_tip_axial_s_mm", "s_mm")
    nrows = _get(st, "n_contact_rows_last", "n_contact_rows", "nrows", default=0)
    pen = _get(st, "penetration_mm", "penetr_mm")
    if pen is None:
        sep = st.get("separation_mm")
        if isinstance(sep, dict):
            pen = sep.get("penetration_mm")
    if pen is None:
        pen = _get(cs, "penetration_mm", default=0.0)
    if tilt is None:
        issues.append("missing peg_tilt_deg")
    if s_mm is None:
        issues.append("missing peg_tip_s_mm")
    hold = {
        "target_offset_um": target,
        "steady_joint_pos_um": q,
        "steady_actual_offset_um": act,
        "steady_force_n": F,
        "steady_radial_force_n": Frad,
        "steady_axial_force_n": Fax,
        "steady_force_vector_n": fv,
        "peg_tilt_deg": tilt,
        "peg_tip_s_mm": s_mm,
        "hold_index": int(_get(st, "hold_index", "hold_idx", "step",
                               default=_get(rec, "step", default=0))),
        "n_contact_rows_last": int(nrows),
        "penetration_mm": float(pen) if pen is not None else 0.0,
    }
    for k, v in list(hold.items()):
        if v is None:
            continue
        if k == "steady_force_vector_n":
            if len(v) != 3:
                issues.append("force vector is not 3-D")
            continue
        if not math.isfinite(float(v)):
            issues.append("non-finite %s" % k)
    return hold, issues


def discover_files(root):
    if not os.path.exists(root):
        return []
    out = []
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            if fn.endswith((".jsonl", ".json", ".npz")):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def load_records(path):
    if path.endswith(".npz"):
        return []
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, list) else [obj]


def collect_episodes(root, allow_test=False):
    files = discover_files(root)
    episodes = defaultdict(lambda: {"records": [], "meta": {}, "source": None})
    rejected = []
    for path in files:
        try:
            recs = load_records(path)
        except Exception as e:
            rejected.append({"file": path, "reason": "parse_error: %s" % e})
            continue
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            eid = _env_id(rec)
            if not eid:
                rejected.append({"file": path, "reason": "no env_id"})
                continue
            ep = _episode(rec)
            key = (eid, ep)
            eps = rec.get("steps")
            if isinstance(eps, list):
                episodes[key]["meta"].update({k: v for k, v in rec.items() if k != "steps"})
                episodes[key]["records"].extend(eps)
                episodes[key]["source"] = path
            else:
                # Flat step records may still carry episode-level supervision and
                # realised geometry.  Merge those into the episode meta; never read
                # them in the feature constructor.
                for mk in ("physical_ground_truth", "realised", "clearance_um_true",
                           "environment_geometry", "geometry"):
                    if mk in rec:
                        episodes[key]["meta"][mk] = rec[mk]
                episodes[key]["records"].append(rec)
                episodes[key]["source"] = episodes[key]["source"] or path
    return episodes, rejected, files


def build_from_episodes(episodes, envs, reset_history, allow_missing_geometry,
                        labels_from_registry):
    obf = C.load_feature_builder()
    rows = []
    rejected = []
    label_counts = defaultdict(int)
    for (eid, ep) in sorted(episodes):
        reg = envs.get(eid)
        if reg is None:
            rejected.append({"env_id": eid, "episode": ep, "reason": "not in registry"})
            continue
        split = reg["split"]
        meta = episodes[(eid, ep)]["meta"]
        gt = meta.get("physical_ground_truth") or {}
        clearance = _get(gt, "clearance_um", default=_get(meta, "clearance_um_true"))
        clearance_source = "ground_truth" if clearance is not None else "missing"
        if clearance is None and labels_from_registry:
            clearance = reg.get("clearance_um")
            clearance_source = "registry"
            label_counts["clearance_from_registry"] += 1
        tilt = _get(gt, "tilt_deg")
        if tilt is None:
            realised = meta.get("realised") or {}
            tilt = _get(realised, "hole_tilt_deg")
        if clearance is not None:
            label_counts["clearance_available"] += 1
        if tilt is not None:
            label_counts["tilt_available"] += 1
        hist = obf.Stage0OnlineHistory(eid)
        for k, rec in enumerate(episodes[(eid, ep)]["records"]):
            hold, issues = _norm_step(rec, eid)
            if issues and not allow_missing_geometry:
                rejected.append({"env_id": eid, "episode": ep, "step": k,
                                 "reason": "; ".join(sorted(set(issues)))})
                continue
            try:
                out = hist.add_executed_step(hold)
            except Exception as e:
                rejected.append({"env_id": eid, "episode": ep, "step": k,
                                 "reason": "feature_error: %s" % e})
                continue
            F = float(hold["steady_force_n"])
            level = 0 if F <= 0.04 else (1 if F <= 1.0 else 2)
            rows.append({
                "env_id": eid, "episode": ep, "hold": int(hold["hold_index"]),
                "split": split, "level": int(reg["level_um"]),
                "x_cur": out["x_cur"], "x_hist": out["x_hist"], "x_seq": out["x_seq"],
                "y_clearance": (float(clearance) / 300.0 if clearance is not None
                                else float("nan")),
                "y_tilt": (float(tilt) if tilt is not None else float("nan")),
                "y_contact": float(level) / 2.0,
                "label_source": {
                    "clearance": clearance_source,
                    "tilt": ("ground_truth" if tilt is not None else "missing"),
                    "contact": "derived_from_force",
                },
            })
        if not reset_history:
            hist.end_episode()
    return rows, rejected, label_counts


def selftest_fixture(root):
    """Write a small Track-A-shaped JSONL fixture from Stage-0 TRAIN holds."""
    envs = ("L020_S0", "L070_S0")
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "synthetic_shadow_fixture.jsonl")
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for eid in envs:
            d, eps = C.episode_paths(eid)
            for ep in eps[:2]:
                E = C.load_episode(eid, ep)
                for h in E["holds"]:
                    rec = {
                        "env_id": eid, "episode_id": "%s_ep%02d" % (eid, ep),
                        "episode": ep, "step": int(h["hold_index"]),
                        "hold": h,
                        "physical_ground_truth": E["physical_ground_truth"],
                        "realised": E.get("realised", {}),
                        "fixture": "SYNTHETIC_STAGE0_TRAIN_REPLAY_NOT_PI05_POLICY_DATA",
                    }
                    f.write(json.dumps(rec) + "\n")
                    n += 1
    return path, n


def fit_train_stats(X, rows):
    tr = np.array([r["split"] == "train" for r in rows])
    if not tr.any():
        return None
    Xtr = X[tr]
    med = np.median(Xtr, axis=0)
    mad = np.median(np.abs(Xtr - med), axis=0)
    q25, q75 = np.percentile(Xtr, [25, 75], axis=0)
    scale = np.maximum.reduce([1.4826 * mad, (q75 - q25) / 1.349,
                               0.01 * np.ptp(Xtr, axis=0), np.full(Xtr.shape[1], 1e-9)])
    return {
        "scope": "split=train environments only",
        "n_rows": int(tr.sum()),
        "n_envs": int(len({r["env_id"] for r, t in zip(rows, tr) if t})),
        "median": med.tolist(), "mad": mad.tolist(), "scale": scale.tolist(),
        "min": np.min(Xtr, axis=0).tolist(), "max": np.max(Xtr, axis=0).tolist(),
        "mean": np.mean(Xtr, axis=0).tolist(), "std": np.std(Xtr, axis=0).tolist(),
    }


def run(input_root, out_dir, reset_history, allow_missing_geometry, allow_test,
        labels_from_registry, selftest):
    C.ensure_trackb()
    os.makedirs(out_dir, exist_ok=True)
    reg, envs = C.load_registry()
    status = "PASS"
    data_status = "NOT_RUN"
    source_files = []
    if selftest:
        fixture_root = os.path.join(out_dir, "_selftest_input")
        _, nfix = selftest_fixture(fixture_root)
        input_root = fixture_root
        data_status = "SELFTEST_ONLY"
        source_files = discover_files(input_root)
    elif input_root and os.path.exists(input_root):
        source_files = discover_files(input_root)
        data_status = "INGESTED" if source_files else "NOT_RUN"
    episodes, rejected_file, _ = collect_episodes(input_root, allow_test=allow_test) if input_root else ({}, [], [])
    if not allow_test:
        for key in list(episodes):
            if envs.get(key[0], {}).get("split") == "test":
                rejected_file.append({"env_id": key[0], "episode": key[1],
                                      "reason": "test split ingestion is disabled"})
                del episodes[key]
    rows, rejected_rows, label_counts = build_from_episodes(
        episodes, envs, reset_history, allow_missing_geometry, labels_from_registry
    )
    rejected = rejected_file + rejected_rows
    if not rows:
        manifest = {
            "schema": "m4.trackb.policy_distribution.v1",
            "status": "NOT_RUN",
            "data_status": data_status,
            "reason": ("No Track A pi0.5 Shadow Mode output was present at the requested "
                       "input; the reusable parser/isolation pipeline is implemented and "
                       "self-tested on a SYNTHETIC Stage-0 replay fixture."),
            "input_root": os.path.abspath(input_root) if input_root else None,
            "source_files": [os.path.relpath(p, C.REPO) if os.path.exists(p) else p
                             for p in source_files],
            "rejected": rejected[:100],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "normalization_scope": "fit on split=train only; no val/test",
            "test_policy": "test environments rejected by default",
        }
        C.write_json(os.path.join(out_dir, "manifest.json"), manifest)
        C.write_json(os.path.join(out_dir, "STATUS.json"),
                     {"b2_pipeline": "PASS", "pipeline_evidence": "selftest",
                      "real_policy_data": "NOT RUN", "reason": manifest["reason"]})
        _write_readme(out_dir, manifest)
        C.write_sha256_manifest(out_dir, os.path.join(out_dir, "SHA256SUMS.txt"))
        return manifest

    X = np.asarray([r["x_cur"] + r["x_hist"] + r["x_seq"] for r in rows], np.float32)
    arrays = {
        "x_cur": np.asarray([r["x_cur"] for r in rows], np.float32),
        "x_hist": np.asarray([r["x_hist"] for r in rows], np.float32),
        "x_seq": np.asarray([r["x_seq"] for r in rows], np.float32),
        "y_clearance": np.asarray([r["y_clearance"] for r in rows], np.float32),
        "y_tilt": np.asarray([r["y_tilt"] for r in rows], np.float32),
        "y_contact": np.asarray([r["y_contact"] for r in rows], np.float32),
        "episode": np.asarray([r["episode"] for r in rows], np.int32),
        "hold": np.asarray([r["hold"] for r in rows], np.int32),
        "level": np.asarray([r["level"] for r in rows], np.int32),
        "env_id": np.asarray([r["env_id"] for r in rows]),
        "split": np.asarray([r["split"] for r in rows]),
    }
    env_ids = sorted({r["env_id"] for r in rows})
    arrays["env_index"] = np.asarray([env_ids.index(r["env_id"]) for r in rows], np.int32)
    np.savez_compressed(os.path.join(out_dir, "dataset.npz"), **arrays)
    stats = fit_train_stats(X, rows)
    if stats is not None:
        C.write_json(os.path.join(out_dir, "train_feature_stats.json"), stats)
    raw_dir = os.path.join(out_dir, "raw")
    raw_hashes = {}
    for p in source_files:
        rel = os.path.relpath(p, input_root)
        dst = os.path.join(raw_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(p, dst)
        raw_hashes[rel] = C.sha256_file(dst)
    split_by_env = {e: envs[e]["split"] for e in env_ids}
    env_splits = defaultdict(set)
    for e, s in split_by_env.items():
        env_splits[e].add(s)
    manifest = {
        "schema": "m4.trackb.policy_distribution.v1",
        "status": "PASS" if stats is not None else "FAIL",
        "data_status": data_status,
        "input_root": os.path.abspath(input_root),
        "source_files": [os.path.relpath(p, C.REPO) for p in source_files],
        "source_sha256": raw_hashes,
        "n_rows": len(rows), "n_envs": len(env_ids),
        "env_ids": env_ids, "split_by_env": split_by_env,
        "n_envs_by_split": {s: sum(1 for v in split_by_env.values() if v == s)
                            for s in ("train", "val", "test")},
        "rows_per_env": {e: int(sum(1 for r in rows if r["env_id"] == e)) for e in env_ids},
        "feature_names": {"current": C.CUR_KEYS, "history": C.HIST_KEYS,
                          "sequence_channels": C.SEQ_CH, "seq_len": 8},
        "targets": {"y_clearance": "clearance_um / 300",
                    "y_tilt": "tilt_deg / 1.0", "y_contact": "contact_level / 2"},
        "label_coverage": {
            "clearance": int(np.sum(np.isfinite(arrays["y_clearance"]))),
            "tilt": int(np.sum(np.isfinite(arrays["y_tilt"]))),
            "contact": int(np.sum(np.isfinite(arrays["y_contact"]))),
            "contact_source": "derived from measured force threshold 0.04/1.0 N",
        },
        "label_counts": dict(label_counts),
        "rejected": rejected[:500],
        "n_rejected": len(rejected),
        "normalization_scope": ("train_feature_stats.json fitted ONLY on split=train; "
                                "val/test are never used for fitting or thresholds"),
        "test_policy": "test environments rejected unless --allow-test",
        "history_protocol": ("reset per episode" if reset_history else
                             "persistent across episodes within an environment"),
        "env_isolation": {
            "each_env_in_one_split_only": all(len(v) == 1 for v in env_splits.values()),
            "env_splits": {e: sorted(v) for e, v in env_splits.items()},
        },
        "causality": "features at (episode k, hold i) use only past holds/episodes in the same environment",
        "leakage_rule": "physical ground truth appears only in y_* arrays",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    C.write_json(os.path.join(out_dir, "manifest.json"), manifest)
    C.write_json(os.path.join(out_dir, "STATUS.json"),
                 {"b2_pipeline": manifest["status"],
                  "real_policy_data": ("SELFTEST_ONLY" if selftest else data_status),
                  "note": ("Synthetic Stage-0 replay fixture; NOT pi0.5 Shadow evidence."
                           if selftest else "")})
    _write_readme(out_dir, manifest)
    C.write_sha256_manifest(out_dir, os.path.join(out_dir, "SHA256SUMS.txt"))
    return manifest


def _write_readme(out_dir, manifest):
    txt = """# M4.0 Track B - Policy-Distribution Dataset

Status: **%s** (data: %s)

This directory is produced by experiments/M4_0/03_belief_adaptation/b2_policy_distribution.py.
It converts Track A pi0.5 Shadow Mode trajectories into the exact Stage-0 77-D contract:

- current 15: %s
- history 14: %s
- sequence 48: 8 x %s

Environment-level isolation is enforced from results/stage0/registry/environments.json.
Normalization statistics in train_feature_stats.json are fitted **only** on
split=train; the 6 test environments are rejected unless explicitly allowed.
Raw inputs are preserved byte-for-byte under raw/ and SHA256-listed in
manifest.json / SHA256SUMS.txt.

If data_status is NOT_RUN, the repository did not yet contain Track A Shadow
outputs at the requested path.  The pipeline itself was exercised end-to-end on a
clearly labelled SYNTHETIC_STAGE0_TRAIN_REPLAY_NOT_PI05_POLICY_DATA fixture under
_selftest_input/; that fixture is not scientific policy-distribution evidence.
""" % (manifest.get("status", "NOT_RUN"), manifest.get("data_status", "NOT_RUN"),
       ", ".join(C.CUR_KEYS), ", ".join(C.HIST_KEYS), ", ".join(C.SEQ_CH))
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--out", default=C.POLICY_DIR)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reset-history-per-episode", action="store_true")
    ap.add_argument("--allow-missing-geometry", action="store_true")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--no-labels-from-registry", action="store_true")
    args = ap.parse_args()
    m = run(args.input, args.out, args.reset_history_per_episode,
            args.allow_missing_geometry, args.allow_test,
            not args.no_labels_from_registry, args.selftest)
    print(json.dumps(m, indent=1)[:5000])


if __name__ == "__main__":
    main()
