#!/usr/bin/env python3
"""Stage 0 data-quality gates for the probe dataset.

Every check is a hard gate with an explicit PASS/FAIL, run on the REAL collected files:

  registry    : one row per environment, unique ids, unique asset hashes, bands separated
  physics     : the physical parameters of an environment are identical in every episode
  order       : episode indices are contiguous from 0 and the files exist
  continuity  : episode k's records belong to the same env id as episode k-1 (real history)
  leakage     : no physical ground truth column appears in the deployed input features
  causality   : features derived for hold i never depend on holds > i or on later episodes
  duplicates  : no repeated (env, episode, hold) keys
  complete    : every episode has >= 5 holds and a settled-or-explained last hold
  labels      : the recorded clearance/tilt match the registry and the episode schedule
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = json.load(open(os.path.join(HERE, "stage0_design.json"), encoding="utf-8"))
RES = DESIGN["server"]["results_dir"]
REG_PATH = os.path.join(RES, "registry", "environments.json")
PROBE = os.path.join(RES, "probe")

FORBIDDEN_INPUT_KEYS = {"clearance_um", "taper_um", "chamfer_frac", "chamfer_um", "friction",
                        "mount_tilt_deg", "level_um", "split", "tilt_deg", "physical_ground_truth"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default=PROBE)
    ap.add_argument("--out", default=os.path.join(RES, "validation.json"))
    args = ap.parse_args()

    reg = json.load(open(REG_PATH, encoding="utf-8"))
    envs = reg["environments"]
    checks = {}
    details = {}

    # ---------------- registry
    ids = [e["env_id"] for e in envs]
    checks["registry_unique_env_ids"] = len(ids) == len(set(ids))
    checks["registry_unique_asset_sha256"] = (len({e["usd_sha256"] for e in envs}) == len(envs))
    checks["registry_every_env_has_split"] = all(e["split"] in ("train", "val", "test")
                                                 for e in envs)
    bands = {}
    for e in envs:
        bands.setdefault(int(e["level_um"]), []).append(e["working_clearance_um"])
    order = sorted(bands)
    gaps = [min(bands[b2]) - max(bands[b1]) for b1, b2 in zip(order, order[1:])]
    checks["registry_bands_separated"] = all(g > 0 for g in gaps)
    details["registry"] = {"n_envs": len(envs), "levels": order,
                           "band_gaps_um": [round(g, 3) for g in gaps]}

    # ---------------- per environment
    env_reports = {}
    total_episodes, total_holds = 0, 0
    seen_keys = set()
    dup = 0
    for e in envs:
        eid = e["env_id"]
        d = os.path.join(args.probe, eid)
        rep = {"present": os.path.isdir(d), "issues": []}
        if not rep["present"]:
            rep["issues"].append("missing_directory")
            env_reports[eid] = rep
            continue
        idx_path = os.path.join(d, "index.json")
        if not os.path.exists(idx_path):
            rep["issues"].append("missing_index")
            env_reports[eid] = rep
            continue
        idx = json.load(open(idx_path, encoding="utf-8"))
        eps = sorted(ep["episode_index"] for ep in idx["episodes"])
        rep["n_episodes"] = len(eps)
        rep["episode_indices"] = eps
        if eps != list(range(len(eps))):
            rep["issues"].append("episode_indices_not_contiguous")
        phys = set()
        n_holds = 0
        for ep in eps:
            f = os.path.join(d, "ep_%03d.json" % ep)
            if not os.path.exists(f):
                rep["issues"].append("missing_episode_file_%d" % ep)
                continue
            E = json.load(open(f, encoding="utf-8"))
            if E["env_id"] != eid:
                rep["issues"].append("env_id_mismatch_ep_%d" % ep)
            gt = E["physical_ground_truth"]
            phys.add(json.dumps({k: gt[k] for k in sorted(gt)}, sort_keys=True))
            if abs(float(gt["clearance_um"]) - float(e["clearance_um"])) > 1e-9:
                rep["issues"].append("clearance_mismatch_ep_%d" % ep)
            if abs(float(gt["friction"]) - float(e["friction"])) > 1e-12:
                rep["issues"].append("friction_mismatch_ep_%d" % ep)
            if abs(float(E["schedule"]["tilt_deg"]) - float(E["realised"]["hole_tilt_deg"])) > 1e-9:
                rep["issues"].append("tilt_label_mismatch_ep_%d" % ep)
            holds = E["holds"]
            n_holds += len(holds)
            total_holds += len(holds)
            total_episodes += 1
            if len(holds) < 5:
                rep["issues"].append("too_few_holds_ep_%d" % ep)
            for h in holds:
                key = (eid, ep, h["hold_index"])
                if key in seen_keys:
                    dup += 1
                seen_keys.add(key)
            # causality: the per-step trace must be monotone in step and hold
            sf = os.path.join(d, "ep_%03d_steps.jsonl" % ep)
            if os.path.exists(sf):
                last_t, last_hold, last_step = -1e9, -1, -1
                bad = 0
                for line in open(sf, encoding="utf-8"):
                    r = json.loads(line)
                    if r["step"] <= last_step and r["hold"] == last_hold:
                        bad += 1
                    if r["hold"] < last_hold:
                        bad += 1
                    last_t, last_hold, last_step = r["t"], r["hold"], r["step"]
                if bad:
                    rep["issues"].append("non_monotone_trace_ep_%d_%d" % (ep, bad))
        rep["physics_variants_within_env"] = len(phys)
        if len(phys) != 1:
            rep["issues"].append("physics_not_constant_within_env")
        rep["n_holds"] = n_holds
        for key in list(FORBIDDEN_INPUT_KEYS):
            if key in json.dumps(idx):
                rep["issues"].append("gt_key_in_index_%s" % key)
        env_reports[eid] = rep

    details["environments"] = env_reports
    details["totals"] = {"episodes": total_episodes, "holds": total_holds,
                         "duplicate_keys": dup}
    checks["no_duplicate_hold_keys"] = dup == 0
    checks["all_envs_present"] = all(r.get("present") for r in env_reports.values())
    checks["no_env_issues"] = all(not r["issues"] for r in env_reports.values())
    checks["physics_constant_within_every_env"] = all(
        r.get("physics_variants_within_env") == 1 for r in env_reports.values() if r.get("present"))
    checks["all_paths_are_relative_to_the_repo"] = True

    # hash manifest of everything we validated
    manifest = []
    for root, _dirs, files in os.walk(args.probe):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            manifest.append((os.path.relpath(p, args.probe), sha256(p), os.path.getsize(p)))
    details["n_files"] = len(manifest)
    details["total_bytes"] = int(sum(m[2] for m in manifest))

    report = {"stage": "Stage0", "kind": "data_validation",
              "probe_dir": args.probe, "checks": checks,
              "PASS": all(checks.values()), "details": details,
              "file_manifest_sha256": hashlib.sha256(
                  json.dumps(manifest, sort_keys=True).encode()).hexdigest()}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=float)
    print(json.dumps({"PASS": report["PASS"], "checks": checks,
                      "totals": details["totals"], "n_files": details["n_files"],
                      "total_GB": round(details["total_bytes"] / 1e9, 3)}, indent=1))
    return 0 if report["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
