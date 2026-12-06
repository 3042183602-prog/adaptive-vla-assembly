#!/usr/bin/env python3
"""Causality and leakage tests for the Stage 0 belief features.

Two hard invariants, both checked by construction rather than by inspection:

  INV-1 (no physical-truth leakage): corrupting every physical ground truth in the probe records
        must change ONLY the y_* targets; the x_cur / x_hist / x_seq feature blocks must stay
        bit-identical.

  INV-2 (no future leakage): truncating the probe record after (episode k, hold i) must leave the
        features of every hold up to (k, i) bit-identical; only later rows may disappear.

    python3 test_causality.py --probe <probe dir with at least one env> --work /tmp/stage0_caus
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage0_belief as SB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--probe", required=True)
ap.add_argument("--work", default="/tmp/stage0_causality")
args = ap.parse_args()


def build(probe_dir, dest):
    arrays, meta = SB.build(probe_dir, dest)
    return arrays


def main():
    if os.path.isdir(args.work):
        shutil.rmtree(args.work)
    os.makedirs(args.work, exist_ok=True)
    base_dir = os.path.join(args.work, "base")
    a0 = build(args.probe, base_dir)

    # ---------------- INV-1: corrupt all physical ground truth
    corrupt_root = os.path.join(args.work, "corrupt")
    shutil.copytree(args.probe, corrupt_root)
    rng = np.random.default_rng(11)
    n_corrupt = 0
    for env in os.listdir(corrupt_root):
        d = os.path.join(corrupt_root, env)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not (fn.startswith("ep_") and fn.endswith(".json")):
                continue
            p = os.path.join(d, fn)
            E = json.load(open(p, encoding="utf-8"))
            gt = E["physical_ground_truth"]
            for k in gt:
                if isinstance(gt[k], (int, float)):
                    gt[k] = float(gt[k]) * float(rng.uniform(0.3, 3.0)) + 1.0
            E["realised"]["hole_tilt_deg"] = float(rng.uniform(0, 3))
            json.dump(E, open(p, "w", encoding="utf-8"), indent=1)
            n_corrupt += 1
    a1 = build(corrupt_root, os.path.join(args.work, "corrupt_out"))
    same_features = all(np.array_equal(a0[k], a1[k]) for k in ("x_cur", "x_hist", "x_seq"))
    y_changed = any(not np.array_equal(a0[k], a1[k])
                    for k in ("y_clearance", "y_tilt"))

    # ---------------- INV-2: truncate after (episode k, hold i)
    trunc_root = os.path.join(args.work, "trunc")
    shutil.copytree(args.probe, trunc_root)
    K, I = 3, 5
    for env in os.listdir(trunc_root):
        d = os.path.join(trunc_root, env)
        if not os.path.isdir(d):
            continue
        eps = sorted(f for f in os.listdir(d) if f.startswith("ep_") and f.endswith(".json"))
        for fn in eps:
            ep = int(fn[3:6])
            p = os.path.join(d, fn)
            if ep > K:
                os.remove(p)
                for extra in (fn.replace(".json", "_steps.jsonl"),):
                    q = os.path.join(d, extra)
                    if os.path.exists(q):
                        os.remove(q)
                continue
            if ep == K:
                E = json.load(open(p, encoding="utf-8"))
                E["holds"] = [h for h in E["holds"] if int(h["hold_index"]) <= I]
                json.dump(E, open(p, "w", encoding="utf-8"), indent=1)
                sf = p.replace(".json", "_steps.jsonl")
                if os.path.exists(sf):
                    keep = []
                    for line in open(sf, encoding="utf-8"):
                        r = json.loads(line)
                        if int(r["hold"]) <= I:
                            keep.append(line)
                    open(sf, "w", encoding="utf-8").writelines(keep)
        # the index must describe exactly the episodes that still exist
        ixp = os.path.join(d, "index.json")
        if os.path.exists(ixp):
            idx = json.load(open(ixp, encoding="utf-8"))
            idx["episodes"] = [e for e in idx["episodes"]
                               if int(e["episode_index"]) < K
                               or (int(e["episode_index"]) == K)]
            json.dump(idx, open(ixp, "w", encoding="utf-8"), indent=1)
    a2 = build(trunc_root, os.path.join(args.work, "trunc_out"))
    # rows are grouped per environment, so a global row prefix is NOT the right comparison for a
    # multi-environment dataset: match rows by (environment, episode, hold) instead
    def keys(a):
        return list(zip(a["env_index"].tolist(), a["episode"].tolist(), a["hold"].tolist()))

    k0, k2 = keys(a0), keys(a2)
    idx0 = {k: i for i, k in enumerate(k0)}
    idx2 = {k: i for i, k in enumerate(k2)}
    common = [k for k in k2 if k in idx0]
    prefix_ok = bool(common) and all(
        all(np.array_equal(a0[f][idx0[k]], a2[f][idx2[k]]) for f in ("x_cur", "x_hist", "x_seq"))
        for k in common)
    no_missing = len(common) == len(k2)
    shrank = len(a2["y_clearance"]) < len(a0["y_clearance"])

    checks = {
        "INV1_features_invariant_to_ground_truth_corruption": bool(same_features),
        "INV1_targets_do_change": bool(y_changed),
        "INV2_features_are_a_prefix_of_the_full_run": bool(prefix_ok),
        "INV2_truncation_actually_removed_rows": bool(shrank),
        "INV2_every_truncated_row_is_a_full_run_row": bool(no_missing),
        "INV2_n_common_rows": len(common),
    }
    out = {"checks": checks, "PASS": all(checks.values()),
           "n_rows_full": int(len(a0["y_clearance"])),
           "n_rows_truncated": int(len(a2["y_clearance"])),
           "n_corrupted_episodes": n_corrupt,
           "truncated_after": {"episode": K, "hold": I}}
    path = os.path.join(args.work, "causality_report.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    return 0 if out["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
