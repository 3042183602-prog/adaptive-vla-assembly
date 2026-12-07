#!/usr/bin/env python3
"""M4.0-0 Review 2 driver - physics changes optimal action?

Runs two single-env Isaac workers sequentially (Isaac forbids two SimulationContexts in one
process), then compares matched states, frozen-PPO actions, replay responses, and action scans.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit_common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=os.path.join(C.OUT_ROOT, "physics_changes_action"))
ap.add_argument("--pairs", default="P1,P2,P3")
ap.add_argument("--pilot", action="store_true")
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--isaac-python", default="/home/student4/IsaacLab/env_isaaclab/bin/python")
ap.add_argument("--scan-z-units", type=float, default=1.0)
ap.add_argument("--scan-steps", type=int, default=8)
ap.add_argument("--worker-timeout", type=float, default=420.0)
args = ap.parse_args()

OUT = args.out_dir
WORK = os.path.join(OUT, "_work")
os.makedirs(WORK, exist_ok=True)
T0 = time.time()


def log(*xs):
    print(*xs, flush=True)


def pair_definitions(envs):
    base = envs["L020_S0"]
    return [
        {"id": "P1_friction",
         "a": C.make_row(base, friction=0.30, env_id="L020_S0__F030"),
         "b": C.make_row(base, friction=1.20, env_id="L020_S0__F120"),
         "changed": "friction",
         "description": "same USD/gap/taper/chamfer/mount; friction 0.30 vs 1.20"},
        {"id": "P2_gap",
         "a": C.make_row(envs["L020_S0"], env_id="L020_S0__G020"),
         "b": C.make_row(envs["L040_S3"], env_id="L040_S3__G040"),
         "changed": "clearance_um",
         "description": "same friction/taper/chamfer/mount; gap 20 vs 40 um"},
        {"id": "P3_mount_tilt",
         "a": C.make_row(base, mount_tilt_deg=0.0, env_id="L020_S0__T000"),
         "b": C.make_row(base, mount_tilt_deg=0.6, env_id="L020_S0__T060"),
         "changed": "mount_tilt_deg",
         "description": "same USD/friction/gap; fixture tilt 0.0 vs 0.6 deg"},
    ]


def state_specs():
    return [
        {"name": "near_axis", "lateral_um": 30.0, "azimuth_rad": 0.0,
         "tilt_deg": 0.4, "gap_um": 500.0},
        {"name": "off_axis", "lateral_um": 250.0, "azimuth_rad": 0.0,
         "tilt_deg": 0.8, "gap_um": 500.0},
    ]


def action_delta(da, db):
    a = np.asarray(da, np.float64).reshape(-1)
    b = np.asarray(db, np.float64).reshape(-1)
    d = a - b
    return {"l2": float(np.linalg.norm(d)), "per_dim": d.tolist(),
            "max_abs": float(np.max(np.abs(d))) if len(d) else 0.0,
            "corr": float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))}


def obs_delta(oa, ob):
    a = np.asarray(oa, np.float64).reshape(-1)
    b = np.asarray(ob, np.float64).reshape(-1)
    d = a - b
    return {"l2": float(np.linalg.norm(d)), "max_abs": float(np.max(np.abs(d))) if len(d) else 0.0,
            "corr": float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))}


def run_worker(tag, row, states, replay=None, scan=False):
    d = os.path.join(WORK, tag)
    os.makedirs(d, exist_ok=True)
    row_file = os.path.join(d, "row.json")
    states_file = os.path.join(d, "states.json")
    out_file = os.path.join(d, "out.json")
    replay_file = os.path.join(d, "replay.json")
    C.write_json(row_file, row)
    C.write_json(states_file, states)
    cmd = [args.isaac_python, os.path.join(HERE, "physics_worker.py"),
           "--row-file", row_file, "--states-file", states_file, "--out", out_file,
           "--steps", str(args.steps), "--scan-z-units", str(args.scan_z_units),
           "--scan-steps", str(args.scan_steps)]
    if replay is not None:
        C.write_json(replay_file, replay)
        cmd += ["--replay-file", replay_file]
    if scan:
        cmd += ["--scan"]
    log("RUN " + " ".join(cmd))
    last = None
    for attempt in range(2):
        try:
            with open(os.path.join(d, "worker.log"), "w", encoding="utf-8") as lf:
                subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=C.REPO,
                               check=True, timeout=args.worker_timeout)
            last = None
            break
        except Exception as e:  # noqa: BLE001
            last = e
            log("  worker attempt %d failed: %r" % (attempt + 1, e))
    if last is not None:
        raise last
    with open(out_file, encoding="utf-8") as f:
        return json.load(f)


def compare_state(sa, sb):
    pol_a = sa["policy_sequence"]
    pol_b = sb["policy_sequence"]
    n = min(len(pol_a), len(pol_b))
    pol_rows = []
    for k in range(n):
        pol_rows.append({
            "k": k,
            "action_delta": action_delta(pol_a[k]["action"], pol_b[k]["action"]),
            "obs_delta": obs_delta(pol_a[k]["obs_policy"], pol_b[k]["obs_policy"]),
            "force_delta_n": float(pol_a[k]["force_n"] - pol_b[k]["force_n"]),
            "depth_delta_mm": float(pol_a[k]["depth_mm"] - pol_b[k]["depth_mm"]),
            "a": {"force_n": pol_a[k]["force_n"], "depth_mm": pol_a[k]["depth_mm"],
                  "post": pol_a[k]["post"]},
            "b": {"force_n": pol_b[k]["force_n"], "depth_mm": pol_b[k]["depth_mm"],
                  "post": pol_b[k]["post"]},
        })
    rep_a = sa["replay_sequence"]
    rep_b = sb["replay_sequence"]
    n2 = min(len(rep_a), len(rep_b))
    replay_rows = []
    for k in range(n2):
        replay_rows.append({
            "k": k, "action": rep_a[k]["action"],
            "force_delta_n": float(rep_a[k]["force_n"] - rep_b[k]["force_n"]),
            "depth_delta_mm": float(rep_a[k]["depth_mm"] - rep_b[k]["depth_mm"]),
            "a": {"force_n": rep_a[k]["force_n"], "depth_mm": rep_a[k]["depth_mm"],
                  "post": rep_a[k]["post"]},
            "b": {"force_n": rep_b[k]["force_n"], "depth_mm": rep_b[k]["depth_mm"],
                  "post": rep_b[k]["post"]},
        })
    out = {"policy_rows": pol_rows, "replay_rows": replay_rows}
    if "scan" in sa and "scan" in sb:
        sca, scb = sa["scan"], sb["scan"]
        out["scan"] = {
            "a": sca, "b": scb,
            "best_force_same": bool(sca["best_force"]["index"] == scb["best_force"]["index"]),
            "best_depth_same": bool(sca["best_depth"]["index"] == scb["best_depth"]["index"]),
            "best_action_changes": bool(sca["best_force"]["index"] != scb["best_force"]["index"]
                                        or sca["best_depth"]["index"] != scb["best_depth"]["index"]),
            "force_span_a_n": sca["force_span_n"], "force_span_b_n": scb["force_span_n"],
            "depth_span_a_mm": sca.get("depth_span_mm"), "depth_span_b_mm": scb.get("depth_span_mm"),
        }
    return out


def main():
    envs, reg = C.load_envs()
    pairs = pair_definitions(envs)
    want = {s.strip() for s in args.pairs.split(",") if s.strip()}
    pairs = [p for p in pairs if p["id"].split("_")[0] in want or p["id"] in want]
    if args.pilot:
        pairs = pairs[:1]
    specs = state_specs()
    if args.pilot:
        specs = specs[:1]
    report = {
        "schema": "m4_0.review2.physics_changes_action.v1",
        "stage": "M4.0-0 Review 2 (diagnostic offline simulation)",
        "question": "Do physical parameters change the optimal action at a matched state?",
        "generated_unix": time.time(),
        "pairs": [], "status": None,
        "notes": [
            "PPO Factory.pth is the frozen, reproducible proxy policy. It has no physical-parameter input channel.",
            "Each physical pair is two sequential single-env Isaac workers; reset noise is zeroed and the hole is placed relative to the live peg tip.",
            "contact_force_n is the post-control-step ContactSensor force (one control step = 8 physics steps).",
            "The direct action-value test is argmin force / argmax depth over the 13-candidate lateral scan.",
            "Review 2 PASS means the optimal action changes with physics; policy invariance alone is not PASS.",
        ],
    }
    for p in pairs:
        log("PAIR " + p["id"])
        pair_rec = {"id": p["id"], "description": p["description"], "changed": p["changed"],
                    "a": {k: p["a"].get(k) for k in ("env_id", "clearance_um", "taper_um",
                                                     "chamfer_um", "friction", "mount_tilt_deg",
                                                     "usd_path")},
                    "b": {k: p["b"].get(k) for k in ("env_id", "clearance_um", "taper_um",
                                                     "chamfer_um", "friction", "mount_tilt_deg",
                                                     "usd_path")}, "states": []}
        for si, spec in enumerate(specs):
            state_tag = "%s__%s" % (p["id"], spec["name"])
            log("  STATE " + state_tag)
            sa = run_worker(state_tag + "__a", p["a"], [spec], replay=None, scan=(si == 0))
            replay_actions = sa["states"][0]["replay_actions"]
            sb = run_worker(state_tag + "__b", p["b"], [spec], replay=replay_actions,
                            scan=(si == 0))
            cmp = compare_state(sa["states"][0], sb["states"][0])
            rec = {"spec": spec, "a": sa["states"][0], "b": sb["states"][0], "comparison": cmp}
            pair_rec["states"].append(rec)
            C.write_json(os.path.join(OUT, state_tag + ".json"), rec)
            t0 = cmp["policy_rows"][0] if cmp["policy_rows"] else None
            if t0:
                log("    t0 action diff %.3g obs diff %.3g force_a %.4f force_b %.4f"
                    % (t0["action_delta"]["max_abs"], t0["obs_delta"]["max_abs"],
                       t0["a"]["force_n"], t0["b"]["force_n"]))
            if "scan" in cmp:
                sc = cmp["scan"]
                log("    scan best_force a=%s b=%s depth a=%s b=%s changes=%s"
                    % (sc["a"]["best_force"]["candidate"], sc["b"]["best_force"]["candidate"],
                       sc["a"]["best_depth"]["candidate"], sc["b"]["best_depth"]["candidate"],
                       sc["best_action_changes"]))
        report["pairs"].append(pair_rec)
    policy_t0 = []
    force_deltas = []
    opt_changes = []
    scan_recs = []
    for p in report["pairs"]:
        for s in p["states"]:
            cmp = s["comparison"]
            if cmp["policy_rows"]:
                policy_t0.append(cmp["policy_rows"][0]["action_delta"]["max_abs"])
            force_deltas.extend(abs(r["force_delta_n"]) for r in cmp["policy_rows"])
            if "scan" in cmp:
                opt_changes.append(cmp["scan"]["best_action_changes"])
                scan_recs.append({"pair": p["id"], "state": s["spec"]["name"],
                                  **{k: cmp["scan"][k] for k in
                                     ("best_force_same", "best_depth_same",
                                      "best_action_changes", "force_span_a_n",
                                      "force_span_b_n")}})
    summary = {
        "n_pairs": len(report["pairs"]),
        "n_states": sum(len(p["states"]) for p in report["pairs"]),
        "policy_action_max_abs_diff_t0": float(max(policy_t0)) if policy_t0 else None,
        "policy_action_identical_t0": bool(policy_t0 and max(policy_t0) <= 1e-6),
        "max_abs_force_delta_same_policy_n": float(max(force_deltas)) if force_deltas else None,
        "n_scans": len(opt_changes),
        "n_scans_with_changed_optimal_action": int(sum(opt_changes)),
        "optimal_action_changes_any": bool(any(opt_changes)),
        "optimal_action_changes_all": bool(opt_changes and all(opt_changes)),
        "per_scan": scan_recs,
        "premise_negated": bool((not opt_changes) and policy_t0 and max(policy_t0) <= 1e-6),
    }
    report["summary"] = summary
    report["status"] = "PASS" if summary["optimal_action_changes_any"] else "FAIL"
    report["total_seconds"] = round(time.time() - T0, 2)
    C.write_json(os.path.join(OUT, "physics_changes_action.json"), report)
    C.write_json(os.path.join(C.OUT_ROOT, "physics_changes_action.json"), report)
    log("RESULT " + json.dumps(summary, indent=1))
    log("WROTE " + os.path.join(OUT, "physics_changes_action.json"))


if __name__ == "__main__":
    main()