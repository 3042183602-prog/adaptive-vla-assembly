"""T2.1.4 - analysis of the quasi-static radial contact sweep (no Isaac Sim; CPU only).

Inputs : sweep_<level>_<tag>.json, zero_<level>_<tag>.json, zero_offset_gate.json,
         contact_threshold.json, contact_events_<level>_<tag>.jsonl, store manifests
Outputs: results/t2_1_4/contact_curve.csv
         results/t2_1_4/per_clearance_curve.json
         results/t2_1_4/contact_curve.png
         results/t2_1_4/failures.json
         results/t2_1_4/summary.json
         results/t2_1_4/SHA256SUMS.txt

Every measurement is a settled hold: the harness steps the slider servo in <=5 um increments,
waits until joint-position peak-to-peak <= 0.5 um, contact-force peak-to-peak <= max(5 mN, 2%),
and body speed <= 10 mm/s over a 5-step window (or gives up after 80 steps and records
settled=false), then averages 10 further steps.  The x axis is the ACTUAL radial offset
reconstructed from the geometric axes, never the commanded one.
"""
import argparse, csv, glob, hashlib, json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = ["tight", "nominal", "loose"]
ORDER = ["zero_offset_gate", "tight", "nominal", "loose"]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_runs(raw_dir, tag, prefix):
    out = {}
    for level in LEVELS:
        p = os.path.join(raw_dir, "%s_%s_%s.json" % (prefix, level, tag))
        out[level] = (json.load(open(p)) if os.path.exists(p) else None, p)
    return out


def load_events(raw_dir, tag, level):
    p = os.path.join(raw_dir, "contact_events_%s_%s.jsonl" % (level, tag))
    rows = []
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows, p


def hold_rows(run, level):
    rows = []
    for ep in run["episodes"]:
        for h in ep["holds"]:
            rows.append({
                "level": level, "clearance_um": run["clearance_um"],
                "environment_id": ep["environment_id"],
                "episode_id": ep["episode_id"], "episode_index": ep["episode_index"],
                "environment_seed": ep["environment_seed"],
                "robot_reset_seed": ep["robot_reset_seed"], "episode_seed": ep["episode_seed"],
                "phase": h["phase"], "hold_index": h["hold_index"],
                "target_offset_um": h["target_offset_um"],
                "actual_offset_um": h["steady_actual_offset_um"],
                "joint_pos_um": h["steady_joint_pos_um"],
                "body_speed_um_s": h["steady_body_speed_um_s"],
                "peg_tilt_deg": h["peg_tilt_deg"],
                "peg_tip_s_mm": h["peg_tip_s_mm"],
                "settled": bool(h["settled"]), "settle_steps": h["settle_steps"],
                "steady_force_n": h["steady_force_n"],
                "steady_force_std_n": h["steady_force_std_n"],
                "peak_force_n": h["peak_force_n"],
                "peak_force_incl_approach_n": h["peak_force_including_approach_n"],
                "radial_force_n": h["steady_radial_force_n"],
                "axial_force_n": h["steady_axial_force_n"],
                "servo_force_n": h["steady_servo_force_n"],
                "n_contact_rows": h["n_contact_rows_last"],
                "n_patch_rows": h["n_patch_rows_last"],
                "hole_pose_drift_m": h["hole_pose_drift_m"],
                "wall": h["contact_class_counts"].get("wall", 0),
                "bottom": h["contact_class_counts"].get("bottom", 0),
                "edge": h["contact_class_counts"].get("edge", 0),
                "undefined": h["contact_class_counts"].get("undefined", 0),
                "detected": bool(h["contact_detected"]),
                "separation_mm": (h.get("separation_mm") or {}),
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--store-root", required=True)
    ap.add_argument("--threshold-file", required=True)
    ap.add_argument("--tag", default="run1")
    args = ap.parse_args()
    out = args.out_dir
    os.makedirs(out, exist_ok=True)

    th = json.load(open(args.threshold_file))
    if not th.get("frozen"):
        raise SystemExit("threshold not frozen")
    threshold_n = float(th["event_threshold_n"])
    classify_deg = float(th.get("classify_threshold_deg", 15.0))
    th_sha = sha_file(args.threshold_file)

    gate_path = os.path.join(out, "zero_offset_gate.json")
    gate = json.load(open(gate_path)) if os.path.exists(gate_path) else None

    sweep = load_runs(args.raw_dir, args.tag, "sweep")
    zero = load_runs(args.raw_dir, args.tag, "zero")

    failures, all_rows, curve_rows = [], [], []
    per_level = {}
    hypothesis = {0: "no contact (any clearance)",
                  40: "tight only",
                  80: "tight + nominal",
                  160: "all three (loose: ~10 um interference, may be marginal)",
                  200: "all three (strong positive control for loose)"}

    for level in LEVELS:
        run, path = sweep[level]
        if run is None:
            failures.append({"kind": "missing_sweep_file", "level": level, "file": path})
            per_level[level] = {"exists": False, "file": path}
            continue
        if run.get("geometry", {}).get("gate") != "PASS":
            failures.append({"kind": "geometry_gate_failed", "level": level,
                             "file": path, "geometry_gate": run["geometry"]["gate"]})
        rows = hold_rows(run, level)
        events, ev_path = load_events(args.raw_dir, args.tag, level)
        by_key = {(e["episode_id"], e["hold_index"]): [] for e in events}
        for e in events:
            by_key.setdefault((e["episode_id"], e["hold_index"]), []).append(e)
        for el in events:
            if el["contact_class"] not in ("wall", "bottom", "edge"):
                failures.append({"kind": "unclassified_contact_row", "level": level,
                                 "episode_id": el["episode_id"], "hold_index": el["hold_index"],
                                 "contact_class": el["contact_class"], "theta_deg": el["theta_deg"]})
        for r in rows:
            evs = by_key.get((r["episode_id"], r["hold_index"]), [])
            counts_ev = {"wall": 0, "bottom": 0, "edge": 0, "undefined": 0}
            for e in evs:
                counts_ev[e["contact_class"]] = counts_ev.get(e["contact_class"], 0) + 1
            seps = [e["separation_m"] for e in evs if e.get("separation_m") is not None]
            r["event_rows"] = len(evs)
            r["event_class_counts"] = counts_ev
            r["event_separation_mm_min"] = (min(seps) * 1e3) if seps else None
            r["event_separation_mm_mean"] = (float(np.mean(seps)) * 1e3) if seps else None
            r["penetration_mm"] = (-min(seps) * 1e3) if seps and min(seps) < 0 else 0.0
            r["interference_um"] = r["actual_offset_um"] - float(run["clearance_um"])
            r["target_interference_um"] = r["target_offset_um"] - float(run["clearance_um"])
            r["frozen_threshold_n"] = threshold_n
            all_rows.append(r)
            # ---- failure checks that do not depend on the expected pattern
            if not r["settled"]:
                failures.append({"kind": "unsettled_hold", "level": level,
                                 "episode_id": r["episode_id"], "robot_reset_seed": r["robot_reset_seed"],
                                 "hold_index": r["hold_index"], "target_offset_um": r["target_offset_um"],
                                 "settle_steps": r["settle_steps"],
                                 "steady_body_speed_um_s": r["body_speed_um_s"]})
            if 0.0 < r["steady_force_n"] < threshold_n and abs(r["actual_offset_um"]) > 1e-9:
                failures.append({"kind": "force_between_zero_and_threshold", "level": level,
                                 "episode_id": r["episode_id"], "hold_index": r["hold_index"],
                                 "target_offset_um": r["target_offset_um"],
                                 "steady_force_n": r["steady_force_n"], "threshold_n": threshold_n})
            # episode_settle holds run without an event sink by design (they are the 0 um
            # baseline, covered by the zero-offset gate), so only ramp holds are checked here.
            if r["phase"] == "ramp" and r["steady_force_n"] > threshold_n and r["event_rows"] == 0:
                failures.append({"kind": "force_above_threshold_without_contact_rows",
                                 "level": level, "episode_id": r["episode_id"],
                                 "hold_index": r["hold_index"], "steady_force_n": r["steady_force_n"]})
            if r["steady_force_n"] > threshold_n and counts_ev.get("wall", 0) == 0                     and (counts_ev.get("bottom", 0) + counts_ev.get("edge", 0)) > 0:
                failures.append({"kind": "contact_detected_but_not_wall", "level": level,
                                 "episode_id": r["episode_id"], "hold_index": r["hold_index"],
                                 "steady_force_n": r["steady_force_n"], "classes": counts_ev})
            if r["steady_force_n"] > threshold_n and r["peg_tilt_deg"] > 1.0:
                failures.append({"kind": "tilt_excursion_under_contact", "level": level,
                                 "episode_id": r["episode_id"], "hold_index": r["hold_index"],
                                 "peg_tilt_deg": r["peg_tilt_deg"]})
            if r["hole_pose_drift_m"] > 1e-6:
                failures.append({"kind": "hole_pose_drift", "level": level,
                                 "episode_id": r["episode_id"], "hole_pose_drift_m": r["hole_pose_drift_m"]})

        # ---- per clearance aggregation over seeds, keyed by labeled target offset
        targets = sorted({r["target_offset_um"] for r in rows})
        points = []
        for t in targets:
            sel = [r for r in rows if r["target_offset_um"] == t]
            fa = np.array([r["actual_offset_um"] for r in sel], float)
            ff = np.array([r["steady_force_n"] for r in sel], float)
            pk = np.array([r["peak_force_n"] for r in sel], float)
            rad = np.array([r["radial_force_n"] for r in sel], float)
            ax = np.array([r["axial_force_n"] for r in sel], float)
            cls = {k: int(sum(r["event_class_counts"].get(k, 0) for r in sel))
                   for k in ("wall", "bottom", "edge", "undefined")}
            det = [bool(r["detected"]) for r in sel]
            points.append({
                "target_offset_um": float(t), "n": len(sel),
                "actual_offset_um_mean": float(fa.mean()), "actual_offset_um_std": float(fa.std()),
                "actual_offset_um_min": float(fa.min()), "actual_offset_um_max": float(fa.max()),
                "steady_force_n_mean": float(ff.mean()), "steady_force_n_std": float(ff.std()),
                "steady_force_n_min": float(ff.min()), "steady_force_n_max": float(ff.max()),
                "peak_force_n_mean": float(pk.mean()),
                "radial_force_n_mean": float(rad.mean()), "axial_force_n_mean": float(ax.mean()),
                "detected_fraction": float(np.mean(det)),
                "settled_fraction": float(np.mean([bool(r["settled"]) for r in sel])),
                "interference_um_mean": float(fa.mean() - float(run["clearance_um"])),
                "contact_class_counts": cls,
                "per_seed": [{"robot_reset_seed": r["robot_reset_seed"],
                              "episode_id": r["episode_id"],
                              "actual_offset_um": r["actual_offset_um"],
                              "steady_force_n": r["steady_force_n"],
                              "peak_force_n": r["peak_force_n"],
                              "settled": r["settled"], "detected": r["detected"]}
                             for r in sorted(sel, key=lambda x: x["robot_reset_seed"])],
            })
        det_pts = [p for p in points if p["detected_fraction"] > 0.0 and p["target_offset_um"] > 0]
        onset = (min([p["target_offset_um"] for p in det_pts]) if det_pts else None)
        onset_actual = (min([p["actual_offset_um_min"] for p in det_pts]) if det_pts else None)
        # Contact stiffness from the steady wall force vs the *labeled* interference
        # (target - clearance).  Once the peg is blocked the actual offset saturates at the
        # clearance, so the labeled interference is the quantity that sets the servo error
        # force = K_servo * (target - q); the fit should come out near K_servo = 0.08 N/um.
        fit = None
        fsel = [r for r in rows if r["detected"] and r["target_interference_um"] > 0
                and r["steady_force_n"] > 0]
        if len(fsel) >= 3:
            x = np.array([r["target_interference_um"] for r in fsel], float)
            y = np.array([r["steady_force_n"] for r in fsel], float)
            A = np.vstack([x, np.ones_like(x)]).T
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            pred = A @ coef
            ss = float(np.sum((y - y.mean()) ** 2))
            fit = {"slope_n_per_um": float(coef[0]), "slope_n_per_m": float(coef[0]) * 1e6,
                   "intercept_n": float(coef[1]),
                   "r2": float(1.0 - np.sum((y - pred) ** 2) / ss) if ss > 0 else None,
                   "n_points": int(len(x)),
                   "x": "labeled interference = target_offset_um - clearance_um",
                   "servo_stiffness_n_per_m_reference": 80000.0}
        store_man = os.path.join(args.store_root, "env0_%s" % level, "manifest.json")
        store = json.load(open(store_man)) if os.path.exists(store_man) else None
        per_level[level] = {
            "exists": True, "file": path, "file_sha256": sha_file(path),
            "clearance_um": run["clearance_um"],
            "measured_clearance_um": run["geometry"]["measured_clearance_um"],
            "environment_id": run["store"]["environment_id"],
            "environment_seed": run["store"]["environment_seed"],
            "n_episodes": run["n_episodes"],
            "episode_ids": [e["episode_id"] for e in run["episodes"]],
            "robot_reset_seeds": sorted({e["robot_reset_seed"] for e in run["episodes"]}),
            "threshold_n": threshold_n, "classify_threshold_deg": classify_deg,
            "points": points,
            "first_contact_target_offset_um": onset,
            "first_contact_actual_offset_um": onset_actual,
            "max_steady_force_n": float(max([p["steady_force_n_mean"] for p in points] + [0.0])),
            "max_peak_force_n": float(max([p["peak_force_n_mean"] for p in points] + [0.0])),
            "contact_stiffness_fit": fit,
            "contact_class_totals": {k: int(sum(p["contact_class_counts"][k] for p in points))
                                     for k in ("wall", "bottom", "edge", "undefined")},
            "store": {"manifest": store_man,
                      "episodes": len(store.get("episodes", [])) if store else None,
                      "n_transitions": [e["n_transitions"] for e in store.get("episodes", [])] if store else None},
        }
        # store integrity: one namespace, all 15 episodes (3 zero + 12 sweep) present
        if store is not None:
            n_store = len(store.get("episodes", []))
            if n_store != 15:
                failures.append({"kind": "store_episode_count", "level": level,
                                 "environment_id": run["store"]["environment_id"],
                                 "episodes_in_store": n_store, "expected": 15})
            ids = {e["episode_id"] for e in store.get("episodes", [])}
            for e in run["episodes"]:
                if e["episode_id"] not in ids:
                    failures.append({"kind": "episode_missing_from_store", "level": level,
                                     "episode_id": e["episode_id"]})

    # ---------------- hypothesis vs observed (reported, never enforced)
    comparison = []
    for t, hyp in sorted(hypothesis.items()):
        obs = {}
        for level in LEVELS:
            pts = (per_level.get(level) or {}).get("points") or []
            m = [p for p in pts if abs(p["target_offset_um"] - t) < 1e-9]
            obs[level] = (m[0]["detected_fraction"] > 0.0) if m else None
        comparison.append({"target_offset_um": t, "hypothesis": hyp, "observed": obs,
                           "agrees": None})
    for row in comparison:
        t, obs = row["target_offset_um"], row["observed"]
        exp = {"0": {"tight": False, "nominal": False, "loose": False},
               "40": {"tight": True, "nominal": False, "loose": False},
               "80": {"tight": True, "nominal": True, "loose": False},
               "160": {"tight": True, "nominal": True, "loose": True},
               "200": {"tight": True, "nominal": True, "loose": True}}[str(int(t))]
        row["expected_boolean"] = exp
        diffs = [k for k in LEVELS if obs.get(k) is not None and obs[k] != exp[k]]
        row["disagreements"] = diffs
        row["agrees"] = (len(diffs) == 0)
        row["note"] = ("agreement is reported, not enforced: the geometric pattern is a hypothesis"
                       if not diffs else
                       "reality differs from the hypothesis for " + ", ".join(diffs))

    # ---------------- CSV
    csv_path = os.path.join(out, "contact_curve.csv")
    cols = ["level", "clearance_um", "environment_id", "episode_id", "episode_index",
            "environment_seed", "robot_reset_seed", "episode_seed", "phase", "hold_index",
            "target_offset_um", "actual_offset_um", "interference_um", "target_interference_um",
            "joint_pos_um",
            "body_speed_um_s", "peg_tilt_deg", "peg_tip_s_mm", "settled", "settle_steps",
            "steady_force_n", "steady_force_std_n", "peak_force_n", "peak_force_incl_approach_n",
            "radial_force_n", "axial_force_n", "servo_force_n", "n_contact_rows", "n_patch_rows",
            "wall", "bottom", "edge", "undefined", "event_rows",
            "event_separation_mm_min", "event_separation_mm_mean", "penetration_mm",
            "frozen_threshold_n", "detected", "hole_pose_drift_m"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(all_rows, key=lambda x: (ORDER.index(x["level"]), x["episode_index"],
                                                 x["hold_index"])):
            row = dict(r)
            for k in ("event_separation_mm_min", "event_separation_mm_mean"):
                if row.get(k) is None:
                    row[k] = ""
            w.writerow(row)

    # ---------------- per-clearance curve json
    curve = {"stage": "T2.1.4", "kind": "per_clearance_contact_curve", "tag": args.tag,
             "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "x_axis": "actual radial offset from the geometric axes (um)",
             "y_axis": "steady peg-side contact force against the hole body (N)",
             "threshold": {"event_threshold_n": threshold_n,
                           "classify_threshold_deg": classify_deg,
                           "file": args.threshold_file, "file_sha256": th_sha},
             "clearing_order": LEVELS, "levels": per_level}
    with open(os.path.join(out, "per_clearance_curve.json"), "w") as f:
        json.dump(curve, f, indent=1)

    # ---------------- plot
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    colors = {"tight": "#1f77b4", "nominal": "#2ca02c", "loose": "#ff7f0e"}
    for level in LEVELS:
        info = per_level.get(level) or {}
        pts = info.get("points") or []
        if not pts:
            continue
        x = np.array([p["actual_offset_um_mean"] for p in pts], float)
        y = np.array([p["steady_force_n_mean"] for p in pts], float)
        lo = np.array([p["steady_force_n_min"] for p in pts], float)
        hi = np.array([p["steady_force_n_max"] for p in pts], float)
        axes[0].fill_between(x, lo, hi, color=colors[level], alpha=0.18, lw=0)
        axes[0].plot(x, y, "-o", color=colors[level], ms=3.5, lw=1.6,
                     label="%s (clearance %d um)" % (level, info["clearance_um"]))
        for p in pts:
            for s in p["per_seed"]:
                axes[0].plot(s["actual_offset_um"], s["steady_force_n"], "o", color=colors[level],
                             ms=2.0, alpha=0.55, mew=0)
        axes[1].plot(x, np.array([p["radial_force_n_mean"] for p in pts], float), "-o",
                     color=colors[level], ms=2.5, lw=1.2, label="%s radial" % level)
        axes[1].plot(x, np.array([abs(p["axial_force_n_mean"]) for p in pts], float), "--s",
                     color=colors[level], ms=2.5, lw=1.0, alpha=0.75, label="%s |axial|" % level)
    axes[0].axhline(threshold_n, color="k", ls=":", lw=1.2,
                    label="frozen threshold %.3g N" % threshold_n)
    axes[0].set_xlabel("actual radial offset from geometric axes [um]")
    axes[0].set_ylabel("steady contact force [N]")
    axes[0].set_title("T2.1.4 quasi-static radial contact at 14 mm depth")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(alpha=0.25)
    axes[1].set_xlabel("actual radial offset from geometric axes [um]")
    axes[1].set_ylabel("force component [N]")
    axes[1].set_title("radial vs axial decomposition")
    axes[1].legend(fontsize=7, ncol=2, loc="upper left")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    png = os.path.join(out, "contact_curve.png")
    fig.savefig(png, dpi=150)
    plt.close(fig)

    # ---------------- failures
    if gate is not None:
        for level, rec in gate.get("levels", {}).items():
            if not rec.get("pass"):
                failures.append({"kind": "zero_offset_gate_failed", "level": level,
                                 "checks": rec.get("checks"), "worst_sample": rec.get("worst_sample")})
    fail_path = os.path.join(out, "failures.json")
    with open(fail_path, "w") as f:
        json.dump({"stage": "T2.1.4", "n_failures": len(failures),
                   "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "kinds": sorted({x["kind"] for x in failures}),
                   "failures": failures}, f, indent=1)

    # ---------------- summary
    tally = {}
    for r in all_rows:
        tally.setdefault(r["level"], {}).setdefault(r["target_offset_um"], {"n": 0, "det": 0})
        tally[r["level"]][r["target_offset_um"]]["n"] += 1
        tally[r["level"]][r["target_offset_um"]]["det"] += int(r["detected"])
    st_assets = {}
    for level in LEVELS:
        run = (sweep.get(level) or (None, None))[0]
        if run:
            st_assets[level] = run.get("assets", {})

    notes_path = os.path.join(out, "run_notes.json")
    incidents = (json.load(open(notes_path)).get("incidents") if os.path.exists(notes_path) else [])
    summary = {
        "stage": "T2.1.4", "kind": "summary", "tag": args.tag,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "question": ("At a fixed 14 mm insertion depth, does the peg touch the hole wall, and at "
                     "which ACTUAL radial offset does the contact force appear for each of the three "
                     "frozen clearances?"),
        "scope_statement": [
            "This measures radial wall contact at a fixed insertion depth.",
            "It does NOT prove sustained deep-bore engagement.",
            "It is not an assembly-success claim.",
        ],
        "threshold": {"event_threshold_n": threshold_n,
                      "classify_threshold_deg": classify_deg,
                      "file": args.threshold_file, "file_sha256": th_sha,
                      "frozen_utc": th.get("frozen_utc"),
                      "dominant_term": (th.get("basis") or {}).get("dominant_term"),
                      "terms_n": (th.get("basis") or {}).get("terms_n")},
        "zero_offset_gate": None if gate is None else {
            "path": gate_path, "overall_pass": gate["overall_pass"],
            "per_level_pass": {k: v.get("pass") for k, v in gate["levels"].items()},
            "max_force_n": {k: v.get("max_force_n") for k, v in gate["levels"].items()},
            "max_actual_offset_um": {k: v.get("max_actual_offset_um") for k, v in gate["levels"].items()},
        },
        "matrix": {"offsets_um": [0, 40, 80, 160, 200],
                   "step_um": 5,
                   "robot_reset_seeds": [1101, 1102, 1103],
                   "episodes_per_level": 12, "episodes_total": 36,
                   "note": "each sweep episode ramps 0 -> labeled offset in 5 um steps, settling at every step"},
        "settling_criterion": {
            "window_steps": 5, "joint_pos_p2p_um": 0.5,
            "force_p2p_n": "max(5 mN, 2% of mean)",
            "body_speed_um_s_max": 10000, "max_steps": 80, "measure_steps": 10,
        },
        "levels": per_level,
        "hypothesis_vs_observed": comparison,
        "detection_tally": tally,
        "assets": st_assets,
        "n_holds_total": len(all_rows),
        "incidents": incidents,
        "n_failures": len(failures),
        "failures_file": fail_path,
        "files": {},
    }

    # ---------------- SHA256SUMS (deliverables in the results dir)
    sha_lines = []
    deliverable_globs = ["zero_*_*.json", "sweep_*_*.json", "zero_offset_gate.json",
                         "zero_offset_noise.json", "contact_threshold.json",
                         "contact_events_*.jsonl", "contact_curve.csv", "contact_curve.png",
                         "per_clearance_curve.json", "process_geometry_check.json",
                         "failures.json", "summary.json"]
    names = []
    for g in deliverable_globs:
        names.extend(sorted(glob.glob(os.path.join(out, g))))
    names = sorted(set(names))
    summary["files"] = {}
    for p in names:
        rel = os.path.basename(p)
        if rel in ("summary.json", "SHA256SUMS.txt"):
            continue  # hashed after they are written, below
        summary["files"][rel] = sha_file(p)
        sha_lines.append("%s  %s" % (summary["files"][rel], rel))
    # the per-episode store records are hashed individually so `sha256sum -c` covers them too
    store_dir = os.path.join(out, "store")
    if os.path.isdir(store_dir):
        for dirpath, _dirnames, filenames in os.walk(store_dir):
            for name in sorted(filenames):
                p = os.path.join(dirpath, name)
                rel = os.path.relpath(p, out)
                summary["files"][rel] = sha_file(p)
                sha_lines.append("%s  %s" % (summary["files"][rel], rel))
    # summary.json is written first and then hashed, so SHA256SUMS.txt covers every deliverable
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    summary_sha = sha_file(os.path.join(out, "summary.json"))
    sha_lines.append("%s  summary.json" % summary_sha)
    with open(os.path.join(out, "SHA256SUMS.txt"), "w") as f:
        f.write("\n".join(sha_lines) + "\n")

    print(json.dumps({
        "n_holds": len(all_rows), "n_failures": len(failures),
        "failure_kinds": sorted({x["kind"] for x in failures}),
        "zero_gate": None if gate is None else gate["overall_pass"],
        "first_contact_target_um": {k: (per_level.get(k) or {}).get("first_contact_target_offset_um")
                                    for k in LEVELS},
        "max_force_n": {k: (per_level.get(k) or {}).get("max_steady_force_n") for k in LEVELS},
        "files": [os.path.basename(p) for p in
                  (csv_path, png, os.path.join(out, "per_clearance_curve.json"), fail_path,
                   os.path.join(out, "summary.json"), os.path.join(out, "SHA256SUMS.txt"))],
    }, indent=1))


if __name__ == "__main__":
    main()
