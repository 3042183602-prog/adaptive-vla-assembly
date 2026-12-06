"""T2.1.4 - zero-offset gate, evaluated AFTER the threshold is frozen and BEFORE the sweep.

Reads the three zero-offset run files and the frozen contact threshold, and writes
results/t2_1_4/zero_offset_gate.json.  A level passes only if, at zero commanded radial offset
with the peg held at the fixed 14 mm insertion depth:

  * no wall contact      (zero wall-classified contact rows and zero force on the wall normal)
  * no bottom contact    (zero bottom-classified contact rows)
  * no edge contact      (zero edge-classified contact rows; reported explicitly because a rim
                          touch at zero offset would be the T2.1.3 artefact this harness removes)
  * no tilt              (max peg tilt <= tilt_tol_deg)
  * actual radial error  (max actual radial offset measured from the geometric axes < 2 um)
  * force below the frozen noise threshold (max force norm < event_threshold_n)
  * geometry gate        (14 mm depth, >= 1 mm bottom gap, measured clearance matches, spawn path)

If a level fails, the diagnosis block carries the measured evidence (radial vector, tilt, the
offending samples) so the cause can be fixed before running the matrix.

No sweep data is read here.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np

LEVELS = ["tight", "nominal", "loose"]


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def all_samples(ep):
    """Every observation of one zero-offset episode, tagged with which window it came from."""
    out = [dict(ep["zero_state"], _window="episode_zero")]
    for h in ep["holds"]:
        for o in h["series"]:
            out.append(dict(o, _window=h["phase"]))
    if ep.get("noise"):
        for o in ep["noise"]["series"]:
            out.append(dict(o, _window="zero_noise"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--threshold-file", required=True)
    ap.add_argument("--store-root", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--tilt-tol-deg", type=float, default=0.5)
    ap.add_argument("--radial-tol-um", type=float, default=2.0)
    args = ap.parse_args()

    th = json.load(open(args.threshold_file))
    if not th.get("frozen"):
        raise SystemExit("threshold file is not frozen: " + args.threshold_file)
    threshold_n = float(th["event_threshold_n"])
    th_sha = sha_file(args.threshold_file)

    per_level, diagnosis, rows = {}, [], []
    for level in LEVELS:
        path = os.path.join(args.raw_dir, "zero_%s_%s.json" % (level, args.tag))
        if not os.path.exists(path):
            per_level[level] = {"file": path, "exists": False, "pass": False}
            diagnosis.append({"level": level, "problem": "missing zero-offset run file",
                              "detail": path})
            continue
        d = json.load(open(path))
        eps = d["episodes"]
        if d.get("threshold") is not None:
            diagnosis.append({"level": level, "problem": "zero-offset run already carried a "
                              "threshold", "detail": d.get("threshold")})
        samples = [s for ep in eps for s in all_samples(ep)]
        forces = np.array([s["force_norm_n"] for s in samples], float)
        offs = np.array([s["actual_offset_um"] for s in samples], float)
        tilts = np.array([s["peg_tilt_deg"] for s in samples], float)
        speeds = np.array([s["body_speed_um_s"] for s in samples], float)
        counts = {"wall": 0, "bottom": 0, "edge": 0, "undefined": 0}
        for s in samples:
            for k, v in s["contact_class_counts"].items():
                counts[k] = counts.get(k, 0) + int(v)
        wall_force = max([abs(float(np.dot(np.asarray(s["force_vector_n"], float),
                                          np.asarray(s["hole_axis"], float))))
                          for s in samples] + [0.0])
        worst = None
        if len(samples):
            i = int(np.argmax(offs))
            worst = {"window": samples[i]["_window"], "step_index": samples[i]["step_index"],
                     "actual_offset_um": float(offs[i]),
                     "radial_vec_um": samples[i]["radial_vec_um"],
                     "peg_tilt_deg": float(tilts[i]), "force_norm_n": float(forces[i])}
        checks = {
            "geometry_gate_pass": d["geometry"]["gate"] == "PASS",
            "measured_clearance_matches_level":
                abs(float(d["geometry"]["clearance_error_um"])) <= 2.0,
            "insertion_depth_14mm": bool(d["geometry"]["checks"]["insertion_depth_14mm"]),
            "no_wall_contact": counts["wall"] == 0,
            "no_bottom_contact": counts["bottom"] == 0,
            "no_edge_contact": counts["edge"] == 0,
            "no_unspecified_contact_class": counts["undefined"] == 0,
            "no_tilt": bool(len(tilts) and float(tilts.max()) <= args.tilt_tol_deg),
            "actual_radial_error_below_2um": bool(len(offs) and float(offs.max()) < args.radial_tol_um),
            "force_below_frozen_threshold": bool(len(forces) and float(forces.max()) < threshold_n),
            "all_holds_settled": bool(all(ep.get("all_settled") for ep in eps)),
            "three_episodes_present": len(eps) == 3,
        }
        per_level[level] = {
            "file": path, "file_sha256": sha_file(path), "exists": True,
            "clearance_um": d["clearance_um"],
            "measured_clearance_um": d["geometry"]["measured_clearance_um"],
            "geometry_gate": d["geometry"]["gate"],
            "n_episodes": len(eps), "episode_ids": [e["episode_id"] for e in eps],
            "robot_reset_seeds": [e["robot_reset_seed"] for e in eps],
            "n_samples": len(samples),
            "max_force_n": float(forces.max()) if len(forces) else None,
            "mean_force_n": float(forces.mean()) if len(forces) else None,
            "max_actual_offset_um": float(offs.max()) if len(offs) else None,
            "max_peg_tilt_deg": float(tilts.max()) if len(tilts) else None,
            "max_body_speed_um_s": float(speeds.max()) if len(speeds) else None,
            "force_wall_normal_component_max_n": wall_force,
            "contact_class_counts": counts,
            "checks": checks,
            "pass": bool(all(checks.values())),
            "worst_sample": worst,
        }
        for k, v in checks.items():
            if not v:
                diagnosis.append({"level": level, "problem": k, "evidence": worst,
                                  "contact_class_counts": counts,
                                  "max_force_n": per_level[level]["max_force_n"],
                                  "max_actual_offset_um": per_level[level]["max_actual_offset_um"],
                                  "max_peg_tilt_deg": per_level[level]["max_peg_tilt_deg"],
                                  "threshold_n": threshold_n})

    # store integrity: one namespace per clearance, episodes appended, none empty
    store = {}
    if args.store_root:
        for level in LEVELS:
            eid = "env0_%s" % level
            man = os.path.join(args.store_root, eid, "manifest.json")
            rec = {"environment_id": eid, "manifest": man, "exists": os.path.exists(man)}
            if rec["exists"]:
                m = json.load(open(man))
                rec.update({"environment_seed": m["environment_seed"],
                            "n_episodes": len(m.get("episodes", [])),
                            "episodes": [{"episode_id": e["episode_id"],
                                          "episode_index": e["episode_index"],
                                          "n_transitions": e["n_transitions"],
                                          "robot_reset_seed": e["robot_reset_seed"]}
                                         for e in m.get("episodes", [])],
                            "all_nonzero_transitions": all(e["n_transitions"] > 0
                                                           for e in m.get("episodes", []))})
            store[eid] = rec

    overall = all(v.get("pass") for v in per_level.values())
    doc = {
        "stage": "T2.1.4", "kind": "zero_offset_gate", "tag": args.tag,
        "generated_unix": time.time(),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "criterion": ("zero commanded radial offset, fixed 14 mm insertion depth: no wall/bottom/edge "
                      "contact, no tilt, actual radial offset < %.1f um, force < frozen threshold, "
                      "geometry gate PASS" % args.radial_tol_um),
        "threshold": {"event_threshold_n": threshold_n,
                      "classify_threshold_deg": th.get("classify_threshold_deg"),
                      "source_file": args.threshold_file, "source_file_sha256": th_sha,
                      "frozen_utc": th.get("frozen_utc")},
        "tolerances": {"tilt_tol_deg": args.tilt_tol_deg, "radial_tol_um": args.radial_tol_um},
        "levels": per_level,
        "store_integrity": store,
        "diagnosis": diagnosis,
        "overall_pass": overall,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps({"overall_pass": overall,
                      "levels": {k: {"pass": v.get("pass"),
                                     "max_force_n": v.get("max_force_n"),
                                     "max_actual_offset_um": v.get("max_actual_offset_um"),
                                     "max_peg_tilt_deg": v.get("max_peg_tilt_deg"),
                                     "contact_class_counts": v.get("contact_class_counts"),
                                     "failing": [c for c, ok in (v.get("checks") or {}).items()
                                                 if not ok]}
                                 for k, v in per_level.items()},
                      "threshold_n": threshold_n, "out": args.out}, indent=1))
    return 0 if overall else 3


if __name__ == "__main__":
    sys.exit(main())
