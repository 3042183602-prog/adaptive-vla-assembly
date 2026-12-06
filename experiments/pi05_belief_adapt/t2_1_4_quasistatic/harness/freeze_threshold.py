"""T2.1.4 - freeze the contact threshold from the zero-offset noise, BEFORE any nonzero result.

Inputs : raw zero-offset episode files (zero_<level>_<tag>.json) produced by t214_run.py --phase zero
Outputs: results/t2_1_4/zero_offset_noise.json
         results/t2_1_4/contact_threshold.json
         experiments/pi05_belief_adapt/t2_1_4_quasistatic/config/contact_threshold.json
         config/t214_config.json  (contact.event_threshold_n becomes a frozen value)

Derivation (all terms are inputs, never data from a nonzero-offset run):

    event_threshold_n = max(
        floor_n,                              # stated numerical floor            (1e-6 N)
        10 * max_zero_force_n,                # zero-offset noise envelope (x10)
        100 * max_episode_std_n,              # zero-offset noise dispersion (x100)
        10 * sensor_force_threshold_n,        # ContactSensorCfg force threshold (x10)
        servo_resolution_n)                   # K_servo * settle_q_p2p  (the force that
                                              # corresponds to the joint-position
                                              # resolution we demand at a settled hold)

The servo term matters in this build: the peg-side contact sensor reports *bit-exact*
0.0 N whenever no contact penetrates, so the pure noise terms collapse to the floor.  The
smallest force that the servo/joint state itself can resolve at a settled hold is
K * q_p2p = 80 kN/m * 0.5 um = 40 mN; anything below that is indistinguishable from the
servo's own position quantisation.  The threshold is therefore 40 mN, which is still
>= 20x below the smallest expected physical signal in this matrix (10 um interference on the
loose level -> 0.8 N).  It is written once, marked frozen, and never changed afterwards; the
sweep runner reads it, records its SHA256, and cross-checks it against the frozen config value.
No nonzero-offset result is consulted here.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config-out", required=True,
                    help="frozen threshold file read by the sweep runner")
    ap.add_argument("--config-json", default=None,
                    help="t214_config.json to stamp with the frozen value")
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--sensor-floor-n", type=float, default=1e-9)
    ap.add_argument("--floor-n", type=float, default=1e-6)
    ap.add_argument("--classify-deg", type=float, default=15.0)
    ap.add_argument("--servo-stiffness-n-per-m", type=float, default=80000.0)
    ap.add_argument("--servo-damping-ns-per-m", type=float, default=100.0)
    ap.add_argument("--settle-q-p2p-um", type=float, default=0.5)
    args = ap.parse_args()

    episodes, levels, samples = [], {}, []
    for level in LEVELS:
        path = os.path.join(args.raw_dir, "zero_%s_%s.json" % (level, args.tag))
        if not os.path.exists(path):
            raise SystemExit("missing zero-offset file: " + path)
        d = json.load(open(path))
        if d.get("threshold") is not None:
            raise SystemExit("zero-offset file already carries a threshold, refusing to "
                             "derive from contaminated data: " + path)
        levels[level] = {"file": path, "file_sha256": sha_file(path),
                         "clearance_um": d["clearance_um"],
                         "measured_clearance_um": d["geometry"]["measured_clearance_um"],
                         "geometry_gate": d["geometry"]["gate"],
                         "n_episodes": len(d["episodes"]), "episodes": []}
        for e in d["episodes"]:
            nz = e["noise"]
            if nz is None:
                raise SystemExit("zero episode without noise window: " + e["episode_id"])
            f = [o["force_norm_n"] for o in nz["series"]]
            samples.extend(f)
            rec = {"level": level, "environment_id": e["environment_id"],
                   "episode_id": e["episode_id"], "episode_index": e["episode_index"],
                   "environment_seed": e["environment_seed"],
                   "robot_reset_seed": e["robot_reset_seed"],
                   "episode_seed": e["episode_seed"],
                   "n_steps": len(f),
                   "max_force_n": float(max(f + [0.0])),
                   "mean_force_n": float(np.mean(f)),
                   "std_force_n": float(np.std(f)),
                   "p99_force_n": float(np.percentile(f, 99)) if f else 0.0,
                   "max_n_contact_rows": int(max(o["n_contact_rows"] for o in nz["series"])),
                   "max_n_patch_rows": int(max(o["n_patch_rows"] for o in nz["series"])),
                   "max_joint_pos_p2p_um": float(nz["max_joint_pos_p2p_um"]),
                   "max_body_speed_um_s": float(nz["max_body_speed_um_s"]),
                   "max_actual_offset_um": float(max(o["actual_offset_um"] for o in nz["series"])),
                   "max_peg_tilt_deg": float(max(o["peg_tilt_deg"] for o in nz["series"])),
                   "max_peg_tip_s_dev_mm": float(max(abs(o["peg_tip_s_mm"] - 11.0)
                                                     for o in nz["series"])),
                   "settled": bool(e["all_settled"])}
            levels[level]["episodes"].append(rec)
            episodes.append(rec)

    samples = np.asarray(samples, float)
    zero_max = float(samples.max()) if len(samples) else 0.0
    zero_std = float(samples.std()) if len(samples) else 0.0
    max_episode_std = max([e["std_force_n"] for e in episodes] + [0.0])
    max_episode_max = max([e["max_force_n"] for e in episodes] + [0.0])

    q_res_m = float(args.settle_q_p2p_um) * 1e-6
    servo_resolution_n = float(args.servo_stiffness_n_per_m) * q_res_m
    terms = {"floor_n": float(args.floor_n),
             "ten_times_max_zero_force_n": 10.0 * zero_max,
             "hundred_times_max_episode_std_n": 100.0 * max_episode_std,
             "ten_times_sensor_resolution_n": 10.0 * float(args.sensor_floor_n),
             "servo_resolution_n": servo_resolution_n}
    threshold = max(terms.values())
    frozen_unix = time.time()
    basis = {
        "formula": ("event_threshold_n = max(floor, 10*max_zero_force, 100*max_episode_std, "
                    "10*sensor_force_threshold, K_servo*settle_q_p2p)"),
        "terms_n": terms,
        "dominant_term": max(terms, key=terms.get),
        "n_zero_samples": int(len(samples)),
        "zero_force_max_n": zero_max,
        "zero_force_std_n": zero_std,
        "max_episode_std_n": max_episode_std,
        "max_episode_max_n": max_episode_max,
        "sensor_force_threshold_n": float(args.sensor_floor_n),
        "servo": {"stiffness_n_per_m": float(args.servo_stiffness_n_per_m),
                  "damping_ns_per_m": float(args.servo_damping_ns_per_m),
                  "settle_q_p2p_um": float(args.settle_q_p2p_um),
                  "settle_q_p2p_m": q_res_m,
                  "rationale": ("the force equivalent of the joint-position tolerance that the "
                                "settling criterion requires; a smaller force cannot be told apart "
                                "from the servo's own position quantisation")},
        "source": "zero-offset episodes only; no nonzero-offset result was consulted",
        "frozen_unix": frozen_unix,
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(frozen_unix)),
        "margin_note": ("expected smallest physical contact in this matrix: 10 um interference on "
                        "the loose level -> K*10um = 0.8 N, i.e. >= 20x the frozen threshold"),
    }
    noise = {
        "stage": "T2.1.4", "kind": "zero_offset_noise",
        "description": ("Steady-state peg/hole force at the fixed 14 mm insertion depth with the slider "
                        "servo held at zero radial offset. This is the only data used to freeze the "
                        "contact threshold."),
        "levels": levels,
        "episodes": episodes,
        "global": {"n_samples": int(len(samples)), "max_force_n": zero_max,
                   "mean_force_n": float(samples.mean()) if len(samples) else 0.0,
                   "std_force_n": zero_std,
                   "p99_force_n": float(np.percentile(samples, 99)) if len(samples) else 0.0,
                   "sensor_force_threshold_n": float(args.sensor_floor_n)},
        "threshold_derivation": basis,
        "threshold_n": threshold,
        "threshold_sha256_inputs": {k: v["file_sha256"] for k, v in levels.items()},
    }
    threshold_doc = {
        "stage": "T2.1.4", "kind": "frozen_contact_threshold",
        "frozen": True,
        "event_threshold_n": threshold,
        "classify_threshold_deg": float(args.classify_deg),
        "basis": basis,
        "inputs_zero_offset_files": {k: {"file": os.path.basename(v["file"]),
                                         "sha256": v["file_sha256"]} for k, v in levels.items()},
        "frozen_unix": frozen_unix,
        "frozen_utc": basis["frozen_utc"],
        "statement": ("This threshold was derived from zero-offset noise and sensor resolution before "
                      "any nonzero-offset sweep was run. It is not changed afterwards."),
    }
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.config_out), exist_ok=True)
    with open(os.path.join(args.out_dir, "zero_offset_noise.json"), "w") as f:
        json.dump(noise, f, indent=1)
    with open(os.path.join(args.out_dir, "contact_threshold.json"), "w") as f:
        json.dump(threshold_doc, f, indent=1)
    with open(args.config_out, "w") as f:
        json.dump(threshold_doc, f, indent=1)

    cfg_sha = None
    if args.config_json:
        cfg = json.load(open(args.config_json))
        cur = cfg.get("contact", {}).get("event_threshold_n")
        if cur is not None and not cfg["contact"].get("threshold_frozen"):
            raise SystemExit("config already carries an unfrozen threshold; refusing")
        if cur is not None and abs(float(cur) - threshold) > 0:
            raise SystemExit("config threshold %r != derived %r; refusing to silently change a "
                             "frozen threshold" % (cur, threshold))
        cfg.setdefault("contact", {})
        cfg["contact"]["event_threshold_n"] = threshold
        cfg["contact"]["threshold_frozen"] = True
        cfg["contact"]["threshold_frozen_utc"] = basis["frozen_utc"]
        cfg["contact"]["threshold_derivation_sha256"] = sha_file(args.config_out)
        cfg["contact"]["threshold_derivation_terms_n"] = terms
        with open(args.config_json, "w") as f:
            json.dump(cfg, f, indent=1)
            f.write("\n")
        cfg_sha = sha_file(args.config_json)

    print(json.dumps({"event_threshold_n": threshold, "terms_n": terms,
                      "dominant_term": basis["dominant_term"],
                      "zero_max_n": zero_max, "max_episode_std_n": max_episode_std,
                      "frozen_utc": basis["frozen_utc"],
                      "threshold_file": args.config_out,
                      "threshold_file_sha256": sha_file(args.config_out),
                      "config_json": args.config_json,
                      "config_json_sha256": cfg_sha}, indent=1))


if __name__ == "__main__":
    main()
