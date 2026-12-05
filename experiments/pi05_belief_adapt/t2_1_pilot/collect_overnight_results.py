"""Collect the overnight Stage 1/2/3 evidence into the requested deliverables."""
import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone

OUT = "/home/student4/results/t2_1_overnight"
LEVELS = ["tight", "nominal", "loose"]
OFFSETS = [0.0, 40.0, 80.0, 160.0]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    assets = load(os.path.join(OUT, "asset_identity.json"))
    stage2 = {l: load(os.path.join(OUT, "stage_validation_%s.json" % l)) for l in LEVELS}
    matrix = {}
    rows = []
    for l in LEVELS:
        p = os.path.join(OUT, "physx_matrix_%s.json" % l)
        d = load(p)
        matrix[l] = d
        rows += d["runs"]

    # Explicit, stated contact thresholds.  The raw force is always kept; these flags are not
    # used to tune anything, only to make the noise floor visible.
    for r in rows:
        fmax = r.get("max_contact_force_n") or 0.0
        r["contact_flag_1mn"] = bool(fmax > 1e-3)
        r["contact_flag_100mn"] = bool(fmax > 0.1)
        r["episode_outcome_100mn"] = ("contact" if fmax > 0.1 else "no_meaningful_contact")

    summary = {}
    for l in LEVELS:
        summary[l] = {}
        for off in OFFSETS:
            rr = [r for r in rows if r["clearance_level"] == l
                  and abs(r["requested_radial_offset_um"] - off) < 1e-9]
            fs = [r.get("max_contact_force_n") or 0.0 for r in rr]
            summary[l]["%g" % off] = {
                "n": len(rr),
                "max_force_n": fs,
                "mean_force_n": sum(fs) / len(fs) if fs else None,
                "contact_rate_1mn": sum(r["contact_flag_1mn"] for r in rr) / len(rr) if rr else None,
                "contact_rate_100mn": sum(r["contact_flag_100mn"] for r in rr) / len(rr) if rr else None,
                "measured_offset_um": [r.get("measured_radial_offset_um") for r in rr],
            }

    with open(os.path.join(OUT, "physx_matrix.json"), "w") as f:
        json.dump({"stage": 3, "method": "direct_pose_placement",
                   "method_note": "arm-driven setup was attempted first and is documented as failed; "
                                  "this matrix uses deterministic root-pose placement, no A1/policy",
                   "n_runs": len(rows), "levels": LEVELS, "offsets_um": OFFSETS,
                   "seeds": [1101, 1102, 1103], "summary": summary, "runs": rows}, f, indent=1)
    fields = ["run_id", "environment_id", "clearance_level", "nominal_clearance_um",
              "measured_clearance_um", "requested_radial_offset_um",
              "measured_radial_offset_um", "zero_residual_um", "episode_seed",
              "first_contact_step", "contact_force_n", "max_contact_force_n",
              "contact_normal", "max_penetration_m", "episode_outcome",
              "execution_time_s", "collision_mesh_hash", "setup_ok",
              "final_peg_below_rim_m", "contact_flag_1mn", "contact_flag_100mn"]
    with open(os.path.join(OUT, "physx_matrix.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    sv = {"stage": 2, "levels": {l: stage2[l] for l in LEVELS},
          "gates": {l: stage2[l]["gate"] for l in LEVELS},
          "all_levels_pass": all(stage2[l]["gate"] == "PASS" for l in LEVELS)}
    with open(os.path.join(OUT, "stage_validation.json"), "w") as f:
        json.dump(sv, f, indent=1)

    # Observed-vs-hypothesis summary, stated without tuning.
    observed = {}
    for l in LEVELS:
        observed[l] = {}
        for off in OFFSETS:
            s = summary[l]["%g" % off]
            observed[l]["%g" % off] = {
                "forces_n": s["max_force_n"],
                "contact_100mn": s["contact_rate_100mn"],
            }
    hyp = {"0": "no contact", "40": "tight only", "80": "tight + nominal", "160": "all three"}
    matches = {
        "0": all(observed[l]["0"]["contact_100mn"] == 0 for l in LEVELS),
        "40": (observed["tight"]["40"]["contact_100mn"] == 1
               and observed["nominal"]["40"]["contact_100mn"] == 0
               and observed["loose"]["40"]["contact_100mn"] == 0),
        "80": (observed["tight"]["80"]["contact_100mn"] == 1
               and observed["nominal"]["80"]["contact_100mn"] == 1
               and observed["loose"]["80"]["contact_100mn"] == 0),
        "160": all(observed[l]["160"]["contact_100mn"] == 1 for l in LEVELS),
    }

    recovery = {
        "task": "T2.1 overnight recovery / Factory-topology assets / PhysX discrimination",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "stages": {
            "1_rebuild": {"gate": assets.get("gate"),
                          "checks": assets.get("checks"),
                          "outputs": {l: assets["verification"][l]["path"] for l in LEVELS}},
            "2_stage_identity": {"gate": sv["gates"], "all_levels_pass": sv["all_levels_pass"]},
            "3_physx_matrix": {"executed": True, "n_runs": len(rows),
                               "all_setup_ok": all(r.get("setup_ok") for r in rows),
                               "method": "direct_pose_placement (exploratory fallback)",
                               "hypothesis": hyp, "observed_contact_100mn": observed,
                               "hypothesis_matches": matches,
                               "hypothesis_supported": all(matches.values())},
        },
        "last_passing_gate": "Stage 2 (stage identity, real Isaac Sim, all three levels)",
        "last_passing_gate_detail": {
            "tight": stage2["tight"]["gate"], "nominal": stage2["nominal"]["gate"],
            "loose": stage2["loose"]["gate"],
            "asserts": ["spawn path equals target", "collider 1536 points",
                        "active collider radius within 2 um", "hole pose stable over 10 steps",
                        "peg-hole contact reachable"],
        },
        "key_findings": [
            "Stage 1 passed all CPU topology checks; visual 1897 / collider 1536, one RigidBodyAPI, "
            "ArticulationRootAPI on FixedJoint, frozen and original assets byte-unchanged.",
            "Stage 2 passed in the real simulator for all three levels: spawn path is the injected "
            "factory asset, active collider has 1536 points and the measured bore radii are "
            "4.013000 / 4.050000 / 4.143000 mm (errors < 0.001 um).",
            "A plain triangle collider is rejected by PhysX for this articulation and silently "
            "falls back to convexHull, which closes the bore. SDF is required.",
            "Default SDF resolution (256 over a 56 mm block) cannot resolve 20-57 um clearances; "
            "the rebuilt collider therefore authors PhysxSDFMeshCollisionAPI with sdfResolution=8192.",
            "The arm-driven Stage 3 setup did not produce a valid matrix: IK near the SDF surface "
            "stalled the solver, and after a z increment the free peg tilted/offset by ~232 um with "
            "no recoverable action correction. Those runs were not recorded as matching.",
            "The exploratory direct-pose matrix completed 36/36 runs with exact commanded offsets "
            "(0/40/80/160 um), but contact at 0 um occurs for tight and nominal (5.2 N and 17.6 N "
            "mean peak force); the expected no-contact-at-zero pattern is not supported.",
            "Loose is the only level with a clear force separation: 0/40 um give 0.015-0.049 N, "
            "80/160 um give 9.5-16.2 N. Tight and nominal contact at every offset.",
        ],
        "shortest_fix_path": [
            "Use a kinematics-safe exact collider instead of a coarse SDF: make the fixed-asset link "
            "kinematic and use a triangle-mesh collider (approximation none), or author a much higher "
            "per-level SDF resolution and verify the SDF bore with a swept-sphere probe.",
            "For arm-driven Stage 3, hold the peg orientation with the wrist (not just position) and "
            "correct lateral offset before every physics step; do not use IK while the peg is within "
            "the SDF contact margin.",
            "Re-run the 36-run matrix only after a zero-offset tight run shows no contact at the "
            "stated threshold; otherwise the matrix cannot discriminate clearance.",
        ],
        "constraints_observed": {
            "gpu": "CUDA_VISIBLE_DEVICES=0 only",
            "no_push": True, "no_training": True, "no_540_episode_collection": True,
            "a1_checkpoint_untouched": True, "original_usd_untouched": True,
            "frozen_assets_untouched": True,
        },
    }
    with open(os.path.join(OUT, "recovery_summary.json"), "w") as f:
        json.dump(recovery, f, indent=1)

    try:
        git = subprocess.check_output(["git", "-C", "/srv/drone/Desktop/零次方/adaptive_vla_assembly",
                                       "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git = None
    repro = {
        "generated_utc": recovery["generated_utc"],
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "gpu": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition (CUDA_VISIBLE_DEVICES=0)",
        "git_head_at_collection": git,
        "isaac_python": "/home/student4/IsaacLab/env_isaaclab/bin/python",
        "torch": "2.11.0+cu128",
        "asset_inputs": {
            "original_usd": assets["original_usd"],
            "original_sha256": assets["original_sha256"],
            "frozen": assets["frozen"],
        },
        "asset_outputs": {l: assets["outputs"][l] for l in LEVELS},
        "asset_output_sha256": {l: assets["verification"][l]["sha256"] for l in LEVELS},
        "stage2_commands": {
            l: "CUDA_VISIBLE_DEVICES=0 python validate_factory_stage.py %s" % l for l in LEVELS
        },
        "stage3_commands": {
            l: "CUDA_VISIBLE_DEVICES=0 python physx_discrimination_matrix.py --level %s" % l
            for l in LEVELS
        },
        "stage3_seeds": [1101, 1102, 1103],
        "stage3_note": "direct pose placement fallback; arm-driven attempt documented as failed",
        "environment_note": "A runaway cloudflared_guard cron loop (same student4 account, 850 stuck "
                            "cron/sh/pgrep processes) was cleaned up during the night; it was not an "
                            "experiment process and no other user's process was touched.",
        "result_files": sorted([f for f in os.listdir(OUT) if not f.startswith(".")]),
    }
    with open(os.path.join(OUT, "reproducibility.json"), "w") as f:
        json.dump(repro, f, indent=1)

    # checksums of all deliverable files except the checksum file itself
    names = ["asset_identity.json", "stage_validation.json", "stage_validation_tight.json",
             "stage_validation_nominal.json", "stage_validation_loose.json",
             "physx_matrix.json", "physx_matrix.csv", "recovery_summary.json",
             "reproducibility.json"]
    lines = []
    for n in names:
        p = os.path.join(OUT, n)
        if os.path.exists(p):
            lines.append("%s  %s" % (sha(p), n))
    with open(os.path.join(OUT, "SHA256SUMS.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(json.dumps({"n_runs": len(rows), "all_setup_ok": all(r.get("setup_ok") for r in rows),
                      "hypothesis_matches": matches,
                      "summary": summary,
                      "last_passing_gate": recovery["last_passing_gate"]}, indent=1))


if __name__ == "__main__":
    main()
