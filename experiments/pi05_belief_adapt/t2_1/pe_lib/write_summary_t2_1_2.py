#!/usr/bin/env python3
"""T2.1.2 Workstream A - summary.json + SHA256SUMS.txt."""
import hashlib, json
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
R = REPO / "results/t2_1_2"

def main():
    summ = json.loads((R / "tests/summary.json").read_text())
    rep = {
        "milestone": "PI05-BELIEF-ADAPT-T2.1.2",
        "workstream": "A / gap randomisation hook",
        "scope": "code integration + CPU tests + dry run; NO formal collection, NO pilot",
        "hook": {
            "config_file": "configs/t2_1/gap_hook.yaml",
            "enabled_by_default": False,
            "what_it_mutates": "hole inner-wall COLLISION geometry on the instantiated stage only",
            "what_it_never_touches": ["source USD file on disk", "visual mesh (scale 1.0)", "the peg",
                                      "the robot", "any other physical parameter"],
            "guards": ["touch_peg must stay false", "collision_only must stay true",
                       "source USD SHA256 recorded before/after and compared"],
        },
        "tests": summ,
        "clearance_path": {
            "nominal": "always available",
            "measured": "BLOCKED without a spawnable collision mesh (NVML driver mismatch + assets not on "
                        "local disk); measured_clearance stays null and verification.verified stays false",
            "measurement_math": "pe_lib.gap_hook.measure_inner_radius_from_points (pure function, 2nd "
                                "percentile of the radial profile inside the middle z band)",
        },
        "status": {"n_tests": summ["n"], "n_pass": summ["n_pass"],
                   "real_measurement": "BLOCKED", "synthetic_measurement_path": "PASS"},
    }
    (R / "summary.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    lines = []
    for p in [REPO / "docs/T2.1.2_GAP_HOOK_REPORT.md", REPO / "configs/t2_1/gap_hook.yaml"] + \
             sorted((REPO / "experiments/pi05_belief_adapt/t2_1/pe_lib").glob("gap_*.py")) + \
             sorted(p for p in R.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        if p.exists():
            lines.append("%s  %s" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(REPO)))
    (R / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(rep["status"], indent=1))
    print("WROTE", R / "summary.json", "| files:", len(lines))

if __name__ == "__main__":
    raise SystemExit(main())
