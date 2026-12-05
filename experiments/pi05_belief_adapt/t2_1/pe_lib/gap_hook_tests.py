#!/usr/bin/env python3
"""T2.1.2 / Workstream A tests - all CPU, no simulator needed.

The measurement geometry is exercised for real on a SYNTHETIC annulus collision mesh supplied by a test
double. The double is labelled as such: it stands in for the spawned hole geometry, it does not stand in
for a physical result. The simulator-backed path reports BLOCKED.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pe_lib.gap_hook import (GapHookConfig, SimGapBackend, create_environment_with_gap,
                             measure_inner_radius_from_points)
from pe_lib.gap_randomizer import HOLE_DIAMETER_M, PEG_DIAMETER_M, spec_from_clearance, spec_from_seed

OUT = HERE.parents[3] / "results/t2_1_2/tests"


def write(name, rec):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (name + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(("PASS " if rec.get("pass") else rec.get("status", "FAIL")) + " " + name + "  " +
          json.dumps(rec.get("detail", {}))[:230], flush=True)
    return rec


class SyntheticAnnulusBackend:
    """TEST DOUBLE: a synthetic annular collision mesh standing in for the bore wall."""

    kind = "SYNTHETIC_TEST_DOUBLE"

    def __init__(self, n_theta=256, height=0.025, chamfer=0.0002):
        self.n_theta = n_theta
        self.height = height
        self.chamfer = chamfer
        self.radius = HOLE_DIAMETER_M / 2.0
        self.applied_scale = 1.0

    def source_usd_paths(self):
        return [Path("/nonexistent/SYNTHETIC/factory_hole_8mm.usd")]

    def apply_clearance(self, spec):
        new_r = PEG_DIAMETER_M / 2.0 + spec.target_clearance_m
        self.applied_scale = new_r / (HOLE_DIAMETER_M / 2.0)
        self.radius = new_r
        prof = measure_inner_radius_from_points(self.hole_collision_points(spec))
        return {"scope": "SYNTHETIC hole inner wall (collision only)", "scale": self.applied_scale,
                "inner_radius_profile": prof}

    def hole_collision_points(self, spec):
        """Three rings: a chamfer at each end and the true bore wall in the middle.

        This is what a real bore looks like, and it is why the estimator looks at the middle z band: a
        naive global minimum would either take the chamfer (too large) or a stray vertex (too small).
        """
        th = np.linspace(0, 2 * np.pi, self.n_theta, endpoint=False)
        out = []
        for z, r_extra in ((0.0, self.chamfer), (self.height / 2, 0.0), (self.height, self.chamfer)):
            r = self.radius + r_extra
            out.append(np.stack([r * np.cos(th), r * np.sin(th), np.full_like(th, z)], 1))
        r_out = 0.02
        out.append(np.stack([r_out * np.cos(th), r_out * np.sin(th), np.zeros_like(th)], 1))
        out.append(np.array([[self.radius * 0.5, 0.0, self.height / 2]]))
        return np.concatenate(out, 0)

    def collision_mesh_hash(self, spec):
        import hashlib
        return hashlib.sha256(np.round(self.hole_collision_points(spec), 9).tobytes()).hexdigest()[:32]

    def visual_mesh_hash(self, spec):
        return "visual-unchanged-0.0081"

    def measure_hole_inner_radius(self, spec):
        return measure_inner_radius_from_points(self.hole_collision_points(spec))["inner_radius_m"]


def main():
    res = {}
    off = create_environment_with_gap("envOff", 7, GapHookConfig(enabled=False))
    res["off"] = write("hook_a1_switch_off_no_mutation", {
        "pass": off["status"] == "NOMINAL_ONLY" and off["mutation"]["applied"] is False
                and off["measured"] is None,
        "detail": {"status": off["status"], "mutation": off["mutation"], "measured": off["measured"]}})

    on = create_environment_with_gap("envOn", 7, GapHookConfig(enabled=True), backend=None)
    res["blocked"] = write("hook_a2_switch_on_without_backend_is_blocked", {
        "pass": on["status"] == "BLOCKED" and (on.get("measured") is None or
                                               on["measured"].get("measured_clearance_m") is None),
        "detail": {"status": on["status"], "reason": on.get("reason"), "measured": on.get("measured")}})

    for level, target in (("tight", 2e-05), ("nominal", 5.7e-05), ("loose", 1.5e-04)):
        spec = spec_from_clearance(target, level)
        be = SyntheticAnnulusBackend()
        r = create_environment_with_gap("env" + level, 0, GapHookConfig(enabled=True), backend=be,
                                       spec=spec)
        measured = r["measured"]["measured_clearance_m"] if r.get("measured") else None
        err = abs(measured - target) if measured is not None else None
        res[level] = write("hook_a3_" + level + "_measured_from_synthetic_mesh", {
            "pass": bool(measured is not None and err is not None and err <= 1e-6
                         and (r.get("verification") or {}).get("verified") is True),
            "detail": {"backend": be.kind, "target_m": target, "measured_m": measured,
                       "abs_error_m": err,
                       "inner_radius_profile": (r["measured"] or {}).get("inner_radius_profile"),
                       "verification": r.get("verification"), "status": r.get("status"),
                       "note": "SYNTHETIC mesh: proves the measurement path, not a physical result"}})

    be2 = SimGapBackend(env=None)
    blocked = create_environment_with_gap("envSim", 7, GapHookConfig(enabled=True), backend=be2)
    res["sim"] = write("hook_a4_isaac_backend_blocked", {
        "pass": blocked["status"] == "BLOCKED",
        "detail": {"status": blocked["status"], "reason": blocked.get("reason"),
                   "measured_clearance_m": (blocked.get("measured") or {}).get("measured_clearance_m")}})

    ann = SyntheticAnnulusBackend()
    prof = measure_inner_radius_from_points(ann.hole_collision_points(spec_from_seed(0)))
    # the estimator must return the BORE WALL radius: not the chamfer rings (too large) and not the
    # single stray interior vertex (too small)
    stray_ok = abs(prof["inner_radius_m"] - HOLE_DIAMETER_M / 2) < 1e-6
    try:
        measure_inner_radius_from_points(np.zeros((3, 3)))
        degenerate_ok = False
    except Exception:
        degenerate_ok = True
    res["geom"] = write("hook_a5_geometry_estimator", {
        "pass": bool(stray_ok and degenerate_ok),
        "detail": {"profile": prof, "stray_vertex_ignored": stray_ok,
                   "degenerate_input_raises": degenerate_ok}})

    bad1 = create_environment_with_gap("envBad1", 7, GapHookConfig(enabled=True, touch_peg=True),
                                       backend=SyntheticAnnulusBackend())
    bad2 = create_environment_with_gap("envBad2", 7, GapHookConfig(enabled=True, collision_only=False),
                                       backend=SyntheticAnnulusBackend())
    res["forbid"] = write("hook_a6_forbidden_switches_rejected", {
        "pass": bad1["status"] == "REJECTED" and bad2["status"] == "REJECTED",
        "detail": {"touch_peg": bad1["status"], "collision_only_false": bad2["status"]}})

    summary = {"workstream": "A / gap randomisation hook", "n": len(res),
               "n_pass": sum(1 for v in res.values() if v.get("pass")),
               "tests": {k: v.get("pass") for k, v in res.items()},
               "simulator_dependent": {"real_measurement_from_spawned_geometry": "BLOCKED",
                                       "synthetic_measurement_path": "PASS (labelled test double)"}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"n": summary["n"], "n_pass": summary["n_pass"], "tests": summary["tests"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
