#!/usr/bin/env python3
"""M3.2.4: block-wise comparison of the learned arms against analytic baselines.

Answers the question the RMSE totals hide: does the model really predict the
*hard* blocks (velocity changes, i.e. contact / controller dynamics) or does it
only reproduce the trivial kinematic relations d_position ~= velocity * dt ?

Runs with numpy only.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "m3_2_4" / "results"
BLOCKS = ["d_joint_pos", "d_joint_vel", "d_rotvec", "d_ee_linvel", "d_ee_angvel"]
KINEMATIC_BLOCKS = {"d_joint_pos", "d_rotvec"}      # predictable from velocity alone
DYNAMIC_BLOCKS = {"d_joint_vel", "d_ee_linvel", "d_ee_angvel"}  # need contact/controller


def main() -> int:
    rows = list(csv.DictReader(open(RES / "metrics.csv", encoding="utf-8")))
    kin = json.loads((RES / "kinematic_baselines.json").read_text(encoding="utf-8"))
    summary = json.loads((RES / "ablation_summary.json").read_text(encoding="utf-8"))

    by_arm = {}
    for r in rows:
        if r["split"] != "test":
            continue
        arm = r["arm"]
        by_arm.setdefault(arm, []).append({b: float(r["rmse_" + b]) for b in BLOCKS})
    arm_block = {a: {b: sum(d[b] for d in v) / len(v) for b in BLOCKS} for a, v in by_arm.items()}

    test_kin = kin["test"]
    out = {"test": {}, "notes": {
        "kinematic_dt": "d_position from velocity*dt, d_rotvec from angvel*dt, other blocks = 0",
        "zero_delta": "predict no change at all",
        "units": "RMSE in the native units of the 30-D contract (rad, rad/s, m/s)",
    }}
    for b in BLOCKS:
        out["test"][b] = {
            "zero_delta": test_kin["zero_delta"][b],
            "kinematic_dt": test_kin["kinematic_dt"][b],
            "arms": {a: arm_block[a][b] for a in arm_block},
            "kind": "kinematic" if b in KINEMATIC_BLOCKS else "dynamic",
        }
    (RES / "blockwise_comparison.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    arms = [a for a in ("A", "M", "B", "C", "D", "E") if a in arm_block]
    print("test-split per-block RMSE (seed-averaged) vs analytic baselines")
    print("%-12s %8s %8s %8s" % ("block", "zero", "kin_dt", "") + "".join("%9s" % a for a in arms) + "   kind")
    for b in BLOCKS:
        kind = "kinematic" if b in KINEMATIC_BLOCKS else "dynamic"
        print("%-12s %8.5f %8.5f %8s" % (b, test_kin["zero_delta"][b], test_kin["kinematic_dt"][b], "")
              + "".join("%9.5f" % arm_block[a][b] for a in arms) + "   " + kind)
    print()
    def total(sel):
        return {a: sum(arm_block[a][b] for b in sel) / len(sel) for a in arms}
    for name, sel in (("kinematic blocks", KINEMATIC_BLOCKS), ("dynamic blocks", DYNAMIC_BLOCKS)):
        t = total(sel)
        print("%s (mean RMSE over %d blocks): %s" % (
            name, len(sel), ", ".join("%s=%.5f" % (a, t[a]) for a in arms)))
        print("   kinematic_dt=%.5f   zero=%.5f" % (
            sum(test_kin["kinematic_dt"][b] for b in sel) / len(sel),
            sum(test_kin["zero_delta"][b] for b in sel) / len(sel)))
    # improvement of C over B on dynamic blocks only (did action conditioning buy dynamics?)
    if "B" in arm_block and "C" in arm_block:
        for name, sel in (("kinematic", KINEMATIC_BLOCKS), ("dynamic", DYNAMIC_BLOCKS)):
            b_ = sum(arm_block["B"][x] for x in sel) / len(sel)
            c_ = sum(arm_block["C"][x] for x in sel) / len(sel)
            print("C vs B on %-9s blocks: B=%.5f C=%.5f  delta=%+.5f (%.1f%%)" % (
                name, b_, c_, c_ - b_, 100.0 * (c_ - b_) / b_))
    print("WROTE", RES / "blockwise_comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
