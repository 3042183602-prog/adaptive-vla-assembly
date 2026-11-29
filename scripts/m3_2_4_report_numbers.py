#!/usr/bin/env python3
"""M3.2.4: print the exact numbers that go into the report (no rounding by hand)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "m3_2_4" / "results"
s = json.loads((RES / "ablation_summary.json").read_text(encoding="utf-8"))
BLOCKS = ["d_joint_pos", "d_joint_vel", "d_rotvec", "d_ee_linvel", "d_ee_angvel"]

for split in ("val", "test"):
    blk = s["splits"][split]
    arms = [a for a in ("A", "M", "B", "C", "D", "E") if a in blk]
    print("### split", split)
    print("arm | 1-step phys_rmse | 95%CI | 1-step ee_rmse | 95%CI | ms1 | ms2 | ms3 | ms5")
    for a in arms:
        b = blk[a]
        p = b["phys_rmse_across_seeds"]; e = b["ee_rmse_across_seeds"]
        ms = {h: b["multistep"].get(h, {}).get("mean") for h in ("1", "2", "3", "5")}
        print("%s | %.6f | [%.6f, %.6f] | %.6f | [%.6f, %.6f] | %s" % (
            a, p["mean"], p["ci95_low"], p["ci95_high"], e["mean"], e["ci95_low"], e["ci95_high"],
            " | ".join("%.6f" % ms[h] if ms[h] is not None else "-" for h in ("1", "2", "3", "5"))))
    print("per-component (seed-averaged):")
    for a in arms:
        print("  %s: %s" % (a, ", ".join("%s=%.6f" % (k, blk[a]["per_component_rmse"][k]) for k in BLOCKS)))
    print("paired (1-step phys_rmse, negative = first better):")
    for p in s["paired"][split]:
        d = p["diff_across_seeds"]
        print("  %-8s mean=%+.6f t=%.2f CI[%+.6f, %+.6f] win=%.3f seeds=%s pooled_n=%d" % (
            p["comparison"], d["mean"], d["t"], d["ci95_low"], d["ci95_high"], p["win_rate_mean"],
            [round(x, 6) for x in p["per_seed_mean_diff"]], p["pooled_pairs"]))
    print("best epochs per arm/seed:")
    for a in arms:
        eps = []
        for seed in s["config"]["seeds"]:
            h = ROOT / "models" / "innovation" / "m3_2_4" / ("arm%s_seed%d" % (a, seed)) / "history.json"
            if h.is_file():
                hist = json.loads(h.read_text(encoding="utf-8"))
                eps.append(hist.get("best_epoch", "n/a"))
        print("  %s: %s" % (a, eps))
    print()
