#!/usr/bin/env python3
"""T2.0 - documentation/data consistency check + SHA256 manifest.

Every headline claim in docs/T2.0_PERSISTENT_BELIEF_FEASIBILITY.md is re-derived from the machine-readable
results here. If a number in the document and a number in the results disagree, this script fails.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
RES = REPO / "results/t2_0"
DOC = REPO / "docs/T2.0_PERSISTENT_BELIEF_FEASIBILITY.md"


def j(n):
    return json.loads((RES / n).read_text())


def main() -> int:
    doc = DOC.read_text()
    ei, ph, hv, pw, a1, fs = (j("env_identity.json"), j("physics_outcome.json"), j("history_value.json"),
                              j("power_analysis.json"), j("a1_checkpoint_verification.json"),
                              j("feasibility_summary.json"))
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ("" if not detail else "  " + str(detail)))

    def L(t0, lv, tgt):
        return hv["results"]["t0=%d|%s|%s" % (t0, lv, tgt)]["test_r2"]

    check("120 episodes", ei["n_episodes"] == 120, ei["n_episodes"])
    check("120 distinct environments", ei["exact_identity"]["n_distinct_environments"] == 120)
    check("no environment visited twice",
          ei["exact_identity"]["n_environments_with_more_than_one_episode"] == 0)
    check("realised min pairwise 0.723 mm",
          abs(ph["realised_identity"]["min_pairwise_mm"] - 0.723) < 0.001,
          round(ph["realised_identity"]["min_pairwise_mm"], 4))
    check("zero near-degenerate pairs", ph["near_degenerate_pairs"]["n_pairs"] == 0)
    check("requested vs realised tilt max 0.669 deg",
          abs(ph["realised_identity"]["requested_vs_realised_tilt_max_abs_diff_deg"] - 0.6685) < 0.001)
    check("AUC tilt only 0.876", abs(ph["outcome_separation"]["auc_tilt_only_all120"] - 0.876) < 0.001)
    check("leave-band-out AUC 0.859",
          abs(ph["outcome_model_physics"]["auc_leave_band_out"] - 0.859) < 0.001)
    check("success/failure tilt means 1.99 / 3.69",
          abs(ph["outcome_vs_tilt"]["tilt_success_all120"]["mean"] - 1.99) < 0.01
          and abs(ph["outcome_vs_tilt"]["tilt_failure_all120"]["mean"] - 3.69) < 0.01)
    check("frozen split success rate 1.0",
          all(v["success_rate"] == 1.0 for k, v in ph["outcome_vs_tilt"]["split_success_rates"].items()
              if k in ("train", "val", "test")))
    check("offset magnitude R2 0.9745 at t0=60 (A)",
          abs(L(60, "A", "offset_mag_mm") - 0.9745) < 0.001, round(L(60, "A", "offset_mag_mm"), 4))
    check("offset magnitude R2 0.95 at t0=30 (A) - 'visible'",
          L(30, "A", "offset_mag_mm") > 0.9, round(L(30, "A", "offset_mag_mm"), 4))
    check("offset direction cos R2 0.84 at t0=30 (A) - 'visible'",
          L(30, "A", "offset_dir_cos") > 0.8, round(L(30, "A", "offset_dir_cos"), 4))
    check("realised tilt not recovered by the linear probe",
          abs(L(60, "A", "realised_tilt_deg")) < 0.05, round(L(60, "A", "realised_tilt_deg"), 4))
    ec = [hv["results"][k]["test_r2"] - hv["results"][k.replace("|E|", "|C|")]["test_r2"]
          for k in hv["results"] if "|E|" in k]
    check("interaction result E never meaningfully improves on C (E-C <= 1e-3 in all 12 cells)",
          max(ec) <= 1e-3, {"n": len(ec), "max": round(max(ec), 6), "min": round(min(ec), 5),
                            "n_exactly_zero": sum(1 for v in ec if abs(v) < 1e-9), "values": [round(v, 5) for v in ec]})
    inf = [v["test_r2"] - hv["results"][k.replace("|D|", "|C|")]["test_r2"]
           for k, v in hv["results"].items() if "|D|" in k
           and hv["results"][k.replace("|D|", "|C|")]["test_r2"] >= 0.5]
    check("in 5 of 6 informative cells, cross-episode history is worse",
          len(inf) == 6 and sum(1 for v in inf if v < 0) == 5, [round(v, 4) for v in inf])
    check("power: 60 environments for A vs C at 0.25->0.50",
          pw["power"]["A_vs_C_big_025_050"].get("min_n_80pct_rho=0.5") == 60)
    check("power: +0.10 needs >150 environments",
          pw["power"]["A_vs_B_small_030_040"].get("min_n_80pct_rho=0.5") is None)
    check("A1 restored at step 750", a1["restore"]["restored_step"] == 750)
    check("A1 trainable 52,153,376", a1["freeze_configuration"]["trainable_parameters"] == 52153376)
    check("A1 vision tower frozen", a1["freeze_configuration"]["vision_tower_frozen"] is True)
    check("A1 inference finite",
          not a1["inference"]["has_nan"] and not a1["inference"]["has_inf"])
    check("decision recorded as NO-GO for training on existing data",
          fs["decision"]["GO_NO_GO_for_training_on_existing_data"] == "NO-GO")
    check("540 episodes in the minimum plan",
          fs["answers_to_task5"]["Q6_minimum_new_data"]["episodes_total"] == 540)
    # document must cite the same numbers
    for token in ("120 个不同环境", "0.723", "0.669", "0.876", "0.859", "0.9745", "60", "540",
                  "52,153,376", "0.057", "sub-pixel" if False else "亚像素"):
        check("document cites %s" % token, token in doc)
    n_fail = sum(1 for c in checks if not c["pass"])
    (RES / "consistency_check.json").write_text(json.dumps({"checks": checks, "n_pass": len(checks) - n_fail,
                                                           "n_fail": n_fail}, indent=1), encoding="utf-8")
    # SHA256 manifest over every committed T2.0 artefact
    lines = []
    targets = [REPO / "docs/T2.0_PERSISTENT_BELIEF_FEASIBILITY.md",
               REPO / "configs/t2_0/belief_contract.yaml",
               REPO / "configs/t2_0/experiment_abc.yaml"]
    for d in (REPO / "results/t2_0", REPO / "experiments/pi05_belief_adapt/t2_0"):
        targets += sorted(p for p in d.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    for p in targets:
        lines.append("%s  %s" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(REPO)))
    (REPO / "results/t2_0/SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n%d checks, %d fail" % (len(checks), n_fail))
    print("WROTE", RES / "consistency_check.json")
    print("WROTE", REPO / "results/t2_0/SHA256SUMS.txt", "(%d files)" % len(lines))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
