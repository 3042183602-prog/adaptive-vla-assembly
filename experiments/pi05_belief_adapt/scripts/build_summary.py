#!/usr/bin/env python3
"""PI05-BELIEF-ADAPT-0 - assemble results/summary.json and results/metrics.json from the artefacts.

Every value is read from a file that a script produced during this milestone.  Nothing is typed in.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

OUT = Path.home() / "experiments/pi05_belief_adapt"
W = Path.home() / "experiments/pi05_zerith_workspace"
REPO = OUT  # files are synced back to the git repo by the caller


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def sha(p):
    import hashlib
    p = Path(p)
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def metrics_rows(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "summary"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    audit = jload(OUT / "results/data_audit.json")
    fail = jload(OUT / "results/failure_analysis.json")
    dq = jload(OUT / "results/data_quality_report.json")
    uni = jload(OUT / "unified/manifest.json")
    hist = jload(OUT / "unified/history_index.json")
    pre = jload(OUT / "results/preflight.json")
    rev = jload(OUT / "results/revalidate_adapter_t0_1.json")
    ev = jload(OUT / "results/eval_a0_a1.json")
    budgets = sorted(OUT.glob("results/budget_probe_bs*.json"))
    budget = [jload(p) for p in budgets]
    train_sum = sorted(p for p in OUT.glob("results/train_summary_*.json") if "resume" not in p.name)
    tsum = jload(train_sum[-1]) if train_sum else None
    metrics_file = sorted(p for p in OUT.glob("results/train_metrics_*.jsonl") if "resume" not in p.name)
    mrows = metrics_rows(metrics_file[-1]) if metrics_file else []
    tr = [r for r in mrows if r.get("phase") == "train"]
    va = [r for r in mrows if r.get("phase") == "val"]
    initv = [r for r in mrows if r.get("phase") == "init"]

    metrics = {
        "milestone": "PI05-BELIEF-ADAPT-0 (T0 + T1)",
        "generated_from": {
            "data_audit": "results/data_audit.json",
            "failure_analysis": "results/failure_analysis.json",
            "data_quality": "results/data_quality_report.json",
            "unified": "unified/manifest.json",
            "history": "unified/history_index.json",
            "preflight": "results/preflight.json",
            "revalidate_adapter": "results/revalidate_adapter_t0_1.json",
            "budget": [p.name for p in budgets],
            "training": [p.name for p in metrics_file],
            "evaluation": "results/eval_a0_a1.json",
        },
        "data": audit and {
            "n_episodes": audit["distributions"]["episodes_by_success"]["success"]
            + audit["distributions"]["episodes_by_success"]["failure"],
            "n_success": audit["distributions"]["episodes_by_success"]["success"],
            "n_failure": audit["distributions"]["episodes_by_success"]["failure"],
            "success_rate": audit["distributions"]["success_rate"],
            "frames": dq["dataset"]["frames_total"] if dq else None,
            "transitions": uni["n_transitions"] if uni else None,
            "splits": audit["splits"]["counts"],
            "leakage_free": audit["splits"]["leakage_free"],
            "tilt_deg_range": [audit["distributions"]["tilt_measured_deg"]["min"],
                               audit["distributions"]["tilt_measured_deg"]["max"]],
            "unique_scene_seeds": audit["distributions"]["unique_scene_seeds"],
            "images_complete_all_episodes": all(e["images_complete"] for e in audit["episodes"]),
            "alignment": audit["alignment"],
            "norm_stats_train_only": None if not dq else dq["leakage"]["norm_stats_from_train_only"],
            "norm_stats_all_episodes_gap": None if not dq else dq["leakage"]["norm_stats_all_episodes_would_differ_by"],
        },
        "failure_modes": fail and {
            "n_failures": fail["n_failures"],
            "stage_counts": fail["stage_counts"],
            "depth_deficit_mm": fail["summary"]["depth_deficit_mm"],
            "max_insertion_depth_mm": fail["summary"]["max_insertion_depth_mm"],
            "all_entered_bore": fail["summary"]["all_failures_entered_bore"],
            "corr_deficit_vs_tilt": fail["summary"]["corr_depth_deficit_vs_tilt"],
            "contact_mode": "UNAVAILABLE - no force/torque channel in the record",
        },
        "unified_dataset": uni and {
            "n_episodes": uni["n_episodes"], "n_frames": uni["n_frames"],
            "n_transitions": uni["n_transitions"],
            "episodes_per_split": uni["episodes_per_split"],
            "n_episodes_with_history": hist["n_episodes"] if hist else None,
            "contract": "unified/UNIFIED_INTERACTION_CONTRACT.json",
        },
        "budget_probe": {b["batch_size"]: b for b in budget if b},
        "preflight": pre and {"summary": pre["summary"], "checks": {
            k: {"pass": v["pass"]} for k, v in pre["checks"].items()}},
        "revalidate_adapter": rev and {
            "n_checks": len(rev["checks"]),
            "n_pass": sum(1 for c in rev["checks"].values() if c["pass"]),
            "failed": rev["fail"], "PASS": rev["PASS"],
        },
        "training": {
            "run": tsum,
            "n_logged_train_rows": len(tr),
            "n_val_points": len(va) + len(initv),
            "train_loss_first": tr[0]["loss"] if tr else None,
            "train_loss_last": tr[-1]["loss"] if tr else None,
            "train_loss_min": min((r["loss"] for r in tr), default=None),
            "val_init": initv[0]["val_loss"] if initv else None,
            "val_first": va[0]["val_loss"] if va else None,
            "val_last": va[-1]["val_loss"] if va else None,
            "val_min": min((r["val_loss"] for r in va), default=None),
            "val_curve": [{"step": r["step"], "val_loss": r["val_loss"]} for r in initv + va],
            "step_time_s_median": sorted(r["step_time_s"] for r in tr[5:])[len(tr[5:]) // 2] if len(tr) > 6 else None,
            "gpu_util_median": sorted(r.get("gpu_util_pct", 0) for r in tr)[len(tr) // 2] if tr else None,
            "gpu_mem_mib_max": max((r.get("gpu_mem_mib", 0) for r in tr), default=None),
        } if tr else None,
        "evaluation": ev,
    }

    summary = {
        "milestone": "PI05-BELIEF-ADAPT-0",
        "title": "T0 unified ZERITH data integration + T1 first real pi0.5 LoRA baseline (A1)",
        "research_goal_unchanged": (
            "Persistent Physical Belief for Adaptive VLA - can a robot form and update a persistent "
            "physical belief from cross-episode history, identify environment differences by active "
            "interaction, and use the belief to adapt a pretrained VLA's actions, lowering the "
            "adaptation cost in a new environment?"),
        "scope_of_this_milestone": "T0 + T1 only; no history encoder, no belief head, no active probing "
                                   "controller, no belief-conditioned policy",
        "status": {},
        "deliverables": {},
        "key_numbers": {},
        "gates": {},
        "next_milestone_inputs": {},
    }

    def setg(name, ok, detail):
        summary["gates"][name] = {"status": "PASS" if ok else ("BLOCKED" if ok is None else "FAIL"),
                                 "detail": detail}

    # ---------------------------------------------------------------- gates
    setg("T0.1 data audit re-run", audit is not None and audit["splits"]["leakage_free"],
         {"episodes": metrics["data"]["n_episodes"] if metrics["data"] else None,
          "images_complete": metrics["data"]["images_complete_all_episodes"] if metrics["data"] else None,
          "leakage_free": audit["splits"]["leakage_free"] if audit else None})
    if rev:
        ok = bool(rev.get("PASS"))
        setg("T0.1 ADAPT-1 validation re-executed", ok,
             {"n_checks": len(rev["checks"]),
              "n_pass": sum(1 for c in rev["checks"].values() if c["pass"]),
              "failed": rev["fail"]})
    else:
        setg("T0.1 ADAPT-1 validation re-executed", None, {"note": "not run yet"})
    setg("T0.2 failure episodes converted", fail is not None and fail["n_failures"] == 41,
         {"n_failures": fail["n_failures"] if fail else None,
          "stage_counts": fail["stage_counts"] if fail else None,
          "contact_mode": "UNAVAILABLE (documented, not invented)"})
    setg("T0.3 unified interaction dataset", uni is not None and uni["n_episodes"] == 120,
         {"episodes": uni["n_episodes"] if uni else None,
          "transitions": uni["n_transitions"] if uni else None})
    setg("T0.4 data quality report", dq is not None, {"file": "results/data_quality_report.json"})
    setg("T1.3 pre-flight checks", pre is not None and pre["summary"]["n_fail"] == 0,
         pre["summary"] if pre else None)
    if tsum:
        setg("T1.4 training completed", tsum["final_step"] == tsum["num_train_steps"],
             {"final_step": tsum["final_step"], "steps_planned": tsum["num_train_steps"],
              "best_val_loss": tsum["best_val_loss"], "best_step": tsum["best_step"]})
    else:
        setg("T1.4 training completed", None, {"note": "not finished yet"})
    if ev:
        setg("T1 evaluation A0 vs A1", True,
             {"n_frames": ev["n_frames_evaluated"],
              "A0_mae": ev["metrics"]["A0"]["mae_overall_physical"],
              "A1_mae": ev["metrics"]["A1"]["mae_overall_physical"],
              "relative_improvement": ev["relative_improvement_A1_vs_A0_overall"],
              "note": "open-loop action error only - no closed-loop deployment, so no success rate"})
    else:
        setg("T1 evaluation A0 vs A1", None, {"note": "not run yet"})

    summary["status"] = {
        "T0_data_integration": "COMPLETE" if (audit and fail and uni and dq) else "PARTIAL",
        "T1_baseline_training": "COMPLETE" if (pre and pre["summary"]["n_fail"] == 0 and tsum
                                              and tsum["final_step"] == tsum["num_train_steps"])
                                else "IN_PROGRESS",
        "T1_baseline_evaluation": "COMPLETE" if ev else "NOT_STARTED",
    }
    summary["key_numbers"] = {k: metrics[k] for k in
                              ("data", "failure_modes", "unified_dataset", "training", "evaluation")}
    summary["deliverables"] = {
        "data": {"success_dataset": str(W / "datasets/zerith/m3_11_0_train"),
                 "val_dataset": str(W / "datasets/zerith/m3_11_0_val"),
                 "test_dataset": str(W / "datasets/zerith/m3_11_0_test"),
                 "failure_dataset": str(W / "datasets/zerith/zerith_failure_m3_11_0"),
                 "unified_records": str(OUT / "unified"),
                 "contract": str(OUT / "unified/UNIFIED_INTERACTION_CONTRACT.json"),
                 "split_list": str(Path.home() / "experiments/pi05_zerith_adapter/results/splits.json"),
                 "norm_stats": str(W / "assets/pi05_belief_zerith/zerith_m3_11_0/norm_stats.json"),
                 "quality_report": str(OUT / "results/data_quality_report.json")},
        "code": str(OUT / "scripts"),
        "config": str(OUT / "configs/train_a1.yaml"),
        "checkpoints": {"last": str(OUT / "checkpoints/pi05_belief_zerith/lora_a1"),
                        "best": str(OUT / "checkpoints/pi05_belief_zerith/lora_a1_best")},
        "figures": str(OUT / "results/plots"),
    }
    summary["next_milestone_inputs"] = {
        "transition_records": "unified/episodes/*.npz - action_applied, next_proprio, delta_proprio",
        "history_index": "unified/history_index.json - past episodes in collection order, window ranges",
        "physical_labels": "unified/manifest.json -> per-episode physical_params (deployable=false)",
        "outcome_labels": "unified/episodes/*.npz insertion_depth_mm + results/failure_analysis.json",
        "policy_to_adapt": "checkpoints/pi05_belief_zerith/lora_a1_best (A1) and the A0 zero-shot baseline",
        "forbidden": ["physical_params as a model input", "privileged / obs_policy as a model input",
                      "action_applied as a behaviour-cloning target", "failure episodes as expert targets"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary["gates"], indent=1)[:4000])
    print("WROTE", out / "summary.json")
    print("WROTE", out / "metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
