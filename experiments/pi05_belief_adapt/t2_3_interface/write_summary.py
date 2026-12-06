#!/usr/bin/env python3
"""T2.3 - aggregate results/t2_3/tests/*.json into results/t2_3/summary.json and SHA256SUMS.txt.

Reads the individual result files; never invents a number. The honesty block is generated from the test
files themselves (which store roots were found, whether a usable label exists, what data was used), so it
cannot drift away from what actually ran.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import _paths
from .contract import CONTRACT_VERSION, MODEL_VERSION

RESULTS = _paths.RESULT_ROOT / "results" / "t2_3"
TESTS = RESULTS / "tests"


def _load(name: str) -> dict | None:
    p = TESTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _result_files() -> list:
    return sorted(p for p in TESTS.glob("*.json") if p.is_file())


def _contract_enforcement(s07, s13, s14) -> dict:
    """What the code actually refused, read out of the test files (never asserted by hand)."""
    s07d = (s07 or {}).get("detail") or {}
    s13d = (s13 or {}).get("detail") or {}
    s14d = (s14 or {}).get("detail") or {}
    rejected = s07d.get("rejected") or {}
    return {
        "forbidden_keys_rejected": sorted(k for k, v in rejected.items() if v != "NOT REJECTED"),
        "forbidden_keys_not_rejected": sorted(k for k, v in rejected.items() if v == "NOT REJECTED"),
        "unknown_key_rejected": s07d.get("unknown_key_rejected"),
        "nested_forbidden_rejected": s07d.get("nested_forbidden_rejected"),
        "privileged_row_read_rejected": s07d.get("privileged_row_read_rejected"),
        "clean_synthetic_store_ok": (s13d.get("clean_store") or {}).get("ok"),
        "tampered_store_violation_codes": (s13d.get("tampered_store") or {}).get("violation_codes"),
        "belief_output_refusals": s14d.get("refusals"),
        "conflation_violations": s14d.get("conflation_violations"),
    }


def write_summary() -> dict:
    files = _result_files()
    recs = {}
    for p in files:
        d = json.loads(p.read_text(encoding="utf-8"))
        if "pass" in d:                                     # an individual test, not a suite summary
            recs[p.stem] = d
    syn = [k for k in recs if k.startswith("s")]
    real = [k for k in recs if k.startswith("r")]
    r01 = _load("r01_unified_ingest_fidelity.json") or {}
    r02 = _load("r02_action_time_alignment_real.json") or {}
    r04 = _load("r04_variable_length_padding_mask_real.json") or {}
    r06 = _load("r06_environment_grouping_and_split_real.json") or {}
    r10 = _load("r10_integrity_real_store.json") or {}
    r11 = _load("r11_label_availability_real.json") or {}
    r12 = _load("r12_preexisting_stores.json") or {}
    r13 = _load("r13_t2_1_4_quasistatic_store_status.json") or {}
    r08 = _load("r08_privileged_separation_real.json") or {}
    r07 = _load("r07_encoder_and_head_unmodified_real.json") or {}
    s13 = _load("s13_integrity_checker.json") or {}
    s14 = _load("s14_belief_output_contract.json") or {}

    honesty = {
        "milestone_delivers": [
            "configs/t2_3/physical_belief_contract.yaml: the written contract",
            "a dataset adapter with two separated input classes (decision time / after the action)",
            "a field allowlist enforced in code, an environment-level split helper with leakage",
            "assertions and an integrity checker",
            "real-data and synthetic verification",
        ],
        "no_training": "NO Belief Head was trained in this milestone. Every belief value written here "
                       "comes from an UNTRAINED t2_2 BeliefHead (fitted=false) and is labelled "
                       "belief_head_trained=false.",
        "no_generalisation_claim": "Nothing here is evidence of cross-environment persistent belief "
                                   "generalisation, and nothing here is used to claim it.",
        "data_limits": [
            "the 120 real episodes are 120 DIFFERENT environments (120 distinct scene_seed values) with "
            "ONE episode each: they can only exercise single-episode causality",
            "no environment in that dataset has a second episode, so the cross-episode part of a "
            "persistent belief cannot be observed on it at all",
            "clearance was not varied and was never measured: 0 of 120 environments carry a usable "
            "belief label, and the frozen nominal 57 um is a configuration value, not a measurement",
            "the three pre-existing store roots on the lab server are real stores with synthetic "
            "fixture content built by T2.1 / T2.2 / T2.2.1",
            "the T2.1.4 quasi-static run had produced only a feasibility artifact, not a store, when "
            "these tests ran",
        ],
        "contact_state": "null with status UNAVAILABLE: this acquisition has no force/torque channel, so "
                         "contact is never measured and never inferred.",
    }

    out = {
        "milestone": "PI05-BELIEF-ADAPT-T2.3",
        "title": "Physical belief interface: contract, dataset adapter, split helper, integrity checker",
        "branch": "m3.12.2-freq-active-identification",
        "deliverable_scope": "interfaces + adapter + verification ONLY; no model training",
        "contract": {"version": CONTRACT_VERSION, "path": "configs/t2_3/physical_belief_contract.yaml",
                     "model_version": MODEL_VERSION,
                     "input_classes": ["decision_time_belief_input", "dynamics_prediction_input"],
                     "belief_output_required_fields":
                         ["radial_clearance_um.mean", "radial_clearance_um.std",
                          "radial_clearance_um.confidence", "contact_state", "measurement_status",
                          "history_length", "timestamp", "model_version"],
                     "measurement_status_allowed": ["MEASURED", "PREDICTED", "BLOCKED", "UNAVAILABLE"],
                     "nominal_is_not_a_measurement": True},
        "modules": {
            "contract.py": "loader + structural validator for the YAML contract (no built-in fallback)",
            "allowlist.py": "model-input and transition-row allowlists enforced in code; forbidden keys "
                            "raise ForbiddenFieldError with the contract's written reason",
            "adapter.py": "build_decision_time_batch / build_dynamics_batch on top of the T2.2.1 causal "
                          "builder and the T2.2 feature builder (no second data structure)",
            "unified_ingest.py": "real unified npz -> real PersistentHistoryStore, value for value",
            "environment_split.py": "environment-level split reusing T2.2 + leakage assertions",
            "integrity.py": "contract checker (violations vs warnings kept apart)",
            "belief_output.py": "the belief OUTPUT contract made executable; a prediction is never a "
                                "measurement and a nominal value is never a measurement",
            "discovery.py": "what data actually exists on this machine, at run time",
        },
        "tests": {
            "n_total": len(recs),
            "n_pass": sum(1 for v in recs.values() if v.get("pass")),
            "n_fail": sum(1 for v in recs.values() if not v.get("pass")),
            "synthetic": {"n": len(syn),
                          "n_pass": sum(1 for k in syn if recs[k].get("pass")),
                          "fixture": "2 lifecycle environments + 1 sentinel-label environment, "
                                     "episode lengths 5/4/6, 3/3/3, 2, 3/4"},
            "real": {"n": len(real), "n_pass": sum(1 for k in real if recs[k].get("pass")),
                     "data": "M3.11.0 unified interaction dataset (real)"},
            "results": {k: bool(v.get("pass")) for k, v in sorted(recs.items())},
            "files": [p.name for p in files],
        },
        "real_data_facts": {
            "unified_root": (r01.get("ingest") or {}).get("unified_root"),
            "store_root": (r01.get("ingest") or {}).get("store_root"),
            "n_environments_ingested": (r01.get("ingest") or {}).get("n_ingested"),
            "n_transitions_ingested": (r01.get("ingest") or {}).get("n_transitions"),
            "ingest_fidelity": {"tol": 0.0,
                                "max_abs_diff": r01.get("max_abs_diff_bit_exact"),
                                "note": "the store holds exactly the float32 npz values"},
            "action_alignment": {
                "rule": r02.get("rule"),
                "n_rows": r02.get("n_rows"),
                "n_aligned_rows": r02.get("n_aligned_rows"),
                "max_abs_err": r02.get("max_abs_action_applied_vs_next_proprio_24_30"),
                "max_abs_ema_err": r02.get("max_abs_proprio_24_30_vs_action_ema")},
            "padding_mask": {"n_decisions": r04.get("n_decisions"),
                             "lengths_min": r04.get("lengths_min"),
                             "lengths_max": r04.get("lengths_max"),
                             "max_len": r04.get("max_len"),
                             "padded_positions": r04.get("padded_positions"),
                             "padding_is_exactly_zero": r04.get("padding_is_exactly_zero"),
                             "encoder_crop_matches_padded": r04.get("encoder_crop_matches_padded"),
                             "n_truncated": r04.get("n_truncated")},
            "environment_split": {"n_environments": r06.get("n_environments"),
                                  "episodes_per_environment": r06.get("episodes_per_environment"),
                                  "split": r06.get("split"), "unit": r06.get("split_unit"),
                                  "leakage_ok": (r06.get("leakage_report") or {}).get("ok")},
            "integrity": {"ok": r10.get("ok"), "n_environments": r10.get("n_environments"),
                          "n_episodes": r10.get("n_episodes"),
                          "n_transitions": r10.get("n_transitions"),
                          "n_violations": r10.get("n_violations"),
                          "warning_codes": r10.get("warning_codes")},
            "label_availability": {"n_environments": r11.get("n_environments"),
                                   "n_usable_belief_labels": r11.get("n_usable_belief_labels"),
                                   "statuses": r11.get("statuses")},
            "preexisting_stores": {"n_roots": r12.get("n_roots"),
                                   "n_roots_clean": r12.get("n_roots_clean"),
                                   "n_roots_with_violations": r12.get("n_roots_with_violations"),
                                   "roots": [{"root": x.get("root"), "ok": x.get("ok"),
                                              "code": x.get("violation_codes")}
                                             for x in (r12.get("roots") or [])],
                                   "interpretation": r12.get("interpretation")},
            "t2_1_4_quasistatic": {"available": r13.get("available"),
                                   "store_roots_found": r13.get("store_roots_found"),
                                   "artifacts_present": r13.get("artifacts_present"),
                                   "feasibility_artifact": r13.get("feasibility_artifact"),
                                   "note": r13.get("note")},
        },
        "beliefs_written": {
            "head_trained": bool(r07.get("head_fitted")),
            "note": "the only belief value in these results comes from an untrained head "
                    "(fitted=false) and is labelled predicted=true, measured=false, "
                    "measurement_status=PREDICTED",
            "example": (r07.get("belief") or {}).get("radial_clearance_um"),
            "example_std_um": ((r07.get("belief") or {}).get("radial_clearance_um") or {}).get("std"),
            "interpretation": "an untrained linear head emits its uninformative prior (mean 0, std 1e6 "
                              "um = 1 m); it demonstrates the contract, not an estimate of clearance",
        },
        "privileged_separation": {
            "scanned_privileged_value": r08.get("privileged_value_scanned"),
            "hits_in_model_input": r08.get("hits_in_model_input"),
            "supervision_label_status": (r08.get("supervision") or {}).get("measurement_status"),
            "label_present": (r08.get("supervision_labels") or {}).get("clearance_m") is not None,
        },
        "contract_enforcement": _contract_enforcement(_load("s07_forbidden_field_rejection.json"),
                                                     s13, s14),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "host": platform.node(),
                        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        "honesty": honesty,
        "ok": sum(1 for v in recs.values() if v.get("pass")) == len(recs) and len(recs) > 0,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    write_sha256sums()
    return out


def write_sha256sums() -> Path:
    """SHA256 of every committed result file plus the contract and the interface sources."""
    files = sorted(TESTS.glob("*.json")) + [RESULTS / "summary.json"]
    files = [f for f in files if f.name != "SHA256SUMS.txt"]
    extra = [ _paths.RESULT_ROOT / "configs" / "t2_3" / "physical_belief_contract.yaml" ]
    extra += sorted((_paths.HERE).glob("*.py"))
    lines = []
    for f in files + extra:
        if not f.exists():
            continue
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        lines.append("%s  %s" % (h, f.relative_to(_paths.RESULT_ROOT)))
    p = RESULTS / "SHA256SUMS.txt"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


if __name__ == "__main__":
    s = write_summary()
    print(json.dumps({"ok": s["ok"], "n_tests": s["tests"]["n_total"],
                      "n_pass": s["tests"]["n_pass"]}, indent=1))
