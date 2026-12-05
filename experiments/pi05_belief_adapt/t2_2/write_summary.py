#!/usr/bin/env python3
"""T2.2-PREP - summary.json + SHA256SUMS.txt."""
import hashlib, json
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
R = REPO / "results/t2_2"

def main():
    tests = {}
    for p in sorted((R / "tests").glob("b*_*.json")):
        tests[p.stem] = {"pass": json.loads(p.read_text()).get("pass")}
    s = json.loads((R / "tests/summary.json").read_text())
    rep = {
        "milestone": "PI05-BELIEF-ADAPT-T2.2-PREP",
        "workstream": "B / belief data and model interfaces",
        "scope": "interfaces only: NO model training, NO formal collection, A1 untouched",
        "modules": {
            "history_sequence": "env -> episode -> timestep ordering, variable length, padding, "
                                "attention mask, episode boundaries, deployable allowlist",
            "history_encoder": "masked GRU + attention pooling -> z_history (64-D); vision-free by default, "
                               "image features only via a caller provider",
            "belief_head": "per-attribute mean/std/confidence, multi-attribute ready, privileged labels "
                           "supervision-only, predictions tagged predicted=true and never called measurements",
            "belief_dataset": "grouping by environment_id, environment-level split, leakage assertion",
        },
        "tests": s,
        "important_caveats": [
            "all sequences in these tests come from a SYNTHETIC fixture (2 envs x 3 episodes); they test "
            "the machinery, not a belief",
            "the 120 M3.11.0 episodes are 120 environments with 1 episode each: pipeline compatibility only",
            "the belief head in b8 is fitted on 3 synthetic samples to prove the interface; its residual is "
            "~1e-6 and must not be read as an estimation result",
            "no image features exist in the store beyond references, so the encoder ran vision-free",
        ],
        "blocked": {"belief head training on real data": "needs clearance-labelled multi-episode "
                                                        "environments (Stage 0 collection)",
                    "visual conditioning": "needs an image feature provider fed by the real datasets"},
    }
    (R / "summary.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    lines = []
    for p in [REPO / "docs/T2.2_PREP_INTERFACES_REPORT.md", REPO / "configs/t2_2/prep.yaml"] + \
             sorted((REPO / "experiments/pi05_belief_adapt/t2_2").glob("*.py")) + \
             sorted(p for p in R.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        if p.exists():
            lines.append("%s  %s" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(REPO)))
    (R / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"n_tests": s["n"], "n_pass": s["n_pass"]}, indent=1), "| files:", len(lines))

if __name__ == "__main__":
    raise SystemExit(main())
