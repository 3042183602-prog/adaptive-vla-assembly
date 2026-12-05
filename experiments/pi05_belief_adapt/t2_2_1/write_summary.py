#!/usr/bin/env python3
"""T2.2.1 - summary.json + SHA256SUMS.txt."""
import hashlib, json
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
R = REPO / "results/t2_2_1"

def main():
    tests = json.loads((R / "tests/summary.json").read_text())
    alloc = json.loads((R / "stage0_allocation.json").read_text())
    integ = json.loads((R / "stage0_integrity.json").read_text()) if (R / "stage0_integrity.json").exists() else {}
    rep = {
        "milestone": "PI05-BELIEF-ADAPT-T2.2.1",
        "title": "Causal persistent belief contexts, belief-to-action conditioning, Stage 0 preparation",
        "tests": tests,
        "causal_contexts": {
            "episode_level": "episodes 1..k-1 only",
            "step_level": "episodes 1..k-1 + episode k timesteps < t",
            "excluded_at_t": ["action_policy[t]", "action_applied[t]", "next_observation[t]",
                              "interaction_outcome[t]", "all timesteps > t"],
            "alignment_note": "action_applied[t] = action_ema[t+1] and proprio[24:30][t] == action_ema[t], "
                              "so the newest causal action feedback is transition t-1 and proprio[t] "
                              "carries it without leaking the current decision",
            "truncation": "keeps the MOST RECENT max_len rows; padding is exactly zero and masked",
        },
        "vla_conditioning": {
            "model_facts": {"paligemma_width": 2048, "action_expert_width": 1024,
                            "action_expert_depth": 18, "action_dim": 32, "horizon": 15},
            "route_I_prefix_token": "BLOCKED (needs an upstream edit to embed_prefix)",
            "route_II_adarms_cond": "BLOCKED (needs an upstream edit to embed_suffix)",
            "route_III_action_residual_gate": "IMPLEMENTED; g=0 at init => bit-identical to A1; "
                                              "correction bounded by max_step=0.05; only the first 6 "
                                              "channels are touched; gate off reproduces A1 exactly",
            "abc_modes": {"A": "adapter disabled (equal to A1)", "B": "belief computed, gate off",
                          "C": "belief applied"},
            "a1_untouched": True,
        },
        "stage0": {
            "executed": False,
            "formal": alloc["formal"], "pilot": alloc["pilot"], "vision": alloc["vision"],
            "allocation_checks": alloc["allocation_checks"],
            "integrity_checker": {"exists": True, "ran_on_synthetic_store": True,
                                  "ok": integ.get("ok"), "problems_found": len(integ.get("problems", [])),
                                  "note": "the checker refuses the synthetic store, exactly as it must: "
                                          "clearance is BLOCKED (not MEASURED), the clearance levels are "
                                          "incomplete, and an invalid transition carries an action_applied"},
            "launcher": {"path": "experiments/pi05_belief_adapt/t2_2_1/launch_stage0.sh",
                         "exit_code_when_invoked": 2, "refuses_to_run": True},
        },
        "blocked": {
            "training_any_model": "no clearance-labelled multi-episode data exists",
            "in_model_conditioning": "forbidden to edit upstream; documented with exact tensor shapes",
            "measured_clearance": "no simulator (NVML mismatch) and no local assets",
            "vision_conditioning": "no image feature provider yet; configuration is vision_free",
        },
        "synthetic_disclosure": "every history fixture in these tests is synthetic (2 envs x 3 episodes, "
                                "values encode environment+episode+step). No number here is a model result.",
    }
    (R / "summary.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    lines = []
    for p in [REPO / "docs/T2.2.1_CAUSAL_BELIEF_REPORT.md",
              REPO / "configs/t2_2_1/stage0_collection.yaml"] + \
             sorted((REPO / "experiments/pi05_belief_adapt/t2_2_1").glob("*.py")) + \
             sorted((REPO / "experiments/pi05_belief_adapt/t2_2_1").glob("*.sh")) + \
             sorted(p for p in R.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt"):
        if p.exists():
            lines.append("%s  %s" % (hashlib.sha256(p.read_bytes()).hexdigest(), p.relative_to(REPO)))
    (R / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"tests": [tests["n_pass"], tests["n"]],
                      "stage0_episodes": [alloc["pilot"]["n_episodes"], alloc["formal"]["n_episodes"]],
                      "checker_ok": integ.get("ok")}, indent=1), "| files:", len(lines))

if __name__ == "__main__":
    raise SystemExit(main())
