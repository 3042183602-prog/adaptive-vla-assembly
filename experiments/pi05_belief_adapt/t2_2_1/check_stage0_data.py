#!/usr/bin/env python3
"""T2.2.1 / Task 3 - Stage 0 data integrity checker (runs BEFORE any collection too).

Checks a store directory against the frozen contract. It is usable today on the synthetic dry-run store
and on the future real store without modification.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/pi05_belief_adapt/t2_1"))


def check_store(root: Path, required_levels=("tight", "nominal", "loose"),
                min_episodes_per_env: int = 3) -> dict:
    from pe_lib.persistent_history_store import PersistentHistoryStore
    st = PersistentHistoryStore(root)
    envs = st.environments()
    rep = {"store_root": str(root), "n_environments": len(envs), "environments": {}, "problems": []}
    levels_seen, split = set(), {}
    for env in envs:
        meta = st.load_environment_state(env)
        p = meta.get("physical_params") or {}
        eps = meta.get("episodes", [])
        integ = st.verify(env)
        info = {"clearance_m": p.get("clearance_m"), "clearance_level": p.get("clearance_level"),
                "measurement_status": p.get("measurement_status"),
                "n_episodes": len(eps), "integrity_ok": integ["ok"],
                "integrity_sha256": integ.get("integrity_sha256"),
                "contact_mode": meta.get("contact_mode")}
        rep["environments"][env] = info
        levels_seen.add(p.get("clearance_level"))
        if not integ["ok"]:
            rep["problems"].append("%s: file hash mismatch %s" % (env, integ["mismatched"]))
        if len(eps) < min_episodes_per_env:
            rep["problems"].append("%s: only %d episodes (< %d)" % (env, len(eps), min_episodes_per_env))
        if p.get("measurement_status") != "MEASURED":
            rep["problems"].append("%s: clearance is %r, not MEASURED" % (env, p.get("measurement_status")))
        if meta.get("contact_mode") is not None:
            rep["problems"].append("%s: contact_mode present but there is no force channel" % env)
        # action alignment must hold in every stored transition
        for e in eps:
            for row in st.get_history(env, include_privileged=True)["episodes"][
                    [x["episode_id"] for x in st.get_history(env)["episodes"]].index(e["episode_id"])
            ]["transitions"]:
                if row.get("action_applied") is not None and not row.get("transition_valid", True):
                    rep["problems"].append("%s/%s t=%s: invalid transition carries an action_applied"
                                           % (env, e["episode_id"], row.get("timestep")))
    rep["clearance_levels_present"] = sorted(x for x in levels_seen if x)
    rep["levels_complete"] = set(required_levels) <= levels_seen
    if not rep["levels_complete"]:
        rep["problems"].append("clearance levels present %s do not cover %s"
                              % (rep["clearance_levels_present"], list(required_levels)))
    rep["ok"] = not rep["problems"]
    return rep


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        REPO / "results/t2_2_1/stage0_store"
    rep = check_store(root)
    out = REPO / "results/t2_2_1/stage0_integrity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("n_environments", "clearance_levels_present",
                                          "levels_complete", "ok")}, indent=1))
    print("problems:", rep["problems"][:6])
    print("WROTE", out)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
