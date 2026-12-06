"""T2.3 - discovery: which data actually exists on this machine right now.

Used by the real-data tests so the report can state facts instead of assumptions: where the unified
dataset is, which PersistentHistoryStore roots exist, and whether a T2.1.4 quasi-static run has produced
one yet.
"""
from __future__ import annotations

import json
from pathlib import Path


def _first_existing(cands) -> str | None:
    for c in cands:
        p = Path(c).expanduser()
        if p.exists():
            return str(p)
    return None


def find_unified_root(hints=("~/experiments/pi05_belief_adapt/unified",
                             "~/adaptive_vla_assembly/experiments/pi05_belief_adapt/unified",
                             "./experiments/pi05_belief_adapt/unified")) -> dict:
    p = _first_existing(hints)
    return {"unified_root": p, "found": p is not None,
            "manifest": (str(Path(p) / "manifest.json") if p else None),
            "n_episode_files": (len(list((Path(p) / "episodes").glob("*.npz"))) if p else 0)}


def _store_root_children(p: Path) -> list:
    """Environment directories of p: a PersistentHistoryStore root's children look exactly like this."""
    return [c for c in sorted(p.glob("*"))
            if c.is_dir() and (c / "manifest.json").exists() and (c / "episodes").is_dir()]


def find_store_roots(roots=("~/results", "~/experiments/pi05_belief_adapt", "results",
                            "experiments/pi05_belief_adapt"), max_depth: int = 3) -> dict:
    """Every directory that IS a PersistentHistoryStore root, searched at most max_depth levels down.

    A store root has environment directories as CHILDREN, each of which has manifest.json plus an
    episodes/ directory. Checking the children - not the directory itself - is what keeps an unrelated
    manifest (the unified dataset's own manifest.json, for example) from being mistaken for a store.
    """
    found = []
    for r in roots:
        base = Path(r).expanduser()
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_dir() or p.name.startswith("."):
                continue
            try:
                depth = len(p.relative_to(base).parts)
            except ValueError:
                continue
            if depth > max_depth:
                continue
            kids = _store_root_children(p)
            if kids:
                found.append({"root": str(p), "environments": [c.name for c in kids],
                              "n_environments": len(kids),
                              "total_bytes": sum(
                                  f.stat().st_size for c in kids for f in c.rglob("*") if f.is_file())})
    # de-duplicate by root
    seen, uniq = set(), []
    for f in found:
        if f["root"] not in seen:
            seen.add(f["root"])
            uniq.append(f)
    return {"n_roots": len(uniq), "roots": uniq,
            "searched": [str(Path(r).expanduser()) for r in roots]}


def find_t2_1_4_quasistatic(hints=("~/results/t2_1_4", "~/experiments/pi05_belief_adapt/t2_1_4",
                                   "results/t2_1_4",
                                   "experiments/pi05_belief_adapt/t2_1_4")) -> dict:
    """Has the T2.1.4 quasi-static clearance run produced a store yet? And what IS there?"""
    present = [str(Path(h).expanduser()) for h in hints if Path(h).expanduser().exists()]
    stores, artifacts = [], []
    for h in present:
        root = Path(h)
        for p in sorted(root.rglob("manifest.json")):
            stores.append(str(p.parent))
        for f in sorted(root.rglob("*")):
            if f.is_file() and f.suffix in (".json", ".csv", ".txt"):
                artifacts.append(str(f))
    mode = None
    for a in artifacts:
        if Path(a).name.startswith("feasibility"):
            try:
                d = json.loads(Path(a).read_text(encoding="utf-8"))
                mode = {"file": a, "mode": d.get("mode"), "ok": d.get("ok"),
                        "stage": d.get("stage")}
            except Exception:                                        # noqa: BLE001
                pass
    return {"search_paths": [str(Path(h).expanduser()) for h in hints],
            "paths_present": present,
            "artifacts_present": artifacts[:10],
            "feasibility_artifact": mode,
            "available": bool(stores),
            "store_roots_found": stores,
            "note": ("the T2.1.4 quasi-static run had not produced a PersistentHistoryStore at the "
                     "time these tests ran" if not stores else "store root(s) found")}
