"""T2.3 - tiny test harness shared by the synthetic and the real-data test files.

Every test writes one JSON file into results/t2_3/tests/ and prints a single PASS/FAIL line, so a run can
be read without trusting the summary.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import _paths  # noqa: F401

RESULTS_DIR = _paths.RESULT_ROOT / "results" / "t2_3" / "tests"


def write(name: str, rec: dict, out_dir: Path | None = None) -> dict:
    d = Path(out_dir or RESULTS_DIR)
    d.mkdir(parents=True, exist_ok=True)
    (d / (name + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(("PASS " if rec.get("pass") else "FAIL ") + name + "  " +
          json.dumps(rec.get("detail", {}))[:200], flush=True)
    return rec


def np_to_json(obj):
    """Make a result JSON-serialisable (numpy -> python, NaN -> null)."""
    if isinstance(obj, dict):
        return {str(k): np_to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [np_to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return np_to_json(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, float):
        return None if obj != obj or obj in (float("inf"), float("-inf")) else obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def summary(milestone: str, tag: str, recs: dict, extra: dict | None = None) -> dict:
    out = {"milestone": milestone, "tag": tag, "n": len(recs),
           "n_pass": sum(1 for v in recs.values() if v.get("pass")),
           "tests": {k: bool(v.get("pass")) for k, v in recs.items()}}
    if extra:
        out.update(extra)
    return out
