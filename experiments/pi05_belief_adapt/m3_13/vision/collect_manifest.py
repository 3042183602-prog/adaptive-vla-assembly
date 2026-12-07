#!/usr/bin/env python3
"""Consolidate per-case metadata and the latest TEST_END result from batch logs."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

OUT = Path("/home/student4/results/m3_13_vla_closed_loop/vision")
LOGS = OUT / "logs"


def main():
    latest = {}
    for p in sorted(LOGS.glob("matrix_*.log"), key=lambda x: x.stat().st_mtime):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("TEST_END "):
                continue
            try:
                d = json.loads(line[len("TEST_END ") :])
                latest[d["name"]] = d
            except Exception:
                pass
    cases = []
    for cmd_path in sorted(LOGS.glob("*.cmd.json")):
        try:
            meta = json.loads(cmd_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        name = meta["name"]
        end = latest.get(name, {})
        text_path = LOGS / f"{name}.log"
        text = text_path.read_text(encoding="utf-8", errors="replace") if text_path.exists() else ""
        parsed = None
        for line in reversed(text.splitlines()):
            if line.startswith("PROBE_RESULT "):
                try:
                    parsed = json.loads(line[len("PROBE_RESULT ") :])
                except Exception:
                    pass
                break
        meta.update(
            {
                "exit_code": end.get("rc"),
                "timed_out": bool(end.get("timeout", False) or end.get("rc") == 124),
                "duration_s": end.get("duration_s"),
                "probe_status": (parsed or {}).get("status") or end.get("probe_status"),
                "probe_error": (parsed or {}).get("error"),
                "pixel_stats": (parsed or {}).get("pixel_stats"),
                "frame_count": len((parsed or {}).get("frames", [])),
                "log": str(text_path),
            }
        )
        cases.append(meta)
    manifest = {
        "started_at": "2026-12-07T01:43:00Z",
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": "shanghai-System-Product-Name",
        "python": "/home/student4/IsaacLab/env_isaaclab/bin/python",
        "timeout_s": 300,
        "note": "Consolidated from all matrix_*.log batches; later TEST_END wins. Cases whose app startup hung have exit_code 124 or null and no PROBE_RESULT.",
        "cases": cases,
    }
    path = LOGS / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("WROTE", path, "cases", len(cases))
    for c in cases:
        print(c["name"], c.get("exit_code"), c.get("probe_status"))


if __name__ == "__main__":
    main()
