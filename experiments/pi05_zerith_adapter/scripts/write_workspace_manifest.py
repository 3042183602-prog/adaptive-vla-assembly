#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-1 - SHA-256 manifest for the workspace (dataset + checkpoints + results)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

W = Path.home() / "experiments/pi05_zerith_workspace"


def sha(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    lines, by_area = [], {}
    for p in sorted(W.rglob("*")):
        if not p.is_file() or p.name in ("SHA256SUMS.txt",):
            continue
        if "__pycache__" in str(p):
            continue
        rel = p.relative_to(W)
        area = rel.parts[0]
        lines.append("%s  %s" % (sha(p), rel))
        a = by_area.setdefault(area, {"files": 0, "bytes": 0})
        a["files"] += 1
        a["bytes"] += p.stat().st_size
    out = W / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = {"n_files": len(lines), "by_area": {k: {"files": v["files"], "GB": round(v["bytes"] / 2 ** 30, 3)}
                                              for k, v in by_area.items()},
           "total_GB": round(sum(v["bytes"] for v in by_area.values()) / 2 ** 30, 3)}
    (W / "results/workspace_manifest_summary.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    print("WROTE", out)


if __name__ == "__main__":
    main()
