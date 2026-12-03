#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-0 - SHA-256 manifest of everything this stage produced."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

W = Path.home() / "experiments/pi05_zerith_adapter"


def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    lines, counts = [], {}
    for p in sorted(W.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(W)
        if rel.name == "SHA256SUMS.txt" or "__pycache__" in str(rel):
            continue
        lines.append("%s  %s" % (sha(p), rel))
        ext = p.suffix or "noext"
        counts[ext] = counts.get(ext, 0) + 1
    out = W / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    total = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    print("wrote %d hashes to %s (work dir %.1f MB)" % (len(lines), out, total / 2 ** 20))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
