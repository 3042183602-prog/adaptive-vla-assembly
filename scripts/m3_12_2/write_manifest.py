#!/usr/bin/env python3
"""M3.12.2 - SHA-256 manifest of everything the stage produced, so results are verifiable."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data" / "m3_12_2"


def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--out", default=str(OUT / "SHA256SUMS.txt"))
    a = ap.parse_args()
    lines = []
    for p in sorted(OUT.rglob("*")):
        if not p.is_file():
            continue
        if p.name == "SHA256SUMS.txt":
            continue
        rel = p.relative_to(ROOT)
        lines.append("%s  %s" % (sha(p), rel))
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    counts = {}
    for ln in lines:
        ext = Path(ln.split("  ", 1)[1]).suffix or "noext"
        counts[ext] = counts.get(ext, 0) + 1
    print("wrote %d hashes to %s" % (len(lines), a.out))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
