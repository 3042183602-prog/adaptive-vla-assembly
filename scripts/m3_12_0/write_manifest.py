#!/usr/bin/env python3
"""M3.12.0-F - SHA-256 manifest for the derived frequency-analysis artefacts."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent


def sha256(p, chunk=1 << 20):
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
    ap.add_argument("--out", default="data/m3_12_0/SHA256SUMS.txt")
    a = ap.parse_args()
    lines = []
    for p in sorted((ROOT / "data" / "m3_12_0").rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            lines.append("%s  %s  %d" % (sha256(p), p.relative_to(ROOT), p.stat().st_size))
    out = ROOT / a.out
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("HASHED %d files -> %s" % (len(lines), out))


if __name__ == "__main__":
    main()
