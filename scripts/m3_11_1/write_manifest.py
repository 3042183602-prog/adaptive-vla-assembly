#!/usr/bin/env python3
"""M3.11.1 - SHA-256 manifest for everything this stage produced.

Raw simulation data (1.7 GB, M3.11.0) is untouched and is not re-hashed here; M3.11.1 reads it
read-only.  This manifest covers the derived datasets, models, predictions, results and plots.
"""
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
    ap.add_argument("--out", default="data/m3_11_1/SHA256SUMS.txt")
    a = ap.parse_args()
    lines = []
    for base in (ROOT / "data" / "m3_11_1", ROOT / "models" / "m3_11_1"):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS.txt":
                lines.append("%s  %s  %d" % (sha256(p), p.relative_to(ROOT), p.stat().st_size))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("HASHED %d files -> %s" % (len(lines), out))


if __name__ == "__main__":
    main()
