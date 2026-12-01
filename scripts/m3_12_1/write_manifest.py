#!/usr/bin/env python3
"""M3.12.1 - SHA-256 manifest for the derived artefacts."""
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
    ap.add_argument("--out", default="data/m3_12_1/SHA256SUMS.txt")
    a = ap.parse_args()
    lines = []
    base = ROOT / "data" / "m3_12_1"
    for stage in ("pilot", "formal"):
        for ep in sorted((base / "raw" / stage).glob("ep_*")):
            if not ep.is_dir():
                continue
            h = hashlib.sha256()
            files = sorted(p for p in ep.rglob("*") if p.is_file())
            for p in files:
                h.update(str(p.relative_to(ep)).encode())
                h.update(sha256(p).encode())
            lines.append("%s  %s  %d files" % (h.hexdigest(), ep.relative_to(ROOT), len(files)))
    for sub in ("raw", "results", "manifests"):
        d = base / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*")):
            if p.is_file() and p.name != "SHA256SUMS.txt":
                lines.append("%s  %s  %d" % (sha256(p), p.relative_to(ROOT), p.stat().st_size))
    out = ROOT / a.out
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("HASHED %d lines -> %s" % (len(lines), out))


if __name__ == "__main__":
    main()
