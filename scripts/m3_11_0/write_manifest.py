#!/usr/bin/env python3
"""M3.11.0 - SHA-256 manifest.

Raw episodes and model binaries stay out of git (repo discipline).  Individual frames are too
numerous to list one per line, so each episode directory is fingerprinted with a single chained
hash over its sorted (relative path, file hash) list; every other derived artefact gets its own
line.  Re-hashing any episode reproduces its fingerprint exactly.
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


def episode_fingerprint(ep_dir):
    h = hashlib.sha256()
    files = sorted(p for p in ep_dir.rglob("*") if p.is_file())
    for p in files:
        h.update(str(p.relative_to(ep_dir)).encode())
        h.update(sha256(p).encode())
    return h.hexdigest(), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/m3_11_0/SHA256SUMS.txt")
    a = ap.parse_args()
    lines = []
    raw = ROOT / "data" / "m3_11_0" / "raw"
    total_files = 0
    for stage in ("smoke", "pilot", "formal"):
        for ep in sorted((raw / stage).glob("ep_*")):
            if not ep.is_dir():
                continue
            fp, n = episode_fingerprint(ep)
            total_files += n
            lines.append("%s  %s  %d files" % (fp, ep.relative_to(ROOT), n))
    for p in sorted(raw.glob("manifest_*.json")):
        lines.append("%s  %s  %d" % (sha256(p), p.relative_to(ROOT), p.stat().st_size))
    for base in (ROOT / "data" / "m3_11_0" / "results", ROOT / "models" / "m3_11_0"):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in (".npz", ".np", ".pt", ".pth", ".json"):
                lines.append("%s  %s  %d" % (sha256(p), p.relative_to(ROOT), p.stat().st_size))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("HASHED %d lines covering %d raw files -> %s" % (len(lines), total_files, out))


if __name__ == "__main__":
    main()
