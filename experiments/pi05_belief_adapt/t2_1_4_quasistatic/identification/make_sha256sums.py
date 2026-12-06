#!/usr/bin/env python3
"""Regenerate results/t2_1_4/identification/SHA256SUMS.txt.

Covers every new analysis script, result artifact, plot and the report.
Paths are relative to the repository root so the file can be checked with
sha256sum -c results/t2_1_4/identification/SHA256SUMS.txt from the root.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import common as C

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    files = []
    for pat in ("*.py", "*.sh", "README.md"):
        files.extend(sorted(HERE.glob(pat)))
    files.extend(
        sorted(
            p
            for p in C.OUT_DIR.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS.txt" and "__pycache__" not in p.parts
        )
    )
    report = REPO / "docs" / "T2.1.4_IDENTIFICATION_REPORT.md"
    if report.exists():
        files.append(report)
    unique = sorted({p.resolve() for p in files})
    lines = []
    for p in unique:
        rel = p.relative_to(REPO)
        lines.append(f"{sha(p)}  {rel}")
    out = C.OUT_DIR / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} with {len(lines)} entries")


if __name__ == "__main__":
    main()
