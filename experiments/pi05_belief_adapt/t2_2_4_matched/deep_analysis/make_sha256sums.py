#!/usr/bin/env python3
"""Write results/t2_2_4/deep/SHA256SUMS.txt over every new deep-analysis artifact."""
from __future__ import annotations

import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DEEP = REPO / "results" / "t2_2_4" / "deep"
CODE = REPO / "experiments" / "pi05_belief_adapt" / "t2_2_4_matched" / "deep_analysis"
REPORT = REPO / "docs" / "T2.2.4_DEEP_ANALYSIS.md"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    paths = []
    for pat in ("*.py", "*.sh", "README.md"):
        paths.extend(sorted(CODE.glob(pat)))
    paths.extend(sorted(DEEP.glob("*.json")))
    paths.extend(sorted(DEEP.glob("*.csv")))
    if REPORT.exists():
        paths.append(REPORT)
    paths = [p for p in paths if p.name != "SHA256SUMS.txt" and "__pycache__" not in p.parts]
    lines = []
    for p in sorted(set(paths)):
        rel = p.relative_to(REPO).as_posix()
        lines.append(f"{sha256(p)}  {rel}")
    out = DEEP / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[sha256] wrote {out.relative_to(REPO)} with {len(lines)} entries")


if __name__ == "__main__":
    main()
