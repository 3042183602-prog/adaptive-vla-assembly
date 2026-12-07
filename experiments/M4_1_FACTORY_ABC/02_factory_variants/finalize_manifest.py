#!/usr/bin/env python3
"""M4.1 Stage 2 - write the SHA256 manifest of every artifact.

Usage:
  python finalize_manifest.py --out-dir <results/M4_1/factory_variants> --code-dir <experiments/.../02_factory_variants>
"""
from __future__ import annotations

import argparse
import json
import os

import variant_common as V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--code-dir", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    code = os.path.abspath(args.code_dir)

    files = []
    for root, dirs, names in os.walk(out):
        dirs.sort()
        for n in sorted(names):
            p = os.path.join(root, n)
            rel = os.path.relpath(p, out)
            if rel in ("SHA256SUMS", "final_manifest.json"):
                continue
            files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": V.sha256_file(p)})
    files.sort(key=lambda r: r["path"])
    with open(os.path.join(out, "SHA256SUMS"), "w", encoding="utf-8") as f:
        for r in files:
            f.write("%s  %s\n" % (r["sha256"], r["path"]))

    code_files = []
    for n in sorted(os.listdir(code)):
        p = os.path.join(code, n)
        if os.path.isfile(p) and (n.endswith(".py") or n.endswith(".sh") or n.endswith(".md")):
            code_files.append({"name": n, "bytes": os.path.getsize(p), "sha256": V.sha256_file(p)})

    def read(name):
        p = os.path.join(out, name)
        return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None

    reg = read("registry.json")
    ver = read("friction_verification.json")
    smoke = read("smoke_ppo.json")
    final = {
        "schema": "m4_1.factory_variants.final_manifest.v1",
        "generated_unix": V.time.time(),
        "code_dir": code,
        "code_files": code_files,
        "registry_sha256": V.sha256_file(os.path.join(out, "registry.json")),
        "env_count": reg["env_count"] if reg else None,
        "splits": reg["splits"] if reg else None,
        "friction_levels": reg["variant_axis"]["levels"] if reg else None,
        "asset_sha256": reg["baseline"]["asset_sha256"] if reg else None,
        "friction_verification_status": ver["overall_status"] if ver else "NOT RUN",
        "smoke_ppo_status": smoke["overall_status"] if smoke else "NOT RUN",
        "artifacts": files,
        "n_artifacts": len(files),
    }
    V.write_json(os.path.join(out, "final_manifest.json"), final)
    print("MANIFEST artifacts=%d code_files=%d" % (len(files), len(code_files)))
    print("STATUS friction_verification=%s smoke_ppo=%s" % (
        final["friction_verification_status"], final["smoke_ppo_status"]))


if __name__ == "__main__":
    main()
