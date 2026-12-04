#!/usr/bin/env python3
"""Final, method-correct verification of the downloaded pi05_base objects.

GCS exposes md5Hash only for simple uploads; objects under CSEK/KMS encryption have no md5Hash and
their ETag is not an MD5, so an MD5 comparison structurally cannot pass for them.  This verifier
asks the JSON API for the authoritative per-object metadata and checks md5Hash when present,
otherwise crc32c, and always checks the size.
"""
from __future__ import annotations

import base64
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

import google_crc32c

W = Path.home() / "experiments/pi05_zerith_workspace"
ROOT = W / "checkpoints/openpi-assets"
PREFIX = "checkpoints/pi05_base/"


def listing(prefix):
    import re
    out, marker = [], ""
    while True:
        url = "https://storage.googleapis.com/openpi-assets?prefix=%s&max-keys=1000" % urllib.parse.quote(prefix)
        if marker:
            url += "&marker=" + urllib.parse.quote(marker)
        x = urllib.request.urlopen(url, timeout=90).read().decode()
        for m in re.finditer(r"<Contents>(.*?)</Contents>", x, re.S):
            b = m.group(1)
            out.append({"key": re.search(r"<Key>([^<]+)</Key>", b).group(1),
                        "size": int(re.search(r"<Size>(\d+)</Size>", b).group(1))})
        if "<IsTruncated>true</IsTruncated>" in x:
            marker = out[-1]["key"]
        else:
            return out


def main():
    objs = listing(PREFIX)
    rows, bad = [], []
    n_md5 = n_crc = 0
    for o in objs:
        url = ("https://storage.googleapis.com/storage/v1/b/openpi-assets/o/%s?fields=size,md5Hash,crc32c"
               % urllib.parse.quote(o["key"], safe=""))
        meta = json.loads(urllib.request.urlopen(url, timeout=60).read())
        p = ROOT / o["key"]
        size = p.stat().st_size if p.is_file() else -1
        if meta.get("md5Hash"):
            h = hashlib.md5()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 22), b""):
                    h.update(b)
            mine = base64.b64encode(h.digest()).decode()
            method, want = "md5", meta["md5Hash"]
            n_md5 += 1
        else:
            c = google_crc32c.Checksum()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 22), b""):
                    c.update(b)
            mine = base64.b64encode(c.digest()).decode()
            method, want = "crc32c", meta["crc32c"]
            n_crc += 1
        ok = (size == int(meta["size"])) and (mine == want)
        rows.append({"key": o["key"], "method": method, "local": mine, "expected": want,
                     "size": size, "expected_size": int(meta["size"]), "ok": ok})
        if not ok:
            bad.append(o["key"])
    total = sum(r["expected_size"] for r in rows)
    rep = {"prefix": PREFIX, "n_objects": len(rows), "total_bytes": total,
           "total_GB": round(total / 2 ** 30, 3), "verified": not bad, "bad": bad,
           "method_counts": {"md5": n_md5, "crc32c": n_crc},
           "note": "crc32c is used for the 6 CSEK objects because GCS publishes no md5Hash for them; "
                   "their ETag is base64 and is not an MD5, which is why the first verification "
                   "falsely reported them as corrupt",
           "rows": rows}
    out = W / "results/download_pi05_base_verification.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("VERIFY %s  objects=%d (md5 %d / crc32c %d)  total %.2f GB  bad=%d"
          % ("PASS" if not bad else "FAIL", len(rows), n_md5, n_crc, total / 2 ** 30, len(bad)))
    print("WROTE", out)


if __name__ == "__main__":
    main()
