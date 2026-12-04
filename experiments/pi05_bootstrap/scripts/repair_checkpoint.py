#!/usr/bin/env python3
"""Verify a checkpoint object chunk-by-chunk against the bucket and repair only the bad chunks.

Built after the resume logic declared a download complete while 6 objects still failed their MD5.
Markers alone cannot be trusted, so this compares the on-disk bytes of every chunk with a freshly
fetched copy and rewrites only the chunks that differ, then re-checks the object MD5.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "openpi-assets"
W = Path(os.environ.get("PI05_CKPT_DEST", str(Path.home() / "experiments/pi05_zerith_workspace/checkpoints")))
SRC = W / BUCKET
PREFIX = os.environ.get("PI05_CKPT_PREFIX", "checkpoints/pi05_base/")
CHUNK = int(os.environ.get("PI05_CKPT_CHUNK_MB", "4")) * 1024 * 1024
TMP = Path("/dev/shm/pi05_repair")
LOG = Path(os.environ.get("PI05_CKPT_LOG", str(Path.home() / "experiments/pi05_zerith_workspace/logs/repair.log")))
BASE = "https://storage.googleapis.com"
log_lock = __import__("threading").Lock()


def log(*a):
    with log_lock:
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def listing(prefix):
    out, marker = [], ""
    while True:
        url = "%s/%s?prefix=%s&max-keys=1000" % (BASE, BUCKET, urllib.parse.quote(prefix))
        if marker:
            url += "&marker=" + urllib.parse.quote(marker)
        x = urllib.request.urlopen(url, timeout=90).read().decode()
        for m in re.finditer(r"<Contents>(.*?)</Contents>", x, re.S):
            b = m.group(1)
            out.append({"key": re.search(r"<Key>([^<]+)</Key>", b).group(1),
                        "size": int(re.search(r"<Size>(\d+)</Size>", b).group(1)),
                        "etag": re.search(r"<ETag>([^<]+)</ETag>", b).group(1).strip('"')})
        if "<IsTruncated>true</IsTruncated>" in x:
            marker = out[-1]["key"]
        else:
            return out


def md5_file(p, size=None):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def check_chunk(o, lo, hi, tmpdir):
    n = hi - lo + 1
    url = "%s/%s/%s" % (BASE, BUCKET, o["key"])
    tmp = tmpdir / ("%s_%d.part" % (hashlib.md5(o["key"].encode()).hexdigest()[:12], lo))
    for attempt in range(6):
        r = subprocess.run(["curl", "-sS", "--fail", "--location", "-m", "1800",
                            "-r", "%d-%d" % (lo, hi), "-o", str(tmp), url],
                           capture_output=True, text=True)
        if r.returncode == 0 and tmp.is_file() and tmp.stat().st_size == n:
            break
    else:
        return {"key": o["key"], "lo": lo, "status": "fetch_failed"}
    target = SRC / o["key"]
    with open(target, "rb") as f:
        f.seek(lo)
        have = f.read(n)
    with open(tmp, "rb") as f:
        want = f.read()
    tmp.unlink(missing_ok=True)
    if have == want:
        return {"key": o["key"], "lo": lo, "status": "ok"}
    with open(target, "r+b") as f:
        f.seek(lo)
        f.write(want)
    return {"key": o["key"], "lo": lo, "status": "repaired"}


def main():
    only = sys.argv[1:] or None
    TMP.mkdir(parents=True, exist_ok=True)
    objs = listing(PREFIX.rstrip("/") + "/")
    if only:
        objs = [o for o in objs if any(o["key"].endswith(s) for s in only)]
    log("=" * 70)
    log("objects=%d chunk=%dMB dest=%s" % (len(objs), CHUNK // 2 ** 20, SRC))
    total_repaired = 0
    results = []
    for o in objs:
        target = SRC / o["key"]
        if not target.is_file() or target.stat().st_size != o["size"]:
            log("MISSING/SHORT %s" % o["key"])
            results.append({"key": o["key"], "status": "missing"})
            continue
        jobs = [(o, lo, min(lo + CHUNK - 1, o["size"] - 1), TMP) for lo in range(0, o["size"], CHUNK)]
        bad = []
        with ThreadPoolExecutor(max_workers=int(os.environ.get("REPAIR_WORKERS", "48"))) as ex:
            for res in ex.map(lambda j: check_chunk(*j), jobs):
                if res["status"] != "ok":
                    bad.append(res)
        md5 = md5_file(target)
        ok = md5 == o["etag"]
        nrep = sum(1 for b in bad if b["status"] == "repaired")
        total_repaired += nrep
        log("%-9s %s  chunks=%d repaired=%d failed=%d md5=%s/%s"
            % ("OK" if ok else "MISMATCH", o["key"][-40:], len(jobs), nrep,
               sum(1 for b in bad if b["status"] == "fetch_failed"), md5[:12], o["etag"][:12]))
        results.append({"key": o["key"], "chunks": len(jobs), "repaired": nrep,
                        "failed": sum(1 for b in bad if b["status"] == "fetch_failed"),
                        "md5": md5, "etag": o["etag"], "ok": ok})
    allok = all(r.get("ok") for r in results)
    log("RESULT %s  objects=%d repaired_chunks=%d" % ("PASS" if allok else "FAIL", len(results),
                                                      total_repaired))
    out = Path(os.environ.get("PI05_CKPT_SUMMARY", str(Path.home() /
              "experiments/pi05_zerith_workspace/results/repair_summary.json")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "repaired_chunks": total_repaired,
                               "pass": allok}, indent=1), encoding="utf-8")
    log("WROTE %s" % out)
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
