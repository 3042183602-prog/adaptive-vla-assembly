#!/usr/bin/env python3
"""Parallel, verified fetch of an official gs://openpi-assets checkpoint into the openpi cache.

WHY THIS EXISTS (all numbers measured on this server, 2026-12-03):
  * the official downloader (openpi/shared/download.py::_download_fsspec) fetches one object at a time
    on one connection: 68-110 KB/s -> ~43 h for the 11.58 GB pi05_droid checkpoint;
  * doing the I/O from Python threads (14 workers, urllib) reached only 0.47 MB/s, because the
    per-flow TCP limit on this link is tiny and Python's read path serialises;
  * many independent curl flows scale almost linearly: 32 flows 4.5 MB/s, 64 flows 8.8 MB/s,
    96 flows 9.6 MB/s.  So the bytes are fetched here as 64 concurrent curl|dd pipelines and placed
    exactly where openpi.shared.download.maybe_download looks for them.

INTEGRITY: every object is checked against the size and MD5 recorded in the bucket listing (the GCS
ETag of a non-composite object is its MD5).  The official API call
(download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")) is still what the inference
script uses; only the transport is different, and the mtimes are set to now so openpi's cache
validity check (> 2025-02-03) accepts the entries.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "openpi-assets"
PREFIX = (sys.argv[1] if len(sys.argv) > 1 else "checkpoints/pi05_droid").rstrip("/") + "/"
DEST = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "experiments/pi05_bootstrap/model_cache"
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 64
CHUNK = 16 * 1024 * 1024
BASE = "https://storage.googleapis.com"
W = Path.home() / "experiments/pi05_bootstrap"
LOG = W / "logs/download.log"

_lock = threading.Lock()
_done = [0]
_t0 = time.time()


def log(*a):
    msg = " ".join(str(x) for x in a)
    with _lock:
        print(time.strftime("%H:%M:%S"), msg, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def listing(prefix):
    out, marker = [], ""
    while True:
        url = f"{BASE}/{BUCKET}?prefix={urllib.parse.quote(prefix)}&max-keys=1000"
        if marker:
            url += "&marker=" + urllib.parse.quote(marker)
        x = urllib.request.urlopen(url, timeout=60).read().decode()
        for m in re.finditer(r"<Contents>(.*?)</Contents>", x, re.S):
            b = m.group(1)
            out.append({"key": re.search(r"<Key>([^<]+)</Key>", b).group(1),
                        "size": int(re.search(r"<Size>(\d+)</Size>", b).group(1)),
                        "etag": re.search(r"<ETag>([^<]+)</ETag>", b).group(1).strip('"')})
        if "<IsTruncated>true</IsTruncated>" in x:
            marker = out[-1]["key"]
        else:
            return out


def get_chunk(key, lo, hi, path):
    url = f"{BASE}/{BUCKET}/{key}"
    cmd = ('set -o pipefail; curl -sS --fail --retry 4 --retry-delay 2 -m 1800 '
           f'-r {lo}-{hi} "{url}" | dd of="{path}" bs=1M iflag=fullblock '
           f'oflag=seek_bytes seek={lo} conv=notrunc status=none')
    r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("chunk %s [%d-%d] failed rc=%d %s" % (key, lo, hi, r.returncode,
                                                                r.stderr.strip()[:200]))
    n = hi - lo + 1
    with _lock:
        _done[0] += n
    return n


def main():
    objs = listing(PREFIX)
    total = sum(o["size"] for o in objs)
    log("=" * 70)
    log("objects=%d total=%.2f GB dest=%s workers=%d chunk=%dMB"
        % (len(objs), total / 2 ** 30, DEST, WORKERS, CHUNK // 2 ** 20))
    jobs, todo = [], []
    for o in objs:
        path = DEST / BUCKET / o["key"]
        path.parent.mkdir(parents=True, exist_ok=True)
        done_marker = path.with_suffix(path.suffix + ".done")
        if done_marker.is_file() and path.is_file():
            log("skip (verified earlier) %s" % o["key"])
            _done[0] += o["size"]
            continue
        if path.is_file():
            path.unlink()          # never trust a truncated pre-allocated file
        with open(path, "wb") as f:
            f.truncate(o["size"])
        todo.append(o)
        if o["size"] <= CHUNK:
            jobs.append((o["key"], 0, o["size"] - 1, str(path)))
        else:
            lo = 0
            while lo < o["size"]:
                hi = min(lo + CHUNK - 1, o["size"] - 1)
                jobs.append((o["key"], lo, hi, str(path)))
                lo = hi + 1
    log("chunks=%d files_to_fetch=%d" % (len(jobs), len(todo)))
    last = [0.0]

    def prog():
        now = time.time()
        if now - last[0] > 20:
            last[0] = now
            el = now - _t0
            log("progress %.2f/%.2f GB  %.2f MB/s  eta %.1f min"
                % (_done[0] / 2 ** 30, total / 2 ** 30, _done[0] / max(el, 1e-9) / 2 ** 20,
                   (total - _done[0]) / max(_done[0] / max(el, 1e-9), 1) / 60))

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(get_chunk, *j): j for j in jobs}
        pending = set(futs)
        while pending:
            done, pending = concurrent.futures.wait(pending, timeout=5)
            for f in done:
                f.result()
            prog()
    log("transport done in %.1f min, verifying sizes and MD5 ..." % ((time.time() - _t0) / 60))
    bad = []
    for o in objs:
        path = DEST / BUCKET / o["key"]
        h = hashlib.md5()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        size_ok = path.stat().st_size == o["size"]
        md5_ok = h.hexdigest() == o["etag"]
        if size_ok and md5_ok:
            path.with_suffix(path.suffix + ".done").write_text(h.hexdigest(), encoding="utf-8")
        else:
            bad.append(o["key"])
        os.utime(path, None)
        log("%-9s %-72s size=%d/%d md5=%s" % ("OK" if (size_ok and md5_ok) else "MISMATCH",
                                              o["key"], path.stat().st_size, o["size"],
                                              h.hexdigest()[:12]))
    el = time.time() - _t0
    verdict = "PASS" if not bad else "FAIL"
    log("VERIFY %s files=%d bad=%d total=%.2f GB in %.1f min (mean %.2f MB/s)"
        % (verdict, len(objs), len(bad), total / 2 ** 30, el / 60, total / el / 2 ** 20))
    summary = {"bucket": BUCKET, "prefix": PREFIX, "n_objects": len(objs), "total_bytes": total,
               "total_gb": round(total / 2 ** 30, 3), "workers": WORKERS,
               "chunk_bytes": CHUNK, "elapsed_s": round(el, 1),
               "mean_MBps": round(total / el / 2 ** 20, 2),
               "verified": not bad, "bad": bad,
               "dest": str(DEST / BUCKET / PREFIX.rstrip("/")), "objects": objs,
               "integrity": "size + MD5 == GCS ETag for every object"}
    out = W / "results/download_summary.json"
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log("WROTE %s" % out)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
