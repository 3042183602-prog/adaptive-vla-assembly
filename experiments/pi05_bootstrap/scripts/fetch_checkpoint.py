#!/usr/bin/env python3
"""Parallel, verified fetch of an official gs://openpi-assets checkpoint into the openpi cache.

WHY THIS EXISTS: the official downloader (openpi/shared/download.py::_download_fsspec) fetches one
object at a time over a single connection. Measured on this server that is 68-110 KB/s, i.e. ~43 h for
the 11.58 GB pi05_droid checkpoint. Six concurrent range requests measured ~1.3 MB/s aggregate, so
the bytes are fetched here with N parallel range requests and then placed exactly where
openpi.shared.download.maybe_download expects them, with mtimes set to now so the official cache
validity check (> 2025-02-03) accepts them. The official API call is still used at inference time;
only the transport is different. Every object is verified byte-for-byte against the size and the
MD5 recorded in the bucket listing (GCS ETag of a non-composite object is its MD5).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

BUCKET = "openpi-assets"
# NOTE: the trailing slash matters. "checkpoints/pi05_droid" also matches pi05_droid_finetune and
# returns 46 objects / 23.16 GB; "checkpoints/pi05_droid/" returns exactly the 20 objects / 11.58 GB
# of the DROID-finetuned checkpoint.
PREFIX = (sys.argv[1] if len(sys.argv) > 1 else "checkpoints/pi05_droid").rstrip("/") + "/"
DEST = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "experiments/pi05_bootstrap/model_cache"
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
CHUNK = 64 * 1024 * 1024
BASE = "https://storage.googleapis.com"

_lock = threading.Lock()
_done = [0]
_t0 = time.time()
_log = Path.home() / "experiments/pi05_bootstrap/logs/download.log"


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(time.strftime("%H:%M:%S"), msg, flush=True)
    with open(_log, "a", encoding="utf-8") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def listing(prefix):
    out, marker = [], ""
    while True:
        url = f"{BASE}/{BUCKET}?prefix={prefix}&max-keys=1000"
        if marker:
            url += "&marker=" + urllib.parse.quote(marker)
        x = urllib.request.urlopen(url, timeout=60).read().decode()
        for m in re.finditer(r"<Contents>(.*?)</Contents>", x, re.S):
            body = m.group(1)
            key = re.search(r"<Key>([^<]+)</Key>", body).group(1)
            size = int(re.search(r"<Size>(\d+)</Size>", body).group(1))
            etag = re.search(r"<ETag>([^<]+)</ETag>", body).group(1).strip('"')
            out.append({"key": key, "size": size, "etag": etag})
        if "<IsTruncated>true</IsTruncated>" in x:
            marker = out[-1]["key"]
        else:
            break
    return out


def fetch_chunk(key, off, end, path):
    url = f"{BASE}/{BUCKET}/{key}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={off}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != end - off + 1:
                raise IOError("short read %d != %d" % (len(data), end - off + 1))
            with open(path, "r+b") as f:
                f.seek(off)
                f.write(data)
            with _lock:
                _done[0] += len(data)
                if _done[0] % (256 * 1024 * 1024) < len(data):
                    el = time.time() - _t0
                    log("progress %.2f GB  %.2f MB/s  elapsed %.1f min"
                        % (_done[0] / 2 ** 30, _done[0] / el / 2 ** 20, el / 60))
            return len(data)
        except Exception as e:  # noqa: BLE001
            log("retry %d %s [%d-%d]: %s" % (attempt + 1, key, off, end, e))
            time.sleep(2 + 3 * attempt)
    raise RuntimeError("failed chunk %s %d-%d" % (key, off, end))


def main():
    objs = listing(PREFIX)
    total = sum(o["size"] for o in objs)
    log("objects=%d total=%.2f GB dest=%s workers=%d" % (len(objs), total / 2 ** 30, DEST, WORKERS))
    t_start = time.time()
    jobs = []
    for o in objs:
        rel = o["key"]
        path = DEST / BUCKET / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size == o["size"]:
            log("skip (present) %s" % rel)
            continue
        with open(path, "wb") as f:
            f.truncate(o["size"])
        if o["size"] <= CHUNK:
            jobs.append((o["key"], 0, o["size"] - 1, str(path)))
        else:
            off = 0
            while off < o["size"]:
                end = min(off + CHUNK - 1, o["size"] - 1)
                jobs.append((o["key"], off, end, str(path)))
                off = end + 1
    log("chunks=%d" % len(jobs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch_chunk, *j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            f.result()
    log("transport done in %.1f min, verifying ..." % ((time.time() - t_start) / 60))
    bad = []
    for o in objs:
        path = DEST / BUCKET / o["key"]
        size = path.stat().st_size
        h = hashlib.md5()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        ok = (size == o["size"])
        md5_ok = (h.hexdigest() == o["etag"])
        os.utime(path, None)  # mtime now, so openpi's cache-validity check accepts it
        status = "OK" if (ok and md5_ok) else "MISMATCH"
        if not (ok and md5_ok):
            bad.append(o["key"])
        log("%-9s %s  size=%d/%d md5=%s/%s" % (status, o["key"], size, o["size"],
                                               h.hexdigest()[:12], o["etag"][:12]))
    el = time.time() - t_start
    log("VERIFY %s  files=%d bad=%d  %.2f GB in %.1f min (%.2f MB/s)"
        % ("PASS" if not bad else "FAIL", len(objs), len(bad), total / 2 ** 30, el / 60,
           total / el / 2 ** 20))
    summary = {"prefix": PREFIX, "bucket": BUCKET, "n_objects": len(objs),
               "total_bytes": total, "total_gb": total / 2 ** 30,
               "workers": WORKERS, "elapsed_s": el, "bad": bad,
               "verified": not bad, "dest": str(DEST / BUCKET / PREFIX),
               "objects": objs}
    out = Path.home() / "experiments/pi05_bootstrap/results/download_summary.json"
    out.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log("WROTE %s" % out)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
