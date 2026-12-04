#!/usr/bin/env python3
"""Resumable, per-chunk-verified parallel fetch of a gs://openpi-assets checkpoint (or one object).

Design notes, all learned the hard way on this link:
  * one connection gives 68-110 KB/s; many concurrent curl flows scale to ~2-9 MB/s;
  * a single 16 MB range can fail with "OpenSSL SSL_read: connection reset" (curl 56) and must not
    abort the whole download - failures are collected, retried with backoff, and reported;
  * a pre-allocated file has the right size even when its content is garbage, so completeness is
    tracked per 16 MB chunk with a marker file, and every chunk is fetched into a temporary file
    first so a partial transfer can never be written at the target offset;
  * the whole object is finally checked against the size and MD5 that the bucket listing reports
    (a GCS ETag of a non-composite object is its MD5).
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
W = Path.home() / "experiments/pi05_bootstrap"
# PI05-ZERITH-ADAPT-1: allow a different checkpoint prefix / destination / log so the same verified
# downloader can fetch pi05_base into the new workspace without touching the pi05_droid cache.
PREFIX_ARG = os.environ.get("PI05_CKPT_PREFIX", "checkpoints/pi05_droid/")
DEST_ARG = os.environ.get("PI05_CKPT_DEST", str(W / "model_cache"))
LOG = Path(os.environ.get("PI05_CKPT_LOG", str(W / "logs/download_robust.log")))
TMP = Path("/dev/shm/pi05_chunks")
# Under heavy throttling a 16 MB chunk at ~10 KB/s per flow needs far more than the original 600 s
# curl timeout, so chunks started timing out and their retries wasted worker slots.  Both the chunk
# size and the per-chunk timeout are therefore configurable.
CHUNK = int(os.environ.get("PI05_CKPT_CHUNK_MB", "16")) * 1024 * 1024
CURL_TIMEOUT = int(os.environ.get("PI05_CKPT_TIMEOUT_S", "600"))
BASE = "https://storage.googleapis.com"

_lock = threading.Lock()
_done = [0]
_t0 = time.time()


def log(*a):
    msg = "".join(str(x) for x in a)
    with _lock:
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def listing(prefix):
    out, marker = [], ""
    while True:
        url = "%s/%s?prefix=%s&max-keys=1000" % (BASE, BUCKET, urllib.parse.quote(prefix))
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


def fetch_chunk(key, lo, hi, target, tmpdir):
    n = hi - lo + 1
    tmp = tmpdir / ("%s_%d.part" % (hashlib.md5(key.encode()).hexdigest()[:12], lo))
    url = "%s/%s/%s" % (BASE, BUCKET, key)
    last = ""
    for attempt in range(8):
        if tmp.is_file() and tmp.stat().st_size == n:
            break
        r = subprocess.run(["curl", "-sS", "--fail", "--location", "-m", str(CURL_TIMEOUT),
                            "-r", "%d-%d" % (lo, hi), "-o", str(tmp), url],
                           capture_output=True, text=True)
        if r.returncode == 0 and tmp.is_file() and tmp.stat().st_size == n:
            break
        last = "rc=%d %s" % (r.returncode, (r.stderr or "").strip()[:160])
        time.sleep(3 + 4 * attempt)
    else:
        return {"key": key, "lo": lo, "hi": hi, "ok": False, "reason": last}
    # only now write at the target offset: a partial transfer can never corrupt the object
    r = subprocess.run(["dd", "if=%s" % tmp, "of=%s" % target, "bs=1M", "iflag=fullblock",
                        "oflag=seek_bytes", "seek=%d" % lo, "conv=notrunc", "status=none"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {"key": key, "lo": lo, "hi": hi, "ok": False, "reason": "dd: " + r.stderr[:160]}
    Path(str(target) + ".c%d.done" % lo).write_text("ok", encoding="utf-8")
    tmp.unlink(missing_ok=True)
    with _lock:
        _done[0] += n
    return {"key": key, "lo": lo, "hi": hi, "ok": True}


def main():
    only = sys.argv[2] if len(sys.argv) > 2 else None
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    dest = Path(DEST_ARG) / BUCKET
    TMP.mkdir(parents=True, exist_ok=True)
    objs = listing(PREFIX_ARG.rstrip("/") + "/")
    if only:
        objs = [o for o in objs if o["key"].endswith(only)]
    log("=" * 70)
    log("targets=%d workers=%d chunk=%dMB" % (len(objs), workers, CHUNK // 2 ** 20))
    jobs = []
    for o in objs:
        target = dest / o["key"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.stat().st_size != o["size"]:
            with open(target, "wb") as f:
                f.truncate(o["size"])
        lo = 0
        while lo < o["size"]:
            hi = min(lo + CHUNK - 1, o["size"] - 1)
            if not Path(str(target) + ".c%d.done" % lo).is_file():
                jobs.append((o["key"], lo, hi, str(target), TMP))
            else:
                _done[0] += hi - lo + 1
            lo = hi + 1
    total = sum(o["size"] for o in objs)
    log("chunks_to_fetch=%d of %d  bytes_missing=%.2f GB"
        % (len(jobs), sum(max(1, (o["size"] + CHUNK - 1) // CHUNK) for o in objs),
           (total - _done[0]) / 2 ** 30))

    stop = threading.Event()

    def reporter():
        last = 0
        while not stop.wait(20):
            el = time.time() - _t0
            with _lock:
                cur = _done[0]
            if cur != last:
                last = cur
                log("progress %.2f/%.2f GB  %.2f MB/s" % (cur / 2 ** 30, total / 2 ** 30,
                                                          cur / max(el, 1e-9) / 2 ** 20))

    th = threading.Thread(target=reporter, daemon=True)
    th.start()
    fails = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch_chunk, *j) for j in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(futs)):
            res = f.result()
            if not res["ok"]:
                fails.append(res)
                log("FAIL %s [%d-%d] %s" % (res["key"], res["lo"], res["hi"], res["reason"]))
            elif i % 50 == 0:
                log("completed %d/%d chunks" % (i + 1, len(futs)))
    stop.set()
    log("transport finished in %.1f min, failures=%d" % ((time.time() - _t0) / 60, len(fails)))
    rows, bad = [], []
    for o in objs:
        target = dest / o["key"]
        h = hashlib.md5()
        with open(target, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        ok = target.stat().st_size == o["size"] and h.hexdigest() == o["etag"]
        rows.append({"key": o["key"], "size": o["size"], "md5": h.hexdigest(),
                     "etag": o["etag"], "status": "OK" if ok else "MISMATCH"})
        if not ok:
            bad.append(o["key"])
        log("%-9s %s" % (rows[-1]["status"], o["key"]))
        os.utime(target, None)
    log("VERIFY %s files=%d bad=%d" % ("PASS" if not bad else "FAIL", len(objs), len(bad)))
    prev = {}
    sp = Path(os.environ.get("PI05_CKPT_SUMMARY", str(W / "results/download_summary.json")))
    if sp.is_file():
        prev = json.loads(sp.read_text())
    prev.update({"robust_pass": {"n_objects": len(objs), "bad": bad, "verified": not bad,
                                 "rows": rows, "failures": fails,
                                 "elapsed_s": round(time.time() - _t0, 1),
                                 "integrity": "size + MD5 == GCS ETag; per-chunk temp files + "
                                              "markers make the transfer resumable"}})
    prev["verified"] = not bad
    sp.write_text(json.dumps(prev, indent=1), encoding="utf-8")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
