#!/usr/bin/env python3
"""Run the M3.13 vision test matrix.

Each case is a separate child process wrapped in GNU timeout 300.  Logs, commands and
timings are persisted incrementally so another shell can poll progress without touching
a hung process.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import CASES, COMMON_ENV  # noqa: E402

PYTHON = "/home/student4/IsaacLab/env_isaaclab/bin/python"
DEFAULT_CASES = [
    "rtx_camera_baseline",
    "rtx_tiled_camera",
    "rtx_camera_64_fast",
    "rtx_rtl",
    "rtx_path",
    "rtx_verifydrv_off",
    "rtx_noshadow",
    "rtx_enabled_false",
    "rtx_cuda_visible_0",
    "rtx_software_vulkan",
    "rtx_software_gl",
    "rtx_direct_replicator",
    "isaacsim_camera_direct",
    "viewport_capture",
    "newton_warp",
    "newton_warp_nortx",
    "newton_warp_64",
]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES))
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--force-no-cameras", action="store_true")
    args = ap.parse_args()
    names = [s.strip() for s in args.cases.split(",") if s.strip()]
    unknown = [n for n in names if n not in CASES]
    if unknown:
        raise SystemExit(f"unknown cases: {unknown}")
    out_dir = Path(args.out_dir).resolve()
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    manifest_path = logs / "run_manifest.json"
    manifest = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": os.uname().nodename,
        "python": PYTHON,
        "timeout_s": args.timeout,
        "requested": names,
        "cases": [],
    }
    write_json(manifest_path, manifest)
    print("MATRIX_BEGIN " + json.dumps({"cases": names, "out_dir": str(out_dir)}), flush=True)

    for idx, name in enumerate(names, 1):
        case = CASES[name]
        log_path = logs / f"{name}.log"
        cmd_path = logs / f"{name}.cmd.json"
        env = dict(os.environ)
        env.update(COMMON_ENV)
        env.update(case.get("env", {}))
        env["PYTHONUNBUFFERED"] = "1"
        if args.force_no_cameras:
            env["VISION_FORCE_NO_CAMERAS"] = "1"
        cmd = [
            "timeout",
            "--kill-after=15",
            str(args.timeout),
            PYTHON,
            str(HERE / "vision_probe.py"),
            "--case",
            name,
            "--out-dir",
            str(out_dir),
        ]
        meta = {
            "name": name,
            "index": idx,
            "description": case.get("description", ""),
            "command": cmd,
            "command_shell": " ".join(shlex.quote(x) for x in cmd),
            "env_overrides": case.get("env", {}),
            "settings": case.get("settings", {}),
            "force_no_cameras": bool(args.force_no_cameras),
            "log": str(log_path),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        write_json(cmd_path, meta)
        print(f"TEST_BEGIN {idx}/{len(names)} {name}", flush=True)
        t0 = time.time()
        rc = None
        timed_out = False
        try:
            with log_path.open("wb") as fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(HERE),
                    env=env,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                try:
                    rc = proc.wait(timeout=args.timeout + 45)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    rc = proc.wait(timeout=20)
        except Exception as exc:  # noqa: BLE001
            meta["runner_error"] = repr(exc)
        dur = round(time.time() - t0, 3)
        meta.update({"exit_code": rc, "timed_out": timed_out, "duration_s": dur, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        # Parse only machine-readable markers and a small tail; this keeps the manifest useful.
        text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        markers = [ln for ln in text.splitlines() if ln.startswith("PROBE_RESULT ")]
        if markers:
            try:
                parsed = json.loads(markers[-1][len("PROBE_RESULT ") :])
                meta["probe_status"] = parsed.get("status")
                meta["probe_error"] = parsed.get("error")
                meta["pixel_stats"] = parsed.get("pixel_stats")
                meta["frame_count"] = len(parsed.get("frames", []))
            except Exception as exc:  # noqa: BLE001
                meta["parse_error"] = repr(exc)
        meta["log_tail"] = text.splitlines()[-25:]
        manifest["cases"].append(meta)
        write_json(manifest_path, manifest)
        print("TEST_END " + json.dumps({"name": name, "rc": rc, "timeout": timed_out, "duration_s": dur, "probe_status": meta.get("probe_status")}), flush=True)

    manifest["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(manifest_path, manifest)
    print("MATRIX_END " + json.dumps({"n": len(manifest["cases"]), "manifest": str(manifest_path)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
