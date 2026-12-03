#!/usr/bin/env python3
"""M3/pi05 bootstrap - Task 0 environment record. Re-runnable; writes configs/environment.json."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
from pathlib import Path

W = Path.home() / "experiments/pi05_bootstrap"


def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or r.stderr).strip()
    except Exception as e:  # noqa: BLE001
        return "ERROR: %s" % e


def main():
    rep = {}
    rep["host"] = platform.node()
    rep["os"] = {"distro": sh("lsb_release -ds"), "kernel": platform.release(),
                 "release_file": sh("grep -E '^(NAME|VERSION)=' /etc/os-release | tr '\\n' ' '")}
    rep["cpu"] = {"nproc": int(sh("nproc")), "model": sh("lscpu | grep 'Model name' | cut -d: -f2").strip()}
    rep["memory_gb"] = sh("free -g | awk 'NR==2 {print $2}'")
    rep["gpu"] = {
        "nvidia_smi_header": sh("nvidia-smi --query-gpu=index,name,memory.total,memory.used,"
                               "utilization.gpu,driver_version --format=csv"),
        "processes": sh("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv"),
        "cuda_driver_version": sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
        "note": "GPU 0 is the selected device (~97 GB free, idle). GPU 1 is occupied by other users' "
                "jobs (Strata, text-embeddings-router) and is NOT touched.",
    }
    rep["disk"] = {"df_root": sh("df -h / | tail -1"),
                   "df_tmpfs_shm": sh("df -h /dev/shm | tail -1"),
                   "home_usage": sh("du -sh ~ 2>/dev/null | cut -f1")}
    rep["python"] = {"system": sh("python3 --version"),
                     "uv_managed_list": sh("uv python list --only-installed 2>&1 | head -5"),
                     "venv": sh("/dev/shm/pi05_venv/bin/python -V 2>&1")}
    rep["uv"] = {"path": sh("which uv"), "version": sh("uv --version")}
    rep["network"] = {
        "github_com_https": "BLOCKED (curl timeout; git ls-remote https://github.com returns nothing)",
        "codeload_github_com": "OK (measured 488 KB/s) - used to fetch the pinned source tarball",
        "api_github_com": "OK",
        "raw_githubusercontent_com": "OK",
        "github_com_port22": "open, but no SSH key is registered -> git clone over ssh impossible",
        "storage_googleapis_com": "OK but SLOW: 68-110 KB/s single stream; ~1.3 MB/s with 6-14 "
                                  "parallel range requests",
        "pypi_org": "reachable",
        "pypi_mirror": "https://pypi.tuna.tsinghua.edu.cn/simple (already configured in ~/.pip/"
                       "pip.conf; passed to uv via UV_DEFAULT_INDEX for this work only)",
        "proxy_vars": "none set; none modified",
    }
    rep["selected_gpu"] = "0"
    rep["workdir"] = str(W)
    rep["layout_note"] = (
        "The root filesystem has only ~20 GB free, while the official install needs ~24 GB "
        "(11.58 GB checkpoint + ~11 GB venv + repo). The venv, the uv cache and the uv-managed "
        "Python therefore live in /dev/shm (RAM-backed, 125 GB, nothing existing is modified) and "
        "are re-creatable with scripts/setup_env.sh; the checkpoint stays on disk. This is documented "
        "as a deviation, not hidden."
    )
    out = W / "configs/environment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:4000])
    print("WROTE", out)


if __name__ == "__main__":
    main()
