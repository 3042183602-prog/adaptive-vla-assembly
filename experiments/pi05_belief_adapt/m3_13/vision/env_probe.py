#!/usr/bin/env python3
"""Collect non-destructive host/renderer facts for M3.13 vision diagnosis."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


def run(cmd, timeout=10):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd, "rc": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except FileNotFoundError:
        return {"cmd": cmd, "rc": None, "error": "not_found"}
    except subprocess.TimeoutExpired:
        return {"cmd": cmd, "rc": None, "error": f"timeout_{timeout}s"}


def read(path):
    try:
        return Path(path).read_text(errors="replace").strip()
    except Exception as exc:  # noqa: BLE001
        return f"ERROR {exc!r}"


def main():
    facts = {
        "host": os.uname().nodename,
        "kernel": os.uname().release,
        "os_release": read("/etc/os-release"),
        "loadavg": read("/proc/loadavg"),
        "nvidia_proc_version": read("/proc/driver/nvidia/version"),
        "nvidia_sys_module_version": read("/sys/module/nvidia/version"),
        "nvidia_smi": run(["nvidia-smi"], timeout=8),
        "nvidia_smi_query": run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.free", "--format=csv,noheader"], timeout=8),
        "nvidia_libs": {},
        "vulkan": {},
        "tools": {},
        "mesa_packages": {},
        "cuda_env": {k: v for k, v in os.environ.items() if k.startswith(("CUDA", "NVIDIA", "VK_", "LIBGL", "LP_", "GALLIUM", "__GLX"))},
    }
    for pat in ("libcuda.so*", "libnvidia-ml.so*", "libnvidia-eglcore.so*", "libGLX_nvidia.so*", "libEGL_nvidia.so*", "libvulkan.so*"):
        facts["nvidia_libs"][pat] = [str(p) for p in sorted(Path("/usr/lib/x86_64-linux-gnu").glob(pat))]
    icd = Path("/usr/share/vulkan/icd.d")
    facts["vulkan"]["icd_dir"] = str(icd)
    facts["vulkan"]["icd_files"] = {}
    if icd.is_dir():
        for p in sorted(icd.glob("*.json")):
            facts["vulkan"]["icd_files"][p.name] = read(str(p))
    facts["vulkan"]["lvp_library"] = [str(p) for p in sorted(Path("/usr/lib/x86_64-linux-gnu").glob("libvulkan_lvp.so*"))]
    facts["vulkan"]["mesa_dri"] = [str(p) for p in sorted(Path("/usr/lib/x86_64-linux-gnu/dri").glob("*")) if "swrast" in p.name or "llvmpipe" in p.name]
    for tool in ("vulkaninfo", "eglinfo", "glxinfo", "clinfo", "usdrecord", "nvcc"):
        facts["tools"][tool] = shutil.which(tool)
    try:
        pkg_fmt = "-f=" + chr(36) + "{Package} " + chr(36) + "{Version}\n"
        p = subprocess.run(["dpkg-query", "-W", pkg_fmt, "libgl1-mesa-dri", "mesa-vulkan-drivers", "libegl-mesa0", "libglx-mesa0", "libnvidia-gl-595"], capture_output=True, text=True, timeout=10)
        facts["mesa_packages"] = {"rc": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as exc:  # noqa: BLE001
        facts["mesa_packages"] = {"error": repr(exc)}
    facts["display"] = {"DISPLAY": os.environ.get("DISPLAY"), "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY"), "x11_sockets": [str(p) for p in sorted(Path("/tmp/.X11-unix").glob("*"))]}
    # Import-only probes.  These do not initialize a CUDA context or a Kit app.
    probes = {}
    for mod in ("torch", "warp", "newton", "ovrtx", "isaacsim", "isaacsim.sensors.camera", "isaacsim.core.utils.viewports"):
        try:
            m = __import__(mod, fromlist=["*"])
            probes[mod] = {"ok": True, "file": getattr(m, "__file__", None), "version": getattr(m, "__version__", None)}
        except Exception as exc:  # noqa: BLE001
            probes[mod] = {"ok": False, "error": repr(exc)}
    facts["import_probes"] = probes
    print("ENV_FACTS " + json.dumps(facts, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
