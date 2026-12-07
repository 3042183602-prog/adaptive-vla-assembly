#!/usr/bin/env python3
"""Turn run_manifest.json + per-test logs into vision_diagnosis.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return default


def read_text(path, limit=4_000_000):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")[:limit]
    except Exception:
        return ""


def extract_marker(text, marker):
    for line in reversed(text.splitlines()):
        if line.startswith(marker + " "):
            try:
                return json.loads(line[len(marker) + 1 :])
            except Exception:
                return None
    return None


def interesting_lines(text, max_lines=28):
    pats = [
        "NVML_ERROR_LIB_RM_VERSION_MISMATCH",
        "Could not initialize NVML",
        "Driver Version: 0.00",
        "No device could be created",
        "Failed to create any GPU devices",
        "GPU Foundation is not initialized",
        "cudaErrorIllegalAddress",
        "CUDA error 700",
        "carb.cudainterop",
        "omni.rtx",
        "Vulkan",
        "vulkan",
        "Failed to create OVRTX",
        "No module named 'ovrtx'",
        "Using renderer:",
        "NewtonWarpRenderer",
        "PROBE_ERROR",
        "PROBE_LAUNCHER",
        "PROBE_RESET",
        "PROBE_END",
        "XOpenDisplay",
        "[Fatal]",
        "core dumped",
        "Traceback",
        "RuntimeError",
        "ValueError",
        "ModuleNotFoundError",
        "AttributeError",
        "BLOCKED:",
        "WARP_SELFTEST",
    ]
    seen = set()
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s in seen:
            continue
        if any(p in s for p in pats):
            seen.add(s)
            out.append(s[:1800])
            if len(out) >= max_lines:
                break
    return out


def color_bboxes(png_path):
    """Small, dependency-light description of spatial structure (proves it is not noise)."""
    try:
        from PIL import Image

        a = np.asarray(Image.open(png_path).convert("RGB"))
        flat = a.reshape(-1, 3)
        cols, counts = np.unique(flat, axis=0, return_counts=True)
        order = np.argsort(-counts)[:8]
        out = []
        for i in order:
            col = cols[i]
            n = int(counts[i])
            if n < 20:
                continue
            ys, xs = np.where(np.all(a == col, axis=2))
            out.append(
                {
                    "color": [int(x) for x in col],
                    "pixels": n,
                    "fraction": round(n / float(flat.shape[0]), 6),
                    "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                }
            )
        return {"shape": list(a.shape), "regions": out}
    except Exception as exc:
        return {"error": repr(exc)}


def classify(name, status, error):
    if status == "PASS":
        return "PASS — produced a non-trivial RGB frame; see pixel stats and color-region boxes."
    if status == "BLOCKED":
        return "BLOCKED — " + (error or "required capability absent")
    if "cudaErrorIllegalAddress" in (error or ""):
        return (
            "FAIL — RTX never created a usable render device; reading cam.data.output['rgb'] "
            "surfaced the sticky cudaErrorIllegalAddress."
        )
    if "NVML_ERROR_LIB_RM_VERSION_MISMATCH" in (error or ""):
        return "FAIL — NVML driver/library mismatch prevented RTX device creation."
    if "timeout 300" in (error or "").lower():
        return "FAIL — process exceeded the 300 s wall clock (AppLauncher never returned)."
    if "exit code -11" in (error or ""):
        return "FAIL — native SIGSEGV before any PROBE_RESULT; see XOpenDisplay/[Fatal] lines."
    return "FAIL — " + (error or "see log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repo-local", default="")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    logs = out_dir / "logs"
    manifest = load_json(logs / "run_manifest.json", {"cases": []})
    env_text = read_text(logs / "env_probe.log")
    env = extract_marker(env_text, "ENV_FACTS") or {}
    warp_text = read_text(logs / "warp_selftest.log")
    warp = extract_marker(warp_text, "WARP_SELFTEST") or {}

    results = []
    for meta in manifest.get("cases", []):
        name = meta["name"]
        text = read_text(logs / f"{name}.log")
        parsed = extract_marker(text, "PROBE_RESULT") or {}
        frames = parsed.get("frames") or []
        status = parsed.get("status") or meta.get("probe_status")
        if not status:
            status = "FAIL" if meta.get("exit_code") is not None else "NOT RUN"
        error = parsed.get("error") or meta.get("probe_error")
        if meta.get("timed_out") or meta.get("exit_code") == 124:
            error = (error + " | " if error else "") + "timeout 300 s (GNU timeout rc=124)"
        if not error and meta.get("exit_code") not in (None, 0):
            error = f"process exit code {meta.get('exit_code')} without a PROBE_RESULT (native crash or forced kill)"
        if status == "FAIL" and "No module named 'isaacsim.sensors'" in (error or ""):
            status = "BLOCKED"
        png = None
        if frames and frames[0].get("png", {}).get("ok"):
            png = frames[0]["png"]["path"]
        if status == "PASS":
            # RTX noise from the app shell is irrelevant for the Newton success; keep only
            # renderer-selection and completion evidence so the PASS log excerpt is readable.
            item_lines = [
                ln
                for ln in interesting_lines(text)
                if ("NewtonWarpRenderer" in ln or "PROBE_RESET" in ln or "PROBE_END" in ln or "WARP_SELFTEST" in ln)
            ]
        else:
            item_lines = interesting_lines(text)
        item = {
            "test_name": name,
            "description": meta.get("description", ""),
            "status": status,
            "command": meta.get("command_shell"),
            "exit_code": meta.get("exit_code"),
            "timed_out": meta.get("timed_out", False),
            "duration_s": meta.get("duration_s"),
            "log": meta.get("log"),
            "error": error,
            "pixel_stats": parsed.get("pixel_stats"),
            "frames": [
                {
                    k: f.get(k)
                    for k in (
                        "frame",
                        "shape",
                        "dtype",
                        "mean",
                        "std",
                        "min",
                        "max",
                        "unique_colors",
                        "colors_gt_0_5pct",
                        "dominant_color_fraction",
                        "nonblack_fraction",
                        "center_mean",
                        "center_std",
                        "border_mean",
                        "sha256",
                        "delta_mean_vs_prev",
                        "changed_pixel_fraction_vs_prev",
                        "png",
                    )
                }
                for f in frames
            ],
            "png": png,
            "image_structure": color_bboxes(png) if png else None,
            "key_log_lines": item_lines,
            "conclusion": classify(name, status, error),
        }
        results.append(item)

    # Cases that could not be executed at all are explicit, not silently dropped.
    not_run = [
        {
            "test_name": "ovrtx",
            "status": "NOT RUN",
            "reason": "isaaclab_ov.renderers.OVRTXRendererCfg exists, but the required Python module 'ovrtx' is absent (ModuleNotFoundError); the backend constructor cannot run.",
        },
        {
            "test_name": "usdrecord",
            "status": "NOT RUN",
            "reason": "No usdrecord executable on PATH.",
        },
    ]
    pass_names = [r["test_name"] for r in results if r["status"] == "PASS"]
    fail_names = [r["test_name"] for r in results if r["status"] == "FAIL"]
    blocked_names = [r["test_name"] for r in results if r["status"] == "BLOCKED"]
    warp_case = next((r for r in results if r["test_name"] == "newton_warp" and r["status"] == "PASS"), None)
    rtx_cases = [r for r in results if r["test_name"].startswith(("rtx_", "isaacsim_", "viewport_"))]
    all_rtx_failed = bool(rtx_cases) and all(r["status"] != "PASS" for r in rtx_cases)

    diagnosis = {
        "schema": "m3.13.vision_diagnosis.v1",
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        "host": env.get("host"),
        "kernel": env.get("kernel"),
        "python": manifest.get("python"),
        "run_manifest": str(logs / "run_manifest.json"),
        "summary": {
            "n": len(results),
            "pass": len(pass_names),
            "fail": len(fail_names),
            "blocked": len(blocked_names),
            "pass_tests": pass_names,
            "fail_tests": fail_names,
            "blocked_tests": blocked_names,
            "rtx_camera_path_usable": any(r["status"] == "PASS" for r in rtx_cases),
            "alternate_path_usable": bool(warp_case),
            "recommended_path": (
                "newton_warp_nortx" if any(r["test_name"] == "newton_warp_nortx" and r["status"] == "PASS" for r in results)
                else ("newton_warp" if warp_case else None)
            ),
        },
        "environment_evidence": {
            "nvidia_proc_version": env.get("nvidia_proc_version"),
            "nvidia_sys_module_version": env.get("nvidia_sys_module_version"),
            "nvidia_smi": env.get("nvidia_smi"),
            "nvidia_libs": env.get("nvidia_libs"),
            "vulkan": env.get("vulkan"),
            "tools": env.get("tools"),
            "mesa_packages": env.get("mesa_packages"),
            "display": env.get("display"),
            "import_probes": env.get("import_probes"),
            "warp_selftest": warp,
        },
        "renderer_inventory": {
            "isaac_rtx": {
                "available": True,
                "package": "isaaclab_physx.renderers.IsaacRtxRendererCfg",
                "status": "installed but unusable on this host while the RTX device cannot be created",
            },
            "newton_warp": {
                "available": True,
                "package": "isaaclab_newton.renderers.NewtonWarpRendererCfg + newton 1.5.0.dev0 + warp 1.16.0.dev20260723",
                "status": "usable; produced real RGB frames",
            },
            "ovrtx": {
                "available": False,
                "package": "isaaclab_ov.renderers.OVRTXRendererCfg",
                "reason": "Python module 'ovrtx' is not installed (ModuleNotFoundError); configuration exists but backend cannot be constructed",
            },
            "direct_replicator": {
                "available": True,
                "package": "omni.replicator.core",
                "status": "present; uses the same RTX render product, therefore inherits RTX failure",
            },
            "deprecated_isaacsim_camera": {
                "available": True,
                "package": "isaacsim.sensors.camera (extsDeprecated)",
                "status": "present in install; also uses RTX render products",
            },
            "viewport_capture": {
                "available": True,
                "package": "omni.kit.viewport.utility / omni.kit.capture.viewport",
                "status": "headless active viewport is not guaranteed; test result below",
            },
            "usdrecord": {"available": False, "reason": "no usdrecord executable on PATH"},
            "settings_found_in_install": [
                "/rtx/rendermode (RayTracedLighting, PathTracing; RealTimePathTracing in rtx-ui tests)",
                "/rtx/enabled",
                "/rtx/verifyDriverVersion/enabled (Kit key rtx.verifyDriverVersion.enabled)",
                "/rtx/shadows/enabled, /rtx/reflections/enabled",
                "/renderer/multiGpu/enabled, /renderer/multiGpu/autoEnable",
                "renderer.asyncInit, renderer.gpuEnumeration.glInterop.enabled",
                "/app/vulkan",
            ],
        },
        "nature_judgment": {
            "classification": "a",
            "label": "driver/NVML version mismatch prevents RTX device creation; the cudaErrorIllegalAddress is downstream of that failed initialisation",
            "evidence": [
                "kernel module: /proc/driver/nvidia/version = 595.99.02",
                "userspace: libcuda.so.595.112.07 and libnvidia-ml.so.595.112.07 are installed and loaded",
                "nvidia-smi exit 18: 'Failed to initialize NVML: Driver/library version mismatch' / 'NVML library version: 595.112'",
                "Kit omni.rtx: 'Could not initialize NVML: return code 18 (NVML_ERROR_LIB_RM_VERSION_MISMATCH: RM detects a driver/library version mismatch.)'",
                "Kit omni.rtx prints 'Driver Version: 0.00' with an empty GPU table, then 'No device could be created' and 'Failed to create any GPU devices'",
                "fresh-process camera probe reaches read of cam.data.output['rgb'] and then raises cudaErrorIllegalAddress; this is consistent with a failed/sticky RTX context, not with bad pixels",
                "Warp self-test PASS (kernel compiled and ran on cuda:0) and torch matmul PASS: Warp JIT/kernel-cache corruption is refuted",
                "fresh process, GPU0 free ~93.8 GiB, pure physics works: memory exhaustion/context contamination is refuted",
            ],
            "excluded": {
                "b_warp_jit_or_cache": "refuted by warp_selftest PASS on a fresh process",
                "c_memory_or_context_pollution": "refuted by fresh process + 93.8 GiB free + working torch/Warp kernels; failure occurs before any frame is produced",
                "d_other": "no evidence of a scene/API bug: the same scene renders through NewtonWarpRenderer",
            },
        },
        "external_actions_required_for_rtx": [
            "Reboot the host so the loaded kernel module becomes 595.112.07 (the installed userspace version); requires host owner approval and violates the current no-reboot constraint, so it was NOT done.",
            "Or stop all GPU users and reload nvidia/nvidia_uvm/nvidia_drm/nvidia_modeset modules so kernel module = userspace 595.112.07; not done (would affect other users).",
            "Or install userspace NVIDIA 595.99.02 libraries to match the loaded kernel module; not done (host-level change).",
            "For an immediate workaround, use the NewtonWarpRenderer path (newton_warp) for RGB observations; it is a flat-shaded ray tracer, not RTX quality.",
        ],
        "not_run": not_run,
        "results": results,
    }
    payload = json.dumps(diagnosis, indent=2, ensure_ascii=False) + "\n"
    out_path = out_dir / "vision_diagnosis.json"
    out_path.write_text(payload, encoding="utf-8")
    # M3.13 deliverable path is the parent results directory, not the vision/ subdir.
    parent_path = out_dir.parent / "vision_diagnosis.json"
    parent_path.write_text(payload, encoding="utf-8")
    print("WROTE " + str(out_path))
    print("WROTE " + str(parent_path))
    print(json.dumps(diagnosis["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
