#!/usr/bin/env python3
"""Prove or disprove Warp JIT/kernel-cache breakage independently of RTX."""

from __future__ import annotations

import json
import traceback


def main():
    out = {}
    try:
        import torch

        a = torch.ones((512, 512), device="cuda:0")
        b = a @ a
        torch.cuda.synchronize()
        out["torch_matmul_sum"] = float(b.sum().item())
    except Exception as exc:  # noqa: BLE001
        out["torch_error"] = repr(exc)
    try:
        import warp as wp

        wp.init()
        wp.set_device("cuda:0")
        out["warp_version"] = getattr(wp, "__version__", None)
        out["warp_device"] = str(wp.get_device())

        @wp.kernel
        def kernel(x: wp.array(dtype=wp.float32), y: wp.array(dtype=wp.float32)):
            i = wp.tid()
            y[i] = x[i] * 2.0 + 1.0

        x = wp.zeros(4096, dtype=wp.float32, device="cuda:0")
        y = wp.zeros(4096, dtype=wp.float32, device="cuda:0")
        wp.launch(kernel, dim=4096, inputs=[x], outputs=[y], device="cuda:0")
        wp.synchronize()
        arr = y.numpy()
        out["warp_launch_ok"] = bool(abs(float(arr[0]) - 1.0) < 1e-6 and abs(float(arr[-1]) - 1.0) < 1e-6)
        out["warp_sample"] = [float(arr[0]), float(arr[-1])]
    except Exception as exc:  # noqa: BLE001
        out["warp_error"] = repr(exc)
        out["warp_traceback"] = traceback.format_exc()
    out["status"] = "PASS" if out.get("torch_matmul_sum") and out.get("warp_launch_ok") else "FAIL"
    print("WARP_SELFTEST " + json.dumps(out))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
