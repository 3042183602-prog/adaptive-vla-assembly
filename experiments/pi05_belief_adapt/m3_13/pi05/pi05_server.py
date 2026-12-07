#!/usr/bin/env python3
"""M3.13 - persistent A1 (pi05+LoRA) inference server.

Why a separate process: on m361-lab the Isaac Sim interpreter (env_isaaclab, cp312) and the
JAX interpreter (/dev/shm/pi05_venv, cp311) are disjoint virtualenvs and neither can import the
other's stack.  The model therefore lives in its own long-lived process and serves action chunks
over a localhost TCP socket.  The simulator process pays only a socket round trip per control
step, so the loop is still online: a fresh chunk is produced from the CURRENT state and the
CURRENT image every step.

Protocol (both directions): 8-byte big-endian length, then UTF-8 JSON.
Request  {"state30": [30 floats], "img_a_png_b64": str, "img_b_png_b64": str,
          "prompt": str|null, "noise_key": int|null}
Response {"ok": true, "model_actions_32": [[32 floats] x 15], "env_actions_6": [[6 floats] x 15],
          "infer_seconds": float, "compile_seconds": float|null}
       or {"ok": false, "error": str}

    python pi05_server.py --port 47811 [--host 127.0.0.1]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pi05_common as C  # noqa: E402
import pi05_decode as D  # noqa: E402


def read_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(conn):
    hdr = read_exact(conn, 8)
    if hdr is None:
        return None
    (n,) = struct.unpack(">Q", hdr)
    body = read_exact(conn, n)
    if body is None:
        return None
    return json.loads(body.decode("utf-8"))


def send_msg(conn, obj):
    body = json.dumps(obj, default=str).encode("utf-8")
    conn.sendall(struct.pack(">Q", len(body)) + body)


def png_to_rgb(b64):
    from PIL import Image

    return np.ascontiguousarray(np.asarray(
        Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"), dtype=np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=47811)
    ap.add_argument("--ready-file", default="")
    ap.add_argument("--checkpoint", default="")
    args = ap.parse_args()

    t_start = time.time()
    import jax
    import jax.numpy as jnp
    import flax.nnx as nnx

    C.ensure_paths()
    import openpi.shared.nnx_utils as nnx_utils
    import openpi_train_util as U
    import pi05_belief_zerith as CFG

    ckpt = Path(args.checkpoint) if args.checkpoint else C.CKPT_DIR
    t0 = time.time()
    cfg = CFG.build_train_config(exp_name="m3_13_t4_server", batch_size=1, num_workers=0,
                                 num_train_steps=3000)
    mesh = U.make_mesh(1)
    state, _ = U.init_train_state(cfg, jax.random.key(0), mesh, resume=False)
    jax.block_until_ready(state)
    mgr = U.make_manager(ckpt, max_to_keep=1)
    steps = tuple(mgr.all_steps())
    state, _ = U.restore_lora(mgr, state, cfg, step=max(steps), include_opt_state=False)
    jax.block_until_ready(state)
    mgr.close()
    model = nnx.merge(state.model_def, state.params)
    model.eval()
    jax.block_until_ready(model)
    load_s = time.time() - t0

    inputs, outputs, _ = C.build_transforms(cfg.model)
    ns = C.openpi_imports()
    fn = nnx_utils.module_jit(model.sample_actions)
    astats = D.NormStats.from_norm_stats_json(C.NORM_STATS_DIR / "norm_stats.json", "actions")

    info = {
        "checkpoint_dir": str(ckpt),
        "restored_step": int(state.step),
        "load_seconds": round(load_s, 2),
        "params": {k: v for k, v in U.param_report(cfg, state.params).items()
                   if k in ("n_params_trainable", "n_params_frozen", "all_trainable_are_lora")},
        "jax_devices": [str(d) for d in jax.devices()],
    }
    compile_s = {"first": None}
    print("SERVER_INFO " + json.dumps(info), flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    print("SERVER_READY port=%d total_startup=%.2fs" % (args.port, time.time() - t_start),
          flush=True)
    if args.ready_file:
        Path(args.ready_file).write_text(json.dumps(
            {"port": args.port, "pid": os.getpid(), **info}), encoding="utf-8")

    n_req = 0
    running = True
    while running:
        conn, _addr = srv.accept()
        try:
            while True:
                req = recv_msg(conn)
                if req is None:
                    break
                if req.get("cmd") == "shutdown":
                    send_msg(conn, {"ok": True, "bye": True})
                    running = False
                    break
                try:
                    st = np.asarray(req["state30"], dtype=np.float32)
                    a = png_to_rgb(req["img_a_png_b64"])
                    b = png_to_rgb(req["img_b_png_b64"])
                    prompt = req.get("prompt") or C.TRAIN_PROMPT
                    nk = req.get("noise_key")
                    data = C.build_model_input(st, a, b, prompt=prompt, model_config=cfg.model,
                                               transforms=inputs)
                    obs = C.to_observation(data, ns)
                    key = (jax.random.key(int(nk)) if nk is not None
                           else jax.random.key(1234 + n_req))
                    noise = jax.random.normal(key, (1, cfg.model.action_horizon,
                                                    cfg.model.action_dim))
                    t0 = time.time()
                    out = fn(jax.random.key(7), obs, noise=noise)
                    jax.block_until_ready(out)
                    dt = time.time() - t0
                    if compile_s["first"] is None:
                        compile_s["first"] = dt
                    a32 = np.asarray(out)[0]
                    a6 = D.decode_model_actions(a32, astats)
                    n_req += 1
                    send_msg(conn, {"ok": True, "model_actions_32": a32.tolist(),
                                    "env_actions_6": a6.tolist(),
                                    "infer_seconds": round(dt, 5),
                                    "compile_seconds": compile_s["first"],
                                    "n_requests": n_req})
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    send_msg(conn, {"ok": False, "error": repr(exc),
                                    "traceback": traceback.format_exc()})
            # shutdown requested?
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    main()