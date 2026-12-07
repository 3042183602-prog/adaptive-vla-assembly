#!/usr/bin/env python3
"""M3.13 / T4 - the real A1 (pi05+LoRA) policy driving the real Factory PegInsert env.

Two processes, because on m361-lab the Isaac Sim interpreter (env_isaaclab, cp312) and the JAX
interpreter (/dev/shm/pi05_venv, cp311) are disjoint virtualenvs:
    pi05_server.py        owns the A1 model, serves (15,32) chunks over a localhost socket
    pi05_closed_loop.py   owns the simulator, one socket round trip per control step

That split does not weaken the loop: every control step sends the CURRENT proprio(30) and the
CURRENT image and receives a fresh chunk computed from them.

What is REAL here
-----------------
* environment:  IsaacContrib-Factory-PegInsert-Direct, PhysX, the NATIVE factory_hole_8mm.usd -
                exactly the environment the A1 training data came from.
* state:        proprio(30) from the live env every step
                [joint_pos(7) joint_vel(7) fingertip_quat(4) ee_linvel(3) ee_angvel(3) prev_actions(6)]
* model:        A1 LoRA checkpoint, sample_actions.
* decode:       official Unnormalize(use_quantiles=True) -> 6 env action units (server side).
* execution:    env.step(6-D) -> factory_env._pre_physics_step applies the env EMA
                (0.2 new / 0.8 old) -> _apply_action multiplies by 0.02 m / 0.097 rad -> IK.
* measurement:  depth_mm, lateral_mm, tilt_deg, contact force, reward, success from the sim.

The RGB observation (the one honest caveat)
-------------------------------------------
This host has no working camera renderer: RTX fails at the driver/NVML boundary and the only
working renderer (isaaclab_newton NewtonWarpRenderer) needs Newton physics, which cannot
instantiate this task (the hole is a PhysicsFixedJoint-rooted articulation and Newton parses it
as zero articulations - see probe_newton_factory.py).  The image channel therefore carries the
real M3.12.1 recording ep_000_b, whose cameras (azimuth -55/+55 deg, 35 deg elev, r=0.26 m,
target (0.6,0,0.075), 384x384, same env, same task) are the ones the A1 training data used, one
frame advancing per step.  The state loop is closed and real; the vision channel is real
imagery from the same task, not a render of the current simulator state.

Execution policy: receding horizon - a fresh chunk every control step, row 0 executed.

    python pi05_closed_loop.py --out-dir DIR --steps 30 [--vision recorded|constant]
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

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--seed", type=int, default=20270601)
ap.add_argument("--vision", default="recorded", choices=("recorded", "constant"))
ap.add_argument("--execute-chunk", action="store_true")
ap.add_argument("--server-host", default="127.0.0.1")
ap.add_argument("--server-port", type=int, default=47811)
ap.add_argument("--episode", default="/home/student4/adaptive_vla_assembly/data/m3_12_1/raw/formal/ep_000_b")
ap.add_argument("--tag", default="main")
args, _unknown = ap.parse_known_args()

OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(*xs):
    print(*xs, flush=True)


def emit(tag, obj):
    print(tag + " " + json.dumps(obj, default=str), flush=True)


def quat_rot(q, v):
    x, y, z, w = [float(t) for t in q]
    v = np.asarray(v, float)
    xyz = np.array([x, y, z])
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


H_HOLE = 0.025
PEG_BODY = "/World/envs/env_.*/HeldAsset/forge_round_peg_8mm"
HOLE_BODY = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"


class Pi05Client:
    """Blocking request/response client for pi05_server.py."""

    def __init__(self, host, port, timeout=600.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)
        self.n = 0

    @staticmethod
    def _recv_exact(sock, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("server closed")
            buf.extend(chunk)
        return bytes(buf)

    @staticmethod
    def png_b64(rgb):
        from PIL import Image

        bio = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgb)).save(bio, format="PNG")
        return base64.b64encode(bio.getvalue()).decode("ascii")

    def call(self, obj):
        body = json.dumps(obj).encode("utf-8")
        self.sock.sendall(struct.pack(">Q", len(body)) + body)
        (n,) = struct.unpack(">Q", self._recv_exact(self.sock, 8))
        return json.loads(self._recv_exact(self.sock, n).decode("utf-8"))

    def sample(self, state30, rgb_a, rgb_b, noise_key=None):
        self.n += 1
        rep = self.call({"state30": np.asarray(state30, np.float32).tolist(),
                         "img_a_png_b64": self.png_b64(rgb_a),
                         "img_b_png_b64": self.png_b64(rgb_b),
                         "noise_key": noise_key})
        if not rep.get("ok"):
            raise RuntimeError("server error: " + json.dumps(rep)[:2000])
        return (np.asarray(rep["model_actions_32"], dtype=np.float32),
                np.asarray(rep["env_actions_6"], dtype=np.float32), rep)

    def close(self):
        try:
            self.call({"cmd": "shutdown"})
        except Exception:  # noqa: BLE001
            pass
        try:
            self.sock.close()
        except Exception:  # noqa: BLE001
            pass


def load_episode_frames(path):
    from PIL import Image

    d = Path(path)
    z = np.load(d / "arrays.npz", allow_pickle=True)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    frames = {}
    for cam in ("cam_a", "cam_b"):
        fs = sorted((d / "rgb" / cam).glob("*.jpg"))
        frames[cam] = [np.ascontiguousarray(np.asarray(Image.open(f).convert("RGB"), np.uint8))
                       for f in fs]
    return z, meta, frames


def main():
    from isaaclab.app import AppLauncher

    launcher = AppLauncher({"headless": True, "enable_cameras": False})
    app = launcher.app
    keepalive = [launcher, app]

    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab.utils import math as math_utils  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    rep = {"stage": "M3.13 T4 real pi05/A1 loop in the real Factory env",
           "tag": args.tag, "args": vars(args)}

    t0 = time.time()
    cfg = parse_env_cfg("IsaacContrib-Factory-PegInsert-Direct", device=args.device, num_envs=1)
    cfg.seed = args.seed
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path=PEG_BODY, filter_prim_paths_expr=[HOLE_BODY], update_period=0.0,
        history_length=0, debug_vis=False, track_air_time=False, track_contact_points=False,
        force_threshold=1e-9)
    rep["hole_usd"] = str(cfg.task.fixed_asset_cfg.usd_path)
    rep["hole_usd_is_native_factory_hole"] = "factory_hole_8mm.usd" in str(
        cfg.task.fixed_asset_cfg.usd_path)
    rep["parse_env_cfg_seconds"] = round(time.time() - t0, 2)

    t0 = time.time()
    env = gym.make("IsaacContrib-Factory-PegInsert-Direct", cfg=cfg)
    raw = env.unwrapped
    cs = raw.scene["held_contact"]
    pos_thr = np.asarray(raw.cfg.ctrl.pos_action_threshold, float)
    rot_thr = np.asarray(raw.cfg.ctrl.rot_action_threshold, float)
    rep["env"] = {
        "env_make_seconds": round(time.time() - t0, 2),
        "task": "IsaacContrib-Factory-PegInsert-Direct",
        "action_space": str(env.action_space),
        "num_envs": int(raw.num_envs),
        "decimation": int(raw.cfg.decimation),
        "physics_dt": float(raw.physics_dt),
        "step_dt": float(raw.step_dt),
        "control_hz": round(1.0 / float(raw.step_dt), 3),
        "ema_factor": float(raw.cfg.ctrl.ema_factor),
        "pos_action_threshold": pos_thr.tolist(),
        "rot_action_threshold": rot_thr.tolist(),
        "pos_action_bounds": np.asarray(raw.cfg.ctrl.pos_action_bounds, float).tolist(),
        "success_threshold": float(raw.cfg_task.success_threshold),
        "obs_order": list(raw.cfg.obs_order),
        "renderer": "NONE (enable_cameras=False; RTX unavailable on this host)",
    }
    t0 = time.time()
    env.reset()
    rep["reset_seconds"] = round(time.time() - t0, 2)

    z, meta, frames = load_episode_frames(args.episode)
    rep["vision"] = {
        "mode": args.vision, "source": args.episode,
        "reason": "no working camera renderer on this host (T4 renderer path BLOCKED)",
        "cameras": meta["cameras"], "n_frames": len(frames["cam_a"]),
        "camera_poses": meta["camera_poses"], "intrinsics": meta["intrinsics"],
    }

    t0 = time.time()
    client = Pi05Client(args.server_host, args.server_port)
    rep["server_connect_seconds"] = round(time.time() - t0, 2)

    def measure():
        fp = raw.fixed_pos[0].detach().cpu().numpy().astype(float)
        fq = raw.fixed_quat[0].detach().cpu().numpy().astype(float)
        tp = raw.fingertip_midpoint_pos[0].detach().cpu().numpy().astype(float)
        tq = raw.fingertip_midpoint_quat[0].detach().cpu().numpy().astype(float)
        a_h = quat_rot(fq, [0, 0, 1.0])
        a_h /= np.linalg.norm(a_h) + 1e-12
        entrance = fp + H_HOLE * a_h
        d = tp - entrance
        depth = -float(np.dot(d, a_h)) * 1000.0
        lat_vec = (d - np.dot(d, a_h) * a_h) * 1000.0
        a_p = quat_rot(tq, [0, 0, 1.0])
        a_p /= np.linalg.norm(a_p) + 1e-12
        tilt = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a_h, a_p))), -1, 1))))
        F = np.zeros(3)
        fm = cs.data.force_matrix_w
        if fm is not None:
            arr = fm.detach().cpu().numpy().reshape(-1, 3)
            if len(arr):
                F = arr[int(np.argmax(np.linalg.norm(arr, axis=1)))].astype(float)
        return {
            "fixed_pos": fp.tolist(), "fixed_quat": fq.tolist(),
            "tip_pos": tp.tolist(), "tip_quat": tq.tolist(),
            "depth_mm": round(depth, 4),
            "lateral_mm": round(float(np.linalg.norm(lat_vec)), 4),
            "lat_vec_mm": lat_vec.tolist(),
            "tilt_deg": round(tilt, 4),
            "contact_force_n": round(float(np.linalg.norm(F)), 4),
            "contact_force": F.tolist(),
            "in_contact": bool(float(np.linalg.norm(F)) > 0.2),
        }

    def proprio30():
        o = raw._get_observations()
        x = o["policy"]
        x = (x if torch.is_tensor(x) else torch.as_tensor(x))[0].detach().cpu().numpy().astype(np.float32)
        jp = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
        jv = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
        s = np.concatenate((jp, jv, x[3:7], x[7:10], x[10:13], x[13:19]), 0).astype(np.float32)
        return s, np.asarray(raw.actions[0].detach().cpu().numpy(), np.float32)

    # warm-up: pay the XLA compile on a real observation before the timed loop
    st0, prev0 = proprio30()
    m0 = measure()
    rep["initial"] = {"proprio30": st0.tolist(), "action_ema": prev0.tolist(), **m0}
    t0 = time.time()
    _w32, _w6, wrep = client.sample(st0, frames["cam_a"][0], frames["cam_b"][0], noise_key=123456)
    rep["warmup"] = {"seconds": round(time.time() - t0, 3),
                     "server_compile_seconds": wrep.get("compile_seconds"),
                     "server_infer_seconds": wrep.get("infer_seconds")}

    rows, all_prop, model_actions_all, env_actions_all = [], [], [], []
    chunk, chunk32, chunk_t = None, None, -1
    infer_times, step_times, rtt_times = [], [], []

    for k in range(args.steps):
        st, prev_act = proprio30()
        fi = k if args.vision == "recorded" else 0
        fi = min(fi, len(frames["cam_a"]) - 1)
        rgb_a, rgb_b = frames["cam_a"][fi], frames["cam_b"][fi]

        if (args.execute_chunk and chunk is not None and (k - chunk_t) < chunk.shape[0]):
            a6_row, a32_row = chunk[k - chunk_t], chunk32[k - chunk_t]
            infer_dt = 0.0
        else:
            t1 = time.time()
            a32, a6, srep = client.sample(st, rgb_a, rgb_b, noise_key=9000 + k)
            rtt_times.append(time.time() - t1)
            infer_dt = float(srep.get("infer_seconds") or 0.0)
            infer_times.append(infer_dt)
            chunk, chunk32, chunk_t = a6, a32, k
            a6_row, a32_row = a6[0], a32[0]

        exceeded = bool(np.abs(a6_row).max() > 1.0)
        t1 = time.time()
        with torch.no_grad():
            _o, rew, term, trunc, info = env.step(
                torch.as_tensor(a6_row, dtype=torch.float32, device=args.device).reshape(1, 6))
        step_dt = time.time() - t1
        step_times.append(step_dt)
        ema_after = np.asarray(raw.actions[0].detach().cpu().numpy(), np.float32)
        m1 = measure()
        succ = raw._get_curr_successes(float(raw.cfg_task.success_threshold), check_rot=True)
        row = {
            "k": k, "t_sim": round(k * float(raw.step_dt), 4), "vision_frame": fi,
            "model_action_first_32": a32_row.tolist(),
            "env_action_units_6": a6_row.tolist(),
            "action_exceeds_unit_box": exceeded,
            "delta_pos_m": (a6_row[0:3] * pos_thr).tolist(),
            "delta_rot_rad": (a6_row[3:6] * rot_thr).tolist(),
            "prev_action_ema_in": prev_act.tolist(),
            "env_action_ema_out": ema_after.tolist(),
            "ema_identity_check_max_abs": float(
                np.abs(ema_after - (0.2 * a6_row + 0.8 * prev_act)).max()),
            "reward": float(torch.as_tensor(rew).reshape(-1)[0]),
            "terminated": bool(torch.as_tensor(term).reshape(-1)[0]),
            "truncated": bool(torch.as_tensor(trunc).reshape(-1)[0]),
            "success": bool(succ[0]),
            "infer_seconds": round(infer_dt, 4),
            "env_step_seconds": round(step_dt, 4),
            "proprio30_first8": st[:8].tolist(),
        }
        row.update({k2: v for k2, v in m1.items()})
        rows.append(row)
        all_prop.append(st)
        model_actions_all.append(a32_row)
        env_actions_all.append(a6_row)
        emit("STEP", row)
        if row["terminated"] or row["truncated"]:
            log("[stop] episode ended at k=" + str(k))
            break

    depths = [r["depth_mm"] for r in rows]
    lats = [r["lateral_mm"] for r in rows]
    tilts = [r["tilt_deg"] for r in rows]
    forces = [r["contact_force_n"] for r in rows]
    ema_err = [r["ema_identity_check_max_abs"] for r in rows]
    rep["loop"] = {
        "steps_executed": len(rows),
        "policy": ("receding horizon (fresh 15-step chunk per control step, execute row 0)"
                   if not args.execute_chunk else "open-loop chunk (15 rows of one chunk)"),
        "vision_mode": args.vision,
        "infer_median_seconds": round(float(np.median(infer_times)), 4) if infer_times else None,
        "infer_min_seconds": round(float(np.min(infer_times)), 4) if infer_times else None,
        "infer_max_seconds": round(float(np.max(infer_times)), 4) if infer_times else None,
        "rtt_median_seconds": round(float(np.median(rtt_times)), 4) if rtt_times else None,
        "env_step_median_seconds": round(float(np.median(step_times)), 4),
        "env_step_max_seconds": round(float(np.max(step_times)), 4),
        "control_budget_seconds": float(raw.step_dt),
        "realtime_ratio_median": (round(float(np.median(infer_times) + np.median(step_times))
                                        / float(raw.step_dt), 3) if infer_times else None),
        "depth_mm_first": depths[0] if depths else None,
        "depth_mm_last": depths[-1] if depths else None,
        "depth_mm_min": min(depths) if depths else None,
        "depth_mm_max": max(depths) if depths else None,
        "lateral_mm_first": lats[0] if lats else None,
        "lateral_mm_last": lats[-1] if lats else None,
        "lateral_mm_min": min(lats) if lats else None,
        "lateral_mm_max": max(lats) if lats else None,
        "tilt_deg_first": tilts[0] if tilts else None,
        "tilt_deg_last": tilts[-1] if tilts else None,
        "ever_in_contact": bool(any(r["in_contact"] for r in rows)),
        "n_contact_steps": int(sum(1 for r in rows if r["in_contact"])),
        "max_contact_force_n": max(forces) if forces else None,
        "any_success": bool(any(r["success"] for r in rows)),
        "ema_identity_max_abs_error_over_loop": max(ema_err) if ema_err else None,
        "action_unit_box_violations": int(sum(1 for r in rows if r["action_exceeds_unit_box"])),
        "steps_where_z_pushes_down": int(sum(1 for r in rows if r["env_action_units_6"][2] < -0.5)),
    }
    a6arr = np.asarray(env_actions_all)
    rep["env_action_stats_over_loop"] = {"min": a6arr.min(0).tolist(), "max": a6arr.max(0).tolist(),
                                         "mean": a6arr.mean(0).tolist(),
                                         "std": a6arr.std(0).tolist()}
    np.savez_compressed(
        OUT / ("pi05_closed_loop_%s.npz" % args.tag),
        env_actions_6=np.asarray(env_actions_all),
        model_actions_32=np.asarray(model_actions_all),
        proprio30=np.asarray(all_prop),
        depth_mm=np.asarray(depths), lateral_mm=np.asarray(lats),
        tilt_deg=np.asarray(tilts), contact_force_n=np.asarray(forces),
        action_ema=np.asarray([r["env_action_ema_out"] for r in rows]),
    )
    rep["total_seconds"] = round(time.time() - T0, 2)
    (OUT / ("pi05_closed_loop_%s.json" % args.tag)).write_text(
        json.dumps(rep, indent=1, default=str))
    (OUT / ("pi05_closed_loop_%s_steps.jsonl" % args.tag)).write_text(
        "\n".join(json.dumps(r, default=str) for r in rows) + "\n")
    emit("LOOP_RESULT", rep["loop"])
    client.close()


if __name__ == "__main__":
    main()
