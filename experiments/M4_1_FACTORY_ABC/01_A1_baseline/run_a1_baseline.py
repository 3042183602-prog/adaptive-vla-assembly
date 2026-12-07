#!/usr/bin/env python3
"""M4.1 Stage 1 - frozen A1 (pi0.5 + LoRA) on the original Factory blind-hole asset.

Two processes are mandatory on m361-lab:
  * /dev/shm/pi05_venv/bin/python  -> pi05_server.py (JAX, A1 checkpoint, no Isaac)
  * /home/student4/IsaacLab/env_isaaclab/bin/python -> this file (Isaac/PhysX, no JAX)

The runner uses the real env.step every control step.  It does NOT render: this host has no
working RTX path, so the two image channels carry the real M3.12.1 recording from the same
task, one frame per control step.  State is closed-loop; vision is not.  That caveat is
recorded in every episode and in the report.

Usage (remote, one persistent server already running):
  /home/student4/IsaacLab/env_isaaclab/bin/python run_a1_baseline.py \
      --out-dir /home/student4/adaptive_vla_assembly/results/M4_1/a1_baseline \
      --episodes 20 --server-port 47831

The runner is restartable: an episode with a complete json/marker is skipped, and the seed
list is frozen in seeds.json before the first reset.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import platform
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from action_bridge import ActionBridge  # noqa: E402
from measure import (  # noqa: E402
    CONTACT_THRESHOLD_N, H_HOLE, HOLE_BODY, PEG_BODY, control_target, measure,
    tracking_errors,
)
from stage import aggregate, episode_summary  # noqa: E402

DEFAULT_SEEDS = HERE / "seeds.json"
DEFAULT_EPISODE = "/home/student4/adaptive_vla_assembly/data/m3_12_1/raw/formal/ep_000_b"
DEFAULT_M3_14 = "/home/student4/experiments/pi05_belief_adapt/m3_14"
DEFAULT_ENSEMBLE = "/home/student4/results/stage0/belief/ensemble_C_plus_history_and_last_H.pkl"
DEFAULT_DATASET = "/home/student4/results/stage0/belief/dataset.npz"
DEFAULT_NORM_STATS = ("/home/student4/experiments/pi05_zerith_workspace/assets/"
                      "pi05_belief_zerith/zerith_m3_11_0/norm_stats.json")
DEFAULT_TASK = "IsaacContrib-Factory-PegInsert-Direct"


def log(*xs):
    print(*xs, flush=True)


def jd(obj):
    """Recursively make numpy / torch scalars JSON-safe."""
    if isinstance(obj, dict):
        return {str(k): jd(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jd(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if hasattr(obj, "detach"):
        return jd(obj.detach().cpu().numpy())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def safe_sha(path: str | Path):
    try:
        return sha256_file(path) if Path(path).exists() else None
    except Exception:  # noqa: BLE001
        return None


def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(jd(obj), indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class Pi05Client:
    """Blocking localhost client for M3.13 pi05_server.py (no JAX import here)."""

    def __init__(self, host: str, port: int, timeout: float = 900.0):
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
                         "noise_key": None if noise_key is None else int(noise_key)})
        if not rep.get("ok"):
            raise RuntimeError("server error: " + json.dumps(rep)[:3000])
        return (np.asarray(rep["model_actions_32"], dtype=np.float32),
                np.asarray(rep["env_actions_6"], dtype=np.float32), rep)

    def close(self):
        try:
            self.sock.close()
        except Exception:  # noqa: BLE001
            pass


def wait_server(host: str, port: int, timeout_s: float) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            s = socket.create_connection((host, port), timeout=2.0)
            s.close()
            return time.time() - t0
        except OSError:
            time.sleep(1.0)
    raise TimeoutError("pi05 server not reachable at %s:%d after %.0fs" % (host, port, timeout_s))


def load_frames(path: str):
    from PIL import Image
    d = Path(path)
    frames = {}
    for cam in ("cam_a", "cam_b"):
        files = sorted((d / "rgb" / cam).glob("*.jpg"))
        if not files:
            raise FileNotFoundError("no frames in " + str(d / "rgb" / cam))
        frames[cam] = [np.ascontiguousarray(np.asarray(Image.open(f).convert("RGB"), np.uint8))
                       for f in files]
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    n = min(len(frames["cam_a"]), len(frames["cam_b"]))
    return frames, meta, n


def proprio30(raw):
    import torch
    o = raw._get_observations()
    x = o["policy"] if isinstance(o, dict) else o
    x = x if torch.is_tensor(x) else torch.as_tensor(x)
    x = x[0].detach().cpu().numpy().astype(np.float32)
    jp = raw.joint_pos[0, :7].detach().cpu().numpy().astype(np.float32)
    jv = raw.joint_vel[0, :7].detach().cpu().numpy().astype(np.float32)
    st = np.concatenate((jp, jv, x[3:7], x[7:10], x[10:13], x[13:19]), 0).astype(np.float32)
    prev = np.asarray(raw.actions[0].detach().cpu().numpy(), np.float32)
    return st, prev, x


def official_success(raw):
    # Official Factory peg_insert rule.  DO NOT pass check_rot=True.
    thr = float(raw.cfg_task.success_threshold)
    return bool(raw._get_curr_successes(thr, check_rot=False)[0].item())


def reset_env(env, seed: int):
    try:
        out = env.reset(seed=int(seed))
    except TypeError:
        out = env.reset()
    if isinstance(out, tuple):
        out = out[0]
    return out


def env_meta(raw, cfg) -> dict[str, Any]:
    usd = str(cfg.task.fixed_asset_cfg.usd_path)
    native = "factory_hole_8mm.usd" in usd
    # IsaacLab 3.0 resolves the nucleus URL to a local copy under /tmp/https/<host>/<path>.
    local_candidates = [usd]
    if usd.startswith("https://"):
        local_candidates.append("/tmp/https/" + usd[len("https://"):])
    local = next((p for p in local_candidates if os.path.exists(p)), None)
    return {
        "task": DEFAULT_TASK,
        "native_factory_hole": native,
        "fixed_asset_usd": usd,
        "fixed_asset_usd_local": local,
        "fixed_asset_usd_sha256": sha256_file(local) if local else None,
        "held_asset_usd": str(cfg.task.held_asset_cfg.usd_path),
        "action_space": str(raw.action_space),
        "num_envs": int(raw.num_envs),
        "decimation": int(raw.cfg.decimation),
        "physics_dt": float(raw.physics_dt),
        "step_dt": float(raw.step_dt),
        "control_hz": round(1.0 / float(raw.step_dt), 6),
        "ema_factor": float(raw.cfg.ctrl.ema_factor),
        "pos_action_threshold_m": np.asarray(raw.cfg.ctrl.pos_action_threshold, float).tolist(),
        "rot_action_threshold_rad": np.asarray(raw.cfg.ctrl.rot_action_threshold, float).tolist(),
        "pos_action_bounds_m": np.asarray(raw.cfg.ctrl.pos_action_bounds, float).tolist(),
        "success_threshold": float(raw.cfg_task.success_threshold),
        "hole_height_m": float(raw.cfg_task.fixed_asset_cfg.height),
        "success_xy_threshold_m": 0.0025,
        "success_z_threshold_m": float(raw.cfg_task.fixed_asset_cfg.height)
                                  * float(raw.cfg_task.success_threshold),
        "success_check_rot": False,
        "official_success_function": "raw._get_curr_successes(success_threshold, check_rot=False)",
        "obs_order": list(raw.cfg.obs_order),
        "peg_body_prim": PEG_BODY,
        "hole_body_prim": HOLE_BODY,
        "contact_threshold_n": CONTACT_THRESHOLD_N,
        "measurement_peg_tip": "held_pos (peg lower face), NOT fingertip_midpoint_pos",
        "h_hole_m": H_HOLE,
        "renderer": "NONE (enable_cameras=False; host camera path unavailable)",
    }


def initial_checks(m: dict[str, Any], raw, seed: int, frames_n: int) -> dict[str, Any]:
    checks: dict[str, Any] = {}

    def add(name, ok, value, expected):
        checks[name] = {"pass": bool(ok), "value": jd(value), "expected": expected}

    vecs = ["fixed_pos", "fixed_quat", "held_pos", "held_quat", "fingertip_pos",
            "fingertip_quat", "hole_axis", "peg_axis", "hole_entrance", "lat_vec_mm"]
    add("all_vectors_finite",
        all(np.all(np.isfinite(np.asarray(m[k], float))) for k in vecs),
        {k: bool(np.all(np.isfinite(np.asarray(m[k], float)))) for k in vecs},
        "all finite")
    add("hole_axis_is_vertical", float(m["hole_axis"][2]) > 0.999,
        m["hole_axis"], "z component > 0.999")
    add("initial_tilt_lt_1deg", float(m["tilt_deg"]) < 1.0, m["tilt_deg"], "< 1 deg")
    add("initial_lateral_in_range", 0.0 <= float(m["lateral_mm"]) <= 80.0,
        m["lateral_mm"], "0..80 mm")
    add("initial_depth_in_range", -80.0 <= float(m["depth_mm"]) <= 5.0,
        m["depth_mm"], "-80..5 mm")
    add("fixed_pos_xyz_in_range",
        (0.50 <= m["fixed_pos"][0] <= 0.70 and -0.10 <= m["fixed_pos"][1] <= 0.10
         and 0.0 <= m["fixed_pos"][2] <= 0.20),
        m["fixed_pos"], "x 0.50..0.70, y -0.10..0.10, z 0.00..0.20 m")
    dist = float(np.linalg.norm(np.asarray(m["fingertip_pos"]) - np.asarray(m["held_pos"])))
    add("fingertip_to_peg_offset", abs(dist - 0.03230) <= 0.008,
        dist, "0.03230 +/- 0.008 m (measured asset geometry; constant offset)")
    add("joint_limit_margin_positive",
        m.get("joint_limit_margin_rad") is not None and float(m["joint_limit_margin_rad"]) > 0.0,
        m.get("joint_limit_margin_rad"), "> 0 rad")
    add("reset_not_success", not bool(m["success_recomputed"]), m["success_recomputed"],
        "false at reset")
    add("episode_length_zero", int(raw.episode_length_buf[0].item()) == 0,
        int(raw.episode_length_buf[0].item()), "0 after reset")
    add("frames_cover_episode", frames_n >= 149, frames_n, ">= 149 frames")
    add("torch_seed_recorded", True, int(__import__("torch").initial_seed()),
        "recorded only; env.reset(seed) is authoritative")
    checks["overall"] = "PASS" if all(v.get("pass", False) for k, v in checks.items()
                                     if k != "overall") else "FAIL"
    checks["seed"] = int(seed)
    return checks


def build_env(args, seed0: int):
    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": True, "enable_cameras": False})
    app = launcher.app
    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(DEFAULT_TASK, device=args.device, num_envs=1)
    cfg.seed = int(seed0)
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path=PEG_BODY, filter_prim_paths_expr=[HOLE_BODY], update_period=0.0,
        history_length=0, debug_vis=False, track_air_time=False, track_contact_points=False,
        force_threshold=1e-9)
    env = gym.make(DEFAULT_TASK, cfg=cfg)
    raw = env.unwrapped
    cs = raw.scene["held_contact"]
    return launcher, app, env, raw, cs, cfg


def summarize_shadow(rows: list[dict[str, Any]], rec) -> dict[str, Any]:
    entries = [r.get("shadow", {}) for r in rows]
    runs = [e for e in entries if e.get("shadow_status") == "RUN"]
    mus = [e.get("belief_mu_um") for e in runs if e.get("belief_mu_um") is not None]
    sig = [e.get("belief_sigma_um") for e in runs if e.get("belief_sigma_um") is not None]
    ood = [e.get("ood_score") for e in runs if e.get("ood_score") is not None]
    cnorm = [e.get("candidate_delta_norm") for e in runs if e.get("candidate_delta_norm") is not None]
    cand_steps = [e.get("candidate_step_um") for e in runs if e.get("candidate_step_um") is not None]
    return {
        "status": "PASS" if rec.ok and len(runs) == len(rows) else "FAIL",
        "recorder_ok": rec.ok,
        "recorder_error": rec.error,
        "n_rows": len(rows),
        "n_belief_calls": len(runs),
        "n_shadow_errors": int(sum(1 for e in entries if e.get("shadow_status") == "ERROR")),
        "n_not_run": int(sum(1 for e in entries if e.get("shadow_status") not in ("RUN", "ERROR"))),
        "belief_mu_um_first": mus[0] if mus else None,
        "belief_mu_um_last": mus[-1] if mus else None,
        "belief_mu_um_min": min(mus) if mus else None,
        "belief_mu_um_max": max(mus) if mus else None,
        "belief_sigma_um_last": sig[-1] if sig else None,
        "belief_sigma_um_max": max(sig) if sig else None,
        "ood_score_max": max(ood) if ood else None,
        "ood_score_last": ood[-1] if ood else None,
        "n_ood_rows": int(sum(1 for e in runs if e.get("trust_state") == "OOD")),
        "candidate_delta_norm_mean": float(np.mean(cnorm)) if cnorm else None,
        "candidate_delta_norm_max": max(cnorm) if cnorm else None,
        "candidate_step_um_mean": float(np.mean(cand_steps)) if cand_steps else None,
        "candidate_not_executed_all": all(bool(e.get("candidate_not_executed"))
                                          for e in entries if e.get("shadow_status") == "RUN"),
        "stats": rec.stats(),
    }


def run_episode(args, env, raw, cs, cfg, meta, frames, frames_n, client, bridge,
                shadow_rec, seed: int, ep_idx: int):
    t_ep0 = time.time()
    reset_env(env, seed)
    m_pre = measure(raw, cs)
    checks = initial_checks(m_pre, raw, seed, frames_n)
    initial = {
        "episode_id": ep_idx, "seed": int(seed), "checks": checks,
        "state": {k: m_pre[k] for k in (
            "fixed_pos", "fixed_quat", "held_pos", "held_quat", "fingertip_pos",
            "fingertip_quat", "hole_axis", "peg_axis", "hole_entrance", "depth_mm",
            "lateral_mm", "lat_vec_mm", "tilt_deg", "contact_force_n", "in_contact",
            "success_recomputed", "joint_limit_margin_rad")},
    }
    if checks["overall"] != "PASS":
        raise RuntimeError("initial-state verification FAILED for seed %d: %s"
                           % (seed, json.dumps({k: v for k, v in checks.items()
                                                if v.get("pass") is False})))
    if shadow_rec is not None and shadow_rec.ok:
        shadow_rec.start_episode("FACTORY_NATIVE")

    rows: list[dict[str, Any]] = []
    success_any = False
    success_prev = official_success(raw)
    success_any |= success_prev
    max_steps = int(args.max_steps)
    compile_seconds = None

    for k in range(max_steps):
        fi = min(k if args.vision == "recorded" else 0, frames_n - 1)
        rgb_a, rgb_b = frames["cam_a"][fi], frames["cam_b"][fi]
        st, prev_act, obs_policy = proprio30(raw)
        t_infer0 = time.time()
        a32, a6, srep = client.sample(
            st, rgb_a, rgb_b,
            noise_key=(int(seed) * 1000 + k + 1) % (2**31 - 1))
        infer_s = time.time() - t_infer0
        if compile_seconds is None:
            compile_seconds = srep.get("compile_seconds")

        base = np.asarray(a6[0], dtype=np.float32).reshape(6)
        ema_expected = (np.float32(0.2) * base + np.float32(0.8) * prev_act).astype(np.float32)
        target = control_target(raw, m_pre, ema_expected)
        shadow = None
        if shadow_rec is not None and args.shadow == "on":
            shadow = shadow_rec.step(m_pre, base, k)

        final = np.array(base, dtype=np.float32, copy=True)
        bridge_check = bridge.step_from_decoded(base, delta=None)
        bridge_would_clamp = bool(not np.array_equal(
            np.asarray(bridge_check.final_action, np.float32), base))

        import torch
        t_step0 = time.time()
        with torch.no_grad():
            _o, rew, term, trunc, info = env.step(
                torch.as_tensor(final, dtype=torch.float32, device=args.device).reshape(1, 6))
        step_s = time.time() - t_step0
        term_b = bool(torch.as_tensor(term).reshape(-1)[0].item())
        trunc_b = bool(torch.as_tensor(trunc).reshape(-1)[0].item())
        auto_reset = bool(term_b or trunc_b)

        ema_after = (None if auto_reset else
                     np.asarray(raw.actions[0].detach().cpu().numpy(), np.float32))
        ema_err = (None if auto_reset else
                   float(np.max(np.abs(ema_after - ema_expected))))
        m_after = None if auto_reset else measure(raw, cs)
        succ_after = None if auto_reset else official_success(raw)
        succ_before = bool(success_prev)
        if succ_after is not None:
            success_any |= bool(succ_after)
        success_any |= bool(succ_before)
        track = tracking_errors(target, m_after, prev_fingertip_pos=m_pre["fingertip_pos"])
        log_info = info.get("log", {}) if isinstance(info, dict) else {}
        log_success_rate = log_info.get("Metrics/success_rate") if isinstance(log_info, dict) else None
        if log_success_rate is not None and float(log_success_rate) > 0.5:
            success_any = True

        row = {
            "k": int(k),
            "t_sim_s": round((k + 1) * float(raw.step_dt), 6),
            "vision_frame": int(fi),
            "state_before": m_pre,
            "state_after": m_after,
            "target": target,
            "tracking": track,
            "success_before": bool(succ_before),
            "success_after": (None if succ_after is None else bool(succ_after)),
            "success_any_so_far": bool(success_any),
            "success_formula_match": (
                None if m_after is None else
                bool(m_after["success_recomputed"] == bool(succ_after))),
            "reward": float(torch.as_tensor(rew).reshape(-1)[0].item()),
            "terminated": term_b,
            "truncated": trunc_b,
            "auto_reset": auto_reset,
            "info_log_success_rate": (None if log_success_rate is None
                                      else float(log_success_rate)),
            "action": {
                "base_action": base.tolist(),
                "final_action": final.tolist(),
                "env_input_action": final.tolist(),
                "ema_expected": ema_expected.tolist(),
                "ema_after": (None if ema_after is None else ema_after.tolist()),
                "ema_formula_max_abs": ema_err,
                "ema_lag_norm": float(np.linalg.norm(ema_expected - base)),
                "base_exceeds_unit_box": bool(np.abs(base).max() > 1.0),
                "base_abs_max": float(np.abs(base).max()),
                "bridge_would_clamp": bridge_would_clamp,
                "bridge_base_final": np.asarray(bridge_check.final_action, np.float32).tolist(),
                "final_equals_base": bool(np.array_equal(final, base)),
                "delta": [0.0] * 6,
                "candidate_not_executed": True,
            },
            "model_action_32_row0": a32[0].tolist(),
            "obs_policy_19": obs_policy.tolist(),
            "proprio30": st.tolist(),
            "infer_seconds": round(infer_s, 6),
            "env_step_seconds": round(step_s, 6),
        }
        if shadow is not None:
            row["shadow"] = shadow
        rows.append(row)
        m_pre = m_after if m_after is not None else m_pre
        if succ_after is not None:
            success_prev = bool(succ_after)

        if k % 10 == 0 or k == max_steps - 1:
            ss = m_after or m_pre
            log("[ep %02d seed %d k %03d] depth=%+.3f lat=%.3f tilt=%.3f F=%.3f succ=%s step=%.3fs"
                % (ep_idx, seed, k, ss["depth_mm"], ss["lateral_mm"], ss["tilt_deg"],
                   ss["contact_force_n"], success_any, step_s))
        if auto_reset:
            log("[ep %02d] auto reset after k=%d" % (ep_idx, k))
            break

    if shadow_rec is not None and shadow_rec.ok:
        shadow_rec.end_episode()
    wall = time.time() - t_ep0
    payload = {
        "experiment": "M4.1 Stage1 A1 baseline",
        "episode_id": int(ep_idx),
        "seed": int(seed),
        "max_steps": int(args.max_steps),
        "steps_executed": len(rows),
        "success": bool(success_any),
        "success_source": ("official _get_curr_successes(check_rot=False), per measured state, "
                           "plus final-step Metrics/success_rate when auto-reset hides the "
                           "post-step state"),
        "wall_seconds": round(wall, 4),
        "compile_seconds": compile_seconds,
        "initial": initial,
        "env": meta,
        "vision": {
            "mode": args.vision,
            "episode": args.episode,
            "n_frames": frames_n,
            "closed_loop": False,
            "caveat": ("real M3.12.1 recording from the same task, one frame per control step; "
                       "this host cannot render, so vision is not closed-loop"),
        },
        "rows": rows,
    }
    payload["ema_contract_max_abs"] = max(
        [float(r["action"]["ema_formula_max_abs"]) for r in rows
         if r["action"].get("ema_formula_max_abs") is not None], default=None)
    summary = episode_summary(payload, float(raw.step_dt))
    shadow_summary = summarize_shadow(rows, shadow_rec) if shadow_rec is not None else {
        "status": "NOT RUN", "recorder_error": "shadow disabled"}
    summary["shadow"] = shadow_summary
    summary["initial_checks"] = checks
    summary["wall_seconds"] = round(wall, 4)
    summary["steps_executed"] = len(rows)
    return summary, rows, initial, shadow_summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--start-ep", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=149)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--vision", default="recorded", choices=("recorded", "constant"))
    ap.add_argument("--episode", default=DEFAULT_EPISODE)
    ap.add_argument("--server-host", default="127.0.0.1")
    ap.add_argument("--server-port", type=int, default=47831)
    ap.add_argument("--wait-server-s", type=float, default=900.0)
    ap.add_argument("--shadow", default="on", choices=("on", "off"))
    ap.add_argument("--m3-14-dir", default=DEFAULT_M3_14)
    ap.add_argument("--stage0-ensemble", default=DEFAULT_ENSEMBLE)
    ap.add_argument("--stage0-dataset", default=DEFAULT_DATASET)
    ap.add_argument("--norm-stats", default=DEFAULT_NORM_STATS)
    ap.add_argument("--seeds-file", default=str(DEFAULT_SEEDS))
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--repo-commit", default="010647a")
    ap.add_argument("--tag", default="a1_baseline")
    args, _unknown = ap.parse_known_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds_doc = json.loads(Path(args.seeds_file).read_text(encoding="utf-8"))
    seeds = [int(x) for x in seeds_doc["seeds"]]
    if len(seeds) != 20 or len(set(seeds)) != 20:
        raise SystemExit("seeds.json must contain 20 unique seeds")
    if args.episodes != 20:
        log("[warn] --episodes=%d, but the frozen protocol is 20" % args.episodes)
    seeds_out = out / "seeds.json"
    if seeds_out.exists():
        old = json.loads(seeds_out.read_text(encoding="utf-8"))
        if [int(x) for x in old.get("seeds", [])] != seeds:
            raise SystemExit("existing seeds.json differs from the pre-registered seed list")
    else:
        write_json(seeds_out, seeds_doc)

    frames, vision_meta, frames_n = load_frames(args.episode)
    bridge = ActionBridge(args.norm_stats)
    shadow_rec = None
    if args.shadow == "on":
        from shadow import ShadowRecorder
        shadow_rec = ShadowRecorder(args.stage0_ensemble, args.stage0_dataset,
                                    args.m3_14_dir, args.norm_stats)
        log("[shadow] ok=%s error=%s" % (shadow_rec.ok, shadow_rec.error))

    wait_s = wait_server(args.server_host, args.server_port, args.wait_server_s)
    log("[server] reachable after %.2fs" % wait_s)
    client = Pi05Client(args.server_host, args.server_port)

    launcher, app, env, raw, cs, cfg = build_env(args, seeds[0])
    meta = env_meta(raw, cfg)
    if not meta["native_factory_hole"]:
        raise SystemExit("NOT the native factory_hole_8mm.usd: " + meta["fixed_asset_usd"])
    log("[env] " + json.dumps(meta))

    run_meta = {
        "experiment": "M4.1 Stage1 A1 baseline",
        "tag": args.tag,
        "args": vars(args),
        "repo_commit": args.repo_commit,
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "started_unix": time.time(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds_sha256": safe_sha(seeds_out),
        "norm_stats_sha256": safe_sha(args.norm_stats),
        "m3_13_server_sha256": safe_sha("/home/student4/experiments/pi05_belief_adapt/m3_13/pi05/pi05_server.py"),
        "m3_14_belief_sha256": safe_sha(Path(args.m3_14_dir) / "online_belief_features.py"),
        "stage0_ensemble_sha256": safe_sha(args.stage0_ensemble),
        "stage0_dataset_sha256": safe_sha(args.stage0_dataset),
        "vision_meta": vision_meta,
        "server_wait_seconds": wait_s,
        "shadow_enabled": args.shadow == "on",
    }
    write_json(out / "run_meta.json", run_meta)

    summaries = []
    initial_states = []
    for ep_idx in range(args.start_ep, min(args.episodes, len(seeds))):
        stem = "%s_ep%03d" % (args.tag, ep_idx)
        ep_json = out / (stem + ".json")
        marker = out / (stem + ".complete")
        if args.skip_existing and ep_json.exists() and marker.exists():
            s = json.loads(ep_json.read_text(encoding="utf-8"))["summary"]
            summaries.append(s)
            initial_states.append(json.loads(ep_json.read_text(encoding="utf-8"))["initial"])
            log("[skip] %s" % stem)
            continue
        seed = seeds[ep_idx]
        log("[episode] %d/%d seed=%d" % (ep_idx + 1, len(seeds), seed))
        summary, rows, initial, shadow_summary = run_episode(
            args, env, raw, cs, cfg, meta, frames, frames_n, client, bridge,
            shadow_rec, seed, ep_idx)
        payload = {
            "summary": summary,
            "initial": initial,
            "env": meta,
            "vision": {"mode": args.vision, "episode": args.episode, "n_frames": frames_n,
                       "closed_loop": False,
                       "caveat": "real recording, not a render of the current state"},
            "measurement": {"peg_tip": "held_pos", "check_rot": False,
                            "legacy_depth_key": "depth_fingertip_mm_legacy"},
        }
        write_json(ep_json, payload)
        with open(out / (stem + ".jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(jd(r), allow_nan=False) + "\n")
        marker.write_text(json.dumps({"episode_id": ep_idx, "seed": seed,
                                      "success": summary["success"],
                                      "failure_stage": summary["failure_stage"],
                                      "completed_unix": time.time()}) + "\n",
                          encoding="utf-8")
        summaries.append(summary)
        initial_states.append(initial)
        agg = aggregate(summaries, seeds[:len(summaries)])
        write_json(out / "summary.json", {
            "experiment": "M4.1 Stage1 A1 baseline",
            "n_episodes_completed": len(summaries),
            "n_episodes_planned": len(seeds),
            "success": {"n": sum(1 for s in summaries if s["success"]),
                        "rate": sum(1 for s in summaries if s["success"]) / len(summaries)},
            "failure_stage_distribution": agg["failure_stage_distribution"],
            "aggregate": agg,
            "episodes": summaries,
            "initial_states": initial_states,
            "seeds": seeds,
            "measurement": {"peg_tip": "held_pos (lower face, 44.45 mm below fingertip)",
                            "check_rot": False,
                            "official_success_is_primary": True,
                            "legacy_fingertip_depth_kept_only_as_audit": True},
            "caveat": ("vision channel is a real M3.12.1 recording, not a render of the "
                       "current simulator state; state/action loop is closed-loop and real"),
            "shadow": summaries[-1].get("shadow") if summaries else None,
        })
        log("[episode done] " + json.dumps(jd(summary), default=str)[:2000])

    final = aggregate(summaries, seeds[:len(summaries)])
    final_payload = {
        "experiment": "M4.1 Stage1 A1 baseline",
        "n_episodes_completed": len(summaries),
        "n_episodes_planned": len(seeds),
        "success": {"n": sum(1 for s in summaries if s["success"]),
                    "rate": (sum(1 for s in summaries if s["success"]) / len(summaries)
                             if summaries else None)},
        "failure_stage_distribution": final["failure_stage_distribution"],
        "aggregate": final,
        "episodes": summaries,
        "initial_states": initial_states,
        "seeds": seeds,
        "run_meta": run_meta,
        "measurement": {"peg_tip": "held_pos (lower face, 44.45 mm below fingertip)",
                        "check_rot": False,
                        "official_success_is_primary": True,
                        "legacy_fingertip_depth_kept_only_as_audit": True},
        "caveat": ("vision channel is a real M3.12.1 recording, not a render of the current "
                   "simulator state; state/action loop is closed-loop and real"),
    }
    write_json(out / "summary.json", final_payload)
    write_json(out / "initial_states.json", initial_states)
    write_json(out / "shadow_summary.json", {
        "per_episode": [s.get("shadow") for s in summaries],
        "all_candidate_not_executed": all(
            (s.get("shadow", {}).get("candidate_not_executed_all", True)) for s in summaries),
    })
    client.close()
    log("[done] %d episodes, %d success" % (len(summaries),
                                           sum(1 for s in summaries if s["success"])))
    # The persistent pi05 server is intentionally left running; stop it explicitly if needed.
    del launcher, app, env, raw, cs, cfg


if __name__ == "__main__":
    main()
