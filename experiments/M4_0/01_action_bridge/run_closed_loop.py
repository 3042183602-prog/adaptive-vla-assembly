#!/usr/bin/env python3
"""M4.0 Track A - real pi0.5 closed loop on Stage 0 training environments (A3) and Shadow A4.

Two processes are mandatory on m361-lab: JAX/pi0.5 in /dev/shm/pi05_venv and Isaac/PhysX in
/home/student4/IsaacLab/env_isaaclab.  This script is the Isaac side.  It consumes the existing
M3.13 pi05_server.py over localhost; it does not import JAX and does not modify the server.

A3: every executed action is the frozen pi0.5 action (bridge delta=0).
A4: the same frozen pi0.5 action is executed; Stage 0 belief + a diagnostic candidate delta are
    computed and logged, but the candidate is never sent to env.step.

Vision caveat: this host cannot render the task (RTX unavailable; NewtonWarp cannot instantiate
the Factory hole articulation).  Images are real M3.12.1 recordings, one frame per control step.
The state channel is closed-loop; the vision channel is NOT closed-loop.  Do not read this as a
visual closed-loop result.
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
from action_bridge import ActionBridge, POS_ACTION_THRESHOLD  # noqa: E402
from shadow_adapter import BeliefResidualAdapter  # noqa: E402

HOME = Path(os.path.expanduser("~"))
ROOT = HOME if (HOME / "experiments/pi05_belief_adapt").exists() else HERE.parents[2]
NORM_STATS = (HOME / "experiments/pi05_zerith_workspace/assets/pi05_belief_zerith/"
              "zerith_m3_11_0/norm_stats.json")
REGISTRY = ROOT / "results/stage0/registry/environments.json"
BELIEF_PKL = ROOT / "results/stage0/belief/ensemble_C_plus_history_and_last_H.pkl"
BELIEF_DATASET = ROOT / "results/stage0/belief/dataset.npz"
BELIEF_DIR = ROOT / "experiments/pi05_belief_adapt/m3_14"
DATA_ROOT = ROOT if (ROOT / "data/m3_12_1/raw/formal/ep_000_b").exists() else (HOME / "adaptive_vla_assembly")
DEFAULT_EPISODE = DATA_ROOT / "data/m3_12_1/raw/formal/ep_000_b"
PEG_BODY = "/World/envs/env_.*/HeldAsset/forge_round_peg_8mm"
HOLE_BODY = "/World/envs/env_.*/FixedAsset/forge_hole_8mm/forge_hole_8mm"
H_HOLE = 0.025

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--mode", default="a3", choices=("a3", "shadow"))
ap.add_argument("--native", action="store_true", help="native factory hole, not a Stage0 asset")
ap.add_argument("--env-ids", default="", help="comma separated Stage0 env ids; default all train")
ap.add_argument("--episodes", type=int, default=1, help="episodes per environment")
ap.add_argument("--max-steps", type=int, default=149)
ap.add_argument("--seed", type=int, default=20270601)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--vision", default="recorded", choices=("recorded", "constant"))
ap.add_argument("--episode", default=str(DEFAULT_EPISODE))
ap.add_argument("--server-host", default="127.0.0.1")
ap.add_argument("--server-port", type=int, default=47811)
ap.add_argument("--tag", default="")
args, _unknown = ap.parse_known_args()
OUT = Path(args.out_dir); OUT.mkdir(parents=True, exist_ok=True)
(OUT / "logs").mkdir(exist_ok=True)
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


class Pi05Client:
    """Blocking localhost client for M3.13 pi05_server.py (no JAX import here)."""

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
        # Do NOT send the server shutdown command: one server serves the whole A3/A4 campaign.
        # Closing the socket makes the server recv() return EOF and accept the next client.
        try:
            self.sock.close()
        except Exception:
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


def load_registry():
    d = json.loads(REGISTRY.read_text(encoding="utf-8"))
    return d["environments"]


def selected_rows():
    if args.native:
        return [None]
    reg = load_registry()
    if args.env_ids:
        want = [x.strip() for x in args.env_ids.split(",") if x.strip()]
        by = {r["env_id"]: r for r in reg}
        missing = [x for x in want if x not in by]
        if missing:
            raise SystemExit("unknown env ids: " + ",".join(missing))
        return [by[x] for x in want]
    return [r for r in reg if r["split"] == "train"]


def build_env(row, env_idx):
    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": True, "enable_cameras": False})
    app = launcher.app
    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.sensors import ContactSensorCfg
    from isaaclab_tasks.utils import parse_env_cfg
    cfg = parse_env_cfg("IsaacContrib-Factory-PegInsert-Direct", device=args.device, num_envs=1)
    cfg.seed = int(args.seed + 100000 * env_idx)
    if row is not None:
        cfg.task.fixed_asset.spawn.usd_path = str(row["usd_path"])
        cfg.task.fixed_asset_cfg.friction = float(row["friction"])
        cfg.task.fixed_asset_cfg.diameter = float(2.0 * (0.003993 + row["clearance_um"] * 1e-6))
    cfg.task.fixed_asset.spawn.activate_contact_sensors = True
    cfg.task.held_asset.spawn.activate_contact_sensors = True
    cfg.scene.held_contact = ContactSensorCfg(
        prim_path=PEG_BODY, filter_prim_paths_expr=[HOLE_BODY], update_period=0.0,
        history_length=0, debug_vis=False, track_air_time=False, track_contact_points=False,
        force_threshold=1e-9)
    env = gym.make("IsaacContrib-Factory-PegInsert-Direct", cfg=cfg)
    raw = env.unwrapped
    meta = {
        "task": "IsaacContrib-Factory-PegInsert-Direct",
        "native_factory_hole": row is None,
        "stage0_env_id": None if row is None else row["env_id"],
        "stage0_usd_path": None if row is None else row["usd_path"],
        "stage0_usd_sha256": None if row is None else row["usd_sha256"],
        "stage0_split": None if row is None else row["split"],
        "clearance_um": None if row is None else row["clearance_um"],
        "friction": None if row is None else row["friction"],
        "mount_tilt_deg_registry": None if row is None else row["mount_tilt_deg"],
        "mount_tilt_applied": False,
        "mount_tilt_note": ("Factory reset owns the fixed-asset pose and re-pins it; this run "
                            "uses the Stage0 collision USD + friction, not the registry mount tilt"),
        "ema_factor": float(raw.cfg.ctrl.ema_factor),
        "pos_action_threshold": np.asarray(raw.cfg.ctrl.pos_action_threshold, float).tolist(),
        "rot_action_threshold": np.asarray(raw.cfg.ctrl.rot_action_threshold, float).tolist(),
        "pos_action_bounds": np.asarray(raw.cfg.ctrl.pos_action_bounds, float).tolist(),
        "success_threshold": float(raw.cfg_task.success_threshold),
        "step_dt": float(raw.step_dt),
        "decimation": int(raw.cfg.decimation),
        "physics_dt": float(raw.physics_dt),
        "renderer": "NONE (enable_cameras=False; RTX BLOCKED)",
    }
    return launcher, app, env, raw, meta


def measure(raw, cs):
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
    Fax = float(np.dot(F, a_h))
    Frad = float(np.linalg.norm(F - Fax * a_h))
    return {
        "fixed_pos": fp.tolist(), "fixed_quat": fq.tolist(),
        "tip_pos": tp.tolist(), "tip_quat": tq.tolist(),
        "hole_axis": a_h.tolist(), "tip_axis": a_p.tolist(),
        "depth_mm": round(depth, 4),
        "lateral_mm": round(float(np.linalg.norm(lat_vec)), 4),
        "lat_vec_mm": lat_vec.tolist(),
        "tilt_deg": round(tilt, 4),
        "contact_force_n": round(float(np.linalg.norm(F)), 4),
        "contact_force_radial_n": round(Frad, 4),
        "contact_force_axial_n": round(Fax, 4),
        "contact_force": F.tolist(),
        "in_contact": bool(float(np.linalg.norm(F)) > 0.2),
        "peg_tip_s_mm": round(float(np.clip(H_HOLE * 1000.0 - depth, -3.0, 25.0)), 4),
    }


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


def reset_env(env, seed):
    try:
        out = env.reset(seed=int(seed))
    except TypeError:
        out = env.reset()
    if isinstance(out, tuple):
        out = out[0]
    return out


def trust_state(belief):
    if belief is None:
        return "NO_BELIEF"
    if not belief.get("finite", False):
        return "NONFINITE"
    if not belief.get("within_train_range", True):
        return "OOD"
    if float(belief.get("sigma_um", 0.0)) > 60.1:
        return "LOW_CONFIDENCE"
    return "TRUSTED"


def load_belief():
    sys.path.insert(0, str(BELIEF_DIR))
    import online_belief_features as OBF  # noqa: E402
    predictor = OBF.BeliefPredictor(str(BELIEF_PKL), dataset_path=str(BELIEF_DATASET))
    return OBF, predictor


def episode_loop(env, raw, cs, bridge, client, frames, zrec, meta, env_row, env_idx, ep_idx,
                 belief_pack):
    OBF, predictor = belief_pack if belief_pack is not None else (None, None)
    history = OBF.Stage0OnlineHistory(env_row["env_id"]) if (args.mode == "shadow" and OBF) else None
    adapter = BeliefResidualAdapter() if args.mode == "shadow" else None
    ep_seed = int(args.seed + 100000 * env_idx + ep_idx)
    reset_env(env, ep_seed)
    rows = []
    m0 = measure(raw, cs)
    st0, prev0, _x0 = proprio30(raw)
    fi0 = 0
    t0 = time.time()
    _a32, _a6, wrep = client.sample(st0, frames["cam_a"][fi0], frames["cam_b"][fi0],
                                  noise_key=100000 + 1000 * env_idx + 100 * ep_idx)
    warm_s = time.time() - t0
    for k in range(args.max_steps):
        m_pre = m0 if k == 0 else measure(raw, cs)
        st, prev_act, obs_policy = proprio30(raw)
        fi = min(k if args.vision == "recorded" else 0, len(frames["cam_a"]) - 1)
        rgb_a, rgb_b = frames["cam_a"][fi], frames["cam_b"][fi]
        t1 = time.time()
        a32, a6, srep = client.sample(st, rgb_a, rgb_b,
                                      noise_key=100000 + 1000 * env_idx + 100 * ep_idx + k + 1)
        rtt = time.time() - t1
        base_step = bridge.step_from_decoded(a6[0], delta=None, row=0)
        base_action = np.asarray(base_step.final_action, dtype=np.float32)
        shadow = None
        if args.mode == "shadow":
            lat = np.asarray(m_pre["lat_vec_mm"], dtype=np.float64)
            lat_norm = float(np.linalg.norm(lat))
            cmd_lat_um = 0.0
            if lat_norm > 1e-9:
                cmd_lat_um = float(np.dot(base_action[:3].astype(np.float64) * 0.02,
                                          lat / lat_norm) * 1e6)
            proxy = {
                "target_offset_um": max(0.0, float(m_pre["lateral_mm"]) * 1000.0 + cmd_lat_um),
                "steady_joint_pos_um": float(m_pre["lateral_mm"]) * 1000.0,
                "steady_actual_offset_um": float(m_pre["lateral_mm"]) * 1000.0,
                "steady_force_n": float(m_pre["contact_force_n"]),
                "steady_radial_force_n": float(m_pre["contact_force_radial_n"]),
                "steady_axial_force_n": float(m_pre["contact_force_axial_n"]),
                "steady_force_vector_n": m_pre["contact_force"],
                "peg_tilt_deg": float(m_pre["tilt_deg"]),
                "peg_tip_s_mm": float(m_pre["peg_tip_s_mm"]),
                "hold_index": int(k),
                "n_contact_rows_last": 1 if m_pre["in_contact"] else 0,
                "penetration_mm": 0.0,
            }
            xrow = history.add_executed_step(proxy)
            belief = predictor.predict(xrow["x77"])
            cand = adapter.candidate(m_pre["lat_vec_mm"], belief, contact=m_pre["in_contact"],
                                     pos_threshold=float(POS_ACTION_THRESHOLD[0]))
            cand_bridge = bridge.step_from_decoded(base_action, delta=cand.candidate_delta)
            shadow = {
                "proxy_step": proxy,
                "belief": belief,
                "belief_mu_um": belief["mu_um"],
                "belief_sigma_um": belief["sigma_um"],
                "trust_state": trust_state(belief),
                "ood_score": belief["max_abs_z"],
                "within_train_range": belief["within_train_range"],
                "n_out_of_range_dims": belief["n_out_of_range_dims"],
                "candidate_delta": cand.candidate_delta,
                "candidate_delta_norm": cand.candidate_delta_norm,
                "candidate_reason": cand.reason,
                "candidate_step_um": cand.candidate_step_um,
                "candidate_confidence": cand.confidence,
                "belief_mu_effective_um": cand.belief_mu_effective_um,
                "belief_sigma_effective_um": cand.belief_sigma_effective_um,
                "belief_saturated": cand.belief_saturated,
                "candidate_final_if_executed": cand_bridge.final_action,
                "candidate_clamp_hits": cand_bridge.clamp_hits,
                "candidate_clamp_count": cand_bridge.clamp_count,
                "candidate_not_executed": True,
            }
        exec_step = bridge.step_for_group("A", base_action, delta=None, row=0)
        final = np.asarray(exec_step.final_action, dtype=np.float32).reshape(1, 6)
        import torch
        t2 = time.time()
        with torch.no_grad():
            _o, rew, term, trunc, info = env.step(
                torch.as_tensor(final, dtype=torch.float32, device=args.device))
        step_s = time.time() - t2
        ema_after = np.asarray(raw.actions[0].detach().cpu().numpy(), np.float32)
        _st_next, _prev_next, next_obs = proprio30(raw)
        next_ema_in = np.asarray(next_obs[13:19], np.float32)
        m1 = measure(raw, cs)
        succ = raw._get_curr_successes(float(raw.cfg_task.success_threshold), check_rot=True)
        auto_reset = bool(torch.as_tensor(term).reshape(-1)[0]
                          or torch.as_tensor(trunc).reshape(-1)[0])
        ema_err = None if auto_reset else float(np.max(np.abs(
            ema_after - (np.float32(0.2) * final[0] + np.float32(0.8) * prev_act))))
        next_err = None if auto_reset else float(np.max(np.abs(ema_after - next_ema_in)))
        row = {
            "environment_id": "FACTORY_NATIVE" if env_row is None else env_row["env_id"],
            "episode_id": int(ep_idx), "seed": ep_seed, "k": int(k), "steps": int(k + 1),
            "obs_policy": obs_policy.tolist(),
            "proprio": st.tolist(),
            "raw_action": a6[0].tolist(),
            "raw_action_32_row0": a32[0].tolist(),
            "ema_action": ema_after.tolist(),
            "applied_action": ema_after.tolist(),
            "next_step_ema_in": next_ema_in.tolist(),
            "env_auto_reset": auto_reset,
            "action_applied_valid": not auto_reset,
            "action_applied_equals_next_ema": (None if auto_reset else bool(next_err == 0.0)),
            "ema_formula_max_abs": ema_err,
            "bridge": exec_step.as_dict(),
            "base_action": exec_step.base_action,
            "final_action": final[0].tolist(),
            "env_input_action": final[0].tolist(),
            "delta": exec_step.delta,
            "clamp_hits": exec_step.clamp_hits,
            "clamp_count": exec_step.clamp_count,
            "reward": float(torch.as_tensor(rew).reshape(-1)[0]),
            "terminated": bool(torch.as_tensor(term).reshape(-1)[0]),
            "truncated": bool(torch.as_tensor(trunc).reshape(-1)[0]),
            "success": bool(succ[0]),
            "infer_seconds": float(srep.get("infer_seconds") or 0.0),
            "rtt_seconds": round(rtt, 4),
            "env_step_seconds": round(step_s, 4),
            "vision_frame": int(fi),
        }
        row.update(m1)
        if shadow is not None:
            row["shadow"] = shadow
            row["belief_mu_um"] = shadow["belief_mu_um"]
            row["belief_sigma_um"] = shadow["belief_sigma_um"]
            row["ood_score"] = shadow["ood_score"]
            row["trust_state"] = shadow["trust_state"]
            row["candidate_delta"] = shadow["candidate_delta"]
            row["final_action"] = final[0].tolist()
        rows.append(row)
        m0 = m1
        if k % 16 == 0 or k == args.max_steps - 1:
            emit("STEP", {kk: row[kk] for kk in (
                "k", "depth_mm", "lateral_mm", "tilt_deg", "contact_force_n", "success",
                "env_step_seconds", "infer_seconds", "clamp_count")})
        if row["terminated"] or row["truncated"]:
            log("[stop] episode ended at k=%d" % k)
            break
    if history is not None:
        history.end_episode()
    depths = [r["depth_mm"] for r in rows]
    lats = [r["lateral_mm"] for r in rows]
    forces = [r["contact_force_n"] for r in rows]
    summary = {
        "environment_id": "FACTORY_NATIVE" if env_row is None else env_row["env_id"],
        "episode_id": int(ep_idx), "seed": ep_seed,
        "steps_executed": len(rows),
        "max_steps": args.max_steps,
        "success": bool(any(r["success"] for r in rows)),
        "ever_in_contact": bool(any(r["in_contact"] for r in rows)),
        "n_contact_steps": int(sum(1 for r in rows if r["in_contact"])),
        "max_contact_force_n": max(forces) if forces else None,
        "depth_mm_first": depths[0] if depths else None,
        "depth_mm_last": depths[-1] if depths else None,
        "depth_mm_max": max(depths) if depths else None,
        "downstroke_mm": (depths[-1] - depths[0]) if depths else None,
        "n_steps_depth_gt_25mm": int(sum(1 for d in depths if d > 25.0)),
        "lateral_mm_first": lats[0] if lats else None,
        "lateral_mm_last": lats[-1] if lats else None,
        "lateral_mm_min": min(lats) if lats else None,
        "tilt_deg_last": rows[-1]["tilt_deg"] if rows else None,
        "auto_reset_steps": int(sum(1 for r in rows if r["env_auto_reset"])),
        "ema_contract_pairs": int(sum(1 for r in rows[1:] if not r["env_auto_reset"])),
        "ema_contract_pairs_exact": int(sum(1 for r in rows[1:]
                                            if r["action_applied_equals_next_ema"] is True)),
        "ema_contract_max_abs": max((r["ema_formula_max_abs"] for r in rows
                                     if r["ema_formula_max_abs"] is not None), default=None),
        "clamp_hits_total": int(sum(r["clamp_count"] for r in rows)),
        "warmup_seconds": round(warm_s, 3),
        "wall_seconds": round(time.time() - T0, 2),
    }
    if args.mode == "shadow":
        mus = [r["belief_mu_um"] for r in rows if r.get("belief_mu_um") is not None]
        sig = [r["belief_sigma_um"] for r in rows if r.get("belief_sigma_um") is not None]
        summary.update({
            "belief_calls": len(mus),
            "belief_mu_first": mus[0] if mus else None,
            "belief_mu_last": mus[-1] if mus else None,
            "belief_sigma_last": sig[-1] if sig else None,
            "ood_rows": int(sum(1 for r in rows if r.get("trust_state") == "OOD")),
            "candidate_not_executed_all": bool(all(
                r.get("shadow", {}).get("candidate_not_executed", True) for r in rows)),
            "candidate_delta_norm_mean": (float(np.mean([np.linalg.norm(r["candidate_delta"])
                                                         for r in rows if "candidate_delta" in r]))
                                          if rows else None),
        })
    tag = args.tag or ("shadow" if args.mode == "shadow" else "a3")
    stem = "%s_%s_ep%03d" % (tag, summary["environment_id"], ep_idx)
    payload = {"summary": summary, "rows": rows, "env": meta,
               "bridge_provenance": bridge.provenance(),
               "vision": {"mode": args.vision, "episode": args.episode,
                          "n_frames": len(frames["cam_a"]),
                          "closed_loop": False,
                          "caveat": "real recording, not a render of the current state"}}
    (OUT / (stem + ".json")).write_text(json.dumps(payload, indent=1, default=str),
                                        encoding="utf-8")
    (OUT / (stem + ".jsonl")).write_text(
        "\n".join(json.dumps(r, default=str) for r in rows) + "\n", encoding="utf-8")
    np.savez_compressed(
        OUT / (stem + ".npz"),
        raw_action_6=np.asarray([r["raw_action"] for r in rows], np.float32),
        ema_action_6=np.asarray([r["ema_action"] for r in rows], np.float32),
        applied_action_6=np.asarray([r["applied_action"] for r in rows], np.float32),
        next_ema_in_6=np.asarray([r["next_step_ema_in"] for r in rows], np.float32),
        final_action_6=np.asarray([r["final_action"] for r in rows], np.float32),
        delta_6=np.asarray([r["delta"] for r in rows], np.float32),
        proprio_30=np.asarray([r["proprio"] for r in rows], np.float32),
        obs_policy_19=np.asarray([r["obs_policy"] for r in rows], np.float32),
        model_action_32_row0=np.asarray([r["raw_action_32_row0"] for r in rows], np.float32),
        depth_mm=np.asarray([r["depth_mm"] for r in rows], np.float32),
        lateral_mm=np.asarray([r["lateral_mm"] for r in rows], np.float32),
        lat_vec_mm=np.asarray([r["lat_vec_mm"] for r in rows], np.float32),
        tilt_deg=np.asarray([r["tilt_deg"] for r in rows], np.float32),
        contact_force_n=np.asarray([r["contact_force_n"] for r in rows], np.float32),
        contact_force=np.asarray([r["contact_force"] for r in rows], np.float32),
        reward=np.asarray([r["reward"] for r in rows], np.float32),
        success=np.asarray([r["success"] for r in rows], bool),
        terminated=np.asarray([r["terminated"] for r in rows], bool),
        truncated=np.asarray([r["truncated"] for r in rows], bool),
        clamp_hits=np.asarray([r["clamp_hits"] for r in rows], bool),
    )
    return summary, rows


def main():
    if not NORM_STATS.exists():
        raise SystemExit("norm stats not found: " + str(NORM_STATS))
    if args.mode == "shadow":
        if not BELIEF_PKL.exists() or not BELIEF_DATASET.exists():
            raise SystemExit("Stage0 belief artifacts not found")
    rows_env = selected_rows()
    bridge = ActionBridge(NORM_STATS)
    zrec, rec_meta, frames = load_episode_frames(args.episode)
    belief_pack = load_belief() if args.mode == "shadow" else None
    client = Pi05Client(args.server_host, args.server_port)
    index = {"stage": "M4.0 Track A", "mode": args.mode, "native": args.native,
             "args": vars(args), "registry": str(REGISTRY),
             "norm_stats": str(NORM_STATS), "episodes": []}
    all_summaries = []
    for env_idx, row in enumerate(rows_env):
        log("[env] %d/%d %s" % (env_idx + 1, len(rows_env),
                                "FACTORY_NATIVE" if row is None else row["env_id"]))
        launcher, app, env, raw, meta = build_env(row, env_idx)
        cs = raw.scene["held_contact"]
        try:
            for ep in range(args.episodes):
                summary, _rows = episode_loop(env, raw, cs, bridge, client, frames, zrec, meta,
                                              row, env_idx, ep, belief_pack)
                all_summaries.append(summary)
                index["episodes"].append(summary)
                log("[episode] " + json.dumps(summary, default=str))
                (OUT / "index.json").write_text(json.dumps(index, indent=1, default=str),
                                                encoding="utf-8")
        finally:
            # Do NOT call app.close(): on this host Kit shutdown can block in a futex while
            # still holding a localhost client connection, which stalls the single-threaded
            # pi05 server for every later run.  The process is hard-exited after the last
            # episode; the OS releases the socket and GPU context.
            del app
            del launcher
    index["n_episodes"] = len(all_summaries)
    index["n_success"] = int(sum(1 for s in all_summaries if s["success"]))
    index["episodes_total"] = len(all_summaries)
    index["wall_seconds"] = round(time.time() - T0, 2)
    index["max_steps"] = args.max_steps
    (OUT / "index.json").write_text(json.dumps(index, indent=1, default=str), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps({
        "mode": args.mode, "n_episodes": len(all_summaries),
        "n_success": index["n_success"], "episodes": all_summaries,
        "bridge_provenance": bridge.provenance(), "wall_seconds": index["wall_seconds"],
    }, indent=1, default=str), encoding="utf-8")
    client.close()
    log("[done] " + json.dumps({k: index[k] for k in (
        "n_episodes", "n_success", "wall_seconds")}, default=str))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
