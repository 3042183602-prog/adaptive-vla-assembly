#!/usr/bin/env python3
"""M4.0-0 Review 4 - can a perfect (Oracle) physical belief improve the policy?

Diagnostic offline simulation only.  Three primary conditions at the same matched state:

  pi05_raw       frozen pi0.5 action, no residual
  pi05_oracle    frozen pi0.5 action + a FIXED, INTERPRETABLE rule residual driven by the true
                 physical belief (gap/tilt/contact; friction/taper/chamfer are recorded but are
                 outside the estimator's 3-target output contract)
  pi05_estimated frozen pi0.5 action + the same rule driven by the frozen Stage-0 ensemble estimate

The rule is NOT a trained adapter.  It scales the approach and lateral components by the believed
clearance (and slightly by tilt):
    s_lat = 0.45 + 0.55 * clip(gap/300, 0, 1)
    s_z   = 0.30 + 0.70 * clip(gap/300, 0, 1)
    s_lat *= 1 - 0.25 * clip(tilt/1deg, 0, 1)
    a_exec[0:2] = a_pi[0:2] * s_lat ; a_exec[2] = a_pi[2] * s_z

The key test is not that the interface changes an action; it is whether the Oracle changes any
physical quantity (peak force / depth / entry) relative to the raw policy.  If even the Oracle
cannot, the bottleneck is the policy/executor, not belief estimation.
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
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

from isaaclab.app import AppLauncher  # noqa: E402
_LAUNCHER = AppLauncher({"headless": True, "enable_cameras": False})
_APP = _LAUNCHER.app

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit_common as C  # noqa: E402

HOME = Path(os.path.expanduser("~"))
ROOT = Path(C.REPO)
DATA_ROOT = Path(C.DATA_ROOT)
DEFAULT_EPISODE = DATA_ROOT / "m3_12_1" / "raw" / "formal" / "ep_000_b"
if not DEFAULT_EPISODE.exists():
    DEFAULT_EPISODE = Path("/home/student4/adaptive_vla_assembly/data/m3_12_1/raw/formal/ep_000_b")

ap = argparse.ArgumentParser()
ap.add_argument("--env-id", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--belief-json", required=True)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--server-host", default="127.0.0.1")
ap.add_argument("--server-port", type=int, default=47831)
ap.add_argument("--episode", default=str(DEFAULT_EPISODE))
ap.add_argument("--states-json", default="")
args = ap.parse_args()

OUT = Path(args.out)
OUT.parent.mkdir(parents=True, exist_ok=True)


def log(*xs):
    print(*xs, flush=True)


class Pi05Client:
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

    def sample(self, state30, rgb_a, rgb_b, noise_key):
        self.n += 1
        rep = self.call({"state30": np.asarray(state30, np.float32).tolist(),
                         "img_a_png_b64": self.png_b64(rgb_a),
                         "img_b_png_b64": self.png_b64(rgb_b),
                         "noise_key": int(noise_key)})
        if not rep.get("ok"):
            raise RuntimeError("server error: " + json.dumps(rep)[:2000])
        return (np.asarray(rep["model_actions_32"], np.float32),
                np.asarray(rep["env_actions_6"], np.float32), rep)

    def close(self, shutdown=False):
        if shutdown:
            try:
                self.call({"cmd": "shutdown"})
            except Exception:
                pass
        try:
            self.sock.close()
        except Exception:
            pass


def load_frames(path):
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


def rule(a_pi, belief):
    """Fixed diagnostic rule; belief is [clearance_um, tilt_deg, contact_level]."""
    a = np.asarray(a_pi, np.float32).copy()
    gap = float(np.clip(belief[0] / 300.0, 0.0, 1.0))
    tilt = float(np.clip(abs(belief[1]) / 1.0, 0.0, 1.0))
    s_lat = 0.45 + 0.55 * gap
    s_z = 0.30 + 0.70 * gap
    s_lat *= (1.0 - 0.25 * tilt)
    out = a.copy()
    out[0:2] = a[0:2] * s_lat
    out[2] = a[2] * s_z
    return out, {"gap_norm": gap, "tilt_norm": tilt, "s_lat": float(s_lat),
                 "s_z": float(s_z), "rule": "diagnostic_clearance_scaling_v1",
                 "trained_adapter": False}


def run_condition(h, client, frames, condition, belief, spec, steps, state_idx):
    C.reset_matched(h, spec)
    rows = []
    for k in range(steps):
        st30, prev, obs = proprio30(h["raw"])
        fi = min(k, len(frames["cam_a"]) - 1)
        rgb_a, rgb_b = frames["cam_a"][fi], frames["cam_b"][fi]
        nk = 910000 + 1000 * int(state_idx) + k
        a32, a6, srep = client.sample(st30, rgb_a, rgb_b, nk)
        a_pi = np.asarray(a6[0], np.float32)
        if condition == "pi05_raw":
            a_exec = a_pi.copy()
            rinfo = {"rule": "none", "trained_adapter": False}
        else:
            a_exec, rinfo = rule(a_pi, belief)
        pre = C.measure(h)
        C.step(h, a_exec)
        post = C.measure(h)
        rows.append({
            "k": k, "vision_frame": fi,
            "state30": st30.tolist(), "prev_action": np.asarray(prev).tolist(),
            "model_action_6": a_pi.tolist(),
            "executed_action_6": np.asarray(a_exec, np.float32).tolist(),
            "residual_6": (np.asarray(a_exec, np.float32) - a_pi).tolist(),
            "residual_norm": float(np.linalg.norm(np.asarray(a_exec) - a_pi)),
            "rule": rinfo, "belief": list(map(float, belief)),
            "belief_source": ("none" if condition == "pi05_raw" else condition),
            "pre": pre, "post": post,
            "force_n": post["contact_force_n"], "depth_mm": post["depth_mm"],
            "infer_seconds": float(srep.get("infer_seconds") or 0.0),
            "rtt_seconds": None,
        })
    forces = [r["force_n"] for r in rows]
    depths = [r["depth_mm"] for r in rows]
    return {
        "condition": condition, "belief": list(map(float, belief)),
        "rows": rows,
        "summary": {
            "steps": len(rows),
            "peak_force_n": float(max(forces)) if forces else 0.0,
            "final_force_n": float(forces[-1]) if forces else 0.0,
            "max_depth_mm": float(max(depths)) if depths else 0.0,
            "final_depth_mm": float(depths[-1]) if depths else 0.0,
            "entered_1mm": bool(depths and max(depths) > 1.0),
            "any_success": bool(any(r["post"].get("success") for r in rows)),
            "n_contact_steps": int(sum(1 for r in rows if r["post"].get("in_contact"))),
            "mean_infer_seconds": float(np.mean([r["infer_seconds"] for r in rows])) if rows else None,
        },
    }


def main():
    reg = json.load(open(os.path.join(C.REGISTRY), encoding="utf-8"))
    row = {e["env_id"]: e for e in reg["environments"]}[args.env_id]
    bidata = json.load(open(args.belief_json, encoding="utf-8"))
    best = bidata["envs"][args.env_id]
    if args.states_json:
        states = json.load(open(args.states_json, encoding="utf-8"))
    else:
        states = [
            {"name": "near_axis", "lateral_um": 30.0, "azimuth_rad": 0.0,
             "tilt_deg": 0.4, "gap_um": 500.0},
            {"name": "off_axis", "lateral_um": 250.0, "azimuth_rad": 0.0,
             "tilt_deg": 0.8, "gap_um": 500.0},
        ]
    true_gap = float(row["clearance_um"])
    oracle = [true_gap, float(states[0]["tilt_deg"]) + abs(float(row.get("mount_tilt_deg", 0.0))), 0.0]
    estimated = [float(best["mu_um_median"]), float(best["tilt_deg_median"]),
                 float(best["contact_level_median"])]
    z, meta, frames = load_frames(args.episode)
    client = Pi05Client(args.server_host, args.server_port)
    report = {
        "schema": "m4_0.review4.oracle_belief.v1",
        "stage": "M4.0-0 Review 4 (diagnostic offline simulation)",
        "env_id": args.env_id,
        "env_truth": {k: row[k] for k in ("clearance_um", "taper_um", "chamfer_um",
                                          "friction", "mount_tilt_deg")},
        "oracle_belief_3d": oracle,
        "estimated_belief_3d": estimated,
        "belief_dimensions": {
            "estimator_contract": "3 targets: clearance_um / tilt_deg / contact_level",
            "not_in_estimator": ["friction", "taper_um", "chamfer_um"],
            "note": ("A strict same-dimension Oracle cannot carry friction/taper/chamfer; "
                     "those are recorded in env_truth and are outside the frozen estimator's "
                     "output contract."),
        },
        "rule": {
            "name": "diagnostic_clearance_scaling_v1", "trained_adapter": False,
            "s_lat": "0.45 + 0.55*clip(gap/300,0,1); *= 1 - 0.25*clip(|tilt|/1deg,0,1)",
            "s_z": "0.30 + 0.70*clip(gap/300,0,1)",
            "authority": "dims 0,1,2 only; dims 3,4 are overwritten by the env; dim 5 untouched",
        },
        "vision": {"source": str(args.episode), "mode": "recorded real frames",
                   "closed_loop": False,
                   "reason": "RTX unavailable; the state loop is closed, the vision channel is not"},
        "states": [], "status": None,
    }
    h = None
    try:
        for si, spec in enumerate(states):
            # Same-state action comparison: one pi0.5 call, all three executed actions.
            C.reset_matched(h := C.build_env(row) if si == 0 else h, spec)
            st30, prev, obs = proprio30(h["raw"])
            fi = 0
            a32, a6, srep = client.sample(st30, frames["cam_a"][fi], frames["cam_b"][fi],
                                          900000 + 1000 * si)
            a_pi = np.asarray(a6[0], np.float32)
            true_tilt = float(spec["tilt_deg"]) + abs(float(row.get("mount_tilt_deg", 0.0)))
            a_or, r_or = rule(a_pi, [true_gap, true_tilt, 0.0])
            a_est, r_est = rule(a_pi, estimated)
            same = {
                "spec": spec, "pi05_action": a_pi.tolist(),
                "oracle_action": np.asarray(a_or, np.float32).tolist(),
                "estimated_action": np.asarray(a_est, np.float32).tolist(),
                "delta_oracle": (np.asarray(a_or) - a_pi).tolist(),
                "delta_estimated": (np.asarray(a_est) - a_pi).tolist(),
                "delta_oracle_norm": float(np.linalg.norm(np.asarray(a_or) - a_pi)),
                "delta_estimated_norm": float(np.linalg.norm(np.asarray(a_est) - a_pi)),
                "oracle_vs_estimated_action_l2": float(np.linalg.norm(np.asarray(a_or) - a_est)),
                "belief_oracle": [true_gap, true_tilt, 0.0],
                "belief_estimated": estimated,
                "belief_gap_um": float(true_gap - estimated[0]),
                "oracle_rule": r_or, "estimated_rule": r_est,
            }
            rec = {"same_state": same, "conditions": {}}
            for cond, belief in (("pi05_raw", [0.0, 0.0, 0.0]),
                                 ("pi05_oracle", [true_gap, float(spec["tilt_deg"]) + abs(float(row.get("mount_tilt_deg", 0.0))), 0.0]),
                                 ("pi05_estimated", estimated)):
                log("COND", args.env_id, spec["name"], cond)
                rec["conditions"][cond] = run_condition(
                    h, client, frames, cond, belief, spec, args.steps, si)
            report["states"].append(rec)
            C.write_json(args.out, report)
    finally:
        try:
            client.close(shutdown=False)
        except Exception:
            pass
        try:
            if h is not None:
                h["env"].close()
        except Exception:
            pass
    # summaries and PASS/FAIL evidence
    comp = []
    for rec in report["states"]:
        c = rec["conditions"]
        comp.append({
            "state": rec["same_state"]["spec"]["name"],
            "raw_peak_force_n": c["pi05_raw"]["summary"]["peak_force_n"],
            "oracle_peak_force_n": c["pi05_oracle"]["summary"]["peak_force_n"],
            "estimated_peak_force_n": c["pi05_estimated"]["summary"]["peak_force_n"],
            "raw_max_depth_mm": c["pi05_raw"]["summary"]["max_depth_mm"],
            "oracle_max_depth_mm": c["pi05_oracle"]["summary"]["max_depth_mm"],
            "estimated_max_depth_mm": c["pi05_estimated"]["summary"]["max_depth_mm"],
            "raw_entered": c["pi05_raw"]["summary"]["entered_1mm"],
            "oracle_entered": c["pi05_oracle"]["summary"]["entered_1mm"],
            "estimated_entered": c["pi05_estimated"]["summary"]["entered_1mm"],
            "raw_success": c["pi05_raw"]["summary"]["any_success"],
            "oracle_success": c["pi05_oracle"]["summary"]["any_success"],
            "estimated_success": c["pi05_estimated"]["summary"]["any_success"],
            "same_state_delta_oracle_norm": rec["same_state"]["delta_oracle_norm"],
            "same_state_delta_estimated_norm": rec["same_state"]["delta_estimated_norm"],
            "belief_gap_um": rec["same_state"]["belief_gap_um"],
        })
    def any_better(key, metric, lower=True):
        vals = []
        for x in comp:
            raw, orc = x["raw_" + key], x["oracle_" + key]
            vals.append((orc < raw - 1e-9) if lower else (orc > raw + 1e-9))
        return bool(any(vals))
    report["comparison"] = comp
    report["findings"] = {
        "oracle_changes_action": bool(any(x["same_state_delta_oracle_norm"] > 1e-9 for x in comp)),
        "estimated_changes_action": bool(any(x["same_state_delta_estimated_norm"] > 1e-9 for x in comp)),
        "oracle_improves_peak_force": any_better("peak_force_n", "peak_force", lower=True),
        "oracle_improves_depth": any_better("max_depth_mm", "depth", lower=False),
        "oracle_enters_where_raw_does_not": bool(any(
            x["oracle_entered"] and not x["raw_entered"] for x in comp)),
        "estimated_improves_peak_force": bool(any(
            x["estimated_peak_force_n"] < x["raw_peak_force_n"] - 1e-9 for x in comp)),
        "any_condition_success": bool(any(
            x["raw_success"] or x["oracle_success"] or x["estimated_success"] for x in comp)),
        "max_pi05_residual_norm": float(max(
            max(x["same_state_delta_oracle_norm"], x["same_state_delta_estimated_norm"])
            for x in comp)),
    }
    f = report["findings"]
    strict_improvement = (f["oracle_improves_peak_force"] or f["oracle_improves_depth"]
                          or f["oracle_enters_where_raw_does_not"])
    report["status"] = "PASS" if strict_improvement else "FAIL"
    if not f["oracle_changes_action"]:
        report["conclusion"] = ("Oracle belief does not change any executed action; the residual "
                                "rule has no authority or the base action is zero. Bottleneck is "
                                "before belief (policy/executor or rule).")
    elif not strict_improvement:
        report["conclusion"] = ("Oracle belief changes the action but improves no physical metric; "
                                "the bottleneck is the policy/executor, not belief estimation.")
    else:
        report["conclusion"] = ("Oracle belief changes the action and improves at least one physical "
                                "metric; compare with the estimated-belief condition to see whether "
                                "estimation error is the remaining gap.")
    C.write_json(args.out, report)
    C.write_json(os.path.join(C.OUT_ROOT, "oracle_belief__%s.json" % args.env_id), report)
    log("RESULT " + json.dumps({"env_id": args.env_id, "status": report["status"],
                                  "findings": f, "comparison": comp}, indent=1))
    try:
        _APP.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()