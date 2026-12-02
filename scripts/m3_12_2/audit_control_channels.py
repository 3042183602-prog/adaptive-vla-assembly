#!/usr/bin/env python3
"""M3.12.2 Task 0 - empirical audit of the six action channels and of the observable channels.

Everything here is measured, not inferred from the channel names.  Three questions:

  A. Which world-frame motion does each action channel actually produce, at a real probing
     frequency, while the frozen policy is running?
     A held action is not an offset: factory_env.py recomputes
     target = fingertip_pos + 0.02 * actions_ema on every physics step, so a constant action is a
     velocity-like command, and a first attempt that measured a step response was swamped by the
     arm's own settling drift (kept in the log, superseded).  We therefore apply a
     SINGLE-FREQUENCY sine on one channel and project the realised tip displacement, yaw and PD
     wrench onto that frequency.  Smooth drift and the policy's own motion are orthogonal to the
     projection over an integer number of cycles and drop out.

  B. How much headroom does each channel have under the frozen policy, in contact?
     The action that reaches the environment is clamp(a_ppo + probe, -1, 1) (rl_games.py:303), so a
     probe on a channel that already sits at the bound is silently deleted.

  C. Is the controller's own PD wrench usable as a wideband observable?
     task_wrench = kp * pos_error + kd * (-vel) with no dead zone (factory_env.py:63).  The tip
     position is low pass (kp = 100 N/m against the arm's inertia); the wrench follows the target
     as soon as it moves.

Writes data/m3_12_2/results/control_audit.json.  Every number in docs/M3.12.2_CONTROL_AUDIT.md
comes from that file.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_lib as EL  # noqa: E402

OUT = EL.ROOT / "data" / "m3_12_2" / "results"
CHANNELS = [0, 1, 2, 3, 4, 5]
NAMES = ["action[0]", "action[1]", "action[2]", "action[3]", "action[4]", "action[5]"]
FS = EL.CONTROL_HZ
F_AUDIT = 1.875               # 8 control steps per cycle at 15 Hz
EXC_CYCLES = 4                # excited for 4 cycles
ANA_CYCLES = 3                # the last 3 are analysed (the first is a transient)
STEPS_PER_CYCLE = int(round(FS / F_AUDIT))
EXC_LEN = EXC_CYCLES * STEPS_PER_CYCLE
ANA_LEN = ANA_CYCLES * STEPS_PER_CYCLE
SETTLE = 8
AMP = 0.10
AMP_LIST = [0.004, 0.010, 0.020, 0.040]


def harmonic(series, f, fs=FS):
    """Complex first-harmonic amplitude (real - i*imag) of a (n, d) series at f over n samples."""
    x = np.asarray(series, float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    t = np.arange(n) / fs
    basis = np.stack([np.sin(2 * math.pi * f * t), np.cos(2 * math.pi * f * t)], 1)
    beta, *_ = np.linalg.lstsq(basis, x, rcond=None)
    out = beta[0] - 1j * beta[1]
    return out[0] if x.shape[1] == 1 else out


def main():
    import torch
    a = EL.parse_args()
    EL.launch(enable_cameras=False)
    env = EL.build_env(a.task, a.device)
    player = EL.load_policy(env, a.device)
    raw = env.unwrapped
    rep = {"task": a.task, "ctrl": EL.CTRL, "control_hz": FS,
           "audit": {"setup": {"f_hz": F_AUDIT, "amp": AMP, "exc_cycles": EXC_CYCLES,
                               "ana_cycles": ANA_CYCLES, "exc_len": EXC_LEN,
                               "ana_len": ANA_LEN, "settle": SETTLE}}}

    def obs_tensor(o, tag="x"):
        chain = [type(o).__name__]
        while isinstance(o, dict):
            o = o["policy"] if "policy" in o else next(iter(o.values()))
            chain.append(type(o).__name__)
        if not torch.is_tensor(o):
            o = torch.as_tensor(o)
        rep.setdefault("obs_chain", {})[tag] = chain
        return o

    def step_(act):
        return env.step(torch.as_tensor(act, dtype=torch.float32,
                                        device=a.device).reshape(1, 6))

    def pol_of(o):
        # env.step returns the raw observation dict, so the tensor must be extracted every step
        return player.get_action(obs_tensor(o, "step"), is_deterministic=True)

    def start(tilt, offset_mm=3.0, seed=None):
        rng = np.random.default_rng(seed if seed is not None else int(1000 * tilt) + 7)
        env.reset()
        obs, pert = EL.perturb_bore(raw, offset_mm, tilt, rng)
        op = obs_tensor(obs, "perturb")
        try:
            player.reset()
        except Exception:
            pass
        return op, pert

    def success_from(info, prev):
        s = prev
        for kk in ("logs_rew_curr_success", "log", "episode"):
            cont = info.get(kk) if isinstance(info, dict) else None
            if kk == "logs_rew_curr_success" and cont is not None:
                s = s or bool(float(torch.as_tensor(cont).reshape(-1)[0]) > 0)
            elif isinstance(cont, dict) and "logs_rew_curr_success" in cont:
                s = s or bool(float(torch.as_tensor(cont["logs_rew_curr_success"]
                                                   ).reshape(-1)[0]) > 0)
        return s

    def harmonic_run(tilt, channel, amp, seed=None):
        """Run the frozen policy, superimpose one sine on one channel, return the response."""
        op, pert = start(tilt, seed=seed)
        ts, tips, yaws, ws, aes, acs, deps = [], [], [], [], [], [], []
        succ, t, info = False, 0, {}
        while t < SETTLE + EXC_LEN + 1:
            priv = EL.priv_of(raw, op)
            fing = priv[14:17].astype(np.float64)
            fq = priv[17:21].astype(np.float64)
            a_ema = raw.actions[0].detach().cpu().numpy().astype(np.float64)
            w = EL.wrench_of(raw)
            pol = torch.as_tensor(pol_of(op), dtype=torch.float32,
                                  device=a.device).reshape(1, 6)
            a_ppo = pol[0].detach().cpu().numpy().astype(np.float64)
            act = a_ppo.copy()
            if SETTLE <= t < SETTLE + EXC_LEN:
                act[channel] += amp * math.sin(2 * math.pi * F_AUDIT * (t - SETTLE) / FS)
            op, rew, term, trunc, info = step_(act)
            succ = success_from(info, succ)
            ts.append(t); tips.append(fing); yaws.append(EL.yaw_of(fq)); ws.append(w)
            aes.append(a_ema); acs.append(act); deps.append(float(priv[16]) * 1000.0)
            if bool(torch.as_tensor(term).reshape(-1)[0]) or bool(
                    torch.as_tensor(trunc).reshape(-1)[0]):
                break
            t += 1
        ts = np.asarray(ts)
        # analysed window: the LAST ANA_LEN excited steps -> an integer number of cycles
        sel = np.where((ts >= SETTLE + EXC_LEN - ANA_LEN) & (ts < SETTLE + EXC_LEN))[0]
        tips = np.stack(tips); yaw = np.unwrap(np.asarray(yaws)); W = np.stack(ws)
        AE = np.stack(aes); AC = np.stack(acs)
        U = harmonic(AE[sel][:, channel], F_AUDIT)
        Ucmd = harmonic(AC[sel][:, channel], F_AUDIT)
        disp = tips[sel] - tips[sel].mean(0)               # mm-scale, mean removed for the snr
        Yd = harmonic(disp, F_AUDIT)
        Yy = harmonic(yaw[sel], F_AUDIT)
        Yw = harmonic(W[sel, :3], F_AUDIT)
        var_tot = float(np.sum(np.var(disp, 0))) + 1e-30
        return {
            "n_steps_run": int(len(ts)), "n_analysed": int(len(sel)), "success": bool(succ),
            "depth_mm_end": float(deps[-1]), "depth_mm_mean": float(np.mean(deps)),
            "U_realized_ema": abs(U), "U_cmd": float(abs(Ucmd)),
            "ema_attenuation": float(abs(U) / (abs(Ucmd) + 1e-12)),
            "Y_disp_mm": [float(np.linalg.norm(Yd)) * 1e3,
                          float(np.degrees(np.angle(Yd[np.argmax(np.abs(Yd))])))],
            "Y_disp_axis": [float(v) * 1e3 for v in np.abs(Yd)],
            "Y_disp_rms_mm": float(np.sqrt(var_tot)),
            "Y_disp_snr": float(np.sum(np.abs(Yd) ** 2) / var_tot),
            "Y_yaw_deg": [float(np.degrees(abs(Yy))), float(np.degrees(np.angle(Yy)))],
            "Y_wrench_N": [float(np.linalg.norm(Yw)),
                           float(np.degrees(np.angle(Yw[np.argmax(np.abs(Yw))])))],
            "Y_wrench_axis_N": [float(v) for v in np.abs(Yw)],
            "H_disp_mm_per_ema": float(np.linalg.norm(Yd) * 1e3 / (abs(U) + 1e-30)),
            "H_wrench_N_per_ema": float(np.linalg.norm(Yw) / (abs(U) + 1e-30)),
            "clip_frac_abs_gt1": float(np.mean(np.abs(AC[sel]) > 1.0)),
        }

    # ------------------------------------------------------------------ A. harmonic channel map
    A = {}
    for tilt in (1.0, 4.5):
        key = "tilt_%.1f" % tilt
        A[key] = {}
        for c in CHANNELS:
            row = harmonic_run(tilt, c, AMP, seed=int(1000 * tilt) + 17)
            A[key][NAMES[c]] = row
            print("A %s %-11s |U|%.4f(cmd %.3f x%.2f) |Yd|%7.3f mm  |Yw|%6.2f N  dyaw%+7.2f deg "
                  "snr %.3f  Hd %.1f mm/ema  depth %.1f mm  succ %s  clip %.2f"
                  % (key, NAMES[c], row["U_realized_ema"], row["U_cmd"],
                     row["ema_attenuation"], row["Y_disp_mm"][0], row["Y_wrench_N"][0],
                     row["Y_yaw_deg"][0], row["Y_disp_snr"], row["H_disp_mm_per_ema"],
                     row["depth_mm_end"], row["success"], row["clip_frac_abs_gt1"]), flush=True)
    rep["audit"]["A_harmonic_channel_map"] = A

    # ------------------------------------------------------------------ A2 linearity on channel 0
    lin = []
    for amp in (0.02, 0.05, 0.10):
        row = harmonic_run(4.5, 0, amp, seed=45017)
        row["amp"] = amp
        lin.append(row)
        print("A2 amp %.3f |U|%.4f |Yd|%.3f mm |Yw|%.2f N  Hd %.1f  Hw %.1f"
              % (amp, row["U_realized_ema"], row["Y_disp_mm"][0], row["Y_wrench_N"][0],
                 row["H_disp_mm_per_ema"], row["H_wrench_N_per_ema"]), flush=True)
    rep["audit"]["A2_linearity_channel0"] = lin

    # ------------------------------------------------------------------ B. headroom in contact
    eps = []
    for tilt in (1.0, 3.0, 4.5):
        op, pert = start(tilt)
        rec = {k: [] for k in ("a_ppo", "a_ema", "depth", "tip", "wrench", "frame_clip")}
        succ, t, info = False, 0, {}
        while t < 200:
            priv = EL.priv_of(raw, op)
            fing = priv[14:17].astype(np.float64)
            a_ema = raw.actions[0].detach().cpu().numpy().astype(np.float64)
            pol = torch.as_tensor(pol_of(op), dtype=torch.float32,
                                  device=a.device).reshape(1, 6)
            a_ppo = pol[0].detach().cpu().numpy().astype(np.float64)
            pe, fc = EL.pos_error_of(raw, fing)
            rec["a_ppo"].append(a_ppo); rec["a_ema"].append(a_ema)
            rec["tip"].append(fing); rec["wrench"].append(EL.wrench_of(raw))
            rec["frame_clip"].append(fc.astype(float)); rec["depth"].append(float(priv[16]))
            op, rew, term, trunc, info = step_(a_ppo)
            succ = success_from(info, succ)
            if bool(torch.as_tensor(term).reshape(-1)[0]) or bool(
                    torch.as_tensor(trunc).reshape(-1)[0]):
                break
            t += 1
        P = np.stack(rec["a_ppo"]); W = np.stack(rec["wrench"]); T = np.stack(rec["tip"])
        head = {}
        for c in CHANNELS:
            x = np.abs(P[:, c])
            head[NAMES[c]] = {
                "abs_p50": float(np.median(x)), "abs_p95": float(np.percentile(x, 95)),
                "abs_max": float(x.max()), "frac_gt_0.9": float(np.mean(x > 0.9)),
                "clip_loss_frac": {("%.3f" % A_): float(np.mean(np.abs(P[:, c] + A_) > 1.0))
                                   for A_ in AMP_LIST}}
        eps.append({"tilt_deg": tilt, "steps": int(len(P)), "success": bool(succ),
                    "headroom": head,
                    "frame_clip_frac": np.stack(rec["frame_clip"]).mean(0).tolist(),
                    "depth_mm_series": np.round(np.asarray(rec["depth"]) * 1000, 2).tolist()[:60],
                    "tip_z_mm_series": np.round((T[:, 2] - T[0, 2]) * 1000, 3).tolist()[:60],
                    "wrench_norm_p50": float(np.median(np.linalg.norm(W[:, :3], axis=1))),
                    "wrench_norm_p95": float(np.percentile(np.linalg.norm(W[:, :3], axis=1), 95))})
        print("B tilt %.1f steps %3d success %s |a|p95 %s clip@0.01 %s depth_end %.2f mm"
              % (tilt, len(P), succ,
                 [round(float(np.percentile(np.abs(P[:, c]), 95)), 2) for c in CHANNELS],
                 [round(float(np.mean(np.abs(P[:, c] + 0.01) > 1.0)), 3) for c in CHANNELS],
                 float(rec["depth"][-1]) * 1000), flush=True)
    rep["audit"]["B_headroom"] = eps

    # ------------------------------------------------------------------ C. wrench identity
    rep["audit"]["C_wrench"] = {
        "task_prop_gains": np.asarray(raw.task_prop_gains.detach().cpu()).reshape(-1).tolist(),
        "task_deriv_gains": np.asarray(raw.task_deriv_gains.detach().cpu()).reshape(-1).tolist(),
        "wrench_norm_mean_abs": float(np.mean(np.linalg.norm(W[:, :3], axis=1))),
        "wrench_norm_p99": float(np.percentile(np.linalg.norm(W[:, :3], axis=1), 99)),
        "wrench_lat_axis_ratio": float(np.mean(np.abs(W[:, 1]) / (np.abs(W[:, 0]) + 1e-12))),
        "tip_step_disp_mm_p50": float(np.median(np.linalg.norm(np.diff(T, axis=0), axis=1)) * 1e3),
        "note": "task_wrench is the controller PD wrench with no dead zone; it responds as soon as "
                "the target moves, whereas the tip position is low pass.  On real hardware the "
                "equivalent deployable quantity is the external wrench estimated from joint "
                "torque sensing, not a directly measured contact force."}
    print("C |F| mean %.3f N p99 %.3f N  tip step p50 %.4f mm  gains %s"
          % (rep["audit"]["C_wrench"]["wrench_norm_mean_abs"],
             rep["audit"]["C_wrench"]["wrench_norm_p99"],
             rep["audit"]["C_wrench"]["tip_step_disp_mm_p50"],
             rep["audit"]["C_wrench"]["task_prop_gains"]), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "control_audit.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("WROTE", OUT / "control_audit.json")


if __name__ == "__main__":
    main()
