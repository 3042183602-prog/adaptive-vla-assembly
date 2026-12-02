#!/usr/bin/env python3
"""M3.12.2 - build the frequency-resolved active-interaction dataset.

For each matched baseline/probe pair and each stepped-sine segment we store three estimates of the
response at that segment's frequency:

  probe   : harmonics of the probe arm's own outputs against the REALISED input U(f) - the harmonic
            of the post-EMA applied action, i.e. what actually reached the controller, never the
            design.  This is what the robot could measure about itself.
  base    : the same harmonics computed on the baseline arm, where no probe was played.  This is the
            independent noise floor: the policy's own limit cycle lives in exactly this band
            (measured: 4.3% of the policy action energy at 1.88 Hz, 1.5% at 2.5 Hz, 0.4% at 5.0 Hz),
            so an apparent response here is a property of the controller, not of the environment.
  diff    : the response of (probe - baseline), the paired differential.  Because the reset is now
            seeded by the pair seed, the two arms start from the identical scene and identical state,
            so the differential isolates what the probe itself changed.

Every window holds an integer number of cycles, the first cycle is dropped when at least four are
available, and constant offset plus linear drift are explicit nuisance regressors, so the task's own
motion is orthogonal to the estimate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m3_11_0"))
import geometry as G  # noqa: E402
import freq_lib as FL  # noqa: E402
from train_outcome_observer import estimate_hole_geometric  # noqa: E402

OUT = ROOT / "data" / "m3_12_2"
RAW = OUT / "raw"
OUTS = ("disp_x", "disp_y", "disp_z", "wr_x", "wr_y", "wr_z", "yaw")
QS = ("gain", "phase_deg", "coh", "cycle_gain_cv", "cycle_phase_std_deg", "n_cycles", "Y_gain")


def load_depth(ep_dir, cam, t):
    from PIL import Image
    p = ep_dir / "depth" / cam / ("f%04d.png" % t)
    if not p.is_file():
        return None
    return np.asarray(Image.open(p), dtype=np.float32) / 10000.0


def theta_from_axis(a):
    a = np.asarray(a, float)
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
    return np.degrees(np.arcsin(np.clip(a[..., :2], -1.0, 1.0)))


def visual_prior(ep_dir, meta, priv, n_frames=12):
    """Deployable visual bore-angle estimate from frames before the probe starts (M3.11.0 observer)."""
    rng = np.random.default_rng(0)
    K = meta["intrinsics"]
    cams = [(c["name"], np.array(c["pos"], float), G.quat_to_rotmat(c["rot_xyzw"]))
            for c in meta["camera_poses"]]
    start = int(meta.get("probe_start_step") or 0)
    limit = max(6, min(start if start > 0 else n_frames, n_frames))
    axes = []
    for t in range(limit):
        for name, pos, R in cams:
            dep = load_depth(ep_dir, name, t)
            if dep is None:
                continue
            finger = priv[min(t, len(priv) - 1), 14:17].astype(np.float64)
            e = estimate_hole_geometric(dep, K, R, pos, finger[0:2], finger[2], rng)
            if e is not None and e["valid"]:
                axes.append(e["hole_axis"])
    if not axes:
        return np.array([np.nan, np.nan]), 0
    A = np.stack(axes)
    med = np.median(A, 0)
    med = med / (np.linalg.norm(med) + 1e-12)
    return theta_from_axis(med), len(axes)


def yaw_series(priv):
    q = priv[:, 17:21].astype(np.float64)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def primary_feats(outs, u, f, variant="real", rng=None):
    """The four pre-registered response quantities for one segment, and their three controls."""
    if variant == "shift":
        # same spectrum, same amplitude, wrong phase: shift the input by a third of a cycle
        u = FL.circular_shift(u, int(round(FL.FS / (3.0 * f))))
    if variant == "surrogate":
        # same power spectrum, randomised phases: destroys the input-output correspondence
        outs = {k: FL.spectrum_preserving_surrogate(v, rng) for k, v in outs.items()}
    Yx = FL.harmonic(outs["disp_x"], f)
    Yy = FL.harmonic(outs["disp_y"], f)
    Wx = FL.harmonic(outs["wr_x"], f)
    Wy = FL.harmonic(outs["wr_y"], f)
    return {
        "lat_gain": float(np.hypot(abs(Yx), abs(Yy))),
        "lat_dir": float(np.degrees(0.5 * np.arctan2(2.0 * float(np.real(Yx * np.conj(Yy))),
                                                    float(np.abs(Yx) ** 2 - np.abs(Yy) ** 2)))),
        "wrap_gain": float(np.hypot(abs(Wx), abs(Wy))),
        "wrap_dir": float(np.degrees(0.5 * np.arctan2(2.0 * float(np.real(Wx * np.conj(Wy))),
                                                     float(np.abs(Wx) ** 2 - np.abs(Wy) ** 2)))),
        "U": float(abs(FL.harmonic(u, f))),
    }


def load_arm(d):
    A = np.load(d / "arrays.npz")
    meta = json.loads((d / "meta.json").read_text())
    priv = A["privileged"].astype(np.float64)
    return {"A": A, "meta": meta, "priv": priv, "tip": priv[:, 14:17],
            "wr": A["wrench"].astype(np.float64), "yaw": yaw_series(priv),
            "a_ema": A["action_ema"].astype(np.float64), "dir": d}


def outs_of(arm, lo, hi):
    """The deployable outputs over one segment, with the mean removed for the displacements."""
    t = arm["tip"][lo:hi]
    w = arm["wr"][lo:hi]
    return {"disp_x": t[:, 0] - t[:, 0].mean(), "disp_y": t[:, 1] - t[:, 1].mean(),
            "disp_z": t[:, 2] - t[:, 2].mean(),
            "wr_x": w[:, 0], "wr_y": w[:, 1], "wr_z": w[:, 2], "yaw": arm["yaw"][lo:hi]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pilot")
    ap.add_argument("--skip-visual", action="store_true")
    a = ap.parse_args()
    man = json.loads((RAW / ("manifest_%s.json" % a.stage)).read_text())
    segments = [tuple(s) for s in man["segments"]]
    ch = int(man["probe_channel"])
    start = int(man["probe_start"])
    rows, store = [], {}
    for pair in man["pairs"]:
        rec = {"pair_index": pair["pair_index"], "band": pair["band"], "block": pair["block"],
               "seed": pair["seed"]}
        arms = {}
        ok = True
        for member in ("baseline", "probe"):
            d = RAW / a.stage / pair[member]["tag"]
            if not (d / "arrays.npz").is_file():
                ok = False
                break
            arms[member] = load_arm(d)
        if not ok:
            print("SKIP pair", pair["pair_index"], "incomplete", flush=True)
            continue
        for member in ("baseline", "probe"):
            arm = arms[member]
            rec[member] = {"tag": pair[member]["tag"], "T": int(len(arm["priv"])),
                           "success": arm["meta"]["success"],
                           "probe_killed": arm["meta"]["probe_killed"],
                           "probe_active_frac": float(np.mean(
                               arm["A"]["probe_active"] > 0.5)),
                           "depth_at_probe_mm": float(np.mean(
                               arm["A"]["depth_mm"][start:start + 120])),
                           "tip_speed_at_probe_mm": float(np.median(
                               arm["A"]["tip_speed_mm"][start + 26:start + 120]))}
            i = pair["pair_index"]
            store["%d|%s|tip" % (i, member)] = arm["priv"][:, 14:17].astype(np.float32)
            store["%d|%s|wr" % (i, member)] = arm["wr"].astype(np.float32)
            store["%d|%s|yaw" % (i, member)] = arm["yaw"].astype(np.float32)
            store["%d|%s|a_ema" % (i, member)] = arm["a_ema"].astype(np.float32)
            store["%d|%s|depth" % (i, member)] = arm["A"]["depth_mm"].astype(np.float32)
            store["%d|%s|speed" % (i, member)] = arm["A"]["tip_speed_mm"].astype(np.float32)
            store["%d|%s|probe_active" % (i, member)] = \
                arm["A"]["probe_active"].astype(np.float32)
            store["%d|%s|theta_gt" % (i, member)] = \
                theta_from_axis(arm["priv"][0, 3:7]).astype(np.float32)
        if not a.skip_visual:
            th, nax = visual_prior(arms["baseline"]["dir"], arms["baseline"]["meta"],
                                   arms["baseline"]["priv"])
            rec["theta_visual"] = [float(x) for x in th]
            rec["n_visual_axes"] = int(nax)
        # pre-probe identity: the two arms must be the same episode until the probe starts
        rec["pre_probe_max_diff_m"] = float(np.max(np.abs(
            arms["probe"]["tip"][:start] - arms["baseline"]["tip"][:start])))
        rec["theta_gt"] = theta_from_axis(arms["probe"]["priv"][0, 3:7]).tolist()
        rec["success_both"] = bool(rec["baseline"]["success"] and rec["probe"]["success"])
        rec["success_diff"] = int(rec["probe"]["success"]) - int(rec["baseline"]["success"])
        # deployable context available BEFORE the probe starts (FK proprioception only)
        tipb = arms["probe"]["tip"]
        spd = arms["probe"]["A"]["tip_speed_mm"][max(0, start - 8):start]
        rec["state_tip_speed_pre"] = float(np.median(spd)) if len(spd) else 0.0
        rec["state_z_drop_pre"] = float((tipb[0, 2] - tipb[start - 1, 2]) * 1000.0)
        rec["state_lat_drift_pre"] = float(np.linalg.norm(tipb[start - 1, :2] - tipb[0, :2]) * 1000.0)
        pq = arms["probe"]["priv"][start - 1, 17:21].astype(np.float64)
        R = G.quat_to_rotmat(pq)
        ax = R @ np.array([0.0, 0.0, 1.0])
        # the gripper holds the peg upside down (roll is forced to pi), so the peg axis points DOWN:
        # the tilt must be measured against -Z, not +Z.  The first version measured the angle from
        # +Z and produced a near-constant 179.9 deg with sd 0.04 deg, i.e. a degenerate feature.
        rec["state_axis_tilt_deg"] = float(np.degrees(np.arccos(np.clip(-ax[2], -1, 1))))
        rec["state_axis_dir_deg"] = float(np.degrees(np.arctan2(ax[1], ax[0])))
        ap = arms["probe"]["A"]["ppo_action"].astype(np.float64)
        for c in range(6):
            rec["action_std_%d" % c] = float(np.std(ap[max(0, start - 14):start, c]))
        rec["action_clip_frac_pre"] = float(np.mean(np.abs(ap[:start]) > 0.99))
        rec["action_clip_frac_probe"] = float(np.mean(
            np.abs(arms["probe"]["A"]["action_cmd"][start:start + 120]) > 1.0))
        s = 0
        for si, (f, n) in enumerate(segments):
            lo, hi = start + s, start + s + n
            s += n
            pre = "seg%d" % si
            rec["%s_f_hz" % pre] = float(f)
            rec["%s_steps" % pre] = [int(lo), int(hi)]
            up = arms["probe"]["a_ema"][lo:hi, ch]
            U = FL.harmonic(up, f)
            rec["%s_U" % pre] = float(np.abs(U))
            outp = outs_of(arms["probe"], lo, hi)
            outb = outs_of(arms["baseline"], lo, hi)
            for k in OUTS:
                rp = FL.response(outp[k], up, f)
                rb = FL.response(outb[k], arms["baseline"]["a_ema"][lo:hi, ch], f)
                ydiff = outp[k] - outb[k]
                rd = FL.response(ydiff, up, f)
                for q in QS:
                    rec["%s_probe_%s_%s" % (pre, k, q)] = float(rp[q])
                    rec["%s_base_%s_%s" % (pre, k, q)] = float(rb[q])
                    rec["%s_diff_%s_%s" % (pre, k, q)] = float(rd[q])
                rec["%s_diff_%s_dc" % (pre, k)] = float(np.mean(ydiff))
            # the pre-registered response quantities and their three controls
            rng = np.random.default_rng(1000 + si)
            for tag, var in (("P", "real"), ("S", "shift"), ("G", "surrogate")):
                fe = primary_feats(outp, up, f, variant=var, rng=rng)
                for kk, vv in fe.items():
                    rec["%s_%s_%s" % (pre, tag, kk)] = float(vv)
            diff_outs = {k: outp[k] - outb[k] for k in ("disp_x", "disp_y", "wr_x", "wr_y")}
            fe = primary_feats(diff_outs, up, f, variant="real")
            for kk, vv in fe.items():
                rec["%s_D_%s" % (pre, kk)] = float(vv)
        rows.append(rec)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "results" / ("freq_dataset_%s.npz" % a.stage), **store)
    idx = {"stage": a.stage, "n_pairs": len(rows), "segments": [list(s) for s in segments],
           "probe_channel": ch, "probe_start": start,
           "pre_probe_identity_max_m": float(max([r["pre_probe_max_diff_m"] for r in rows],
                                                 default=float("nan"))),
           "pairs": rows}
    (OUT / "results" / ("freq_dataset_index_%s.json" % a.stage)).write_text(
        json.dumps(idx, indent=1), encoding="utf-8")
    if rows:
        print("pairs %d  success baseline %.3f probe %.3f  pairs with different outcome %d  "
              "pre-probe arms identical to %.2e m"
              % (len(rows), np.mean([r["baseline"]["success"] for r in rows]),
                 np.mean([r["probe"]["success"] for r in rows]),
                 int(sum(abs(r["success_diff"]) for r in rows)),
                 idx["pre_probe_identity_max_m"]))
        vis = [np.linalg.norm(np.array(r["theta_visual"]) -
                              store["%d|probe|theta_gt" % r["pair_index"]])
               for r in rows if "theta_visual" in r and np.isfinite(r["theta_visual"]).all()]
        if vis:
            print("visual prior vs gt: mean %.3f deg median %.3f (n=%d)"
                  % (float(np.mean(vis)), float(np.median(vis)), len(vis)))
    print("WROTE", OUT / "results" / ("freq_dataset_%s.npz" % a.stage))


if __name__ == "__main__":
    main()
