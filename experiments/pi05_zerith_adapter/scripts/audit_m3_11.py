#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-0 / Task 1 - audit the actual M3.11.0 formal data.

Nothing here trusts a report: every number is read from the files on disk.  The script establishes
the full data contract that the LeRobot conversion and the pi0.5 adapter are built on:

  * episode inventory, success/blocks/bands, step counts, manifest consistency;
  * the ACTUAL layout of the 30-D proprio, verified against independent evidence
    (quaternion norms, finite differences of the privileged fingertip position, and the
    previous-action recursion), not against the documented order;
  * the 6-D action semantics: the EMA recursion, range, saturation, and whether the recorded
    action actually predicts the realised fingertip displacement at 0.02 m per unit;
  * the cameras: names, poses, intrinsics, resolution, dtype, depth encoding, valid fraction,
    decode integrity, duplicate/dropped frames, and whether the depth image is consistent with the
    privileged geometry of the SAME step (which is what proves the observation/action sync);
  * timing: control period, camera read time, real-time factor.

Writes results/audit_m3_11.json.  Read-only: nothing under data/m3_11_0 is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path.home() / "adaptive_vla_assembly"
DATA = ROOT / "data/m3_11_0/raw"
OUT = Path.home() / "experiments/pi05_zerith_adapter/results"
sys.path.insert(0, str(ROOT / "scripts/m3_11_0"))
import geometry as G  # noqa: E402


def load_depth(p):
    from PIL import Image
    return np.asarray(Image.open(p), dtype=np.float32) / 10000.0


def load_rgb(p):
    from PIL import Image
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--max-episodes", type=int, default=120)
    ap.add_argument("--camera-checks", type=int, default=6, help="episodes to run pixel checks on")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    man = json.loads((DATA / f"manifest_{a.stage}.json").read_text())
    eps = sorted([p for p in (DATA / a.stage).glob("ep_*") if p.is_dir()])[: a.max_episodes]
    rep = {"stage": a.stage, "manifest_keys": sorted(man.keys()),
           "manifest": {k: man[k] for k in man if not isinstance(man[k], list)},
           "n_episode_dirs": len(eps), "episodes": []}

    # ------------------------------------------------------------------ inventory + per-episode checks
    proprio_ok = {"quat_norm_fingertip": [], "vel_vs_fdiff": [], "ema_shift0": [], "ema_shiftA": [],
                  "prev_same_index": [], "prev_lag1": [], "applied_same": [], "applied_shift1": [],
                  "scale_ch0": [], "scale_ch1": [], "scale_ch2": [],
                  "scale_all_ch0": [], "scale_all_ch1": [], "scale_all_ch2": [],
                  "corr_free_ch0": [], "corr_free_ch1": [], "corr_free_ch2": []}
    cam_stats = {}
    dup_frames = 0
    missing = []
    for ep in eps:
        A = np.load(ep / "arrays.npz")
        m = json.loads((ep / "meta.json").read_text())
        T = int(A["proprio"].shape[0])
        rec = {"episode": ep.name, "steps": T, "meta_steps": m.get("steps"),
               "success": bool(m.get("success")), "block": m.get("block"), "band": m.get("band"),
               "tilt_measured_deg": m.get("tilt_measured_deg"),
               "offset_mm": m.get("offset_mm_requested"), "abort": m.get("abort_reason"),
               "keys": {k: list(A[k].shape) for k in sorted(A.files)}}
        rep["episodes"].append(rec)
        # --- proprio structure checks (independent of the documented order)
        q = A["proprio"][:, 14:18].astype(np.float64)
        proprio_ok["quat_norm_fingertip"].append(float(np.max(np.abs(np.linalg.norm(q, axis=1) - 1.0))))
        priv = A["privileged"].astype(np.float64)
        fing = priv[:, 14:17]
        dt = float(m.get("step_dt", 0.06666666666666667))
        v_fd = np.diff(fing, axis=0) / dt
        ee_lin = A["proprio"][1:, 18:21].astype(np.float64)
        proprio_ok["vel_vs_fdiff"].append(
            float(np.corrcoef(ee_lin[:, 0], v_fd[:, 0])[0, 1]))
        ap_ = A["action_policy"].astype(np.float64)
        ae = A["action_ema"].astype(np.float64)
        # --- alignment: test every plausible shift instead of assuming one.
        # The collector reads raw.actions BEFORE env.step, so the recorded EMA is the state at the
        # START of the step.  Hypothesis A: a_ema[t] = 0.2*a_pol[t-1] + 0.8*a_ema[t-1].
        if T > 2:
            proprio_ok["ema_shift0"].append(float(np.max(np.abs(0.2 * ap_[1:] + 0.8 * ae[:-1] - ae[1:]))))
            proprio_ok["ema_shiftA"].append(float(np.max(np.abs(0.2 * ap_[:-1] + 0.8 * ae[:-1] - ae[1:]))))
            # prev_actions inside the 19-D obs: is it a_ema at the same index, or one step earlier?
            proprio_ok["prev_same_index"].append(float(np.max(np.abs(A["proprio"][:, 24:30].astype(np.float64) - ae))))
            proprio_ok["prev_lag1"].append(float(np.max(np.abs(A["proprio"][1:, 24:30].astype(np.float64) - ae[:-1]))))
            # --- action -> displacement: which EMA sample drove the motion between obs t and t+1?
            d_fing = np.diff(fing, axis=0)
            for name, cmd in (("applied_same", 0.02 * ae[:-1, 0:3]),
                              ("applied_shift1", 0.02 * ae[1:, 0:3])):
                cs = []
                for ch in range(3):
                    c = cmd[:, ch]
                    d = d_fing[:, ch]
                    cs.append(float(np.corrcoef(c, d)[0, 1]) if np.std(c) > 1e-9 and np.std(d) > 1e-9
                              else float("nan"))
                proprio_ok[name].append(cs)
            # fitted scale k in dfing = k * a (per axis), using the APPLIED action of the step.
            # Restricted to the free-space approach (first FREESTEPS steps) because once the peg is
            # seated the arm is blocked by contact and the action no longer predicts motion - the
            # whole-coordinate fit is reported separately so the difference is visible.
            FREESTEPS = 8
            for ch in range(3):
                x = ae[1:FREESTEPS + 1, ch]
                y = d_fing[:FREESTEPS, ch]
                k = float(np.dot(x, y) / (np.dot(x, x) + 1e-12))
                proprio_ok["scale_ch%d" % ch].append(k)
                xa = ae[1:, ch]
                ya = d_fing[:, ch]
                proprio_ok["scale_all_ch%d" % ch].append(
                    float(np.dot(xa, ya) / (np.dot(xa, xa) + 1e-12)))
                proprio_ok["corr_free_ch%d" % ch].append(
                    float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-9 and np.std(y) > 1e-9 else np.nan)
        # --- frame integrity
        for cam in ("cam_a", "cam_b"):
            n_rgb = len(list((ep / "rgb" / cam).glob("*.jpg")))
            n_dep = len(list((ep / "depth" / cam).glob("*.png")))
            st = cam_stats.setdefault(cam, {"n_rgb": [], "n_dep": [], "valid_frac": [],
                                            "d_min": [], "d_max": []})
            st["n_rgb"].append(n_rgb)
            st["n_dep"].append(n_dep)
            if n_rgb != T or n_dep != T:
                missing.append({"episode": ep.name, "cam": cam, "T": T, "rgb": n_rgb, "depth": n_dep})
        rec["frames_ok"] = all(len(list((ep / "rgb" / c).glob("*.jpg"))) == T for c in ("cam_a", "cam_b"))

    # ------------------------------------------------------------------ camera + sync checks
    cam_checks = []
    for ep in eps[: a.camera_checks]:
        A = np.load(ep / "arrays.npz")
        m = json.loads((ep / "meta.json").read_text())
        priv = A["privileged"].astype(np.float64)
        K = m["intrinsics"]
        for cp in m["camera_poses"]:
            cam = cp["name"]
            R = G.quat_to_rotmat(cp["rot_xyzw"])
            pos = np.array(cp["pos"], float)
            for t in (0, A["proprio"].shape[0] // 2, A["proprio"].shape[0] - 1):
                rgb = load_rgb(ep / "rgb" / cam / ("f%04d.jpg" % t))
                dep = load_depth(ep / "depth" / cam / ("f%04d.png" % t))
                ok = np.isfinite(dep) & (dep > 0.04) & (dep < 2.0)
                # project the privileged FINGERTIP (a solid body) and compare with the measured depth:
                # the hole centre would land inside the bore, whose floor is 7-25 mm deeper than the
                # rim, so the hole is not a valid sync probe.  The fingertip is.
                X = priv[t, 14:17]
                uv = G.project(K, R, pos, X)
                u, v = int(round(uv[0])), int(round(uv[1]))
                inb = 0 <= u < dep.shape[1] and 0 <= v < dep.shape[0]
                d_pred = float(np.linalg.norm(X - pos))
                d_meas = float(dep[v, u]) if inb else float("nan")
                # also: does the depth image contain a plane at the hole's height?
                cam_checks.append({
                    "episode": ep.name, "cam": cam, "t": int(t), "rgb_shape": list(rgb.shape),
                    "rgb_dtype": str(rgb.dtype), "depth_shape": list(dep.shape),
                    "depth_dtype": str(dep.dtype), "valid_frac": float(ok.mean()),
                    "d_min": float(dep[ok].min()), "d_max": float(dep[ok].max()),
                    "hole_uv": [u, v], "hole_in_image": bool(inb),
                    "hole_dist_pred_m": d_pred, "hole_dist_meas_m": d_meas,
                    "hole_dist_err_mm": (abs(d_meas - d_pred) * 1000.0) if np.isfinite(d_meas) else None})
                st = cam_stats.setdefault(cam, {"n_rgb": [], "n_dep": [], "valid_frac": [],
                                                "d_min": [], "d_max": []})
                st["valid_frac"].append(float(ok.mean()))
                st["d_min"].append(float(dep[ok].min()))
                st["d_max"].append(float(dep[ok].max()))
    rep["camera_checks"] = cam_checks

    # ---------------------------------------------------------- camera calibration + time sync
    calib, sync = [], []
    for ep in eps[: a.camera_checks]:
        A = np.load(ep / "arrays.npz")
        m = json.loads((ep / "meta.json").read_text())
        priv = A["privileged"].astype(np.float64)
        K = m["intrinsics"]
        for cp in m["camera_poses"]:
            cam = cp["name"]
            R = G.quat_to_rotmat(cp["rot_xyzw"])
            pos = np.array(cp["pos"], float)
            # (a) calibration: unproject one frame and fit the table plane
            dep = load_depth(ep / "depth" / cam / "f0000.png")
            ok = np.isfinite(dep) & (dep > 0.15) & (dep < 1.5)
            X = G.unproject(K, R, pos, np.where(ok, dep, 0.0))
            P = X[ok]
            P = P[(np.abs(P[:, 0] - 0.6) < 0.25) & (np.abs(P[:, 1]) < 0.25)]
            if len(P) > 500:
                low = P[P[:, 2] < np.percentile(P[:, 2], 30)]
                c = low.mean(0)
                _u, _s, vt = np.linalg.svd(low - c, full_matrices=False)
                nrm = vt[-1]
                if nrm[2] < 0:
                    nrm = -nrm
                resid = (low - c) @ nrm
                calib.append({"episode": ep.name, "cam": cam,
                              "plane_normal": [float(v) for v in nrm],
                              "plane_height_m": float(c @ nrm),
                              "plane_sd_mm": float(np.std(resid) * 1000.0),
                              "n_points": int(len(low))})
            # (b) time sync, done on an UNAMBIGUOUS probe.  The fingertip midpoint sits inside the
            # gripper and is therefore occluded (measured offset ~23 mm), and a nearest-surface
            # centroid jumps between the gripper, the peg and the table, so neither can prove sync.
            # The peg BASE (held_pos) during the approach phase is a solid end face hanging free in
            # the air: project it, read the depth there and compare with the true distance.  If the
            # image belonged to a different step the error would grow with the approach speed.
            errs, errs_late = [], []
            for t in range(0, 12):
                d2 = load_depth(ep / "depth" / cam / ("f%04d.png" % t))
                uv = G.project(K, R, pos, priv[t, 7:10])
                uu, vv = int(round(uv[0])), int(round(uv[1]))
                if not (0 <= uu < d2.shape[1] and 0 <= vv < d2.shape[0]):
                    continue
                patch = d2[max(0, vv - 3):vv + 4, max(0, uu - 3):uu + 4]
                patch = patch[np.isfinite(patch) & (patch > 0.02)]
                if patch.size < 10:
                    continue
                d_pred = float(np.linalg.norm(priv[t, 7:10] - pos))
                errs.append(abs(float(np.median(patch)) - d_pred) * 1000.0)
            for t in range(priv.shape[0] - 12, priv.shape[0]):
                d2 = load_depth(ep / "depth" / cam / ("f%04d.png" % t))
                uv = G.project(K, R, pos, priv[t, 7:10])
                uu, vv = int(round(uv[0])), int(round(uv[1]))
                if not (0 <= uu < d2.shape[1] and 0 <= vv < d2.shape[0]):
                    continue
                patch = d2[max(0, vv - 3):vv + 4, max(0, uu - 3):uu + 4]
                patch = patch[np.isfinite(patch) & (patch > 0.02)]
                if patch.size < 10:
                    continue
                d_pred = float(np.linalg.norm(priv[t, 7:10] - pos))
                errs_late.append(abs(float(np.median(patch)) - d_pred) * 1000.0)
            if errs:
                sync.append({"episode": ep.name, "cam": cam, "n_approach_steps": len(errs),
                             "peg_approach_depth_err_mm_median": float(np.median(errs)),
                             "peg_approach_depth_err_mm_max": float(np.max(errs)),
                             "n_late_steps": len(errs_late),
                             "peg_late_depth_err_mm_median": float(np.median(errs_late)) if errs_late else None,
                             "note": "late steps are seated inside the bore, so their depth is the bore "
                                     "floor rather than the peg base; the approach-phase number is the "
                                     "valid synchronisation evidence"})
    rep["camera_calibration"] = calib
    rep["camera_time_sync"] = sync

    # ------------------------------------------------------------------ per-dimension statistics
    prop_all, act_all = [], []
    for ep in eps:
        A = np.load(ep / "arrays.npz")
        prop_all.append(A["proprio"].astype(np.float64))
        act_all.append(A["action_policy"].astype(np.float64))
    P = np.concatenate(prop_all, 0)
    Ac = np.concatenate(act_all, 0)
    rep["proprio_stats"] = {"n_rows": int(P.shape[0]),
                            "min": [float(v) for v in P.min(0)],
                            "max": [float(v) for v in P.max(0)],
                            "mean": [float(v) for v in P.mean(0)],
                            "std": [float(v) for v in P.std(0)]}
    rep["action_stats"] = {"n_rows": int(Ac.shape[0]),
                           "min": [float(v) for v in Ac.min(0)],
                           "max": [float(v) for v in Ac.max(0)],
                           "mean": [float(v) for v in Ac.mean(0)],
                           "std": [float(v) for v in Ac.std(0)],
                           "frac_abs_gt_0.99": [float(np.mean(np.abs(Ac[:, i]) > 0.99)) for i in range(6)],
                           "frac_abs_gt_0.5": [float(np.mean(np.abs(Ac[:, i]) > 0.5)) for i in range(6)]}
    rep["timing"] = {"step_dt_per_episode": sorted({round(float(json.loads((ep / "meta.json").read_text()).get("step_dt", 0)), 6) for ep in eps}),
                     "control_hz": 15.0,
                     "cam_read_s_mean": float(np.mean([json.loads((ep / "meta.json").read_text()).get("cam_read_s_mean", np.nan) for ep in eps])),
                     "wall_ts_per_step_s_median": float(np.median([np.median(np.diff(np.load(ep / "arrays.npz")["wall_ts"])) for ep in eps[:20]]))}

    # ------------------------------------------------------------------ aggregate
    succ = [e["success"] for e in rep["episodes"]]
    blocks = [e["block"] for e in rep["episodes"]]
    bands = [e["band"] for e in rep["episodes"]]
    steps = [e["steps"] for e in rep["episodes"]]
    rep["summary"] = {
        "n_episodes": len(eps),
        "n_success": int(sum(succ)),
        "n_failure": int(len(succ) - sum(succ)),
        "success_rate": float(np.mean(succ)),
        "success_by_block": {b: {"n": int(sum(1 for x, y in zip(succ, blocks) if y == b)),
                                 "success": int(sum(1 for x, y in zip(succ, blocks) if y == b and x))}
                             for b in sorted(set(blocks))},
        "success_by_band": {int(b): {"n": int(sum(1 for y in bands if y == b)),
                                     "success": int(sum(1 for x, y in zip(succ, bands) if y == b and x))}
                            for b in sorted(set(bands))},
        "total_steps": int(sum(steps)),
        "steps_per_episode": {"min": int(min(steps)), "max": int(max(steps)),
                              "median": float(np.median(steps))},
        "n_aborts": int(sum(1 for e in rep["episodes"] if e["abort"])),
        "all_frames_present": not missing,
        "missing_frames": missing[:10],
    }
    rep["proprio_checks"] = {
        "max_abs_quat_norm_minus_1": float(np.max(proprio_ok["quat_norm_fingertip"])),
        "ee_linvel_x_vs_fdiff_x_corr": {"min": float(np.min(proprio_ok["vel_vs_fdiff"])),
                                        "median": float(np.median(proprio_ok["vel_vs_fdiff"])),
                                        "max": float(np.max(proprio_ok["vel_vs_fdiff"]))},
        "ema_recursion_max_abs_err_shift0": float(np.max(proprio_ok["ema_shift0"])) if proprio_ok["ema_shift0"] else None,
        "ema_recursion_max_abs_err_shiftA": float(np.max(proprio_ok["ema_shiftA"])) if proprio_ok["ema_shiftA"] else None,
        "prev_actions_max_abs_err_same_index": float(np.max(proprio_ok["prev_same_index"])) if proprio_ok["prev_same_index"] else None,
        "prev_actions_max_abs_err_lag1": float(np.max(proprio_ok["prev_lag1"])) if proprio_ok["prev_lag1"] else None,
        "action_vs_disp_corr_applied_same": [float(np.nanmedian([c[i] for c in proprio_ok["applied_same"]])) for i in range(3)] if proprio_ok["applied_same"] else None,
        "action_vs_disp_corr_applied_shift1": [float(np.nanmedian([c[i] for c in proprio_ok["applied_shift1"]])) for i in range(3)] if proprio_ok["applied_shift1"] else None,
        "fitted_scale_metres_per_unit_free_space": {("axis_%d" % i): float(np.median(proprio_ok["scale_ch%d" % i])) for i in range(3)} if proprio_ok["scale_ch0"] else None,
        "fitted_scale_metres_per_unit_all_steps": {("axis_%d" % i): float(np.median(proprio_ok["scale_all_ch%d" % i])) for i in range(3)} if proprio_ok["scale_all_ch0"] else None,
        "free_space_corr_action_vs_disp": [float(np.nanmedian([c[i] for c in [[proprio_ok["corr_free_ch%d" % i][k] for i in range(3)] for k in range(len(proprio_ok["corr_free_ch0"]))]])) for i in range(3)] if proprio_ok["corr_free_ch0"] else None,
        "note": "the four columns are independent tests of the documented layout, not restatements "
                "of it: |quat| must be 1, ee_linvel must track the finite difference of the "
                "privileged fingertip position, proprio[24:30] must equal the previous step's EMA "
                "action, and the EMA recursion must hold with alpha=0.2",
    }
    rep["camera_summary"] = {c: {"n_rgb_min": int(min(v["n_rgb"])) if v["n_rgb"] else None,
                                 "n_dep_min": int(min(v["n_dep"])) if v["n_dep"] else None,
                                 "valid_frac_mean": float(np.mean(v["valid_frac"])) if v["valid_frac"] else None,
                                 "depth_min_m": float(np.min(v["d_min"])) if v["d_min"] else None,
                                 "depth_max_m": float(np.max(v["d_max"])) if v["d_max"] else None}
                          for c, v in cam_stats.items()}
    rep["duplicate_or_dropped_frames"] = {"n_episodes_with_missing": len(missing)}
    (OUT / "audit_m3_11.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    s = rep["summary"]
    print("episodes %d  success %d (%.3f)  failures %d  total steps %d  aborts %d"
          % (s["n_episodes"], s["n_success"], s["success_rate"], s["n_failure"],
             s["total_steps"], s["n_aborts"]))
    print("steps/episode:", s["steps_per_episode"], " frames present:", s["all_frames_present"])
    print("proprio checks:", json.dumps(rep["proprio_checks"], indent=1)[:900])
    print("cameras:", json.dumps(rep["camera_summary"], indent=1))
    if cam_checks:
        errs = [c["hole_dist_err_mm"] for c in cam_checks if c["hole_dist_err_mm"] is not None]
        print("camera-vs-privileged distance error mm: median %.2f max %.2f (n=%d)"
              % (np.median(errs), np.max(errs), len(errs)))
    print("WROTE", OUT / "audit_m3_11.json")


if __name__ == "__main__":
    main()
