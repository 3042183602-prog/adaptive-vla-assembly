#!/usr/bin/env python3
"""M3.11.0 Task 1 - geometric task-outcome observer (model based, no training).

Pipeline per camera per frame:
  1. unproject the depth image to the world frame with the stored calibration
  2. restrict to a window around the FK fingertip position (pure forward kinematics of the
     measured joint state, so this prior is deployable)
  3. peel off the dominant horizontal planes one at a time
  4. the block top face is the plane that actually contains the bore: for each candidate we
     count points that lie 2-20 mm *below* the plane inside a small in-plane disc.  A plane
     with a bore in it scores, a table or a floor does not.
  5. fit the bore circle to those interior points and lift it onto the face plane
  6. compose the estimated hole pose with the exactly-known FK peg pose to obtain the outcome
The bootstrap spread over the interior points is the observer uncertainty for that frame.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

UP = np.array([0.0, 0.0, 1.0])


def load_episode_dirs(stage):
    root = ROOT / "data" / "m3_11_0" / "raw" / stage
    return sorted(p.parent for p in root.rglob("meta.json"))


def load_depth(ep_dir, cam, t):
    from PIL import Image
    p = ep_dir / "depth" / cam / ("f%04d.png" % t)
    if not p.is_file():
        return None
    return np.asarray(Image.open(p), dtype=np.float32) / 10000.0


def plane_ls(pts):
    c = pts.mean(0)
    _u, _s, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[2] / (np.linalg.norm(vt[2]) + 1e-12)
    if n @ UP < 0:
        n = -n
    d = -float(n @ c)
    return n, d, float((pts @ n + d).std())


def axis_frame(a):
    a = np.asarray(a, float); a = a / (np.linalg.norm(a) + 1e-12)
    t = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b = np.cross(a, t); b /= (np.linalg.norm(b) + 1e-12)
    return np.stack([b, np.cross(a, b), a], axis=1)


def circle_fit_full(a1, a2):
    """Algebraic circle fit with a free radius -> (c1, c2, r)."""
    A = np.c_[2 * a1, 2 * a2, np.ones(len(a1))]
    b = a1 * a1 + a2 * a2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = np.sqrt(max(1e-12, sol[2] + sol[0] ** 2 + sol[1] ** 2))
    return float(sol[0]), float(sol[1]), float(r)


def circle_fit_r(a1, a2, r=None):
    """Algebraic circle fit; when r is given the radius is constrained."""
    if r is None:
        A = np.c_[2 * a1, 2 * a2, np.ones(len(a1))]
        b = a1 * a1 + a2 * a2
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        return float(sol[0]), float(sol[1])
    # fixed radius: minimise sum (|p - c| - r)^2 by Gauss-Newton from the centroid
    c1, c2 = a1.mean(), a2.mean()
    for _ in range(30):
        dx, dy = a1 - c1, a2 - c2
        dist = np.hypot(dx, dy) + 1e-12
        res = dist - r
        J1 = -dx / dist
        J2 = -dy / dist
        J = np.c_[J1, J2]
        try:
            step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        except np.linalg.LinAlgError:
            break
        c1 += step[0]; c2 += step[1]
        if np.hypot(*step) < 1e-7:
            break
    return float(c1), float(c2)


R_HOLE_LOCAL = 0.0081 / 2.0 * 0.94


def vacancy_search(a1, a2, c1_0, c2_0, refine=True, span=0.012, step=0.0006, r=R_HOLE_LOCAL):
    """Locate the bore centre as the in-plane point with the fewest face points inside the bore
    radius.  Unlike a fixed-radius circle fit this stays well posed when the peg occludes part
    of the rim, because the score is driven by the *absence* of surface on every side."""
    g = np.arange(-span, span + 1e-12, step)
    C1, C2 = np.meshgrid(c1_0 + g, c2_0 + g, indexing="ij")
    c1f, c2f = C1.ravel(), C2.ravel()
    d2 = (a1[None, :] - c1f[:, None]) ** 2 + (a2[None, :] - c2f[:, None]) ** 2
    score = (d2 < r * r).sum(1)
    i = int(np.argmin(score))
    c1, c2 = c1f[i], c2f[i]
    if refine:
        g2 = np.arange(-step, step + 1e-12, step / 5.0)
        C1, C2 = np.meshgrid(c1 + g2, c2 + g2, indexing="ij")
        c1f, c2f = C1.ravel(), C2.ravel()
        d2 = (a1[None, :] - c1f[:, None]) ** 2 + (a2[None, :] - c2f[:, None]) ** 2
        score = (d2 < r * r).sum(1)
        i = int(np.argmin(score))
        c1, c2 = c1f[i], c2f[i]
    return c1, c2


def estimate_hole_geometric(depth, K, R, pos, prior_xy, prior_z, rng, n_boot=12,
                            win_xy=0.075, win_z=0.075):
    if depth is None:
        return None
    ok = np.isfinite(depth) & (depth > 0.04) & (depth < 2.0)
    if ok.sum() < 2000:
        return None
    X = G.unproject(K, R, pos, np.where(ok, depth, 0.0))
    P = X[ok]
    sel = (np.abs(P[:, 0] - prior_xy[0]) < win_xy) & (np.abs(P[:, 1] - prior_xy[1]) < win_xy)
    sel &= (P[:, 2] > prior_z - win_z) & (P[:, 2] < prior_z + win_z)
    Q = P[sel]
    if len(Q) < 800:
        return None
    remaining = Q.copy()
    best = None
    # candidate heights: every strong peak of the full window histogram, highest first, so a
    # large low surface (the table) cannot starve a smaller high one (the block top)
    hist_all, edges_all = np.histogram(Q[:, 2], bins=220,
                                       range=(Q[:, 2].min(), Q[:, 2].max()))
    peaks = [i for i in range(1, len(hist_all) - 1)
             if hist_all[i] > 250 and hist_all[i] >= hist_all[i - 1] and hist_all[i] >= hist_all[i + 1]]
    peaks = sorted(peaks, key=lambda i: -0.5 * (edges_all[i] + edges_all[i + 1]))
    seeds = [0.5 * (edges_all[i] + edges_all[i + 1]) for i in peaks][:8]
    for z_seed in seeds + [None] * 4:
        if len(remaining) < 800 and z_seed is None:
            break
        if z_seed is None:
            hist, edges = np.histogram(remaining[:, 2], bins=160,
                                       range=(remaining[:, 2].min(), remaining[:, 2].max()))
            k = int(hist.argmax())
            z0 = 0.5 * (edges[k] + edges[k + 1])
        else:
            z0 = z_seed
        band = (Q if z_seed is not None else remaining)[np.abs((Q if z_seed is not None else remaining)[:, 2] - z0) < 0.0015]
        if len(band) < 250:
            break
        nrm, dd, sd = plane_ls(band)
        if abs(nrm @ UP) < 0.97:
            remaining = remaining[np.abs(remaining[:, 2] - z0) >= 0.0015]
            continue
        for _ in range(2):
            face = remaining[np.abs(remaining @ nrm + dd) < 0.0012]
            if len(face) < 250:
                break
            nrm, dd, sd = plane_ls(face)
        face = remaining[np.abs(remaining @ nrm + dd) < 0.0012]
        if len(face) < 250:
            remaining = remaining[np.abs(remaining[:, 2] - z0) >= 0.0015]
            continue
        c_face = face.mean(0)
        e1 = np.cross(nrm, UP)
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.array([1.0, 0.0, 0.0])
        e1 /= (np.linalg.norm(e1) + 1e-12)
        e2 = np.cross(nrm, e1)
        h = Q @ nrm + dd                     # height above this candidate face
        # a block top face must sit well below the measured fingertip: the gripper is always
        # at least 30 mm above the block top in this task, and the peg cap sits at the gripper
        plane_z = float(face.mean(0) @ np.array([0.0, 0.0, 1.0]))
        # when the peg is fully inserted its tip is 25 mm below the block top and the fingertip
        # only ~9 mm above it, so the margin has to stay small: it only has to exclude the
        # gripper pads and the peg cap, both of which sit at or above the fingertip
        if plane_z > prior_z - 0.005:
            remaining = remaining[np.abs(remaining @ nrm + dd) >= 0.0012]
            continue
        rel = Q - c_face
        u, w = rel @ e1, rel @ e2
        r_inplane = np.hypot(u, w)
        inner = r_inplane < 0.010
        low = inner & (h < -0.0015) & (h > -0.022)
        # ... and it must actually have a bore in it: a solid face (peg cap, finger pad, table)
        # has a solid centre, a bored face has a hole at the centre.  Compare the observed count
        # inside r < 3.5 mm with the count a solid face would give for the same ring density.
        rface = np.hypot((face - c_face) @ e1, (face - c_face) @ e2)
        n_disk = int((rface < 0.0035).sum())
        n_ring = int(((rface > 0.005) & (rface < 0.010)).sum())
        expected_disk = 0.163 * n_ring
        if n_ring < 20 or n_disk > 0.5 * expected_disk:
            remaining = remaining[np.abs(remaining @ nrm + dd) >= 0.0012]
            continue
        score = int(low.sum())
        # prefer the HIGHEST horizontal plane that actually has a bore: the block top sits above
        # the table it rests on, and both can pass the bore test when the bore is occluded
        cand = {"score": score, "plane_z": plane_z}
        take = False
        if best is None:
            take = True
        elif score >= 40 and best["score"] >= 40:
            take = plane_z > best["plane_z"]
        else:
            take = score > best["score"]
        if take:
            best = {"score": score, "nrm": nrm, "dd": dd, "sd": sd, "c_face": c_face,
                    "e1": e1, "e2": e2, "low": low, "n_face": int(len(face)),
                    "n_disk": n_disk, "n_ring": n_ring, "plane_z": plane_z}
        remaining = remaining[np.abs(remaining @ nrm + dd) >= 0.0012]
    if best is None or best["score"] < 25:
        return None
    nrm, dd, e1, e2, c_face = best["nrm"], best["dd"], best["e1"], best["e2"], best["c_face"]
    face = Q[np.abs(Q @ nrm + dd) < 0.0012]
    fa1 = face @ e1
    fa2 = face @ e2
    # coarse centre: centroid of the bore interior points (bore wall or the inserted peg)
    interior = Q[best["low"]]
    g1, g2 = float(np.mean(interior @ e1)), float(np.mean(interior @ e2))
    i1, i2 = interior @ e1, interior @ e2
    boots, radii = [], []
    for b in range(n_boot):
        take = rng.choice(len(i1), len(i1), replace=(b > 0))
        c1, c2, rfit = circle_fit_full(i1[take], i2[take])
        boots.append((c1, c2)); radii.append(rfit)
    boots = np.asarray(boots)
    rfit = float(np.median(radii))
    # the fit is only meaningful if the recovered radius is the bore radius to within 30%; when
    # the peg sits in the bore this degrades, and the estimate is then reported as invalid rather
    # than silently returned
    radius_ok = bool(abs(rfit - G.R_HOLE) < 0.30 * G.R_HOLE)
    c1, c2 = float(np.median(boots[:, 0])), float(np.median(boots[:, 1]))
    centre = c_face + (c1 - c_face @ e1) * e1 + (c2 - c_face @ e2) * e2
    centre = centre - ((centre @ nrm) + dd) * nrm
    spread = float(np.max(boots.std(0)))
    return {"hole_centre": centre, "hole_axis": nrm, "plane_sd_mm": best["sd"] * 1000.0,
            "boot_spread_mm": spread * 1000.0, "n_face": best["n_face"],
            "n_bore": best["score"], "r_fit_mm": rfit * 1000.0,
            "valid": bool(radius_ok and spread < 0.002 and best["sd"] < 0.001
                          and best["score"] >= 40)}


def outcome_from_hole_estimate(centre, axis, peg_pos, peg_quat):
    q_h = G.rotmat_to_quat(axis_frame(axis))
    return G.outcome_from_pose(np.asarray(centre) - G.H_HOLE * np.asarray(axis), q_h,
                               peg_pos, peg_quat)


KEYS = ("err_centre_mm", "err_axis_deg", "err_depth_mm", "err_lat_mm", "err_ax_deg",
        "err_ay_deg", "plane_sd_mm", "boot_spread_mm", "gt_tilt_deg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--stride", type=int, default=0)
    ap.add_argument("--out", default="data/m3_11_0/results/observer_geometric.npz")
    ap.add_argument("--debug-first", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    eps = load_episode_dirs(a.stage)
    if not eps:
        raise SystemExit("no episodes for stage %s" % a.stage)
    rows = {k: [] for k in ("episode", "block", "band", "t", "valid", "cam_disagree_mm",
                            "est_cx", "est_cy", "est_cz", "est_ax", "est_ay", "est_az") + KEYS}
    t0 = time.time()
    for ep_dir in eps:
        meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
        arr = np.load(ep_dir / "arrays.npz")
        priv = arr["privileged"].astype(np.float64)
        K = meta["intrinsics"]
        cams = [(c["name"], np.array(c["pos"], float), G.quat_to_rotmat(c["rot_xyzw"]))
                for c in meta["camera_poses"]]
        T = len(priv)
        step = a.stride if a.stride > 0 else max(1, T // 40)
        for t in range(0, T, step):
            fixed_pos = priv[t, 0:3]
            a_h = G.quat_to_rotmat(priv[t, 3:7]) @ G.Z
            gt_centre = fixed_pos + G.H_HOLE * a_h
            gt_out = G.outcome_from_pose(fixed_pos, priv[t, 3:7], priv[t, 7:10], priv[t, 10:14])
            fing = priv[t, 14:17]
            ests = []
            for name, pos, R in cams:
                dep = load_depth(ep_dir, name, t)
                if dep is None:
                    continue
                e = estimate_hole_geometric(dep, K, R, pos, fing[0:2], fing[2], rng)
                if e is not None:
                    ests.append(e)
            if a.debug_first and t == 0 and meta["episode_index"] < a.debug_first:
                print("DEBUG ep%03d t%d gt_centre=%s fing=%s n_est=%d" % (
                    meta["episode_index"], t, np.round(gt_centre, 4).tolist(),
                    np.round(fing, 4).tolist(), len(ests)), flush=True)
                for e in ests:
                    print("    est centre=%s axis=%s nface=%d nbore=%d sd=%.2fmm spread=%.2fmm"
                          % (np.round(e["hole_centre"], 4).tolist(), np.round(e["hole_axis"], 3).tolist(),
                             e["n_face"], e["n_bore"], e["plane_sd_mm"], e["boot_spread_mm"]),
                          flush=True)
            rows["episode"].append(meta["episode_index"]); rows["block"].append(meta["block"])
            rows["band"].append(meta["band"]); rows["t"].append(t)
            if not ests:
                rows["valid"].append(False)
                rows["cam_disagree_mm"].append(np.nan)
                for k in KEYS:
                    rows[k].append(np.nan)
                for k in ("est_cx", "est_cy", "est_cz", "est_ax", "est_ay", "est_az"):
                    rows[k].append(np.nan)
                continue
            w = np.array([1.0 / max(1e-6, e["boot_spread_mm"]) ** 2 for e in ests])
            w /= w.sum()
            centre = sum(wi * e["hole_centre"] for wi, e in zip(w, ests))
            axis = sum(wi * e["hole_axis"] for wi, e in zip(w, ests))
            axis /= (np.linalg.norm(axis) + 1e-12)
            # cross-camera disagreement is the honest occlusion detector: when the peg sits in the
            # bore the two views see different parts of it and the two estimates separate
            disagree = (float(np.max([np.linalg.norm(e["hole_centre"] - centre) for e in ests]) * 1000)
                        if len(ests) > 1 else float("nan"))
            rows["cam_disagree_mm"].append(disagree)
            est_out = outcome_from_hole_estimate(centre, axis, priv[t, 7:10], priv[t, 10:14])
            rows["valid"].append(bool(all(e["valid"] for e in ests) and len(ests) == 2
                                      and disagree == disagree and disagree < 1.5))
            for k, val in zip(("est_cx", "est_cy", "est_cz"), centre):
                rows[k].append(float(val))
            for k, val in zip(("est_ax", "est_ay", "est_az"), axis):
                rows[k].append(float(val))
            rows["err_centre_mm"].append(float(np.linalg.norm(centre - gt_centre) * 1000))
            rows["err_axis_deg"].append(float(np.degrees(np.arccos(np.clip(axis @ a_h, -1, 1)))))
            rows["err_depth_mm"].append(float(est_out["insertion_depth_mm"] -
                                              gt_out["insertion_depth_mm"]))
            rows["err_lat_mm"].append(float(np.hypot(
                est_out["lateral_offset_x_mm"] - gt_out["lateral_offset_x_mm"],
                est_out["lateral_offset_y_mm"] - gt_out["lateral_offset_y_mm"])))
            rows["err_ax_deg"].append(float(est_out["axis_error_x_deg"] - gt_out["axis_error_x_deg"]))
            rows["err_ay_deg"].append(float(est_out["axis_error_y_deg"] - gt_out["axis_error_y_deg"]))
            rows["plane_sd_mm"].append(float(np.mean([e["plane_sd_mm"] for e in ests])))
            rows["boot_spread_mm"].append(float(np.mean([e["boot_spread_mm"] for e in ests])))
            rows["gt_tilt_deg"].append(float(np.degrees(np.arccos(np.clip(a_h @ G.Z, -1, 1)))))
        print("EP %03d done %.1fs" % (meta["episode_index"], time.time() - t0), flush=True)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in rows.items()})
    fin = np.isfinite(np.asarray(rows["err_centre_mm"], float))
    print("SAMPLES %d  finite %d (%.2f)" % (len(fin), int(fin.sum()), fin.mean()))
    for k in ("err_centre_mm", "err_axis_deg", "err_depth_mm", "err_lat_mm", "err_ax_deg",
              "err_ay_deg"):
        v = np.asarray(rows[k], float)[fin]
        if v.size:
            print("%-14s MAE=%8.3f  median=%8.3f  p90=%8.3f"
                  % (k, np.abs(v).mean(), np.median(np.abs(v)), np.percentile(np.abs(v), 90)))
    print("WROTE", out)


if __name__ == "__main__":
    main()
