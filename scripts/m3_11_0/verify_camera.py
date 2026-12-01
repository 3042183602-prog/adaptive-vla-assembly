#!/usr/bin/env python3
"""M3.11.0 - geometric verification of the two RGB-D cameras.

Renders through the exact camera rig the collector uses and then closes the loop in both
directions:

  forward  project known ground-truth 3-D points (bore entrance centre, bore rim circle, peg
           tip, peg top, fingertip) and compare the *rendered* depth sampled at those pixels
           with the analytically expected image-plane depth;
  inverse  unproject the whole depth image to world coordinates and fit the dominant plane,
           then check that the plane height agrees with the ground-truth table / block-top
           surface and that its normal is vertical.

Agreement in both directions is what establishes the extrinsics, the intrinsics, the row
direction and the depth encoding.  Nothing here is a model input.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402
import collect_rgbd as C  # noqa: E402  (builds env + cameras exactly like the collector)


def sample_bilinear(img, u, v):
    h, w = img.shape[:2]
    u = np.clip(u, 0, w - 1 - 1e-6); v = np.clip(v, 0, h - 1 - 1e-6)
    u0 = np.floor(u).astype(int); v0 = np.floor(v).astype(int)
    du = u - u0; dv = v - v0
    return (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv)
            + img[v0 + 1, u0] * (1 - du) * dv + img[v0 + 1, u0 + 1] * du * dv)


def fit_plane(points):
    A = np.c_[points[:, 0], points[:, 1], np.ones(len(points))]
    coef, *_ = np.linalg.lstsq(A, points[:, 2], rcond=None)
    res = points[:, 2] - A @ coef
    return coef, float(res.std())


def main():
    rng = np.random.default_rng(11)
    env = C.env
    report = {"intrinsics_used": C.INTR, "isaac_intrinsics": C.ISAAC_K,
              "cameras": [{"name": n, "pos": [float(x) for x in p],
                           "rot_xyzw": [float(x) for x in r]}
                          for n, (p, r) in zip(C.CAM_NAMES, C.POSES)],
              "steps": []}
    for ep in range(2):
        env.reset()
        obs, _ = C.perturb(3.0, 2.0 if ep else 0.4, rng)
        op = C.policy_obs_tensor(obs)
        try:
            C.player.reset()
        except Exception:
            pass
        for t in range(8 if ep == 0 else 5):
            C.raw.sim.render()
            priv = C.priv_of(op).astype(np.float64)
            fixed_pos, fixed_quat = priv[0:3], priv[3:7]
            tip, peg_quat = priv[7:10], priv[10:14]
            fing = priv[14:17]
            a_h = G.quat_to_rotmat(fixed_quat) @ G.Z
            e1 = G.quat_to_rotmat(fixed_quat) @ np.array([1.0, 0.0, 0.0])
            e2 = G.quat_to_rotmat(fixed_quat) @ np.array([0.0, 1.0, 0.0])
            centre = fixed_pos + G.H_HOLE * a_h
            pts = [("hole_centre", centre)]
            for k in range(8):
                th = 2 * np.pi * k / 8.0
                pts.append(("rim_%d" % k, centre + G.R_HOLE * (np.cos(th) * e1 + np.sin(th) * e2)))
            a_p = G.quat_to_rotmat(peg_quat) @ G.Z
            pts += [("peg_tip", tip), ("peg_top", tip + G.PEG_LEN * a_p), ("fingertip", fing)]
            row = {"episode": ep, "t": t}
            for name, cam, (pos, rot) in zip(C.CAM_NAMES, C.cams, C.POSES):
                rgb, dep = C.read_camera(cam)
                R = G.quat_to_rotmat(rot)
                us, vs, ds, names = [], [], [], []
                for k, p in pts:
                    u, v, dd = G.project(C.INTR, R, pos, np.asarray(p))
                    if 1 <= u < C.INTR["width"] - 2 and 1 <= v < C.INTR["height"] - 2:
                        us.append(float(u)); vs.append(float(v)); ds.append(float(dd)); names.append(k)
                meas = sample_bilinear(dep, np.array(us), np.array(vs))
                err = np.abs(meas - np.array(ds))
                inl = err < 0.003
                # inverse: unproject everything, fit the dominant plane
                X = G.unproject(C.INTR, R, pos, dep)
                zc = dep > 0.02
                z = X[..., 2][zc]
                hist, edges = np.histogram(z, bins=400, range=(-0.05, 0.35))
                kb = int(hist.argmax()); z0 = 0.5 * (edges[kb] + edges[kb + 1])
                m = zc & (np.abs(X[..., 2] - z0) < 0.0015)
                coef, sd = fit_plane(X[m]) if m.sum() > 200 else (np.zeros(3), -1.0)
                row[name] = {
                    "n_points_in_frame": len(names), "names": names,
                    "depth_inliers_lt3mm": int(inl.sum()), "median_abs_err_mm": float(np.median(err) * 1000),
                    "plane_z": float(z0), "plane_n": int(m.sum()),
                    "plane_grad_x": float(coef[0]), "plane_grad_y": float(coef[1]),
                    "plane_resid_sd_mm": float(sd * 1000),
                    "hole_centre_px": ([us[names.index("hole_centre")], vs[names.index("hole_centre")]]
                                       if "hole_centre" in names else None),
                    "hole_centre_depth_m": (ds[names.index("hole_centre")]
                                            if "hole_centre" in names else None),
                    "valid_frac": float(zc.mean()),
                    "gt_fixed_pos": [float(x) for x in fixed_pos],
                    "gt_peg_tip": [float(x) for x in tip],
                }
                print(name, "ep%d t%d" % (ep, t), json.dumps(
                    {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in row[name].items() if k != "names"}), flush=True)
            report["steps"].append(row)
            act = C.player.get_action(op, is_deterministic=True)
            act = C.torch.as_tensor(act, dtype=C.torch.float32, device=C.args.device).reshape(1, 6)
            obs, rew, term, trunc, info = env.step(act)
            op = C.policy_obs_tensor(obs)
            if bool(C.torch.as_tensor(term).reshape(-1)[0].item()):
                break
    out = Path(C.ROOT) / "data" / "m3_11_0" / "results" / "camera_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("WROTE", out, flush=True)
    C.env.close()
    C.app.close()


if __name__ == "__main__":
    main()
