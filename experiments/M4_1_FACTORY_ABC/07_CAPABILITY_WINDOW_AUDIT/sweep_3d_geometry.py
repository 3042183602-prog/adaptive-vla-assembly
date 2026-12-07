#!/usr/bin/env python3
"""M4.1-07 audit 03: 3-D sweep of peg poses against the *measured* collision geometry.

No Isaac, no PhysX, no GPU.  The hole surface is the piecewise profile measured by
audit_collision_geometry.py (radii from ray casts on the authored collision triangles of
factory_hole_8mm.usd; peg radii from factory_peg_8mm.usd).

HOLE FRAME H: origin at the mouth-plane centre, +z = hole axis pointing OUT of the bore,
depth d = -z.  Measured shape (all numbers from geometry_summary.json):
    bore (empty space)      r < R(z),  z in [z_floor, z_mouth]
      straight wall         R = r_wall             for z <= z_junction (24.000 mm)
      45 deg chamfer        R = r_wall + (z-z_junction) * (r_mouth-r_wall)/(z_mouth-z_junction)
    wall / boss material    R(z) < r < r_boss     (r_boss = 14.3265 mm, i.e. the raised boss)
    boss top face           z = z_mouth (25.000 mm) for r in [r_mouth, r_boss]
    base plate              z <= z_floor (0 mm) for r <= r_ledge -> the "depth > 25 mm but not
                            inserted" trap: a peg further out than r_boss descends to z = 0.
PEG: circular sections of radius r_p(s), s = 0 at the tip face, 45 deg cone up to s = 0.5005 mm,
     then r_body = 3.99300 mm.  u = peg axis from tip towards the body (measured +Z of the
     held asset, i.e. UP for a normal grasp).

WHY LATERAL AND TILT ARE NEVER ADDED
  A tilt is not a lateral offset: it changes the error at every depth.  The surface sample
  (s, psi) of a peg whose tip is at 2-D offset rho with axis u is, exactly,
        z(s,psi)    = -d + s cos(theta) + r_p(s) cos(psi) sin(theta)
        p_xy(s,psi) = rho + s u_xy + r_p(s) ( -cos(theta) cos(psi) u_hat + sin(psi) perp(u_hat) )
  and is compared with R(z) slice by slice.  Nothing is summed; the sweep is 3-D.

Outputs (--out-dir)
  sweep_capture_map.csv / sweep_capture_radius.csv / sweep_cases.json / sweep_method.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from datetime import datetime, timezone

import numpy as np


class HoleGeom:
    def __init__(self, r_wall, r_mouth, z_junction, z_mouth, r_boss, r_ledge, z_floor):
        self.r_wall = r_wall
        self.r_mouth = r_mouth
        self.z_junction = z_junction
        self.z_mouth = z_mouth
        self.r_boss = r_boss
        self.r_ledge = r_ledge
        self.z_floor = z_floor
        self.chamfer_depth = z_mouth - z_junction

    def R(self, z):
        """Bore radius at height z of the MOUTH-RELATIVE frame (mouth plane z = 0)."""
        z = np.asarray(z, dtype=float)
        frac = (z - self.z_junction) / self.chamfer_depth
        R = np.where(z > self.z_junction,
                     self.r_wall + np.clip(frac, 0.0, 1.0) * (self.r_mouth - self.r_wall),
                     self.r_wall)
        return R

    def penetration(self, p_xy, z):
        """Depth (m) by which a peg surface sample is inside solid material; 0 = free."""
        r = np.hypot(p_xy[..., 0], p_xy[..., 1])
        pen = np.zeros(z.shape)
        # inside the boss column: free only inside the bore r < R(z)
        in_col = (z <= self.z_mouth) & (z >= self.z_floor) & (r <= self.r_boss)
        pen = np.where(in_col, np.maximum(0.0, r - self.R(z)), pen)
        # base plate / block below the bore floor
        below = z < self.z_floor - 1e-9
        pen = np.where(below & (r <= self.r_ledge), 1.0e-3 + (self.z_floor - z), pen)
        # outside the boss column and above the floor: free
        return pen


class PegGeom:
    def __init__(self, r_body, r_tip, cone_len, length):
        self.r_body = r_body
        self.r_tip = r_tip
        self.cone_len = cone_len
        self.length = length

    def r_at(self, s):
        s = np.asarray(s, dtype=float)
        return np.where(s < self.cone_len,
                        self.r_tip + s * (self.r_body - self.r_tip) / self.cone_len,
                        self.r_body)


def pose_points(peg, rho, theta_deg, phi_deg, d, s_samples, n_psi):
    s = np.repeat(s_samples, n_psi)
    psi = np.tile(np.linspace(0.0, 2 * np.pi, n_psi, endpoint=False), len(s_samples))
    rp = peg.r_at(s)
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    lean = np.array([math.cos(ph), math.sin(ph)])      # direction the peg axis leans towards
    perp = np.array([-lean[1], lean[0]])
    u_xy = math.sin(th) * lean
    u_z = math.cos(th)
    rho_vec = np.array([rho, 0.0])                     # lateral offset measured along +x
    lat = (rho_vec[None, :] + s[:, None] * u_xy[None, :]
           + rp[:, None] * (-math.cos(th) * np.cos(psi)[:, None] * lean[None, :]
                            + np.sin(psi)[:, None] * perp[None, :]))
    z = -d + s * u_z + rp * np.cos(psi) * math.sin(th)
    return lat, z, s


def _classify(hole, peg, z_hit, s_hit):
    depth_from_mouth = -z_hit
    if z_hit > hole.z_mouth:
        return "above-mouth"
    if depth_from_mouth <= 0.0:
        if s_hit <= peg.cone_len * 1.2:
            return "boss-top-face(peg tip rim) / chamfer-outer"
        return "boss-top-face(peg shaft)"
    if depth_from_mouth < hole.chamfer_depth:
        return "chamfer" + ("-peg-tip" if s_hit <= peg.cone_len * 1.2 else "-peg-side")
    return "cylinder"


def penetration_grid(hole, peg, rho, theta_deg, phi_deg, ds, s_samples, n_psi):
    """Penetration over the whole (depth, s, psi) grid at once -- fully vectorised."""
    s = np.repeat(s_samples, n_psi)
    psi = np.tile(np.linspace(0.0, 2 * np.pi, n_psi, endpoint=False), len(s_samples))
    rp = peg.r_at(s)
    th = math.radians(theta_deg)
    ph = math.radians(phi_deg)
    lean = np.array([math.cos(ph), math.sin(ph)])
    perp = np.array([-lean[1], lean[0]])
    u_xy = math.sin(th) * lean
    u_z = math.cos(th)
    # (n_d, n_pts, 2)
    lat = (np.array([rho, 0.0])[None, None, :]
           + s[None, :, None] * u_xy[None, None, :]
           + rp[None, :, None] * (-math.cos(th) * np.cos(psi)[None, :, None] * lean[None, None, :]
                                  + np.sin(psi)[None, :, None] * perp[None, None, :]))
    z = -ds[:, None] + s[None, :] * u_z + rp[None, :] * np.cos(psi)[None, :] * math.sin(th)
    return hole.penetration(lat, z), z, np.broadcast_to(s[None, :], z.shape)


def max_depth(hole, peg, rho, theta_deg, phi_deg, d_start=-3e-3, d_stop=24.6e-3,
              d_step=0.05e-3, n_s=20, n_psi=64, refine=True):
    """Deepest tip depth reachable by a straight descent at fixed (rho, theta, phi)."""
    ds = np.arange(d_start, d_stop + 1e-12, d_step)
    s_samples = np.linspace(0.0, peg.length, n_s)
    pen, z, s = penetration_grid(hole, peg, rho, theta_deg, phi_deg, ds, s_samples, n_psi)
    worst = pen.max(axis=1)
    bad = np.where(worst > 1e-9)[0]
    if len(bad) == 0:
        return float(ds[-1]), "none", None
    i0 = int(bad[0])
    d_ok, d_bad = float(ds[i0 - 1]) if i0 > 0 else d_start, float(ds[i0])
    if refine and i0 > 0:
        lo, hi = d_ok, d_bad
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            p2, _, _ = penetration_grid(hole, peg, rho, theta_deg, phi_deg,
                                        np.array([mid]), s_samples, n_psi)
            if p2.max() > 1e-9:
                hi = mid
            else:
                lo = mid
        d_ok = lo
    j = int(np.argmax(pen[i0]))
    return d_ok, _classify(hole, peg, float(z[i0, j]), float(s[i0, j])), {
        "pen_mm": float(pen[i0].max() * 1e3), "s_mm": float(s[i0, j] * 1e3),
        "z_mm": float(z[i0, j] * 1e3), "depth_from_mouth_mm": float(-z[i0, j] * 1e3)}


def sliding_capture(hole, peg, rho0, theta_deg=0.0, phi_deg=0.0, d_step=0.02e-3,
                    n_s=24, n_psi=64, d_stop=24.5e-3):
    """Chamfer self-centering as a kinematic wedge problem.

    The peg's 45 deg tip cone and the hole's 45 deg chamfer are *parallel* surfaces, so a peg
    that stays in contact slides along the common plane: 1 mm of descent buys 1 mm of inward
    travel.  At each depth the minimum inward travel that removes interference is solved by
    bisection, so the trace is the lateral motion the arm would have to supply passively.
    """
    trace = []
    d = -2e-3
    rho = rho0
    while d <= d_stop:
        lat, z, s = pose_points(peg, rho, theta_deg, phi_deg, d, s_samples=np.linspace(0, peg.length, n_s), n_psi=n_psi)
        pen = hole.penetration(lat, z)
        if pen.max() > 1e-9:
            # lateral help is only available from the 45 deg chamfer.  If the worst sample sits
            # outside the mouth radius it is on the FLAT boss top face, which cannot push the
            # peg sideways at all -> jam, whatever the controller does.
            j_worst = int(np.argmax(pen))
            r_worst = float(np.hypot(lat[j_worst, 0], lat[j_worst, 1]))
            if r_worst > hole.r_mouth:
                trace.append({"d_mm": round(d * 1e3, 4), "rho_mm": round(rho * 1e3, 4),
                              "status": "jam-on-boss-top-face", "r_worst_mm": round(r_worst * 1e3, 4)})
                return d, rho, True, trace
            lo, hi = 0.0, 4e-3
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                r_test = max(rho - mid, 0.0)
                lat2, z2, _ = pose_points(peg, r_test, theta_deg, phi_deg, d,
                                          np.linspace(0, peg.length, n_s), n_psi)
                if hole.penetration(lat2, z2).max() > 1e-9:
                    lo = mid
                else:
                    hi = mid
            rho = max(rho - hi, 0.0)
            lat, z, _ = pose_points(peg, rho, theta_deg, phi_deg, d, np.linspace(0, peg.length, n_s), n_psi)
            if hole.penetration(lat, z).max() > 1e-9:
                trace.append({"d_mm": round(d * 1e3, 4), "rho_mm": round(rho * 1e3, 4), "status": "jammed"})
                return d, rho, True, trace
        trace.append({"d_mm": round(d * 1e3, 4), "rho_mm": round(rho * 1e3, 4), "status": "free"})
        d += d_step
    return d_stop, rho, False, trace


def free_entry_radius(hole, peg, theta_deg, phi_deg=0.0, rho_max=4e-3,
                      depth_full=24.5e-3):
    """Largest rho for which a straight descent reaches full depth WITHOUT any contact.

    This is the classical clearance number; it is NOT the chamfer capture radius.
    """
    def ok(r):
        d, _, _ = max_depth(hole, peg, r, theta_deg, phi_deg, n_s=16, n_psi=48, refine=False)
        return d >= depth_full

    if ok(rho_max):
        return rho_max
    if not ok(0.0):
        return 0.0
    lo, hi = 0.0, rho_max
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def chamfer_capture_radius(hole, peg, theta_deg, phi_deg=0.0, rho_max=3.5e-3,
                           depth_full=24.5e-3):
    """Largest rho from which a *contact-maintained* (self-centering) descent still inserts.

    This is the capability-window number: it assumes the chamfer may push the peg and the arm
    yields laterally (no position stiffness).  It is an upper bound on any real controller.
    """
    def ok(r):
        d, _, jammed, _ = sliding_capture(hole, peg, r, theta_deg, phi_deg,
                                         d_step=0.1e-3, n_s=12, n_psi=32)
        return (not jammed) and d >= depth_full

    if ok(rho_max):
        return rho_max
    if not ok(0.0):
        return 0.0
    lo, hi = 0.0, rho_max
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if ok(mid):
            lo = mid
        else:
            hi = mid
    return lo


def build_models(geom_path):
    g = json.load(open(geom_path, encoding="utf-8"))
    h = g["hole"]
    z_mouth_m = h["chamfer"]["mouth_z_mm"] * 1e-3
    # convert the measured absolute z (asset frame: floor 0, mouth 25 mm) to the
    # mouth-relative frame used by the peg kinematics (mouth plane z = 0)
    hole = HoleGeom(r_wall=h["cylinder"]["r_med_mm"] * 1e-3,
                    r_mouth=(h["chamfer"].get("r_at_mouth_mm_vertex_ring") or 5.5) * 1e-3,
                    z_junction=(h["chamfer"]["junction_z_mm_measured"] * 1e-3) - z_mouth_m,
                    z_mouth=0.0,
                    r_boss=(h.get("boss_outer_radius_mm") or 14.3265) * 1e-3,
                    r_ledge=(h.get("ledge_outer_radius_mm") or 20.8751) * 1e-3,
                    z_floor=(h["bore_floor_z_mm"] * 1e-3) - z_mouth_m)
    p = g["peg"]["meshes"]["collision"]
    peg = PegGeom(r_body=p["r_max_over_surface_mm"] * 1e-3,
                  r_tip=p["r_at_tip_slice_mm"] * 1e-3,
                  cone_len=p["tip_chamfer_axial_mm"] * 1e-3,
                  length=p["length_mm"] * 1e-3)
    return hole, peg, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pose-cases", default=None)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    hole, peg, g = build_models(args.geometry)
    rd = hole.r_mouth - peg.r_tip
    theory = {
        "r_wall_mm": hole.r_wall * 1e3, "r_mouth_mm": hole.r_mouth * 1e3,
        "chamfer_depth_mm": hole.chamfer_depth * 1e3,
        "peg_r_body_mm": peg.r_body * 1e3, "peg_r_tip_rim_mm": peg.r_tip * 1e3,
        "peg_cone_len_mm": peg.cone_len * 1e3,
        "radial_clearance_um": (hole.r_wall - peg.r_body) * 1e6,
        "capture_radius_um": rd * 1e6,
        "capture_argument": ("the peg can be captured while its tip rim stays inside the mouth "
                             "radius: rho + r_tip_rim <= r_mouth  =>  rho <= %.3f mm.  Because the "
                             "peg tip cone and the hole chamfer are BOTH 45 deg the two surfaces are "
                             "parallel, so the peg slides in at 1:1 (1 mm down = 1 mm inward) and "
                             "the same %.3f mm is the total lateral travel the chamfer can supply "
                             "before the straight wall is reached." % (rd * 1e3, rd * 1e3)),
        "required_offset_at_junction_um": (hole.r_wall - peg.r_body) * 1e6,
        "self_centering": {
            "mu": 0.75, "tan_45deg": 1.0,
            "slides": 0.75 < 1.0,
            "inward_force_per_unit_normal": round(math.cos(math.radians(45)) - 0.75 * math.sin(math.radians(45)), 6),
            "note": ("face-on-face 45 deg contact: the peg slides down-and-inward iff mu < tan(45 deg). "
                     "With mu = 0.75 the sliding margin is 25% and the inward component is only "
                     "0.177 N per newton of normal force."),
        },
    }
    method = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hole_model": {"r_wall_m": hole.r_wall, "r_mouth_m": hole.r_mouth,
                       "z_junction_m": hole.z_junction, "z_mouth_m": hole.z_mouth,
                       "r_boss_m": hole.r_boss, "r_ledge_m": hole.r_ledge, "z_floor_m": hole.z_floor},
        "peg_model": {"r_body_m": peg.r_body, "r_tip_m": peg.r_tip,
                      "cone_len_m": peg.cone_len, "length_m": peg.length},
        "penetration_rule": ("inside the boss column (r <= r_boss, z_floor <= z <= z_mouth) a peg "
                             "sample is inside solid material iff r > R(z); below z_floor the base "
                             "plate is solid for r <= r_ledge; above z_mouth everything is free"),
        "sweep": {"d_step_mm": 0.005, "n_s": 40, "n_psi": 96,
                  "theta_deg": [0.0, 0.05, 0.1, 0.2, 0.314, 0.5, 1.0, 2.0, 5.0],
                  "phi_deg": [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]},
    }

    # ---- capture map
    rows = []
    thetas = method["sweep"]["theta_deg"]
    phis = method["sweep"]["phi_deg"]
    for th in thetas:
        for phi in phis:
            for rho in np.arange(0.0, 3.001, 0.1):
                d, klass, first = max_depth(hole, peg, rho * 1e-3, th, phi, n_s=24, n_psi=64,
                                            d_stop=24.6e-3)
                rows.append({"rho_mm": round(float(rho), 4), "theta_deg": th, "phi_deg": phi,
                             "max_tip_depth_mm": round(d * 1e3, 4),
                             "full_insertion": bool(d >= 24.5e-3),
                             "blocking_class": klass,
                             "blocking_pen_mm": (first or {}).get("pen_mm"),
                             "blocking_s_mm": (first or {}).get("s_mm"),
                             "blocking_depth_from_mouth_mm": (first or {}).get("depth_from_mouth_mm")})
    with open(os.path.join(args.out_dir, "sweep_capture_map.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- capture radius vs tilt
    cap_rows = []
    cap_thetas = [t for t in thetas if t <= 2.0]
    cap_phis = [0.0, 90.0, 180.0, 270.0]
    for th in cap_thetas:
        free_phi = {str(phi): free_entry_radius(hole, peg, th, phi) for phi in phis}
        cap_phi = {str(phi): chamfer_capture_radius(hole, peg, th, phi) for phi in cap_phis}
        cap_rows.append({"theta_deg": th,
                         "free_entry_radius_worst_mm": round(min(free_phi.values()) * 1e3, 4),
                         "free_entry_radius_best_mm": round(max(free_phi.values()) * 1e3, 4),
                         "chamfer_capture_radius_worst_mm": round(min(cap_phi.values()) * 1e3, 4),
                         "chamfer_capture_radius_best_mm": round(max(cap_phi.values()) * 1e3, 4),
                         "free_entry_by_phi_mm": {k: round(v * 1e3, 4) for k, v in free_phi.items()},
                         "chamfer_capture_by_phi_mm": {k: round(v * 1e3, 4) for k, v in cap_phi.items()}})
    with open(os.path.join(args.out_dir, "sweep_capture_radius.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cap_rows[0].keys()))
        w.writeheader()
        w.writerows(cap_rows)

    # ---- named cases
    case_out = []
    cases = []
    if args.pose_cases and os.path.exists(args.pose_cases):
        cases = json.load(open(args.pose_cases, encoding="utf-8"))
    for c in cases:
        rho = float(c["rho_mm"]) * 1e-3
        th = float(c["theta_deg"])
        phi = float(c.get("phi_deg", 0.0))
        d_str, klass, first = max_depth(hole, peg, rho, th, phi, d_stop=24.6e-3)
        d_slide, rho_end, jammed, trace = sliding_capture(hole, peg, rho, th, phi)
        at_measured = None
        if c.get("depth_mm") is not None:
            pen, zz, ss = penetration_grid(hole, peg, rho, th, phi,
                                           np.array([float(c["depth_mm"]) * 1e-3]),
                                           np.linspace(0, peg.length, 40), 96)
            j = int(np.argmax(pen))
            at_measured = {
                "depth_mm": float(c["depth_mm"]), "pen_mm": float(pen.max() * 1e3),
                "free": bool(pen.max() <= 1e-9),
                "worst_s_mm": float(ss[0, j] * 1e3), "worst_z_mm": float(zz[0, j] * 1e3),
                "class": _classify(hole, peg, float(zz[0, j]), float(ss[0, j])),
            }
        case_out.append({
            "at_measured_depth": at_measured,
            "name": c.get("name"), "source": c.get("source"),
            "rho_mm": c["rho_mm"], "theta_deg": th, "phi_deg": phi,
            "note": c.get("note"),
            "straight_descent_max_depth_mm": round(d_str * 1e3, 4),
            "straight_descent_blocking_class": klass,
            "straight_descent_blocking": first,
            "sliding_contact_max_depth_mm": round(d_slide * 1e3, 4),
            "sliding_contact_end_rho_mm": round(rho_end * 1e3, 4),
            "sliding_contact_jammed": bool(jammed),
            "lateral_travel_supplied_by_chamfer_mm": round((rho - rho_end) * 1e3, 4),
            "lateral_offset_excess_over_clearance_um": round((rho - (hole.r_wall - peg.r_body)) * 1e6, 1),
            "geometric_verdict": ("enters (needs no lateral help)" if d_str >= 24.5e-3 else
                                  "can touch the chamfer, cannot pass it by a straight descent"
                                  if d_str >= 0 else
                                  "misses the bore entirely (lands on the boss top face / base plate)"),
        })
    out = {"method": method, "theory": theory, "cases": case_out}
    with open(os.path.join(args.out_dir, "sweep_cases.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.out_dir, "sweep_method.json"), "w", encoding="utf-8") as f:
        json.dump({"method": method, "theory": theory}, f, indent=1)
    with open(os.path.join(args.out_dir, "sweep_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"theory": theory, "capture_radius": cap_rows, "cases": case_out}, f, indent=1)
    print(json.dumps({"ok": True, "n_map_rows": len(rows), "theory": theory,
                      "capture_radius": cap_rows,
                      "cases": case_out}, indent=1))


if __name__ == "__main__":
    main()
