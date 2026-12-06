"""T2.1.4 - process-level geometry cross-check (CPU only, pxr + numpy; no Isaac Sim app).

Answers one question with numbers that the sweep results cannot answer by themselves: when the peg
is first found in contact, how far is its axis from the hole axis measured from the two collision
meshes, and what does the simulation say?

For each level it reports
  * bore radius of the frozen hole collision mesh (exact cylinder, per height),
  * the mesh containment limit  x* = min_n (h_hole(n) - h_peg(n)) / (n . e1)  -- the radial offset at
    which the two collision meshes would just touch, from the support functions of the real meshes,
  * the measured first-contact actual offset of the sweep,
  * the effective hole radius  R_eff = peg_r_on_push + x_onset  (should reproduce the mesh radius),
  * the effective peg radius along the push direction  r_eff = R_mesh + penetration - x_onset.

The last two are the interesting ones: they separate a hole-side error from a peg-side error.
"""
import argparse, hashlib, json, os
import numpy as np
from pxr import Usd, UsdGeom


def mesh_pts(usd):
    st = Usd.Stage.Open(usd)
    out = []
    for p in Usd.PrimRange(st.GetPseudoRoot()):
        if p.IsA(UsdGeom.Mesh) and p.GetAttribute("physics:collisionEnabled").Get() is True:
            m = UsdGeom.Mesh(p)
            xf = UsdGeom.Xformable(p)
            R = np.array(xf.GetLocalTransformation()) if xf else np.eye(4)
            raw = np.asarray(m.GetPointsAttr().Get(), float)
            out.append(raw @ R[:3, :3].T + R[:3, 3])
    if not out:
        raise RuntimeError("no enabled collider in " + usd)
    return np.concatenate(out, 0)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def containment_limit(hole_pts, peg_pts, n_dirs=7200):
    """Radial offset x along +e1 at which the two convex cross-sections just touch."""
    th = np.linspace(0.0, 2.0 * np.pi, n_dirs, endpoint=False)
    dirs = np.stack([np.cos(th), np.sin(th)], axis=1)
    H2 = hole_pts[:, :2]
    P2 = peg_pts[:, :2]
    h_hole = (H2 @ dirs.T).max(axis=0)
    h_peg = (P2 @ dirs.T).max(axis=0)
    gap = h_hole - h_peg
    m = dirs[:, 0] > 1e-9
    return float((gap[m] / dirs[m, 0]).min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--curve", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="run1")
    args = ap.parse_args()
    cfg = json.load(open(args.config))

    peg_usd = cfg["peg"]["slider_usd"]
    peg_all = mesh_pts(peg_usd)
    # the peg span inside the bore is s_local in [0, insertion_depth]; the bore mouth is the contact
    sel = peg_all[:, 2] <= (float(cfg["geometry"]["insertion_depth_mm"]) * 1e-3 + 0.2e-3)
    peg_sec = peg_all[sel]
    r_peg_mesh = float(np.linalg.norm(peg_sec[:, :2], axis=1).max())

    curve = json.load(open(args.curve))
    out = {"stage": "T2.1.4", "kind": "process_geometry_check", "tag": args.tag,
           "peg_usd": peg_usd, "peg_usd_sha256": sha_file(peg_usd),
           "peg_mesh_circumradius_mm": r_peg_mesh * 1e3,
           "peg_cross_section_points_in_bore_span": int(len(peg_sec)),
           "note": ("The peg collider is physics:approximation='convexHull'; the hole colliders are "
                    "physics:approximation='sdf' with physxSDFMeshCollision:sdfResolution=8192 and "
                    "sdfMargin=0.0 in all three frozen hole assets."),
           "levels": {}}
    for level in ("tight", "nominal", "loose"):
        lev = cfg["levels"][level]
        hole = mesh_pts(lev["hole_usd"])
        r = np.linalg.norm(hole[:, :2], axis=1)
        inner = r < 6e-3
        xstar = containment_limit(hole[inner], peg_sec)
        info = curve["levels"].get(level, {})
        onset_act = info.get("first_contact_actual_offset_um")
        rec = {"hole_usd": lev["hole_usd"], "hole_usd_sha256": sha_file(lev["hole_usd"]),
               "bore_radius_mesh_mm": float(np.median(r[inner])) * 1e3,
               "bore_radius_spread_um": float(r[inner].max() - r[inner].min()) * 1e6,
               "nominal_clearance_um": lev["clearance_um"],
               "mesh_containment_limit_um": xstar * 1e6,
               "measured_first_contact_actual_um": onset_act,
               "measured_first_contact_labeled_um": info.get("first_contact_target_offset_um")}
        if onset_act is not None:
            # penetration at the first detected hold, from contact_curve.csv
            import csv
            rows = [x for x in csv.DictReader(open(os.path.join(os.path.dirname(args.curve),
                                                                "contact_curve.csv")))
                    if x["level"] == level and x["detected"] == "True"]
            first = min(rows, key=lambda x: float(x["target_offset_um"]))
            pen_um = -float(first["event_separation_mm_min"]) * 1e3
            rec["first_contact_penetration_um"] = pen_um
            r_peg_um = r_peg_mesh * 1e6
            bore_um = float(np.median(r[inner])) * 1e6
            rec["effective_hole_radius_um"] = r_peg_um + onset_act
            rec["hole_radius_error_um"] = rec["effective_hole_radius_um"] - bore_um
            rec["effective_peg_radius_on_push_um"] = bore_um + pen_um - onset_act
            rec["residual_vs_mesh_containment_um"] = onset_act - xstar * 1e6
        out["levels"][level] = rec
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                          for kk, vv in v.items() if kk.endswith(("_um", "_mm", "_um"))}
                      for k, v in out["levels"].items()}, indent=1))


if __name__ == "__main__":
    main()
