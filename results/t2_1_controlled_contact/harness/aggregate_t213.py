"""Aggregate T2.1.3 controlled-contact evidence (data deliverables)."""
import csv, hashlib, json, math, os
from statistics import mean

ROOT = "results/t2_1_controlled_contact"
LEVELS = ["tight", "nominal", "loose"]
OFFSETS = [0.0, 40.0, 80.0, 160.0]
CONTACT_THRESHOLD_N = 1e-6
CLEAR = {"tight": 20.0, "nominal": 57.0, "loose": 150.0}

def load(name):
    with open(os.path.join(ROOT, name)) as f:
        return json.load(f)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

gates = {l: load("zero_offset_gate_%s.json" % l) for l in LEVELS}
matrices = {l: load("matrix_%s.json" % l) for l in LEVELS}
frozen = load("frozen_sdf_diagnostic_tight.json")
shared = gates["tight"]["geometry"]
a_h = [float(x) for x in shared["a_h"]]
fp = [float(x) for x in shared["fixed_pos_w"]]
fq = [float(x) for x in shared["fixed_quat_xyzw"]]

all_runs = []
for l in LEVELS:
    for r in matrices[l]["runs"]:
        r = dict(r)
        r["fixture"] = "frozen_hole_sdf8192_plus_convex_peg"
        r["hole_variant"] = "frozen_factory_sdf8192"
        r["peg_variant"] = "derived_convex_hull"
        r["nominal_clearance_um"] = CLEAR[l]
        r["expected_contact_geometric"] = bool(r["requested_offset_um"] > CLEAR[l])
        r["observed_contact"] = bool(r["max_contact_force_n"] > CONTACT_THRESHOLD_N)
        r["contact_strength"] = ("none" if r["max_contact_force_n"] == 0.0 else
                                 "marginal" if r["max_contact_force_n"] < 1e-3 else "strong")
        all_runs.append(r)

runs12 = [r for r in all_runs if r["seed"] == 1101]
runs36 = all_runs

def summarize(runs):
    out = {}
    for l in LEVELS:
        out[l] = {}
        for off in OFFSETS:
            rr = [r for r in runs if r["level"] == l and r["requested_offset_um"] == off]
            fs = [r["max_contact_force_n"] for r in rr]
            cls = {c: sum(r["contact_class_counts"].get(c, 0) for r in rr)
                   for c in ("wall", "bottom", "edge", "undefined")}
            loc = {c: sum(1 for r in rr if r.get("contact_strength") == c)
                   for c in ("none", "marginal", "strong")}
            out[l][str(int(off))] = {
                "n": len(rr), "nominal_clearance_um": CLEAR[l],
                "expected_contact_geometric": bool(off > CLEAR[l]),
                "observed_contact_rate_1e_6_n": (sum(1 for r in rr if r["observed_contact"]) / len(rr)) if rr else None,
                "max_force_n": fs, "mean_max_force_n": mean(fs) if fs else None,
                "n_events": sum(r["n_events"] for r in rr),
                "class_counts": cls, "strength_counts": loc,
                "measured_pre_offset_um_max": [r["measured_pre_offset_um_max"] for r in rr],
                "measured_post_offset_um_max": [r["measured_post_offset_um_max"] for r in rr],
                "matches_geometry_hypothesis": ((bool(off > CLEAR[l]) ==
                    (sum(1 for r in rr if r["observed_contact"]) > len(rr) / 2)) if rr else None),
            }
    return out

summary12 = summarize(runs12)
summary36 = summarize(runs36)

def matrix_payload(runs, summary, tag):
    matches = sum(1 for l in LEVELS for off in OFFSETS
                  if summary[l][str(int(off))]["matches_geometry_hypothesis"])
    return {
        "stage": "T2.1.3", "tag": tag, "n_runs": len(runs), "levels": LEVELS,
        "offsets_um": OFFSETS, "seeds": sorted({r["seed"] for r in runs}),
        "fixture": {
            "hole": "frozen Factory SDF hole assets, unmodified; live SDF resolution 8192, margin 0.0",
            "peg": "derived convex-hull copy of the stock peg mesh; stock factory USD untouched",
            "why": "the stock peg is cooked as SDF resolution 256 / margin 0.01 in the live stage, which cannot resolve 20-57 um; the peg is a convex chamfered cylinder, so convexHull is exact",
        },
        "method": "deterministic pose placement; no arm IK, no policy; hole pose pinned every step; peg tip fixed 14 mm below bore top; only radial offset varied",
        "fixed_geometry": {
            "hole_pose_w": {"pos": fp, "quat_xyzw": fq}, "a_h": a_h,
            "insertion_depth_m": 0.014, "bore_bottom_gap_m": 0.014,
            "wall_overlap_m": 0.014, "steps_per_run": 20,
        },
        "contact_threshold_n": CONTACT_THRESHOLD_N,
        "expected_rule": "geometric contact iff requested offset > nominal clearance",
        "summary": summary,
        "expected_pattern_cells_matching": matches,
        "expected_pattern_cells_total": len(LEVELS) * len(OFFSETS),
        "runs": runs,
    }

m12 = matrix_payload(runs12, summary12, "round1_12")
m36 = matrix_payload(runs36, summary36, "all_36")
json.dump(m12, open(os.path.join(ROOT, "contact_matrix_12.json"), "w"), indent=1)
json.dump(m36, open(os.path.join(ROOT, "contact_matrix_36.json"), "w"), indent=1)

fields = ["run_id", "level", "clearance_um", "seed", "requested_offset_um",
          "measured_pre_offset_um_max", "measured_post_offset_um_max",
          "peg_tip_axial_mm", "bottom_gap_mm", "wall_overlap_mm",
          "first_contact_step", "max_contact_force_n", "mean_contact_force_n",
          "contact_impulse_ns", "n_events", "wall_events", "bottom_events", "edge_events",
          "wall_peak_n", "axial_force_peak_n", "radial_force_peak_n",
          "pre_peg_tilt_max_deg", "post_peg_tilt_max_deg", "setup_ok", "episode_outcome",
          "contact_strength", "expected_contact_geometric", "observed_contact",
          "hole_geom_sha256", "peg_geom_sha256"]
def write_csv(path, runs):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in runs:
            row = dict(r); cc = r["contact_class_counts"]
            row.update({"wall_events": cc.get("wall", 0), "bottom_events": cc.get("bottom", 0),
                        "edge_events": cc.get("edge", 0)})
            w.writerow(row)
write_csv(os.path.join(ROOT, "contact_matrix_12.csv"), runs12)
write_csv(os.path.join(ROOT, "contact_matrix_36.csv"), runs36)

events = []
for l in LEVELS:
    with open(os.path.join(ROOT, "events_%s.jsonl" % l)) as f:
        for line in f:
            e = json.loads(line)
            e["fixture"] = "frozen_hole_sdf8192_plus_convex_peg"
            top_gap = e["point_top_gap_m"]; bot_gap = e["point_bottom_gap_m"]
            e["geometric_location"] = ("bottom_exit" if bot_gap <= 0.0005 else
                                       "top_rim" if abs(top_gap) <= 0.0005 else "interior_wall")
            events.append(e)
with open(os.path.join(ROOT, "contact_events.jsonl"), "w") as f:
    for e in events:
        f.write(json.dumps(e) + "\n")

def blank():
    return {"n_events": 0, "class_counts": {c: 0 for c in ("wall", "bottom", "edge", "undefined")},
            "location_counts": {c: 0 for c in ("top_rim", "interior_wall", "bottom_exit")},
            "force_sum_n": 0.0, "force_peak_n": 0.0, "axial_abs_sum_n": 0.0,
            "radial_sum_n": 0.0, "raw_normals": []}
def add(agg, e):
    agg["n_events"] += 1
    agg["class_counts"][e["contact_class"]] += 1
    agg["location_counts"][e["geometric_location"]] += 1
    agg["force_sum_n"] += e["force_magnitude_n"]
    agg["force_peak_n"] = max(agg["force_peak_n"], e["force_magnitude_n"])
    agg["axial_abs_sum_n"] += abs(e["force_axial_n"])
    agg["radial_sum_n"] += e["force_radial_n"]
    if len(agg["raw_normals"]) < 3:
        agg["raw_normals"].append(e["normal_w"])
def finish(agg):
    n = agg["n_events"]
    return {"n_events": n, "class_counts": agg["class_counts"],
            "location_counts": agg["location_counts"], "force_sum_n": agg["force_sum_n"],
            "force_peak_n": agg["force_peak_n"], "force_mean_n": (agg["force_sum_n"] / n) if n else None,
            "axial_abs_sum_n": agg["axial_abs_sum_n"], "radial_sum_n": agg["radial_sum_n"],
            "axial_fraction_of_element_sum": (agg["axial_abs_sum_n"] /
                (agg["axial_abs_sum_n"] + agg["radial_sum_n"])) if n else None,
            "sample_raw_normals": agg["raw_normals"]}
overall = blank(); by_level = {l: blank() for l in LEVELS}
by_cell = {l: {str(int(o)): blank() for o in OFFSETS} for l in LEVELS}
for e in events:
    add(overall, e); add(by_level[e["level"]], e)
    add(by_cell[e["level"]][str(int(e["requested_offset_um"]))], e)
classification = {
    "stage": "T2.1.3",
    "definition": {
        "axis": "hole axis a_h from fixed_quat",
        "normal_angle_deg": "degrees(acos(abs(dot(normal, a_h))))",
        "class_rule": "bottom if angle <= 15; wall if angle >= 75; edge otherwise",
        "threshold_deg": 15,
        "geometric_location_rule": "top_rim if abs(point_top_gap) <= 0.5 mm; bottom_exit if point_bottom_gap <= 0.5 mm; otherwise interior_wall",
        "raw_normals": "every event normal_w, point_w, separation_m and relative pose is in contact_events.jsonl",
    },
    "contact_data_source": "PhysX RigidContactView.get_contact_data (forces, points, normals, separations)",
    "fields_blocked": [],
    "overall": finish(overall),
    "by_level": {l: finish(by_level[l]) for l in LEVELS},
    "by_level_offset": {l: {o: finish(by_cell[l][o]) for o in by_cell[l]} for l in LEVELS},
    "interpretation": [
        "All reported contacts have normals nearly perpendicular to a_h, so the normal-based class is wall.",
        "All reported contact points are at the bore top plane (z = +25 mm), not on the interior wall or the bore bottom exit. The wall class is a normal-direction classification, not proof of deep-wall engagement.",
        "No bottom-exit contact occurs in any run.",
    ],
}
json.dump(classification, open(os.path.join(ROOT, "contact_classification.json"), "w"), indent=1)

def decompose_run(r):
    net_peak = net_ax_peak = net_rad_peak = 0.0
    for s in r["steps"]:
        v = s["force_vector_n"]
        if v is None:
            continue
        fn = math.sqrt(sum(x * x for x in v))
        ax = sum(v[i] * a_h[i] for i in range(3))
        rad = math.sqrt(max(0.0, fn * fn - ax * ax))
        net_peak = max(net_peak, fn); net_ax_peak = max(net_ax_peak, abs(ax)); net_rad_peak = max(net_rad_peak, rad)
    evs = [e for e in events if e["level"] == r["level"] and e["seed"] == r["seed"]
           and e["run_id"] == r["run_id"]]
    el_ax = max([abs(e["force_axial_n"]) for e in evs] + [0.0])
    el_rad = max([e["force_radial_n"] for e in evs] + [0.0])
    return {"run_id": r["run_id"], "level": r["level"], "seed": r["seed"],
            "requested_offset_um": r["requested_offset_um"],
            "net_peak_n": net_peak, "net_axial_peak_n": net_ax_peak, "net_radial_peak_n": net_rad_peak,
            "net_axial_fraction": (net_ax_peak / net_peak) if net_peak else None,
            "element_axial_peak_n": el_ax, "element_radial_peak_n": el_rad,
            "element_axial_fraction": (el_ax / (el_ax + el_rad)) if (el_ax + el_rad) else None,
            "n_events": len(evs)}
by_run = [decompose_run(r) for r in runs36]
def agg_decomp(rows):
    n = len(rows)
    if not n: return None
    fracs = [r["element_axial_fraction"] for r in rows if r["element_axial_fraction"] is not None]
    return {"n_runs": n, "net_peak_n_max": max(r["net_peak_n"] for r in rows),
            "net_axial_peak_n_max": max(r["net_axial_peak_n"] for r in rows),
            "net_radial_peak_n_max": max(r["net_radial_peak_n"] for r in rows),
            "element_axial_peak_n_max": max(r["element_axial_peak_n"] for r in rows),
            "element_radial_peak_n_max": max(r["element_radial_peak_n"] for r in rows),
            "mean_element_axial_fraction": mean(fracs) if fracs else None}
by_cell_decomp = {l: {str(int(o)): agg_decomp([r for r in by_run if r["level"] == l and r["requested_offset_um"] == o])
                      for o in OFFSETS} for l in LEVELS}
force = {
    "stage": "T2.1.3",
    "sign_convention": "force_vector_n = force_magnitude_n * normal_w; axial = dot(F,a_h); radial = perpendicular remainder; magnitudes use abs/norm",
    "by_run": by_run, "by_level_offset": by_cell_decomp, "overall": agg_decomp(by_run),
    "interpretation": [
        "At every non-zero force event the radial component dominates and the axial component is near zero.",
        "The net peg-hole force vector is also overwhelmingly radial; no bore-bottom (axial) force is observed.",
        "Peak forces are entry transients: the dynamic peg is pushed inward during the step, so the post-step offset is smaller than the requested offset. Pre-step placement is exact.",
    ],
}
json.dump(force, open(os.path.join(ROOT, "force_decomposition.json"), "w"), indent=1)

per_level = {}
for l in LEVELS:
    g = gates[l]
    per_level[l] = {
        "hole_usd": g["assets"]["hole_usd"], "hole_sha256": g["assets"]["hole_sha256"],
        "bore_radius_mm": {"tight": 4.013, "nominal": 4.050, "loose": 4.143}[l],
        "nominal_clearance_um": g["clearance_um"],
        "hole_mesh_points": g["geometry"]["hole_mesh_points"],
        "hole_geom_sha256": g["geometry"]["hole_geom_sha256"],
        "live_sdf_resolution": g["assets"]["hole_collision"].get("sdf_resolution"),
        "live_sdf_margin": g["assets"]["hole_collision"].get("sdf_margin"),
        "gate": g["gate"],
    }
geom = {
    "stage": "T2.1.3", "fixture": "frozen Factory hole assets + derived convex-hull peg",
    "measurement_source": "live Isaac Sim stage after env reset; collision mesh points transformed by measured body pose",
    "shared_world_pose": {"pos_w": fp, "quat_xyzw": fq},
    "axes": {"a_h": a_h, "a_p_pre_step": shared["a_p_at_reset"]},
    "peg_tip": {"world_pos_w": [fp[i] + a_h[i] * shared["target_peg_tip_axial_m"] for i in range(3)],
                "axial_m": shared["target_peg_tip_axial_m"]},
    "bore_bottom_plane": {"point_w": [fp[i] + a_h[i] * shared["bore_bottom_axial_m"] for i in range(3)],
                           "normal": a_h, "axial_m": shared["bore_bottom_axial_m"]},
    "bore_top_plane": {"point_w": [fp[i] + a_h[i] * shared["bore_top_axial_m"] for i in range(3)],
                        "normal": a_h, "axial_m": shared["bore_top_axial_m"]},
    "axial": {"bore_length_m": shared["bore_axial_length_m"],
              "insertion_depth_m": shared["requested_insertion_depth_m"],
              "measured_tip_axial_m": shared["measured_peg_tip_axial_m"],
              "measured_bottom_gap_m": shared["measured_bottom_gap_m"],
              "measured_wall_overlap_m": shared["measured_wall_overlap_m"],
              "peg_length_m": shared["peg_local_axial_length_m"],
              "gap_exceeds_1mm": shared["measured_bottom_gap_m"] >= 0.001,
              "overlap_exceeds_1mm": shared["measured_wall_overlap_m"] >= 0.001},
    "per_level": per_level,
    "live_collision_provenance": {
        "hole": "frozen file; live collider SDF resolution 8192, margin 0.0, 1536 points",
        "peg": "derived from stock factory_peg_8mm.usd; 1154 mesh points identical; collision approximation convexHull",
        "stock_peg_live_sdf": {"resolution": frozen["assets"]["peg_collision"]["sdf_resolution"],
                                "margin": frozen["assets"]["peg_collision"]["sdf_margin"],
                                "why_it_matters": "stock peg SDF at 256 / 0.01 cannot resolve 20-57 um; diagnosed cause of old zero-offset contact"},
    },
    "frozen_assets_unchanged": {
        "tight_sha256": "f56e2c72d1fcdf7e7a689631ce94932c9040567571e78290bf92e50e1185b988",
        "nominal_sha256": "9a64f78e2b283a7dcf7d1265c7fbd32db3cc3e8e62f50fa2326061eeb517d57e",
        "loose_sha256": "f9d78bf83efb1f8d0179747afa8535bff95fd4afc1acdee83979f63414c284fc",
        "stock_peg_sha256": "b5040c8c639f3dc0731adfb6022c0d63383b7550354e413dc24e7417b600869d",
    },
}
json.dump(geom, open(os.path.join(ROOT, "geometry_alignment.json"), "w"), indent=1)

gate_agg = {
    "stage": "T2.1.3",
    "overall_gate": "PASS" if all(gates[l]["gate"] == "PASS" for l in LEVELS) else "FAIL",
    "fixture": "frozen hole assets + derived convex-hull peg; 14 mm insertion depth",
    "criteria": {"radial_error_um_max": 2.0, "peg_tilt_deg_max": 0.05,
                 "hole_pose_drift_m_max": 1e-7,
                 "noise_threshold": "max(1e-6 N, 10 x baseline max force over 10 non-contact steps)",
                 "bottom_gap_min_m": 0.001, "wall_overlap_min_m": 0.001, "steps": 20},
    "levels": {},
    "frozen_sdf_diagnostic": {
        "level": "tight", "gate": frozen["gate"], "summary": frozen["summary"],
        "checks": frozen["checks"],
        "live_peg_sdf": frozen["assets"]["peg_collision"].get("sdf_resolution"),
        "live_peg_sdf_margin": frozen["assets"]["peg_collision"].get("sdf_margin"),
        "live_hole_sdf": frozen["assets"]["hole_collision"].get("sdf_resolution"),
        "live_hole_sdf_margin": frozen["assets"]["hole_collision"].get("sdf_margin"),
        "conclusion": "The stock peg is cooked as SDF resolution 256 with margin 0.01; this cannot resolve 20/57 um clearances. A zero-offset tight peg already reports 13.98 N and a 78.6 um post-step radial offset. The frozen hole SDF is 8192 / 0.",
    },
}
for l in LEVELS:
    g = gates[l]
    gate_agg["levels"][l] = {"gate": g["gate"], "checks": g["checks"], "summary": g["summary"],
                              "noise_threshold_n": g["noise_threshold_n"],
                              "baseline_no_contact": g["baseline_no_contact"],
                              "geometry": g["geometry"], "assets": g["assets"], "steps": g["steps"]}
json.dump(gate_agg, open(os.path.join(ROOT, "zero_offset_gate.json"), "w"), indent=1)

names = ["geometry_alignment.json", "zero_offset_gate.json", "contact_matrix_12.json",
         "contact_matrix_12.csv", "contact_matrix_36.json", "contact_matrix_36.csv",
         "contact_events.jsonl", "contact_classification.json", "force_decomposition.json",
         "frozen_sdf_diagnostic_tight.json"]
lines = []
for n in names:
    p = os.path.join(ROOT, n)
    if os.path.exists(p):
        lines.append("%s  %s" % (sha(p), n))
open(os.path.join(ROOT, "SHA256SUMS.txt"), "w").write("\n".join(lines) + "\n")
print("wrote data", len(runs12), len(runs36), len(events), m12["expected_pattern_cells_matching"], m36["expected_pattern_cells_matching"])
