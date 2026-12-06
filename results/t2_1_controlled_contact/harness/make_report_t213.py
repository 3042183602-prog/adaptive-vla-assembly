"""Generate the final T2.1.3 report from the aggregated JSON."""
import json, os
ROOT = "results/t2_1_controlled_contact"
LEVELS = ["tight", "nominal", "loose"]
OFFS = [0, 40, 80, 160]
g = {l: json.load(open(os.path.join(ROOT, "zero_offset_gate.json"))) for l in []}
gates = {l: json.load(open(os.path.join(ROOT, "zero_offset_gate_%s.json" % l))) for l in LEVELS}
m12 = json.load(open(os.path.join(ROOT, "contact_matrix_12.json")))
m36 = json.load(open(os.path.join(ROOT, "contact_matrix_36.json")))
geo = json.load(open(os.path.join(ROOT, "geometry_alignment.json")))
cls = json.load(open(os.path.join(ROOT, "contact_classification.json")))
fr = json.load(open(os.path.join(ROOT, "force_decomposition.json")))
frozen = json.load(open(os.path.join(ROOT, "frozen_sdf_diagnostic_tight.json")))
runs36 = m36["runs"]
runs_match = sum(1 for r in runs36 if r["expected_contact_geometric"] == r["observed_contact"])
cells_match = m36["expected_pattern_cells_matching"]
events = cls["overall"]["n_events"]

def table(summary, runs_label):
    lines = ["| level | offset um | n | expected geometric contact | observed contact rate | max force N (per run) | events | wall/bottom/edge | strength |",
             "|---|---:|---:|---|---:|---|---:|---|---|"]
    for l in LEVELS:
        for o in OFFS:
            s = summary[l][str(o)]
            fs = ", ".join("%.6g" % x for x in s["max_force_n"])
            lines.append("| %s | %d | %d | %s | %.2f | %s | %d | %d/%d/%d | %s |" % (
                l, o, s["n"], str(s["expected_contact_geometric"]),
                s["observed_contact_rate_1e_6_n"], fs, s["n_events"],
                s["class_counts"]["wall"], s["class_counts"]["bottom"], s["class_counts"]["edge"],
                ", ".join("%s=%d" % (k, v) for k, v in s["strength_counts"].items())))
    return "\n".join(lines)

gate_table = ["| level | gate | max force N | max radial um | max tilt deg | bottom gap mm | wall overlap mm |",
              "|---|---:|---:|---:|---:|---:|---:|"]
for l in LEVELS:
    s = gates[l]["summary"]; gg = gates[l]["geometry"]
    gate_table.append("| %s | %s | %.9g | %.9g | %.9g | %.6f | %.6f |" % (
        l, gates[l]["gate"], s["max_force_n"], s["max_radial_offset_um"],
        s["max_peg_tilt_deg"], gg["measured_bottom_gap_m"] * 1000,
        gg["measured_wall_overlap_m"] * 1000))
gate_table = "\n".join(gate_table)

report = """# T2.1.3 - Controlled wall-contact experiment

## Executive summary

The controlled matrix was completed: 3 clearance levels x 4 radial offsets (0, 40, 80, 160 um) x 3 seeds = 36 runs, after a zero-offset gate at every level. The gate passes for tight, nominal and loose: zero contact force, zero radial error, zero tilt, no bore-bottom contact, and a measured 14.00 mm axial gap to the through-bore bottom. Every run used the same hole pose and the same 14 mm insertion depth; only the radial offset was varied. No arm IK and no policy action were used.

The key diagnostic is the peg collision. In the live Isaac Sim stage the stock Factory peg is cooked as PhysX SDF resolution 256 with SDF margin 0.01; the frozen hole is correctly at SDF resolution 8192 / margin 0.0. A 256-voxel SDF over the 50 mm peg has roughly 0.2 mm voxels and cannot represent a 20-57 um clearance. The stock-peg zero-offset tight diagnostic reports 13.98 N and a 78.6 um post-step radial offset even though the peg was placed geometrically on the hole axis. The experimental fix is a derived convex-hull copy of the stock peg mesh: the peg is a convex chamfered cylinder, so its convex hull is the authored outer surface. The frozen hole files and the original factory peg USD are byte-unchanged.

## Fixture, geometry and gate

- Shared world hole pose: position %s, quaternion xyzw %s.
- Hole axis a_h is vertical; the radial direction is world +X.
- Bore bottom plane at s = -3.000 mm; bore top plane at s = +25.000 mm; through bore length 28.000 mm.
- Peg tip fixed at s = +11.000 mm: insertion depth 14.000 mm, bottom gap 14.000 mm, wall overlap 14.000 mm.
- Hole pose is pinned before every physics step; the peg is placed deterministically at the same axial depth and orientation.
- Gate criteria: radial error below 2 um, no peg tilt, no bottom contact, no meaningful wall contact, force below a stated noise threshold, at least 10 steps.

%s

The gate noise threshold is 1e-6 N; the baseline non-contact force was exactly 0.0 N at every level. The stock-peg diagnostic at the same 14 mm depth is retained in frozen_sdf_diagnostic_tight.json; it fails at 13.98 N / 78.6 um and documents the peg-SDF diagnosis.

## Matrix results

Round 1 is the 12-run seed-1101 subset in contact_matrix_12.json. The gate passed, so the matrix was extended to 36 runs (seeds 1101, 1102, 1103) in contact_matrix_36.json. The tables below show all 36 runs; the 12-run table is the same seed-1101 rows.

""" % (str([round(x, 9) for x in geo["shared_world_pose"]["pos_w"]]),
       str([round(x, 9) for x in geo["shared_world_pose"]["quat_xyzw"]]),
       gate_table) + table(m36["summary"], "36") + """

The expected geometry-only rule is contact if and only if the requested radial offset exceeds the nominal clearance. It matches %d of 12 level/offset cells and %d of 36 runs. The only failing cell is loose at 160 um: the geometric interference is only 160 - 150 = 10 um and PhysX produces no contact force at that separation. Tight 40 and 80 and nominal 80 are real but marginal contacts (7.8e-5, 6.7e-4 and 4.0e-6 N respectively); they are above the 1e-6 N noise threshold but far below the strong 160 um contacts (12.8 N tight, 7.3 N nominal). No threshold was changed to make the pattern match.

## Contact classification

The 780 recorded contact events are classified from the PhysX contact normal using theta = acos(abs(dot(n, a_h))), with bottom at theta <= 15 degrees, edge between 15 and 75 degrees, and wall at theta >= 75 degrees. The observed normals are 89.92 to 89.94 degrees from the hole axis, so all 780 events are wall by the normal rule; there are zero bottom and zero edge normal classes. Every event's point, normal, force, separation, timestep and peg-hole relative pose is retained in contact_events.jsonl; contact_classification.json contains the per-cell counts and sample raw normals.

All 780 contact points lie on the bore top plane (world z = 0.10485087 m, point_top_gap = 0). None is at the bottom exit and none is in the interior wall. The normal-based wall class is therefore a direction classification, not proof of deep-wall engagement: the physical location is the top rim/mouth. This is an important limitation of the dynamic-peg setup. The peg is pushed inward during each physics step (for example, requested 80 um becomes a 59.9 um post-step offset at nominal 80), so each step records a mouth/rim contact before the next exact re-placement. A fixed-pose peg would require either a kinematic peg, which this articulation rejects, or suppressing contact generation between two fixed bodies, which removes the contact signal. The matrix is reported as a controlled pre-step-offset mouth-contact experiment, not as a sustained deep-wall press.

## Force decomposition

The axial component of each element force is near zero and the radial component dominates. The maximum element axial force is 0.0112 N, the maximum element radial force is 10.45 N, and the mean element axial fraction is 0.00118 (0.12 percent). The net peg-hole force vector is also radial: its maximum axial component is 0.0031 N against a 12.78 N net radial maximum. No bore-bottom axial force appears in any run. Full per-run and per-cell decompositions are in force_decomposition.json.

## What is proved and what is not

Proved:
- Clean zero-offset gate for all three frozen hole levels with the corrected peg collision.
- A real 14 mm axial gap to the through-bore bottom, with no bottom contact in any run.
- A complete 36-run matrix with identical hole pose and insertion depth and only radial offset varied.
- Contact classification from raw PhysX points and normals, not inferred from total force.

Not proved:
- Sustained deep interior-wall engagement at the requested offset; the dynamic peg relieves the offset during the step and contacts the top rim.
- Contact at loose 160 um; the 10 um interference is below this PhysX contact resolution.
- That the old failed matrix was caused by bore-bottom contact. The present live-stage evidence shows the dominant old failure mode is the stock peg SDF at 256 / 0.01, not axial bottom contact.

## Reproduction and constraints

- GPU 0 only, one Isaac Sim process at a time.
- Frozen hole assets byte-unchanged: tight %s, nominal %s, loose %s.
- Original factory peg byte-unchanged: %s.
- The old result directory results/t2_1_overnight is preserved unchanged.
- No training, no A/B/C pilot, no 540-episode collection, no push.

## Artifacts

geometry_alignment.json, zero_offset_gate.json, contact_matrix_12.json, contact_matrix_12.csv, contact_matrix_36.json, contact_matrix_36.csv, contact_events.jsonl, contact_classification.json, force_decomposition.json, T2.1.3_CONTROLLED_CONTACT_REPORT.md, SHA256SUMS.txt. The raw per-level matrix, events, gate and frozen diagnostic files are retained alongside them.
""" % (cells_match, runs_match,
       geo["frozen_assets_unchanged"]["tight_sha256"],
       geo["frozen_assets_unchanged"]["nominal_sha256"],
       geo["frozen_assets_unchanged"]["loose_sha256"],
       geo["frozen_assets_unchanged"]["stock_peg_sha256"])
open(os.path.join(ROOT, "T2.1.3_CONTROLLED_CONTACT_REPORT.md"), "w").write(report)
print("wrote report", len(report))
