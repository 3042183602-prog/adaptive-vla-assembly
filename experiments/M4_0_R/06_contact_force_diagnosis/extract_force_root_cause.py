#!/usr/bin/env python3
"""M4.0-R G7: root-cause extraction for the 109.7867 N A3 peak."""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/srv/drone/Desktop/零次方/adaptive_vla_assembly")
P = ROOT / "results/M4_0/trackA/a3_baseline/L020_S2/a3_L020_S2_ep001.json"
OUT = ROOT / "results/M4_0_R/06_contact_force_diagnosis/force_root_cause.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
d = json.load(open(P)); rows = d["rows"]
first = next(r for r in rows if r["contact_force_n"] > 0.2)
peak = max(rows, key=lambda r: r["contact_force_n"])
k0, k1 = first["k"], peak["k"]
cmd_ax = sum(rows[k]["ema_action"][2] * 0.02 * 1000.0 for k in range(k0, k1 + 1))
act_ax = (rows[k1]["tip_pos"][2] - rows[k0]["tip_pos"][2]) * 1000.0
prev = rows[k1 - 1]
tip_delta = (np.asarray(peak["tip_pos"]) - np.asarray(prev["tip_pos"])) * 1000.0
joint_delta = np.asarray(peak["proprio"][:7]) - np.asarray(prev["proprio"][:7])
n_contact = sum(1 for r in rows if r["contact_force_n"] > 0.2)
res = {
 "source_episode": str(P),
 "episode_summary": d["summary"],
 "first_contact": {k: first[k] for k in (
     "k", "depth_mm", "lateral_mm", "tilt_deg", "contact_force_n", "contact_force",
     "contact_force_axial_n", "contact_force_radial_n", "reward")},
 "peak": {k: peak[k] for k in (
     "k", "depth_mm", "lateral_mm", "tilt_deg", "contact_force_n", "contact_force",
     "contact_force_axial_n", "contact_force_radial_n", "reward", "raw_action",
     "ema_action", "final_action", "tip_pos", "fixed_pos", "hole_axis", "tip_axis")},
 "n_contact_steps": n_contact,
 "post_contact_motion": {
     "commanded_axial_mm": round(cmd_ax, 3),
     "actual_fingertip_axial_mm": round(act_ax, 3),
     "blocked_or_unrealised_request_mm": round(cmd_ax - act_ax, 3)},
 "peak_step_motion": {
     "fingertip_delta_mm": tip_delta.tolist(),
     "joint_delta_rad": joint_delta.tolist(),
     "joint_delta_norm_rad": float(np.linalg.norm(joint_delta)),
     "joint_vel_rad_s": peak["proprio"][7:14]},
 "diagnosis": {
     "initial_penetration": "NO: first step force 0, peg starts ~44 mm above the mouth (fingertip frame), lateral ~14 mm",
     "gravity_or_grasp_settling": "NOT the cause: held asset disable_gravity=True and force is 0 until step 10",
     "geometry": ("first contact at k=10 is a +z normal force 22.67 N with the fingertip 18.15 mm off-axis; "
                  "the bore radius is 4.5 mm, so this is the top face, not the bore. At k=59 lateral is "
                  "45.26 mm, still outside the 20 mm half-width block, and the wrench is 105.51 N radial. "
                  "The A3 asset is L020_S2: 24 um collision clearance, no 1 mm chamfer, while the visual mesh "
                  "still shows 507 um; this is the asset/contact geometry failure."),
     "control": ("z action stays about -1 (20 mm/step target). From first contact to peak the controller "
                 "requested 993.6 mm of axial motion; the fingertip actually moved 17.36 mm. The force is "
                 "the Cartesian impedance pressing a rigid peg into the fixed asset/table while the target "
                 "keeps demanding motion, not a unit/scale bug."),
     "force_sensor": ("force_matrix_w is a world-frame N wrench filtered to the hole prim; it is not "
                      "double-counted and does not include gravity. The vector rotates from +z at first "
                      "contact to mostly +y at peak, consistent with top-face then edge contact."),
     "max_penetration": ("BLOCKED for exact material penetration: A3 rows do not record held_pos or contact "
                         "points. The measurable bound is 17.36 mm of actual fingertip axial travel after first "
                         "contact, all at 18-45 mm lateral offset; it is NOT bore penetration."),
     "not_deleted": True},
 "minimal_reproduction": ("run run_closed_loop.py --env-ids L020_S2 --episodes 2 --seed 20270601 with "
                          "held_pos and contact_pos_w logged; the 109.79 N episode is episode 1 (seed 20270602).")}
OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps({k: res[k] for k in ("first_contact", "peak", "post_contact_motion",
                                     "peak_step_motion", "diagnosis")}, indent=1))
