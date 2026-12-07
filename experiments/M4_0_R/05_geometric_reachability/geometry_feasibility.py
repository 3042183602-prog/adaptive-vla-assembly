#!/usr/bin/env python3
"""M4.0-R G5: geometric feasibility table for the measured assets.
Uses collision-geometry clearances from the M3.13 USD audit and registry; no visual mesh.
"""
import json
import math
from pathlib import Path

OUT = Path("/srv/drone/Desktop/零次方/adaptive_vla_assembly/results/M4_0_R/05_geometric_reachability")
OUT.mkdir(parents=True, exist_ok=True)
theta_deg = 2.026
theta = math.radians(theta_deg)
rows = [
    {"asset": "ORIGINAL_FACTORY", "clearance_um": 507.0, "chamfer_um": 1000.0,
     "topology": "blind", "source": "M3.13 geometry audit"},
    {"asset": "L020_S0", "clearance_um": 20.0, "chamfer_um": 0.0,
     "topology": "through", "source": "registry"},
    {"asset": "L040_S0", "clearance_um": 44.0, "chamfer_um": 13.2,
     "topology": "through", "source": "registry"},
    {"asset": "L070_S0", "clearance_um": 78.0, "chamfer_um": 20.0,
     "topology": "through", "source": "registry"},
    {"asset": "L130_S0", "clearance_um": 132.0, "chamfer_um": 0.0,
     "topology": "through", "source": "registry"},
    {"asset": "L260_S0", "clearance_um": 266.0, "chamfer_um": 20.0,
     "topology": "through", "source": "registry"},
    {"asset": "L700_S0", "clearance_um": 700.0, "chamfer_um": 0.0,
     "topology": "through", "source": "registry"},
    {"asset": "FROZEN_NOMINAL", "clearance_um": 57.0, "chamfer_um": 0.0,
     "topology": "through", "source": "M3.13 geometry audit (8.1 mm cfg)"},
]
for r in rows:
    c = r["clearance_um"] / 1000.0  # mm
    r["constant_tilt_contact_depth_mm"] = round(c / math.tan(theta), 3)
    r["max_tilt_for_25mm_deg"] = round(math.degrees(math.atan(c / 25.0)), 4)
    r["max_tilt_for_10mm_deg"] = round(math.degrees(math.atan(c / 10.0)), 4)
    r["max_tilt_for_1mm_deg"] = round(math.degrees(math.atan(c / 1.0)), 4)
    r["required_mouth_radial_um_for_25mm"] = round(25000.0 * math.tan(theta), 1)
    r["with_1mm_chamfer_contact_depth_mm"] = round(1.0 + c / math.tan(theta), 3)
result = {"theta_deg": theta_deg, "rows": rows,
          "note": ("constant-tilt rigid-cylinder bound. It is NOT a hard success criterion: the "
                   "historical PPO reaches 24.9 mm with 1.6-2.1 deg measured peg tilt because the "
                   "1 mm chamfer, contact compliance and the blind bottom let it wedge/straighten. "
                   "The bound only shows why a 2 deg residual tilt cannot be a free insertion.")}
(OUT / "geometry_feasibility.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
print(json.dumps(result, indent=1))
