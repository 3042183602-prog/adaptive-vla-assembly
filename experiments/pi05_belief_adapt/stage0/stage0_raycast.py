"""Direct question: is the bore OPEN in the physics scene, or was it filled by the cooker?

Casts rays straight down through the bore axis of a candidate asset and reports the first hit
distance.  A ray that travels past the whole block means the bore is open; a hit at the top face
means the cooked collider has no bore.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DESIGN = json.load(open(os.path.join(HERE, "stage0_design.json"), encoding="utf-8"))
REG = json.load(open(os.path.join(DESIGN["server"]["results_dir"], "registry", "environments.json"),
                    encoding="utf-8"))
BY_ID = {r["env_id"]: r for r in REG["environments"]}
CANDS = {
    "ORIGINAL": REG["original"]["path"],
    "L700_S0": BY_ID["L700_S0"]["usd_path"],
    "L020_S0": BY_ID["L020_S0"]["usd_path"],
    "T214_LOOSE": "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets/factory/hole_factory_loose.usd",
}
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"headless": True, "enable_cameras": False}).app
import isaaclab.sim as sim_utils  # noqa: E402
import omni.physx  # noqa: E402

for name, usd in CANDS.items():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=1.0 / 120.0))
    sim_utils.UsdFileCfg(usd_path=usd).func("/World/hole", sim_utils.UsdFileCfg(usd_path=usd))
    sim.reset()
    for _ in range(20):
        sim.step()
    q = omni.physx.get_physx_scene_query_interface()
    # hole root is at the origin after spawn; the bore axis is +z, mouth at z = +0.025, bottom -0.003
    out = []
    for r_um in (0, 100, 300, 500, 690, 750, 900):
        origin = (r_um * 1e-6, 0.0, 0.060)
        hit = q.raycast_closest(origin, (0.0, 0.0, -1.0), 0.2)
        d = hit.get("distance") if hit else None
        z = (0.060 - d) if d is not None else None
        out.append({"r_um": r_um, "hit": bool(hit),
                    "hit_z_mm": round(z * 1000.0, 2) if z is not None else None})
    print("RAY " + json.dumps({"asset": name, "usd": os.path.basename(usd), "rays": out}), flush=True)
    try:
        sim.clear_instance()
    except Exception:
        pass
app.close()
