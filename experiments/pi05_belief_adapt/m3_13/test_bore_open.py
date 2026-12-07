"""Is the authored bore actually OPEN after PhysX cooking?  Gravity drop test (InteractiveScene)."""
import json
import os

import numpy as np

ASSETS = {
    "chamfer2mm_700": "/home/student4/experiments/pi05_belief_adapt/m3_13/assets_chamfer/hole_chamfer02mm_700um.usd",
    "chamfer2mm_130": "/home/student4/experiments/pi05_belief_adapt/m3_13/assets_chamfer/hole_chamfer02mm_130um.usd",
    "L700_S0": "/home/student4/experiments/pi05_belief_adapt/stage0/assets/hole_env_L700_S0.usd",
    "L020_S0": "/home/student4/experiments/pi05_belief_adapt/stage0/assets/hole_env_L020_S0.usd",
    "chamfer1mm_700": "/home/student4/experiments/pi05_belief_adapt/m3_13/assets_chamfer/hole_chamfer_700um.usd",
    "ORIGINAL": "/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/factory_hole_8mm.usd",
    "T214_LOOSE": "/home/student4/experiments/pi05_belief_adapt/t2_1_pilot/assets/factory/hole_factory_loose.usd",
}
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"headless": True, "enable_cameras": False}).app
import isaaclab.sim as sim_utils  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402

out = {}
for name, usd in ASSETS.items():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=1.0 / 120.0))
    sc = InteractiveSceneCfg(num_envs=1, env_spacing=2.0)
    sc.hole = AssetBaseCfg(prim_path="/World/hole", spawn=sim_utils.UsdFileCfg(usd_path=usd))
    sc.probe = RigidObjectCfg(
        prim_path="/World/probe",
        spawn=sim_utils.SphereCfg(
            radius=0.003993,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.019),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.0005,
                                                             rest_offset=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.2, 0.9))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.060)))
    scene = InteractiveScene(sc)
    sim.reset()
    scene.update(0.0)
    probe = scene["probe"]
    zs = []
    dt = 1.0 / 120.0
    for _ in range(300):
        sim.step()
        scene.update(dt)
        zs.append(float(probe.data.root_pos_w[0, 2].detach().cpu()))
    z = np.array(zs)
    out[name] = {"z_start": round(float(z[0]), 4), "z_end": round(float(z[-1]), 4),
                 "z_min": round(float(z.min()), 4),
                 "fell_through": bool(z.min() < -0.020),
                 "rests_at_mouth_plane": bool(abs(z[-1] - 0.025) < 0.008)}
    print("DROP %-12s z_start=%.4f z_end=%.4f z_min=%.4f through=%s"
          % (name, z[0], z[-1], z.min(), out[name]["fell_through"]), flush=True)
    sim.clear_instance()
print("RESULT " + json.dumps(out), flush=True)
app.close()
