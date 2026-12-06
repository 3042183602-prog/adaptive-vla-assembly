"""Minimal RTX camera probe: is camera rendering functional on this host right now?

Creates one cube + one camera, renders once, and reports what happened.  Tries three launch
configurations so a failure can be attributed to a specific setting rather than to "cameras".
"""
import json
import sys

import numpy as np

MODE = sys.argv[1] if len(sys.argv) > 1 else "default"
extra = {"headless": True, "enable_cameras": True}
if MODE == "rtl":
    extra["/rtx/rendermode"] = "RayTracedLighting"
    extra["/rtx/directLighting/sampledLighting/enabled"] = False
elif MODE == "path":
    extra["/rtx/rendermode"] = "PathTracing"
elif MODE == "noshadow":
    extra["/rtx/shadows/enabled"] = False
    extra["/rtx/reflections/enabled"] = False
elif MODE == "nogpu":
    extra["/rtx/enabled"] = False

from isaaclab.app import AppLauncher  # noqa: E402
launcher = AppLauncher(extra)
app = launcher.app

import torch  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim import PinholeCameraCfg  # noqa: E402

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device="cuda:0", dt=1.0 / 120.0))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.2, 0.2)),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                    collision_props=sim_utils.CollisionPropertiesCfg()).func("/World/cube",
                                                                            sim_utils.CuboidCfg(
                                                                                size=(0.1, 0.1, 0.1),
                                                                                visual_material=sim_utils.PreviewSurfaceCfg(
                                                                                    diffuse_color=(0.8, 0.2, 0.2)),
                                                                                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                                                                                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                                                                                collision_props=sim_utils.CollisionPropertiesCfg()))
cam = CameraCfg(prim_path="/World/cam",
                offset=CameraCfg.OffsetCfg(pos=(0.6, 0.0, 0.4), rot=(0.859, 0.243, 0.243, 0.382),
                                           convention="opengl"),
                data_types=["rgb"], width=224, height=224, update_period=0.0,
                spawn=PinholeCameraCfg(focal_length=24.0, focus_distance=400.0,
                                       horizontal_aperture=20.955, clipping_range=(0.02, 5.0)))
cam_obj = cam.class_type(cam)
sim.reset()
out = {"mode": MODE}
try:
    sim.render()
    cam_obj.update(0.0)
    rgb = cam_obj.data.output["rgb"][0].detach().cpu().numpy()
    out["rgb_shape"] = list(rgb.shape)
    out["rgb_dtype"] = str(rgb.dtype)
    out["rgb_mean"] = float(np.asarray(rgb, np.float64).mean())
    out["rgb_ok"] = True
except Exception as e:  # noqa: BLE001
    out["rgb_ok"] = False
    out["error"] = repr(e)
print("PROBE_RESULT " + json.dumps(out), flush=True)
app.close()
