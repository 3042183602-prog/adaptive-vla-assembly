#!/usr/bin/env python3
"""M3.13 T4 feasibility probe: can the REAL Factory PegInsert env render REAL RGB
through the Newton warp software renderer (RTX is unavailable on this host)?

Nothing here is a deliverable on its own - it answers one question before the
closed loop is written: does

    IsaacContrib-Factory-PegInsert-Direct  +  NewtonCfg physics
                                           +  CameraCfg(renderer_cfg=NewtonWarpRendererCfg)

reset, step and return non-degenerate 224x224 RGB of the actual peg/hole scene?

It also measures the per-control-step cost of (render 2 cameras + one env.step),
because the host load average is ~600 and every later decision depends on it.

Usage:
    python probe_newton_factory.py --out-dir DIR [--res 224] [--steps 3] [--gpu 0]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True)
ap.add_argument("--task", default="IsaacContrib-Factory-PegInsert-Direct")
ap.add_argument("--res", type=int, default=224)
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--gpu", default="cuda:0")
ap.add_argument("--usd-path", default="", help="override the hole USD (empty = native factory hole)")
args, _ = ap.parse_known_args()

OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)

# Same camera geometry the A1 training data was recorded with (m3_11_0/collect_rgbd.py,
# m3_12_1/collect_active_probe.py defaults): azimuth +-55 deg, 35 deg elevation,
# radius 0.26 m, target (0.6, 0.0, 0.075), focal 24 mm, fov 45.2 deg.
CAM_AZIMUTH_DEG = (-55.0, 55.0)
CAM_ELEV_DEG = 35.0
CAM_RADIUS = 0.26
CAM_FOV_DEG = 45.2
CAM_FOCAL = 24.0
TARGET_XYZ = (0.6, 0.0, 0.075)
CAM_NAMES = ("cam_a", "cam_b")

env_extra = {"headless": True, "enable_cameras": False}
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

EVENTS = []


def emit(tag, obj):
    line = tag + " " + json.dumps(obj, default=str, ensure_ascii=False)
    print(line, flush=True)
    EVENTS.append({"tag": tag, "t": round(time.time() - T0, 3), "obj": obj})


T0 = time.time()


def quat_from_matrix(m):
    t = float(np.trace(m))
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w], float)
    q /= np.linalg.norm(q) + 1e-12
    if q[3] < 0:
        q = -q
    return tuple(float(v) for v in q)


def lookat_opengl_xyzw(eye, target, up=(0.0, 0.0, 1.0)):
    eye = np.asarray(eye, float)
    target = np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return quat_from_matrix(np.stack([r, u, -f], axis=1))


def camera_poses():
    tgt = np.asarray(TARGET_XYZ, float)
    out = []
    for az in CAM_AZIMUTH_DEG:
        a, e = math.radians(az), math.radians(CAM_ELEV_DEG)
        d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
        pos = tgt + CAM_RADIUS * d
        out.append((pos, lookat_opengl_xyzw(pos, tgt)))
    return out


def as_rgb(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy") and not isinstance(value, np.ndarray):
        value = value.numpy()
    a = np.asarray(value)
    a = np.squeeze(a)
    if a.ndim == 4:
        a = a[0]
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
        a = np.transpose(a, (1, 2, 0))
    if a.ndim == 3 and a.shape[-1] == 4:
        a = a[..., :3]
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating) and a.size and float(np.nanmax(a)) <= 1.5:
            a = np.clip(a, 0.0, 1.0) * 255.0
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def save_png(a, path):
    from PIL import Image

    Image.fromarray(a).save(path)
    return str(path)


def pixel_stats(a):
    f = a.reshape(-1, 3).astype(np.float64)
    _, cnt = np.unique(a.reshape(-1, 3), axis=0, return_counts=True)
    return {
        "shape": list(a.shape),
        "mean": round(float(f.mean()), 4),
        "std": round(float(f.std()), 4),
        "min": int(a.min()),
        "max": int(a.max()),
        "unique_colors": int(cnt.size),
        "nonblack_frac": round(float(np.mean(np.any(a.reshape(-1, 3) > 5, axis=1))), 5),
        "dominant_color_frac": round(float(cnt.max() / cnt.sum()), 5),
    }


def main():
    report = {"out_dir": str(OUT), "res": args.res, "steps": args.steps, "task": args.task}
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(env_extra)
    app = launcher.app
    keep = [launcher, app]
    try:
        import gymnasium as gym
        import torch
        import isaaclab_tasks  # noqa: F401
        from isaaclab.sensors import CameraCfg
        from isaaclab.sim import PinholeCameraCfg, SimulationCfg
        from isaaclab_tasks.utils import parse_env_cfg
        from isaaclab_newton.physics.newton_manager_cfg import NewtonCfg
        from isaaclab_newton.renderers import NewtonWarpRendererCfg
        from newton import JointType

        # --- Newton backend adaptation (rendering path only) ---------------------
        # isaaclab_newton's Articulation._initialize_impl builds its ArticulationView with
        # exclude_joint_types=[FREE, FIXED].  The official Factory hole asset
        # (factory_hole_8mm.usd) authors its static fixture as a single PhysicsFixedJoint
        # carrying PhysicsArticulationRootAPI, so excluding FIXED leaves that articulation with
        # zero joints and ArticulationView raises
        #   KeyError: No articulations matching pattern '/World/envs/env_*/FixedAsset/.../FixedJoint'
        # Dropping FIXED from the exclusion list makes the fixture a real 0-DOF body.  It changes
        # no asset, no task parameter, no threshold and no policy interface - only which joint
        # types the backend's selection view accepts.
        import isaaclab_newton.assets.articulation.articulation as _na_art

        _OrigArticulationView = _na_art.ArticulationView

        class _ArticulationViewKeepFixed(_OrigArticulationView):
            def __init__(self, model, pattern, **kw):
                ex = kw.get("exclude_joint_types")
                if ex is not None:
                    kw["exclude_joint_types"] = [t for t in ex if int(t) != int(JointType.FIXED)]
                super().__init__(model, pattern, **kw)

        _na_art.ArticulationView = _ArticulationViewKeepFixed
        report["newton_articulation_view_patch"] = "exclude_joint_types drops FIXED"

        emit("PROBE_ENV", {"extra": env_extra})
        t0 = time.time()
        cfg = parse_env_cfg(args.task, device=args.gpu, num_envs=1)
        report["parse_env_cfg_seconds"] = round(time.time() - t0, 2)
        if args.usd_path:
            cfg.task.fixed_asset_cfg.usd_path = args.usd_path
            cfg.task.fixed_asset.spawn.usd_path = args.usd_path
            report["usd_path"] = args.usd_path
        else:
            report["usd_path"] = str(cfg.task.fixed_asset_cfg.usd_path)

        # Newton physics + the software Warp ray tracer, i.e. no RTX anywhere.
        renderer_cfg = NewtonWarpRendererCfg(enable_shadows=False, create_default_light=True)
        cfg.sim = SimulationCfg(
            device=args.gpu,
            dt=cfg.sim.dt,
            physics=NewtonCfg(load_visual_shapes=True),
            use_newton_actuators=getattr(cfg.sim, "use_newton_actuators", False),
        )
        report["physics_cfg"] = type(cfg.sim.physics).__name__
        report["use_newton_actuators"] = bool(getattr(cfg.sim, "use_newton_actuators", False))

        aperture = 2.0 * CAM_FOCAL * math.tan(math.radians(CAM_FOV_DEG) * 0.5)
        for name, (pos, rot) in zip(CAM_NAMES, camera_poses()):
            setattr(cfg.scene, name, CameraCfg(
                prim_path="/World/envs/env_.*/" + name,
                offset=CameraCfg.OffsetCfg(pos=tuple(float(v) for v in pos),
                                           rot=tuple(float(v) for v in rot), convention="opengl"),
                data_types=["rgb"],
                width=int(args.res), height=int(args.res), update_period=0.0,
                spawn=PinholeCameraCfg(focal_length=CAM_FOCAL, focus_distance=400.0,
                                       horizontal_aperture=aperture, clipping_range=(0.02, 5.0)),
                renderer_cfg=renderer_cfg,
            ))
        report["renderer_cfg"] = type(renderer_cfg).__name__

        # The official Factory hole is spawned as an Articulation whose PhysicsArticulationRootAPI is
        # authored ON the PhysicsFixedJoint prim.  IsaacLab then resolves the articulation root prim to
        # ".../forge_hole_8mm/FixedJoint", while the Newton backend labels articulations by their root
        # BODY (".../forge_hole_8mm").  Pointing the config at the body through the official
        # ArticulationCfg field removes the mismatch without touching any asset or task parameter.
        try:
            prim_path_expr = cfg.task.fixed_asset.prim_path
            cfg.task.fixed_asset.articulation_root_prim_path = "/forge_hole_8mm"
            report["fixed_asset_articulation_root_prim_path"] = prim_path_expr + "/forge_hole_8mm"
        except Exception as exc:  # noqa: BLE001
            report["fixed_asset_articulation_root_prim_path"] = "unavailable: " + repr(exc)

        t0 = time.time()
        env = gym.make(args.task, cfg=cfg)
        raw = env.unwrapped
        report["env_make_seconds"] = round(time.time() - t0, 2)
        report["action_space"] = str(env.action_space)
        report["ema_factor"] = float(raw.cfg.ctrl.ema_factor)
        report["pos_action_threshold"] = np.asarray(raw.cfg.ctrl.pos_action_threshold, float).tolist()
        report["rot_action_threshold"] = np.asarray(raw.cfg.ctrl.rot_action_threshold, float).tolist()
        report["pos_action_bounds"] = np.asarray(raw.cfg.ctrl.pos_action_bounds, float).tolist()
        report["decimation"] = int(raw.cfg.decimation)
        report["step_dt"] = float(raw.step_dt)

        t0 = time.time()
        env.reset()
        report["reset_seconds"] = round(time.time() - t0, 2)

        cams = [raw.scene[n] for n in CAM_NAMES]
        report["cameras"] = [type(c).__name__ for c in cams]

        frames = []
        step_times = []
        for i in range(args.steps):
            t0 = time.time()
            raw.sim.render()
            t_render = time.time() - t0
            t0 = time.time()
            imgs = {}
            for name, cam in zip(CAM_NAMES, cams):
                cam.update(0.0, force_recompute=True)
                imgs[name] = as_rgb(cam.data.output["rgb"])
            t_cam = time.time() - t0
            # a small real action so the scene actually moves between frames
            a = torch.zeros((1, 6), device=raw.device, dtype=torch.float32)
            a[0, 0] = 0.20
            a[0, 2] = -0.35
            t0 = time.time()
            with torch.no_grad():
                env.step(a)
            t_step = time.time() - t0
            rec = {"frame": i, "sim_render_s": round(t_render, 3), "camera_read_s": round(t_cam, 3),
                   "env_step_s": round(t_step, 3),
                   "ema_action": raw.actions[0].detach().cpu().numpy().tolist(),
                   "images": {}}
            for name in CAM_NAMES:
                p = OUT / f"probe_{name}_f{i}.png"
                rec["images"][name] = pixel_stats(imgs[name])
                rec["images"][name]["png"] = save_png(imgs[name], p)
            if i > 0:
                prev = frames[-1]
                for name in CAM_NAMES:
                    rec["images"][name]["changed_pixel_frac_vs_prev"] = round(
                        float(np.mean(np.any(imgs[name] != prev[name], axis=2))), 5)
            frames.append(imgs)
            step_times.append(round(t_render + t_cam + t_step, 3))
            emit("PROBE_STEP", rec)
        report["step_times_s"] = step_times
        report["ok"] = True
        report["total_seconds"] = round(time.time() - T0, 2)
    except Exception as exc:  # noqa: BLE001
        report["ok"] = False
        report["error"] = repr(exc)
        try:
            from isaaclab_newton.physics.newton_manager import NewtonManager
            m = NewtonManager.get_model()
            report["newton_model"] = {
                "world_count": int(m.world_count),
                "articulation_label": [str(x) for x in list(m.articulation_label)],
                "joint_label": [str(x) for x in list(m.joint_label)],
                "joint_type": [int(x) for x in list(m.joint_type.numpy())],
                "body_label_sample": [str(x) for x in list(m.body_label)[:12]],
            }
            emit("PROBE_MODEL", report["newton_model"])
        except Exception as exc2:  # noqa: BLE001
            report["newton_model_error"] = repr(exc2)
        report["traceback"] = traceback.format_exc()
        emit("PROBE_ERROR", {"error": repr(exc), "traceback": report["traceback"]})
    (OUT / "probe_newton_factory.json").write_text(json.dumps(report, indent=1, default=str))
    (OUT / "probe_newton_factory_events.json").write_text(json.dumps(EVENTS, indent=1, default=str))
    emit("PROBE_RESULT", {"ok": report.get("ok"), "error": report.get("error")})
    sys.stdout.flush()
    # keep the app referenced until here so the final JSON is written


if __name__ == "__main__":
    main()