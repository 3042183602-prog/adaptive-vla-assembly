#!/usr/bin/env python3
"""Single-case camera/renderer probe for M3.13 vision diagnosis.

Run one named case from cases.py in a fresh process.  The script deliberately keeps
every test self-contained: it constructs a tiny scene (ground + red cube + blue cube),
captures RGB frames, saves the actual array as PNG, and prints machine-readable
PROBE_* markers.  A failure is recorded, not hidden.

Usage:
    python vision_probe.py --case rtx_camera_baseline --out-dir /path/to/vision
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import CASES, COMMON_ENV  # noqa: E402

# Keep the Kit app and launcher alive until PROBE_RESULT has been flushed.  Dropping
# the last reference shuts Kit down, which otherwise swallows the final result line.
_KEEPALIVE = []


def emit(tag: str, obj) -> None:
    print(tag + " " + json.dumps(obj, default=str, ensure_ascii=False), flush=True)


def quat_from_matrix(m: np.ndarray) -> tuple[float, float, float, float]:
    """Return (x,y,z,w) from a 3x3 rotation matrix, with w >= 0."""
    t = float(np.trace(m))
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return tuple(float(v) for v in q)


def look_at_quat(eye, target, up=(0.0, 0.0, 1.0)) -> tuple[float, float, float, float]:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    f = target - eye
    f /= np.linalg.norm(f)
    upv = np.asarray(up, dtype=np.float64)
    r = np.cross(f, upv)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    # camera local axes in world: +X right, +Y up, -Z forward
    m = np.stack([r, u, -f], axis=1)
    return quat_from_matrix(m)


def as_rgb_array(value) -> np.ndarray:
    """Convert a camera/annotator output into HxWx3 uint8 without inventing data."""
    if hasattr(value, "torch") and value.torch is not None:
        value = value.torch
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy") and not isinstance(value, np.ndarray):
        value = value.numpy()
    a = np.asarray(value)
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating):
            finite = a[np.isfinite(a)]
            if finite.size and float(finite.max()) <= 1.5 and float(finite.min()) >= -0.1:
                a = np.clip(a, 0.0, 1.0) * 255.0
            else:
                a = np.clip(a, 0.0, 255.0)
        a = a.astype(np.uint8)
    a = np.squeeze(a)
    if a.ndim == 4:
        a = a[0]
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
        a = np.transpose(a, (1, 2, 0))
    if a.ndim == 3 and a.shape[-1] == 4:
        a = a[..., :3]
    if a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError(f"expected HxWx3 RGB, got shape {a.shape} dtype {a.dtype}")
    return np.ascontiguousarray(a)


def pixel_stats(a: np.ndarray) -> dict:
    a = np.asarray(a)
    flat = a.reshape(-1, 3)
    uniq = np.unique(flat, axis=0)
    mean = float(flat.mean())
    std = float(flat.std())
    center = a[a.shape[0] // 4 : 3 * a.shape[0] // 4, a.shape[1] // 4 : 3 * a.shape[1] // 4]
    border = np.concatenate(
        [a[: max(1, a.shape[0] // 8)].reshape(-1, 3), a[-max(1, a.shape[0] // 8) :].reshape(-1, 3)], axis=0
    )
    nonblack = float(np.mean(np.any(flat > 5, axis=1)))
    _, color_counts = np.unique(flat, axis=0, return_counts=True)
    color_fracs = color_counts.astype(np.float64) / float(flat.shape[0])
    return {
        "shape": list(a.shape),
        "dtype": str(a.dtype),
        "mean": round(mean, 6),
        "std": round(std, 6),
        "min": int(a.min()),
        "max": int(a.max()),
        "unique_colors": int(uniq.shape[0]),
        "colors_gt_0_5pct": int(np.sum(color_fracs >= 0.005)),
        "dominant_color_fraction": round(float(color_fracs.max()), 6),
        "nonblack_fraction": round(nonblack, 6),
        "channel_mean": [round(float(x), 4) for x in flat.mean(axis=0)],
        "channel_std": [round(float(x), 4) for x in flat.std(axis=0)],
        "center_mean": round(float(center.mean()), 4),
        "center_std": round(float(center.std()), 4),
        "border_mean": round(float(border.mean()), 4),
        "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
    }


def save_png(a: np.ndarray, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image

        Image.fromarray(a, mode="RGB").save(str(path))
        return {"ok": True, "path": str(path), "bytes": path.stat().st_size, "writer": "PIL"}
    except Exception as exc:
        try:
            import imageio.v2 as imageio

            imageio.imwrite(str(path), a)
            return {"ok": True, "path": str(path), "bytes": path.stat().st_size, "writer": "imageio"}
        except Exception:
            return {"ok": False, "path": str(path), "error": repr(exc)}


def import_replicator(app):
    """Import omni.replicator.core, enabling its extension if the app did not load it."""
    try:
        import omni.replicator.core as rep

        return rep
    except ModuleNotFoundError:
        import omni.kit.app

        ext = omni.kit.app.get_app().get_extension_manager()
        ext.set_extension_enabled_immediate("omni.replicator.core", True)
        import omni.replicator.core as rep

        return rep


def gpu_facts() -> dict:
    facts = {}
    try:
        import torch

        facts["torch"] = torch.__version__
        facts["torch_cuda"] = torch.version.cuda
        facts["cuda_available"] = bool(torch.cuda.is_available())
        facts["device_count"] = int(torch.cuda.device_count())
        if torch.cuda.is_available():
            devs = []
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                d = {"index": i, "name": p.name, "memory_GiB": round(p.total_memory / 2**30, 3)}
                try:
                    free, total = torch.cuda.mem_get_info(i)
                    d["free_GiB"] = round(free / 2**30, 3)
                    d["total_GiB"] = round(total / 2**30, 3)
                except Exception as exc:  # noqa: BLE001
                    d["mem_get_info_error"] = repr(exc)
                devs.append(d)
            facts["devices"] = devs
            a = torch.randn(256, 256, device="cuda:0")
            b = a @ a
            torch.cuda.synchronize()
            facts["matmul_0_0"] = round(float(b[0, 0]), 6)
    except Exception as exc:  # noqa: BLE001
        facts["error"] = repr(exc)
    return facts


def build_scene(sim_utils, newton: bool) -> dict:
    """Spawn a deterministic visible scene; all geometry is real USD geometry."""
    from isaaclab.sim import CuboidCfg, DomeLightCfg, MassPropertiesCfg, PreviewSurfaceCfg
    from isaaclab.sim import CollisionPropertiesCfg, RigidBodyPropertiesCfg

    ground = CuboidCfg(
        size=(6.0, 6.0, 0.06),
        visual_material=PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.35), roughness=0.75),
        rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
        collision_props=CollisionPropertiesCfg(),
    )
    ground.func("/World/ground", ground, translation=(0.0, 0.0, -0.03))

    cube = CuboidCfg(
        size=(0.28, 0.28, 0.28),
        visual_material=PreviewSurfaceCfg(diffuse_color=(0.90, 0.08, 0.06), roughness=0.35),
        rigid_props=RigidBodyPropertiesCfg(),
        mass_props=MassPropertiesCfg(mass=0.2),
        collision_props=CollisionPropertiesCfg(),
    )
    cube.func("/World/cube_red", cube, translation=(0.0, 0.0, 0.14))

    cube2 = CuboidCfg(
        size=(0.18, 0.18, 0.18),
        visual_material=PreviewSurfaceCfg(diffuse_color=(0.05, 0.20, 0.90), roughness=0.35),
        rigid_props=RigidBodyPropertiesCfg(),
        mass_props=MassPropertiesCfg(mass=0.1),
        collision_props=CollisionPropertiesCfg(),
    )
    cube2.func("/World/cube_blue", cube2, translation=(0.30, -0.22, 0.09))

    try:
        light = DomeLightCfg(intensity=1200.0, color=(1.0, 1.0, 1.0))
        light.func("/World/dome_light", light)
        light_info = "DomeLightCfg"
    except Exception as exc:  # noqa: BLE001
        light_info = "dome_light_failed:" + repr(exc)
    return {"ground": "/World/ground", "cube": "/World/cube_red", "cube2": "/World/cube_blue", "light": light_info}


def read_camera(cam) -> np.ndarray:
    data = cam.data
    out = data.output
    if "rgb" not in out:
        raise KeyError(f"camera output has no 'rgb'; keys={list(out.keys())}")
    return as_rgb_array(out["rgb"])


def run_isaaclab_camera(case, out_dir, width, height):
    from isaaclab.app import AppLauncher

    extra = {"headless": True, "enable_cameras": bool(case.get("enable_cameras", True))}
    extra.update(case.get("settings", {}))
    emit("PROBE_LAUNCHER", {"extra": extra, "env": case.get("env", {})})
    launcher = AppLauncher(extra)
    app = launcher.app
    _KEEPALIVE.append((launcher, app))
    result = {"case": case["name"], "kind": case["kind"], "frames": []}
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.sim import PinholeCameraCfg, SimulationCfg, SimulationContext
        from isaaclab.sensors import CameraCfg, TiledCameraCfg

        if case["renderer"] == "rtx":
            from isaaclab_physx.renderers import IsaacRtxRendererCfg

            renderer_cfg = IsaacRtxRendererCfg()
            physics = None
        elif case["renderer"] == "newton":
            from isaaclab_newton.physics.newton_manager_cfg import NewtonCfg
            from isaaclab_newton.renderers import NewtonWarpRendererCfg

            renderer_cfg = NewtonWarpRendererCfg(enable_shadows=False, create_default_light=True)
            physics = NewtonCfg(load_visual_shapes=True)
        else:
            raise ValueError(f"unknown isaaclab renderer {case['renderer']}")

        sim = SimulationContext(SimulationCfg(device="cuda:0", dt=1.0 / 120.0, physics=physics))
        scene = build_scene(sim_utils, newton=(case["renderer"] == "newton"))
        emit("PROBE_SCENE", scene)

        eye = (0.78, -0.68, 0.56)
        target = (0.0, 0.0, 0.14)
        quat = look_at_quat(eye, target)
        cfg_cls = TiledCameraCfg if case.get("camera_cfg") == "tiled" else CameraCfg
        cam_cfg = cfg_cls(
            prim_path="/World/cam",
            offset=cfg_cls.OffsetCfg(pos=eye, rot=quat, convention="opengl"),
            data_types=list(case["data_types"]),
            width=int(width),
            height=int(height),
            update_period=float(case.get("update_period", 0.0)),
            update_latest_camera_pose=True,
            spawn=PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.02, 10.0),
            ),
            renderer_cfg=renderer_cfg,
        )
        cam = cam_cfg.class_type(cam_cfg)
        emit("PROBE_CAMERA", {"class": type(cam).__name__, "cfg": type(cam_cfg).__name__})

        sim.reset()
        emit("PROBE_RESET", {"ok": True, "renderer": type(renderer_cfg).__name__})

        previous = None
        for i in range(int(case.get("frames", 1))):
            if i > 0:
                # Move the real camera between frames.  This makes the sequence
                # non-identical and proves that the renderer is actually sampling
                # the scene at the current pose, not replaying one buffer.
                eye_i = (eye[0] - 0.035 * i, eye[1] + 0.012 * i, eye[2])
                cam.set_world_poses_from_view(
                    eyes=np.asarray([eye_i], dtype=np.float32),
                    targets=np.asarray([target], dtype=np.float32),
                )
            sim.render()
            cam.update(0.0, force_recompute=True)
            a = read_camera(cam)
            stats = pixel_stats(a)
            if previous is not None:
                stats["delta_mean_vs_prev"] = round(
                    float(np.abs(a.astype(np.int16) - previous.astype(np.int16)).mean()), 6
                )
                stats["changed_pixel_fraction_vs_prev"] = round(
                    float(np.mean(np.any(a != previous, axis=2))), 6
                )
            previous = a
            png = out_dir / (case["name"] + ("" if i == 0 else f"_f{i}") + ".png")
            stats["png"] = save_png(a, png)
            stats["frame"] = i
            result["frames"].append(stats)
            emit("PROBE_FRAME", stats)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
        emit("PROBE_ERROR", {"error": repr(exc), "traceback": result["traceback"]})
    return result


def run_replicator(case, out_dir, width, height):
    from isaaclab.app import AppLauncher

    extra = {"headless": True, "enable_cameras": bool(case.get("enable_cameras", True))}
    extra.update(case.get("settings", {}))
    emit("PROBE_LAUNCHER", {"extra": extra, "env": case.get("env", {})})
    launcher = AppLauncher(extra)
    app = launcher.app
    _KEEPALIVE.append((launcher, app))
    result = {"case": case["name"], "kind": case["kind"], "frames": []}
    try:
        rep = import_replicator(app)
        import isaaclab.sim as sim_utils
        from isaaclab.sim import PinholeCameraCfg, SimulationCfg, SimulationContext

        sim = SimulationContext(SimulationCfg(device="cuda:0", dt=1.0 / 120.0))
        scene = build_scene(sim_utils, newton=False)
        eye = (0.78, -0.68, 0.56)
        target = (0.0, 0.0, 0.14)
        quat = look_at_quat(eye, target)
        cam_cfg = PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.02, 10.0),
        )
        cam_cfg.func("/World/raw_cam", cam_cfg, translation=eye, orientation=quat)
        sim.reset()
        rp = rep.create.render_product("/World/raw_cam", (int(width), int(height)))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([rp])
        emit("PROBE_REPLICATOR", {"render_product": str(rp), "scene": scene})
        for i in range(int(case.get("frames", 1))):
            sim.render()
            data = None
            for _ in range(30):
                data = rgb.get_data()
                if data is not None:
                    break
                app.update()
            if data is None:
                raise RuntimeError("replicator rgb annotator returned None after 30 updates")
            a = as_rgb_array(data)
            stats = pixel_stats(a)
            png = out_dir / (case["name"] + ("" if i == 0 else f"_f{i}") + ".png")
            stats["png"] = save_png(a, png)
            stats["frame"] = i
            result["frames"].append(stats)
            emit("PROBE_FRAME", stats)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
        emit("PROBE_ERROR", {"error": repr(exc), "traceback": result["traceback"]})
    return result


def run_isaacsim_camera(case, out_dir, width, height):
    from isaaclab.app import AppLauncher

    extra = {"headless": True, "enable_cameras": bool(case.get("enable_cameras", True))}
    extra.update(case.get("settings", {}))
    emit("PROBE_LAUNCHER", {"extra": extra, "env": case.get("env", {})})
    launcher = AppLauncher(extra)
    app = launcher.app
    _KEEPALIVE.append((launcher, app))
    result = {"case": case["name"], "kind": case["kind"], "frames": []}
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext

        try:
            from isaacsim.sensors.camera import Camera as DirectCamera
        except Exception:
            import omni.kit.app

            ext = omni.kit.app.get_app().get_extension_manager()
            ext.set_extension_enabled_immediate("isaacsim.sensors.camera", True)
            from isaacsim.sensors.camera import Camera as DirectCamera

        sim = SimulationContext(SimulationCfg(device="cuda:0", dt=1.0 / 120.0))
        scene = build_scene(sim_utils, newton=False)
        eye = (0.78, -0.68, 0.56)
        target = (0.0, 0.0, 0.14)
        quat = look_at_quat(eye, target)
        cam = DirectCamera(
            prim_path="/World/direct_cam",
            name="direct_cam",
            resolution=(int(width), int(height)),
            position=np.asarray(eye, dtype=np.float32),
            orientation=np.asarray(quat, dtype=np.float32),
            annotator_device="cuda:0",
        )
        sim.reset()
        cam.initialize(attach_rgb_annotator=True)
        emit("PROBE_DIRECT_CAMERA", {"class": type(cam).__name__, "scene": scene})
        for i in range(int(case.get("frames", 1))):
            sim.render()
            data = None
            for _ in range(20):
                data = cam.get_rgb()
                if data is not None:
                    break
                app.update()
            if data is None:
                raise RuntimeError("isaacsim Camera.get_rgb() returned None after 20 updates")
            a = as_rgb_array(data)
            stats = pixel_stats(a)
            png = out_dir / (case["name"] + ("" if i == 0 else f"_f{i}") + ".png")
            stats["png"] = save_png(a, png)
            stats["frame"] = i
            result["frames"].append(stats)
            emit("PROBE_FRAME", stats)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
        emit("PROBE_ERROR", {"error": repr(exc), "traceback": result["traceback"]})
    return result


def run_viewport(case, out_dir, width, height):
    from isaaclab.app import AppLauncher

    extra = {"headless": True, "enable_cameras": bool(case.get("enable_cameras", True))}
    extra.update(case.get("settings", {}))
    emit("PROBE_LAUNCHER", {"extra": extra, "env": case.get("env", {})})
    launcher = AppLauncher(extra)
    app = launcher.app
    _KEEPALIVE.append((launcher, app))
    result = {"case": case["name"], "kind": case["kind"], "frames": []}
    try:
        rep = import_replicator(app)
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext

        sim = SimulationContext(SimulationCfg(device="cuda:0", dt=1.0 / 120.0))
        build_scene(sim_utils, newton=False)
        sim.reset()
        try:
            from omni.kit.viewport.utility import get_active_viewport
        except Exception:
            import omni.kit.app

            ext = omni.kit.app.get_app().get_extension_manager()
            ext.set_extension_enabled_immediate("omni.kit.viewport.utility", True)
            from omni.kit.viewport.utility import get_active_viewport
        vp = get_active_viewport()
        emit("PROBE_VIEWPORT", {"viewport": repr(vp), "render_product": getattr(vp, "render_product_path", None) if vp else None})
        if vp is None:
            raise RuntimeError("BLOCKED: get_active_viewport() is None in headless mode; no viewport render product exists")
        rp = vp.render_product_path
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([rp])
        for i in range(int(case.get("frames", 1))):
            sim.render()
            data = None
            for _ in range(30):
                data = rgb.get_data()
                if data is not None:
                    break
                app.update()
            if data is None:
                raise RuntimeError("viewport rgb annotator returned None after 30 updates")
            a = as_rgb_array(data)
            stats = pixel_stats(a)
            png = out_dir / (case["name"] + ("" if i == 0 else f"_f{i}") + ".png")
            stats["png"] = save_png(a, png)
            stats["frame"] = i
            result["frames"].append(stats)
            emit("PROBE_FRAME", stats)
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
        emit("PROBE_ERROR", {"error": repr(exc), "traceback": result["traceback"]})
    return result


def content_ok(stats: dict) -> bool:
    """Conservative check for a real, spatially structured RGB frame.

    A flat-shaded software/Warp render legitimately has only a handful of exact
    colors, so the unique-color threshold cannot be 32.  Require instead several
    independently present colors plus real contrast.  This accepts the observed
    Newton frame (6 colors: background, ground, two shaded faces of each cube) and
    still rejects all-zero, all-noise and single-color buffers.
    """
    return (
        stats.get("std", 0.0) >= 5.0
        and stats.get("unique_colors", 0) >= 4
        and stats.get("colors_gt_0_5pct", 0) >= 3
        and stats.get("max", 0) - stats.get("min", 0) >= 20
        and stats.get("dominant_color_fraction", 1.0) < 0.98
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    if args.case not in CASES:
        raise SystemExit(f"unknown case {args.case}; known={sorted(CASES)}")
    case = dict(CASES[args.case])
    case["name"] = args.case
    if os.environ.get("VISION_FORCE_NO_CAMERAS") == "1":
        case["enable_cameras"] = False
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(COMMON_ENV)
    env.update(case.get("env", {}))
    os.environ.update(env)
    t0 = time.time()
    emit("PROBE_BEGIN", {"case": args.case, "pid": os.getpid(), "time": time.time(), "env": env, "case_cfg": case})
    emit("PROBE_GPU", gpu_facts())
    kind = case["kind"]
    try:
        if kind in ("isaaclab_camera", "newton_camera"):
            result = run_isaaclab_camera(case, out_dir, case["width"], case["height"])
        elif kind == "replicator":
            result = run_replicator(case, out_dir, case["width"], case["height"])
        elif kind == "isaacsim_camera":
            result = run_isaacsim_camera(case, out_dir, case["width"], case["height"])
        elif kind == "viewport":
            result = run_viewport(case, out_dir, case["width"], case["height"])
        else:
            raise ValueError(kind)
    except BaseException as exc:  # noqa: BLE001
        result = {"case": args.case, "kind": kind, "ok": False, "error": repr(exc), "traceback": traceback.format_exc()}
        emit("PROBE_ERROR", {"error": repr(exc), "traceback": result["traceback"]})
    result["case"] = args.case
    result["elapsed_s"] = round(time.time() - t0, 3)
    frames = result.get("frames", [])
    result["pixel_stats"] = frames[0] if frames else None
    result["all_frames_content_ok"] = bool(frames) and all(content_ok(s) for s in frames)
    if result.get("ok") and result["all_frames_content_ok"]:
        result["status"] = "PASS"
    elif "BLOCKED:" in str(result.get("error", "")):
        result["status"] = "BLOCKED"
    else:
        result["status"] = "FAIL"
    emit("PROBE_RESULT", result)
    emit("PROBE_END", {"status": result["status"], "elapsed_s": result["elapsed_s"]})
    sys.stdout.flush()
    sys.stderr.flush()
    # Do not call app.close(): on this host Kit's shutdown re-enters RTX cleanup,
    # which is poisoned after the initialisation failure and can hang or abort.
    # The process is single-use, so the OS reclaims the CUDA context.
    os._exit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
