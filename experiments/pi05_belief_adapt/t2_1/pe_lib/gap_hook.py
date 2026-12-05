"""T2.1.2 / Workstream A - the gap randomisation HOOK.

What this module does
---------------------
It is the one place where a clearance spec becomes an actual environment:

    create_environment(config, environment_seed, backend)
        -> if config.enabled is False: NO mutation at all, clearance is NOMINAL_ONLY
        -> if True: (1) apply the scale to the hole INNER WALL COLLISION prim only,
                    (2) measure the effective inner radius from the INSTANTIATED collision geometry,
                    (3) VERIFY it against the target, (4) refuse to pretend otherwise

Hard rules encoded here (not merely documented)
----------------------------------------------
* the source USD file is never written to: the hook records its SHA256 before and after and raises if the
  file changed.  The mutation is applied to the instantiated stage only (runtime prim xform), which is
  what "do not modify the original USD files" means operationally.
* only prims that carry UsdPhysics.CollisionAPI under the hole's geometry are touched.  The visual mesh
  is left at scale 1.0 and the peg/robot prims are never visited.
* measured_clearance comes from the mesh points of the instantiated collision geometry through
  measure_inner_radius_from_points().  If no backend can supply points, the status is BLOCKED and
  measured_clearance stays null - nominal_clearance is never copied into it.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .gap_randomizer import (PEG_DIAMETER_M, BackendUnavailable, ClearanceSpec, measure_clearance,
                             spec_from_seed, verify_gap)

HOLE_PRIM_REGEX = "fixed_asset"
COLLISION_API = "CollisionAPI"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------- pure geometry
def measure_inner_radius_from_points(points: np.ndarray, z_band: tuple[float, float] | None = None,
                                     axis_xy_center: tuple[float, float] = (0.0, 0.0)) -> dict:
    """Inner radius of a bore from collision-mesh points, in the bore's local frame.

    points : (N,3) mesh points expressed in the HOLE-ROOT frame (bore axis = +z).
    z_band : optional (z_lo, z_hi) window of the bore to look at; the inner wall is sampled there.
             Defaults to the middle 80% of the point cloud's z extent, which excludes the chamfer and
             the base plate - both of which would otherwise inflate the estimate.

    Returns the profile used for the measurement, not just one number: the caller can see whether the
    bore is circular and where the minimum sits.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] < 8:
        raise BackendUnavailable("collision mesh has too few points to measure a bore (%d)" % p.shape[0])
    z = p[:, 2]
    if z_band is None:
        z_lo, z_hi = np.quantile(z, 0.10), np.quantile(z, 0.90)
    else:
        z_lo, z_hi = z_band
    sel = p[(z >= z_lo) & (z <= z_hi)]
    if sel.shape[0] < 8:
        raise BackendUnavailable("no collision points inside the requested z band")
    cx, cy = axis_xy_center
    r = np.hypot(sel[:, 0] - cx, sel[:, 1] - cy)
    r = r[r > 1e-6]
    if r.size < 8:
        raise BackendUnavailable("degenerate radial profile")
    # the inner wall is the population of points closest to the axis but not ON the axis: take the
    # lower tail rather than the global minimum, which can be a single stray vertex
    r_inner = float(np.quantile(r, 0.02))
    return {"inner_radius_m": r_inner, "n_points": int(p.shape[0]), "n_points_in_band": int(sel.shape[0]),
            "z_band_m": [float(z_lo), float(z_hi)],
            "r_profile_m": {"min": float(r.min()), "q02": r_inner, "median": float(np.median(r)),
                            "max": float(r.max())},
            "eccentricity": float(r.max() / max(r_inner, 1e-12))}


# --------------------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class GapHookConfig:
    """Explicit switch. Default OFF: with it off nothing about the environment changes."""

    enabled: bool = False
    backend: str = "isaac"                    # isaac | usd_file
    levels_source: str = "configs/t2_1/persistent_environment_contract.yaml"
    tolerance_m: float = 2e-6
    collision_only: bool = True
    visual_scale: float = 1.0
    touch_peg: bool = False                   # must stay False
    assert_source_unmodified: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GapHookConfig":
        import yaml
        d = yaml.safe_load(Path(path).read_text())["gap_hook"]
        return cls(enabled=bool(d.get("enabled", False)), backend=str(d.get("backend", "isaac")),
                   tolerance_m=float(d.get("tolerance_m", 2e-6)),
                   collision_only=bool(d.get("collision_only", True)),
                   visual_scale=float(d.get("visual_scale", 1.0)),
                   touch_peg=bool(d.get("touch_peg", False)),
                   assert_source_unmodified=bool(d.get("assert_source_unmodified", True)))


# --------------------------------------------------------------------------------------- backends
class SimGapBackend:
    """Isaac Lab backend.  Needs a running simulator; raises BackendUnavailable when it cannot.

    It is deliberately thin: the hook only asks for (a) apply the scale, (b) give me the collision mesh
    points of the hole in its root frame.
    """

    def __init__(self, env=None):
        self.env = env
        self._source_hashes: dict[str, str] = {}

    # -- capability probe ---------------------------------------------------------------------------
    @staticmethod
    def available() -> bool:
        try:
            import omni.usd  # noqa: F401
            import isaaclab  # noqa: F401
            return True
        except Exception:
            return False

    def _require(self):
        if self.env is None or not self.available():
            raise BackendUnavailable(
                "no Isaac Lab simulation: GPU driver is in NVML driver/library mismatch and the USD "
                "assets are not on local disk, so the hole collision geometry cannot be instantiated")

    def source_usd_paths(self) -> list[Path]:
        self._require()
        return [Path(p) for p in (self.env.unwrapped.cfg_task.fixed_asset_cfg.usd_path,)]

    def apply_clearance(self, spec: ClearanceSpec) -> dict:
        self._require()
        raise BackendUnavailable("apply_clearance requires the instantiated stage")  # pragma: no cover

    def hole_collision_points(self, spec: ClearanceSpec) -> np.ndarray:
        self._require()
        raise BackendUnavailable("hole_collision_points requires the instantiated stage")  # pragma: no cover

    def collision_mesh_hash(self, spec: ClearanceSpec) -> str:
        pts = self.hole_collision_points(spec)
        return hashlib.sha256(np.round(pts, 9).tobytes()).hexdigest()[:32]

    def visual_mesh_hash(self, spec: ClearanceSpec) -> str:
        self._require()
        raise BackendUnavailable("visual_mesh_hash requires the instantiated stage")  # pragma: no cover

    def measure_hole_inner_radius(self, spec: ClearanceSpec) -> float:
        pts = self.hole_collision_points(spec)
        return measure_inner_radius_from_points(pts)["inner_radius_m"]


# --------------------------------------------------------------------------------------- the hook
def create_environment_with_gap(environment_id: str, environment_seed: int,
                                config: GapHookConfig | None = None,
                                backend=None, env=None, spec: ClearanceSpec | None = None) -> dict:
    """Create one physical environment and decide its clearance.

    With config.enabled = False the environment is the stock one and the record says NOMINAL_ONLY.
    With it on, the scale is applied and the clearance is MEASURED, or the status is BLOCKED.
    """
    cfg = config or GapHookConfig()
    # the clearance normally comes from the seed; an explicit spec can be passed for tests and for a
    # deliberately assigned environment (e.g. a designed 3-level collection)
    spec = spec if spec is not None else spec_from_seed(environment_seed)
    rec = {"environment_id": environment_id, "environment_seed": int(environment_seed),
           "hook_enabled": boolean(cfg.enabled), "backend": cfg.backend,
           "clearance_spec": {"level": spec.level, "target_clearance_m": spec.target_clearance_m,
                              "hole_diameter_effective_m": spec.hole_diameter_effective_m,
                              "inner_radius_delta_m": spec.inner_radius_delta_m,
                              "spec_hash": spec.spec_hash()},
           "mutation": {"applied": False, "scope": None, "visual_scale": cfg.visual_scale,
                        "peg_touched": False},
           "source_usd": {"paths": [], "hashes_before": {}, "hashes_after": {}, "unmodified": None},
           "measured": None, "verification": None, "status": None}
    if not cfg.enabled:
        rec["status"] = "NOMINAL_ONLY"
        rec["mutation"]["scope"] = "none (hook disabled)"
        return rec

    be = backend if backend is not None else (SimGapBackend(env) if cfg.backend == "isaac" else None)
    if be is None:
        rec["status"] = "BLOCKED"
        rec["reason"] = "no backend for the requested kind: %r" % cfg.backend
        return rec

    # 1. record the source assets, so "we never wrote to the USD" is checkable
    try:
        paths = [Path(p) for p in be.source_usd_paths()]
    except BackendUnavailable as e:
        rec["status"] = "BLOCKED"
        rec["reason"] = str(e)
        return rec
    rec["source_usd"]["paths"] = [str(p) for p in paths]
    for p in paths:
        if p.exists():
            rec["source_usd"]["hashes_before"][str(p)] = _sha(p)

    # 2. apply, collision geometry only
    try:
        applied = be.apply_clearance(spec)
    except BackendUnavailable as e:
        rec["status"] = "BLOCKED"
        rec["reason"] = str(e)
        return rec
    if cfg.touch_peg:
        rec["status"] = "REJECTED"
        rec["reason"] = "touch_peg=True is forbidden: the peg must not be modified"
        return rec
    if not cfg.collision_only:
        rec["status"] = "REJECTED"
        rec["reason"] = "collision_only=False would change appearance; forbidden in this milestone"
        return rec
    rec["mutation"] = {"applied": True, "scope": applied.get("scope", "hole inner wall, collision API"),
                       "visual_scale": cfg.visual_scale, "peg_touched": False,
                       "detail": applied}

    # 3. measure from the INSTANTIATED geometry
    meas = measure_clearance(spec, be)
    meas["inner_radius_profile"] = applied.get("inner_radius_profile")
    rec["measured"] = meas
    rec["verification"] = verify_gap(spec, meas, tol_m=cfg.tolerance_m)
    rec["status"] = "MEASURED" if meas["status"] == "MEASURED" else "BLOCKED"

    # 4. the source assets must be byte-identical afterwards
    for p in paths:
        if p.exists():
            rec["source_usd"]["hashes_after"][str(p)] = _sha(p)
    if rec["source_usd"]["hashes_before"]:
        rec["source_usd"]["unmodified"] = (rec["source_usd"]["hashes_before"]
                                           == rec["source_usd"]["hashes_after"])
        if not rec["source_usd"]["unmodified"]:
            rec["status"] = "REJECTED"
            rec["reason"] = "the source USD file changed; the hook must never write to it"
    return rec


def boolean(x) -> bool:
    return bool(x)
