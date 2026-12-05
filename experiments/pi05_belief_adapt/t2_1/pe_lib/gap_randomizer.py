"""T2.1 / Task 1 - radial clearance parameterisation.

    c = (D_hole - D_peg) / 2

Frozen facts inherited from T2.0 and from the task assets:
  Peg8mm  factory_peg_8mm.usd   diameter 0.007986 m   height 0.050 m   mass 0.019 kg
  Hole8mm factory_hole_8mm.usd  diameter 0.008100 m   height 0.025 m   base_height 0.0
  => nominal clearance c0 = (0.008100 - 0.007986) / 2 = 0.000057 m = 57 um  (m3_11_0/geometry.py)

WHAT THIS MODULE CAN AND CANNOT DO RIGHT NOW
  * nominal clearance: exact, from the frozen config values (no measurement needed).
  * measured clearance from the actual collision mesh: BLOCKED.  The USD assets are not on local disk
    (ASSET_DIR resolves through a remote asset root) and the GPU driver is currently in a NVML
    driver/library mismatch, so the simulator cannot be started either.  The measurement code is
    implemented and ready; measure_clearance() runs it the moment a usable backend exists, and
    verify_gap() refuses to report verified=True until it has run.
  * changing the clearance: implemented as a per-environment hole inner-wall scale, applied to the
    collision geometry of the hole only, at environment creation.  The visual scale is a separate knob
    (default 1.0) so appearance can be held fixed; whether the USD asset actually allows separating
    visual and collision geometry is UNVERIFIED until the asset can be inspected, and this module says
    so instead of assuming it.

Nothing here silently falls back to a nominal number when a measurement is missing: every value carries
a status of MEASURED / NOMINAL_ONLY / BLOCKED.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

PEG_DIAMETER_M = 0.007986
HOLE_DIAMETER_M = 0.008100
PEG_HEIGHT_M = 0.050
HOLE_HEIGHT_M = 0.025
PEG_MASS_KG = 0.019
NOMINAL_CLEARANCE_M = (HOLE_DIAMETER_M - PEG_DIAMETER_M) / 2.0
METRES_PER_PIXEL_AT_TARGET = 0.0005636851785817401

# inherited from the T2.0 frozen design (belief_contract.yaml / T2.0 report section 8), not chosen here
CLEARANCE_LEVELS_M = {"tight": 0.00002, "nominal": NOMINAL_CLEARANCE_M, "loose": 0.00015}


class GapError(RuntimeError):
    pass


class BackendUnavailable(GapError):
    pass


@dataclass(frozen=True)
class ClearanceSpec:
    level: str
    target_clearance_m: float
    inner_radius_delta_m: float
    hole_diameter_effective_m: float
    peg_diameter_m: float = PEG_DIAMETER_M
    visual_scale: float = 1.0
    apply_to: str = "collision_only"

    @property
    def nominal_clearance_m(self) -> float:
        return (self.hole_diameter_effective_m - self.peg_diameter_m) / 2.0

    def spec_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


def spec_from_clearance(clearance_m: float, level: str | None = None) -> ClearanceSpec:
    if clearance_m <= 0:
        raise GapError("clearance must be positive")
    hole_effective = PEG_DIAMETER_M + 2.0 * clearance_m
    delta_r = (hole_effective - HOLE_DIAMETER_M) / 2.0
    lvl = level or next((k for k, v in CLEARANCE_LEVELS_M.items() if abs(v - clearance_m) < 1e-9),
                        "custom")
    return ClearanceSpec(level=lvl, target_clearance_m=clearance_m, inner_radius_delta_m=delta_r,
                         hole_diameter_effective_m=hole_effective)


def spec_from_seed(environment_seed: int, levels: dict[str, float] | None = None) -> ClearanceSpec:
    """Clearance is a deterministic function of environment_seed ONLY - that is what makes an
    environment persistent: no other seed may influence the physical parameters."""
    levels = levels or CLEARANCE_LEVELS_M
    keys = sorted(levels)
    idx = int(hashlib.sha256(("clearance|%d" % int(environment_seed)).encode()).hexdigest()[:8], 16)
    k = keys[idx % len(keys)]
    return spec_from_clearance(levels[k], level=k)


def measure_clearance(spec: ClearanceSpec, backend=None) -> dict:
    """Measure the effective clearance from the SPAWNED collision geometry.

    A backend must implement measure_hole_inner_radius(spec) -> metres and collision_mesh_hash(spec) /
    visual_mesh_hash(spec) -> str.  Nothing is fabricated when it is missing.
    """
    rec = {"status": "BLOCKED", "measured_clearance_m": None,
           "nominal_clearance_m": spec.nominal_clearance_m, "measured_hole_radius_m": None,
           "collision_mesh_hash": None, "visual_mesh_hash": None, "reason": None}
    if backend is None or not hasattr(backend, "measure_hole_inner_radius"):
        rec["reason"] = ("no simulation backend: GPU driver is in NVML driver/library mismatch and the "
                         "USD assets are not on local disk, so the collision geometry cannot be spawned "
                         "or read")
        return rec
    try:
        r_hole = float(backend.measure_hole_inner_radius(spec))
        rec["measured_hole_radius_m"] = r_hole
        rec["measured_clearance_m"] = r_hole - spec.peg_diameter_m / 2.0
        rec["collision_mesh_hash"] = backend.collision_mesh_hash(spec)
        rec["visual_mesh_hash"] = backend.visual_mesh_hash(spec)
        rec["status"] = "MEASURED"
    except BackendUnavailable as e:
        rec["reason"] = str(e)
    return rec


def verify_gap(spec: ClearanceSpec, measured: dict, tol_m: float = 2e-6) -> dict:
    """VERIFIED only when a measured value exists and matches the target within 2 um.

    2 um is the resolution at which the asset diameters are specified (7.986 / 8.100 mm), not a
    convenient tolerance.
    """
    if measured.get("status") != "MEASURED":
        return {"verified": False, "status": "BLOCKED", "target_m": spec.target_clearance_m,
                "measured_m": None, "abs_error_m": None,
                "reason": measured.get("reason") or "clearance was not measured"}
    err = abs(measured["measured_clearance_m"] - spec.target_clearance_m)
    return {"verified": err <= tol_m, "status": "MEASURED", "target_m": spec.target_clearance_m,
            "measured_m": measured["measured_clearance_m"], "abs_error_m": err, "tol_m": tol_m}


def clearance_table() -> dict:
    out = {}
    for name, c in CLEARANCE_LEVELS_M.items():
        s = spec_from_clearance(c, name)
        out[name] = {"target_clearance_m": c, "target_clearance_um": round(c * 1e6, 2),
                     "hole_diameter_effective_m": s.hole_diameter_effective_m,
                     "inner_radius_delta_m": s.inner_radius_delta_m,
                     "inner_radius_delta_um": round(s.inner_radius_delta_m * 1e6, 3),
                     "sub_pixel_vs_1px": bool(abs(s.inner_radius_delta_m) < METRES_PER_PIXEL_AT_TARGET),
                     "spec_hash": s.spec_hash()}
    return out
