#!/usr/bin/env python3
"""M3.8.0 active probe - fixed, pre-registered probe action generator.

Design (verbatim from configs/m3_8_0/task3_2_preregistration.yaml):
  * six action axes, probed one at a time, never combined
  * amplitude +-0.3 action units (translation = 0.02 m/unit, rotation = 0.097 rad/unit)
  * three steps per axis, sign pattern [+, -, +] so each axis is zero-mean inside the probe
  * free-flight probe  : all six axes            -> 18 steps  (<= 20)
  * shallow-contact probe: translation only      ->  9 steps  (no rotation while in contact)
  * the sequence is a pure function of the axis list and the amplitude: it cannot depend on the
    environment, on the observation, or on any previous prediction error.
"""
from __future__ import annotations

import numpy as np

AMPLITUDE = 0.3
SIGN_PATTERN = (1.0, -1.0, 1.0)
AXIS_NAMES = ("tx", "ty", "tz", "rx", "ry", "rz")
POS_SCALE = 0.02
ROT_SCALE = 0.097
MAX_STEPS = 20


def probe_sequence(axes=(0, 1, 2, 3, 4, 5), amplitude=AMPLITUDE):
    """return (n_steps, 6) array of probe actions; step k probes axes[k // 3] with sign[k % 3]."""
    steps = []
    for ax in axes:
        for sgn in SIGN_PATTERN:
            a = np.zeros(6, dtype=np.float32)
            a[ax] = sgn * amplitude
            steps.append(a)
    seq = np.stack(steps)
    if len(seq) > MAX_STEPS:
        raise ValueError("probe length %d exceeds the pre-registered maximum %d"
                         % (len(seq), MAX_STEPS))
    return seq


def free_flight_probe():
    return probe_sequence(axes=(0, 1, 2, 3, 4, 5))


def shallow_contact_probe():
    return probe_sequence(axes=(0, 1, 2))


def design_matrix(seq):
    """Gram matrix of the probe design; a diagonal matrix means perfectly orthogonal axes."""
    return seq.T @ seq


def safety_report(seq):
    """commanded-offset budget (NOT achieved motion), compared with the pre-registered bounds."""
    # max single-step commanded offset and the NET offset over the whole probe. The pre-registered
    # 40 mm bound applies to the ACHIEVED displacement, which the collector monitors online; the
    # net commanded offset is reported here for completeness.
    per_axis = seq.reshape(-1, 3, 6).sum(1) if len(seq) % 3 == 0 else seq.sum(0, keepdims=True)
    net_translation_m = float(np.abs(per_axis[:, 0:3]).sum() * POS_SCALE)
    net_rotation_rad = float(np.abs(per_axis[:, 3:6]).sum() * ROT_SCALE)
    gross_translation_m = float(np.abs(seq[:, 0:3]).sum() * POS_SCALE)
    max_single_step_m = float(np.abs(seq).max() * POS_SCALE)
    return {"n_steps": int(len(seq)),
            "max_single_step_target_offset_m": max_single_step_m,
            "net_translation_target_offset_m": net_translation_m,
            "net_rotation_target_rad": net_rotation_rad,
            "gross_translation_target_offset_m": gross_translation_m,
            "single_step_bound_m": 0.008, "total_bound_m": 0.040,
            "single_step_ok": max_single_step_m <= 0.008,
            "total_ok": net_translation_m <= 0.040,
            "note": ("the action is a POSITION TARGET offset; these are commanded offsets, not the "
                     "achieved motion")}


def describe(seq):
    rows = []
    for k, a in enumerate(seq):
        nz = np.nonzero(np.abs(a) > 1e-9)[0]
        rows.append({"step": k, "axis": AXIS_NAMES[int(nz[0])] if len(nz) else "none",
                     "value": float(a[nz[0]]) if len(nz) else 0.0,
                     "action": [float(x) for x in a]})
    return rows


if __name__ == "__main__":
    import json
    for name, fn in (("free_flight", free_flight_probe), ("shallow_contact", shallow_contact_probe)):
        seq = fn()
        print("== %s: %d steps" % (name, len(seq)))
        print("   Gram matrix diagonal:", np.diag(design_matrix(seq)).tolist())
        print("   safety:", json.dumps(safety_report(seq)))
        print("   sequence:", [r["axis"] + ("+" if r["value"] > 0 else "-") for r in describe(seq)])
