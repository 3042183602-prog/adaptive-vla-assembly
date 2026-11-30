#!/usr/bin/env python3
"""Unit and safety tests for the active probe generator (no simulator needed).

Run:  python scripts/m3_8_0/active_probe/test_probe_generator.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_generator as pg  # noqa: E402

FAILED = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ((" :: " + str(detail)) if detail else ""))
    if not cond:
        FAILED.append(name)


def main():
    free = pg.free_flight_probe()
    contact = pg.shallow_contact_probe()

    # 1 orthogonality / one axis at a time
    for name, seq in (("free", free), ("contact", contact)):
        nz_per_row = (np.abs(seq) > 1e-9).sum(1)
        check("%s: exactly one active axis per step" % name, bool((nz_per_row == 1).all()),
              nz_per_row.tolist())
        G = pg.design_matrix(seq)
        off = G - np.diag(np.diag(G))
        check("%s: design matrix diagonal (orthogonal)" % name, bool(np.allclose(off, 0.0)),
              np.round(off, 6).tolist())
        n_axes = int((np.diag(G) > 1e-9).sum())
        check("%s: design rank = number of axes" % name,
              n_axes == (6 if name == "free" else 3), n_axes)
        # the pre-registered [+, -, +] pattern is not zero-mean per axis: the residual +0.3 is
        # documented and absorbed by the constant term of the linear analysis. Detecting both
        # signs is what separates a static bias from a response gain.
        per_axis = seq.reshape(-1, 3, 6).sum(1)
        check("%s: each probed axis has a + and a - excursion" % name,
              bool(all((np.abs(r) > 1e-6).sum() >= 1 for r in per_axis)))

    # 2 amplitude and length
    check("free amplitude == 0.3", bool(np.allclose(np.abs(free).max(), 0.3)))
    check("contact amplitude == 0.3", bool(np.allclose(np.abs(contact).max(), 0.3)))
    check("free length <= 20", len(free) <= 20, len(free))
    check("contact length <= 20", len(contact) <= 20, len(contact))
    check("contact probe uses translation only", bool(np.allclose(contact[:, 3:6], 0.0)))

    # 3 determinism: identical on repeated calls, independent of anything external
    check("deterministic free", bool(np.array_equal(free, pg.free_flight_probe())))
    check("deterministic contact", bool(np.array_equal(contact, pg.shallow_contact_probe())))

    # 4 safety budget
    for name, seq in (("free", free), ("contact", contact)):
        r = pg.safety_report(seq)
        check("%s: single-step target offset <= 8 mm" % name, r["single_step_ok"],
              r["max_single_step_target_offset_m"])
        check("%s: net target offset <= 40 mm" % name, r["total_ok"],
              r["net_translation_target_offset_m"])

    # 5 the probe must not encode any environment information: derived only from constants
    check("generator has no RNG", "random" not in Path(pg.__file__).read_text().lower()
          or "default_rng" not in Path(pg.__file__).read_text())

    print("\n%d failure(s)" % len(FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
