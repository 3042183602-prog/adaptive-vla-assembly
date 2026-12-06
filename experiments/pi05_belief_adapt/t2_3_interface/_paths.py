"""Import-path shim: the T2.3 interface reuses T2.1 / T2.2 / T2.2.1 modules in place.

Nothing is copied and no second, incompatible data structure is introduced: this module only makes the
already-tested modules importable when t2_3_interface is used from anywhere (tests, a server run).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # .../experiments/pi05_belief_adapt/t2_3_interface
ADAPT_ROOT = HERE.parent                        # .../experiments/pi05_belief_adapt
RESULT_ROOT = ADAPT_ROOT.parents[1]             # repository root

for _p in (str(ADAPT_ROOT), str(ADAPT_ROOT / "t2_1")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

__all__ = ["HERE", "ADAPT_ROOT", "RESULT_ROOT"]
