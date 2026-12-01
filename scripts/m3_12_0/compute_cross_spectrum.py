#!/usr/bin/env python3
"""M3.12.0-F Task 4.2 - cross power spectrum S_uy between the applied action and each response."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F

OUT = F.OUT


def main():
    eps = F.load_episodes()
    rep = {"note": "S_uy is complex; magnitude and the corresponding PSDs are reported. The "
                   "closed-loop caveat in the pre-registration applies.",
           "pairs": {}}
    store = {}
    for ci, inn in enumerate(F.INPUT_CHANNELS):
        for ch in F.OUTPUT_CHANNELS:
            mags, cohs = [], []
            for e in eps:
                u = F.apply_repr(e["action_exec"][:, ci], "demean")
                y = F.apply_repr(F.channel(e, ch)[0], "demean")
                out = F.csd(u, y)
                if out is None:
                    continue
                f, Suy, Suu, Syy = out
                mags.append(np.log10(np.abs(Suy) + 1e-30))
            if not mags:
                continue
            A = np.asarray(mags)
            rep["pairs"]["%s->%s" % (inn, ch)] = {
                "f_hz": f.tolist(), "log_mag_mean": A.mean(0).tolist(),
                "log_mag_sd": A.std(0).tolist(), "n": int(len(A))}
            store["%s->%s" % (inn, ch)] = A.astype(np.float32)
    np.savez_compressed(OUT / "results" / "cross_spectrum.npz", **store)
    (OUT / "results" / "cross_spectrum.json").write_text(json.dumps(rep, indent=1),
                                                         encoding="utf-8")
    print("cross-spectrum pairs:", len(rep["pairs"]))
    print("WROTE", OUT / "results" / "cross_spectrum.json")


if __name__ == "__main__":
    main()
