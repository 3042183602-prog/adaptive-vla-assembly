#!/usr/bin/env python3
"""M3.12.0-F Task 4.4 - closed-loop action-to-outcome frequency response H(f) = S_yu / S_uu.

This is a CLOSED-LOOP relation, not a plant transfer function: the action comes from a feedback
policy, so H(f) mixes the environment with the controller.  The script therefore reports, for every
pair and band, both the gain and the input excitation, and marks bands without excitation
unidentifiable instead of interpreting them.
"""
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
    q = json.loads((OUT / "signal_quality.json").read_text(encoding="utf-8"))
    identifiable = q["excitation"]["band_identifiable"]
    rep = {"caveat": "closed-loop relation, NOT a plant transfer function",
           "band_identifiable": identifiable, "pairs": {}}
    for ci, inn in enumerate(F.INPUT_CHANNELS):
        for ch in F.OUTPUT_CHANNELS:
            rows_mag, rows_ph = [], []
            for e in eps:
                u = F.apply_repr(e["action_exec"][:, ci], "demean")
                y = F.apply_repr(F.channel(e, ch)[0], "demean")
                f, mag, ph = F.frequency_response(u, y)
                if mag is None:
                    continue
                rows_mag.append(mag); rows_ph.append(ph)
            if not rows_mag:
                continue
            M = np.asarray(rows_mag); Ph = np.asarray(rows_ph)
            bands = {}
            for k, mk in enumerate(F.band_masks(f)):
                if not mk.any():
                    continue
                gm = np.log10(np.maximum(M[:, mk].mean(1), 1e-30))
                z = np.exp(1j * np.deg2rad(Ph[:, mk].mean(1)))
                bands[str(k)] = {"gain_log_mean": float(gm.mean()),
                                 "gain_log_sd": float(gm.std()),
                                 "phase_deg_circular_mean": float(np.degrees(np.angle(z.mean()))),
                                 "phase_deg_resultant_length": float(np.abs(z.mean())),
                                 "identifiable": bool(identifiable[str(k)])}
            rep["pairs"]["%s->%s" % (inn, ch)] = {"f_hz": f.tolist(), "bands": bands,
                                                 "n": int(len(M))}
    (OUT / "results" / "frequency_response.json").write_text(json.dumps(rep, indent=1),
                                                            encoding="utf-8")
    nid = sum(1 for v in rep["pairs"].values() for b in v["bands"].values() if b["identifiable"])
    print("pairs %d, identifiable (pair, band) cells: %d" % (len(rep["pairs"]), nid))
    print("bands identifiable:", identifiable)
    print("WROTE", OUT / "results" / "frequency_response.json")


if __name__ == "__main__":
    main()
