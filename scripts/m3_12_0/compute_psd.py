#!/usr/bin/env python3
"""M3.12.0-F Task 4.1 - Welch PSD per episode, per representation, and per phase (insert only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F

OUT = F.OUT
REPRS = ("raw", "demean", "detrend_linear", "diff1")


def main():
    eps = F.load_episodes()
    rep = {"nperseg": F.NPERSEG, "noverlap": F.NOVERLAP, "fs": F.FS,
           "df_hz": F.FS / F.NPERSEG, "bands_hz": [list(b) for b in F.BANDS],
           "phase_segmentation": {
               "approach": "NOT POSSIBLE: only 1/120 episodes has >= nperseg samples",
               "align": "NOT POSSIBLE: 0/120 episodes has >= nperseg samples",
               "insert": "performed: all 120 episodes have >= nperseg samples in insert"},
           "per_phase": {}, "cross_angle": {}}
    store = {}
    phase_use = {"insert": None}
    for pname in ("insert",):
        acc = {}
        for ch in F.OUTPUT_CHANNELS:
            rows = []
            for e in eps:
                x = F.channel(e, ch)[0]
                m = e["phase"] == pname
                seg = x[m]
                if len(seg) < F.NPERSEG:
                    continue
                f, P = F.welch(F.apply_repr(seg, "demean"))
                if f is None:
                    continue
                rows.append(P)
                store["%d|%s|%s|psd" % (int(e["episode_id"]), pname, ch)] = P.astype(np.float32)
                store["%d|%s|%s|psd_f" % (int(e["episode_id"]), pname, ch)] = f.astype(np.float32)
            A = np.asarray(rows)
            acc[ch] = {"f_hz": (f.tolist() if len(rows) else []),
                       "mean": (A.mean(0).tolist() if len(rows) else []),
                       "p05": (np.percentile(A, 5, axis=0).tolist() if len(rows) else []),
                       "p95": (np.percentile(A, 95, axis=0).tolist() if len(rows) else []),
                       "n_episodes": int(len(rows))}
            pf = F.psd_features(f, A.mean(0)) if len(rows) else {}
            acc[ch]["features_mean_psd"] = {k: float(v) for k, v in pf.items()}
            print("%-8s %-20s n=%3d centroid %.3f Hz b0frac %.3f b1frac %.3f"
                  % (pname, ch, len(rows), pf.get("centroid_hz", np.nan),
                     pf.get("b0_frac", np.nan), pf.get("b1_frac", np.nan)), flush=True)
        rep["per_phase"][pname] = acc
    # whole-episode PSD for the input channels (needed for the excitation argument)
    acc = {}
    for i, nm in enumerate(F.INPUT_CHANNELS):
        rows = []
        for e in eps:
            f, P = F.welch(F.apply_repr(e["action_exec"][:, i], "demean"))
            if P is not None:
                rows.append(P)
        A = np.asarray(rows)
        acc[nm] = {"mean": A.mean(0).tolist(), "n": int(len(rows))}
        pf = F.psd_features(f, A.mean(0))
        acc[nm]["features_mean_psd"] = {k: float(v) for k, v in pf.items()}
    rep["inputs"] = {"f_hz": f.tolist(), "per_channel": acc}
    np.savez_compressed(OUT / "results" / "psd_per_episode.npz", **store)
    (OUT / "results" / "psd.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("WROTE", OUT / "results" / "psd.json")


if __name__ == "__main__":
    main()
