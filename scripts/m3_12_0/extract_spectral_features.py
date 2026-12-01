#!/usr/bin/env python3
"""M3.12.0-F Tasks 3-6 - assemble the per-episode feature vectors for every method.

Feature groups (see configs/m3_12_0/evaluation.yaml):
  static    initial geometric observation (observer angle, spread, band)
  action    action statistics
  time      time-domain dynamic statistics of every output channel
  psd       Welch band powers, centroid, entropy of every output channel
  cross     coherence and closed-loop frequency-response features
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freq_lib as F

OUT = F.OUT


def channel_features(e, ch, repr_kind="demean"):
    x = F.channel(e, ch)[0]
    y = F.apply_repr(x, repr_kind)
    out = {}
    for k, v in F.time_features(y).items():
        out["time_%s_%s" % (ch, k)] = v
    f, P = F.welch(y)
    for k, v in F.psd_features(f, P).items():
        out["psd_%s_%s" % (ch, k)] = v
    return out


def cross_features(e, gates):
    """Coherence and frequency-response features against the two physically dominant inputs."""
    out = {}
    for ci, inn in ((1, "pos_y"), (2, "pos_z"), (0, "pos_x")):
        u = F.apply_repr(e["action_exec"][:, ci], "demean")
        for ch in F.OUTPUT_CHANNELS:
            y = F.apply_repr(F.channel(e, ch)[0], "demean")
            key = "%s->%s" % (inn, ch)
            if key not in gates:
                continue
            f, g2 = F.coherence(u, y)
            for k, v in F.coherence_features(f, g2).items():
                if k.startswith("g2_b"):
                    b = k[-1]
                    if not gates[key].get("identifiable_%s" % b, False):
                        continue
                out["cross_%s_%s" % (key.replace("->", "_"), k)] = v
            f, mag, ph = F.frequency_response(u, y)
            for k, v in F.response_features(f, mag, ph).items():
                if k.startswith("H_b"):
                    b = k.split("_")[1][1:]
                    if not gates[key].get("identifiable_%s" % b, False):
                        continue
                out["cross_%s_%s" % (key.replace("->", "_"), k)] = v
    return out


def main():
    eps = F.load_episodes()
    coh = json.loads((OUT / "results" / "coherence.json").read_text(encoding="utf-8"))
    q = json.loads((OUT / "signal_quality.json").read_text(encoding="utf-8"))
    ident = q["excitation"]["band_identifiable"]
    gates = {}
    for pair, v in coh["pairs"].items():
        g = {}
        for b in v["bands"]:
            # a cross feature is kept only if the band is excited AND the pair is coherent there
            g["identifiable_%s" % b] = bool(ident[b] and v["bands"][b]["mean"] > coh["null_p95"])
        gates[pair] = g
    rows = []
    for e in eps:
        r = {"episode_id": int(e["episode_id"]), "block": e["block"], "band": int(e["band"]),
             "theta_gt": [float(x) for x in e["theta_gt"]]}
        r.update(F.static_features(e))
        r.update(F.action_features(e["action_exec"]))
        for ch in F.OUTPUT_CHANNELS:
            r.update(channel_features(e, ch))
        r.update(cross_features(e, gates))
        rows.append(r)
    OUT.joinpath("spectral_features").mkdir(parents=True, exist_ok=True)
    (OUT / "spectral_features" / "features.json").write_text(json.dumps(rows), encoding="utf-8")
    groups = {"static": "theta_obs_|band$", "action": "^pos_|^rot_", "time": "^time_",
              "psd": "^psd_", "cross": "^cross_"}
    import re
    summary = {}
    for g, pat in groups.items():
        keys = [k for k in rows[0] if re.search(pat, k)]
        summary[g] = len(keys)
    n_cross_pairs = len([k for k in rows[0] if k.startswith("cross_")])
    (OUT / "spectral_features" / "summary.json").write_text(json.dumps(
        {"n_episodes": len(rows), "n_features_total": len(rows[0]) - 4,
         "features_per_group": summary, "cross_features": n_cross_pairs,
         "identifiable_bands": ident,
         "bands_used_for_cross": {k: v for k, v in list(gates.items())[:3]}},
        indent=1), encoding="utf-8")
    print("episodes", len(rows), "total features", len(rows[0]) - 4)
    print("group sizes", summary)
    print("WROTE", OUT / "spectral_features" / "features.json")


if __name__ == "__main__":
    main()
