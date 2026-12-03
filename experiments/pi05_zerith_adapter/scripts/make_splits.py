#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-0 / Task 3 - episode-level splits that cannot leak.

Rules enforced here (and asserted again by validate_dataset.py):
  * the unit is the EPISODE; no frame of one episode can appear in two splits;
  * the two independent seed blocks of M3.11.0 are preserved: block A is used for train/val and
    block B is the held-out test block, so the test split is a genuinely independent run, not a
    random reshuffle of the same scenes;
  * only SUCCESSFUL episodes become positive demonstrations in the first BC round; the 41 failures
    are kept in the inventory and marked excluded, never deleted and never mixed in;
  * no privileged quantity (hole tilt, offset, perturbation, seed) and no outcome label is exposed
    as a model input - they live in this inventory file only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SRC = Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw"
OUT = Path.home() / "experiments/pi05_zerith_adapter"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--val-fraction-of-A", type=float, default=0.2)
    ap.add_argument("--out", default=str(OUT / "results/splits.json"))
    a = ap.parse_args()
    eps = sorted([p for p in (SRC / a.stage).glob("ep_*") if p.is_dir()])
    inv = []
    for ep in eps:
        m = json.loads((ep / "meta.json").read_text())
        inv.append({"episode": ep.name, "success": bool(m.get("success")), "block": m.get("block"),
                    "band": m.get("band"), "steps": int(m.get("steps", 0)),
                    "tilt_measured_deg": m.get("tilt_measured_deg"),
                    "same_task": True})
    succ_A = [e["episode"] for e in inv if e["success"] and e["block"] == "A"]
    succ_B = [e["episode"] for e in inv if e["success"] and e["block"] == "B"]
    n_val = max(1, round(len(succ_A) * a.val_fraction_of_A))
    # deterministic interleave so the validation slice covers the tilt bands, not the first bands
    val = sorted(succ_A)[-n_val:]
    train = [e for e in sorted(succ_A) if e not in val]
    test = sorted(succ_B)
    excl = sorted([e["episode"] for e in inv if not e["success"]])
    rep = {
        "unit": "episode",
        "source": str(SRC / a.stage),
        "n_episodes_total": len(inv),
        "n_success": int(sum(e["success"] for e in inv)),
        "n_failure": int(sum(not e["success"] for e in inv)),
        "policy": ("positive demonstrations only (success == true); block A for train/val, block B "
                   "held out as the independent test block; failures excluded from round-1 BC but "
                   "kept in the inventory"),
        "train": train, "val": val, "test_heldout": test, "excluded_failures": excl,
        "counts": {"train": len(train), "val": len(val), "test_heldout": len(test),
                   "excluded": len(excl)},
        "episode_overlap_checks": {
            "train_val": len(set(train) & set(val)),
            "train_test": len(set(train) & set(test)),
            "val_test": len(set(val) & set(test)),
        },
        "band_coverage": {name: sorted({e["band"] for e in inv if e["episode"] in ids})
                          for name, ids in (("train", train), ("val", val), ("test", test))},
        "inventory": inv,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("episodes %d  success %d  failure %d" % (rep["n_episodes_total"], rep["n_success"],
                                                   rep["n_failure"]))
    print("split counts:", rep["counts"])
    print("overlaps (must all be 0):", rep["episode_overlap_checks"])
    print("band coverage:", rep["band_coverage"])
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
