"""Read-only inspection of the M3.11.0 raw episodes (successes and failures).

Nothing is written next to the source data: this script only prints what is really inside
data/m3_11_0/raw/formal/ep_*/ so that the T0 conversion can be based on observed facts.
"""
import json
import pathlib

import numpy as np

RAW = pathlib.Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw/formal"
MAN = json.load(open(RAW.parent / "manifest_formal.json"))
eps = MAN["episodes"]

succ = [e for e in eps if e["success"]]
fail = [e for e in eps if not e["success"]]
print("planned", MAN["episodes_planned"], "n_episodes", MAN["n_episodes"], "success", len(succ), "fail", len(fail))
print("aborts", MAN["aborts"])

d0 = RAW / f"ep_{eps[0]['episode_index']:03d}"
meta0 = json.load(open(d0 / "meta.json"))
print("\nmeta.json top-level keys:", list(meta0.keys()))


def dump(idx, label):
    d = RAW / f"ep_{idx:03d}"
    meta = json.load(open(d / "meta.json"))
    z = np.load(d / "arrays.npz")
    print("=" * 100)
    print(label, "ep", idx)
    print(" meta keys:", list(meta.keys()))
    for k in ("band", "block", "tilt_measured_deg", "offset_mm_requested", "steps", "success", "abort_reason",
              "phase_counts", "seed", "scene_seed", "env_seed", "task", "perturbation"):
        if k in meta:
            print(f"  meta[{k}] = {json.dumps(meta[k], default=str)[:300]}")
    print("  arrays:", {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
    print("  phase uniq:", dict(zip(*np.unique(z["phase"], return_counts=True))))
    print("  wall_ts[:3]", z["wall_ts"][:3], "dt mean", float(np.diff(z["wall_ts"]).mean()))
    print("  success array uniq:", np.unique(z["success"]))
    for sub in ("rgb", "depth"):
        p = d / sub
        if p.is_dir():
            for c in sorted(x for x in p.iterdir() if x.is_dir()):
                print(f"  {sub}/{c.name}: {len(list(c.glob('*')))} files")
    return meta, z


m_f, z_f = dump(fail[0]["episode_index"], "FAIL")
m_s, z_s = dump(succ[0]["episode_index"], "SUCC")

# do all failed episodes have complete data?
print("=" * 100)
bad = []
for e in fail:
    d = RAW / f"ep_{e['episode_index']:03d}"
    ok = (d / "arrays.npz").is_file() and (d / "meta.json").is_file()
    if not ok:
        bad.append((e["episode_index"], "missing npz/meta"))
        continue
    z = np.load(d / "arrays.npz")
    n = len(z["step"])
    for sub in ("rgb", "depth"):
        for cam in ("cam_a", "cam_b"):
            p = d / sub / cam
            if not p.is_dir() or len(list(p.glob("*.png"))) != n:
                bad.append((e["episode_index"], f"{sub}/{cam} {len(list(p.glob('*.png'))) if p.is_dir() else 0} != {n}"))
print("failed episodes with structural problems:", bad if bad else "NONE")
