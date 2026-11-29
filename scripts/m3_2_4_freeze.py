#!/usr/bin/env python3
"""M3.2.4 Task 1: freeze the 90-episode perturbation dataset as an immutable snapshot.

Writes
  data/m3_2_4/frozen_manifest.json   per-episode hashes, sizes, labels, perturbations
  data/m3_2_4/splits.json            the *existing* 70/10/10 episode split (reused verbatim)
  data/m3_2_4/frozen_episodes.csv    flat table for humans

The split is NOT re-randomised: val/test are whole perturbation groups, exactly as
used by the M3.2.3 acceptance run.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "m3_2_3_perturb"
OUT = ROOT / "data" / "m3_2_4"

VAL_GROUP = "offset_0mm/tilt_5deg"
TEST_GROUP = "offset_3mm/tilt_5deg"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def dir_digest(files: list[Path]) -> str:
    h = hashlib.sha256()
    for p in files:
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    episodes = []
    for offset_dir in sorted(DATA.glob("offset_*mm")):
        for tilt_dir in sorted(offset_dir.glob("tilt_*deg")):
            group = "%s/%s" % (offset_dir.name, tilt_dir.name)
            for ep in sorted(tilt_dir.glob("ep_*")):
                meta_path = ep / "meta.json"
                npz_path = ep / "arrays.npz"
                if not meta_path.is_file() or not npz_path.is_file():
                    raise SystemExit("incomplete episode: %s" % ep)
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                frames = sorted((ep / "rgb").glob("*.jpg"))
                if len(frames) != int(meta["steps"]):
                    raise SystemExit("frame/step mismatch in %s" % ep)
                size = sum(f.stat().st_size for f in ep.rglob("*") if f.is_file())
                pert = meta["perturbation"]
                episodes.append({
                    "episode_id": meta["episode_id"],
                    "group": group,
                    "relative_path": str(ep.relative_to(DATA)),
                    "success": bool(meta["success"]),
                    "steps": int(meta["steps"]),
                    "rgb_frames": len(frames),
                    "bytes": size,
                    "reward_sum": round(float(meta["reward_sum"]), 6),
                    "perturb": {
                        "offset_mm": round(float(pert["offset_norm_mm"]), 6),
                        "offset_vec_m": [round(float(x), 8) for x in pert["offset_vec_m"]],
                        "tilt_deg": round(float(pert["tilt_deg_actual"]), 6),
                        "tilt_axis": [round(float(x), 8) for x in pert["tilt_axis"]],
                        "hole_pos_before": [round(float(x), 8) for x in pert["fixed_pos_before"]],
                        "hole_pos_after": [round(float(x), 8) for x in pert["fixed_pos_after"]],
                        "seed": int(pert["seed"]),
                    },
                    "sha256": {
                        "arrays.npz": sha256_file(npz_path),
                        "meta.json": sha256_file(meta_path),
                        "rgb_frames": dir_digest(frames),
                    },
                    "checkpoint_sha256": meta.get("checkpoint_sha256"),
                })

    if len(episodes) != 90:
        raise SystemExit("expected 90 episodes, found %d" % len(episodes))

    val = [e["episode_id"] for e in episodes if e["group"] == VAL_GROUP]
    test = [e["episode_id"] for e in episodes if e["group"] == TEST_GROUP]
    held = set(val) | set(test)
    train = [e["episode_id"] for e in episodes if e["episode_id"] not in held]
    assert len(train) == 70 and len(val) == 10 and len(test) == 10, (len(train), len(val), len(test))

    split_of = {eid: "train" for eid in train}
    split_of.update({eid: "val" for eid in val})
    split_of.update({eid: "test" for eid in test})
    for e in episodes:
        e["split"] = split_of[e["episode_id"]]

    canonical = json.dumps(
        [{k: e[k] for k in ("episode_id", "group", "relative_path", "success", "steps",
                            "bytes", "sha256", "split")} for e in episodes],
        sort_keys=True,
    )
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_root": str(DATA),
        "episodes": len(episodes),
        "total_bytes": sum(e["bytes"] for e in episodes),
        "total_frames": sum(e["rgb_frames"] for e in episodes),
        "success": sum(int(e["success"]) for e in episodes),
        "success_rate": round(sum(int(e["success"]) for e in episodes) / len(episodes), 4),
        "dataset_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "split_policy": "episode-level, whole perturbation groups held out: "
                        "val=%s test=%s, train=remaining 7 groups" % (VAL_GROUP, TEST_GROUP),
        "split_counts": {"train": len(train), "val": len(val), "test": len(test)},
        "array_keys": ["proprio[T,30]", "action[T,6]", "privileged[T,24]",
                       "reward[T]", "success_step[T]", "terminated[T]", "truncated[T]",
                       "timestamp[T]", "step[T]", "obs_policy[T,19]"],
        "proprio_layout": "joint_pos[7],joint_vel[7],fingertip_quat[4],ee_linvel[3],"
                          "ee_angvel[3],prev_actions[6]",
        "quat_convention": "xyzw",
        "episode_list": episodes,
    }
    (OUT / "frozen_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (OUT / "splits.json").write_text(json.dumps({
        "format_version": 1,
        "policy": manifest["split_policy"],
        "reused_from": "M3.2.3 acceptance.json (not re-randomised)",
        "train": train, "val": val, "test": test,
    }, indent=1), encoding="utf-8")

    with open(OUT / "frozen_episodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["episode_id", "group", "split", "success", "steps", "rgb_frames",
                    "bytes", "reward_sum", "offset_mm", "tilt_deg", "sha256_arrays", "sha256_rgb"])
        for e in episodes:
            w.writerow([e["episode_id"], e["group"], e["split"], int(e["success"]), e["steps"],
                        e["rgb_frames"], e["bytes"], e["reward_sum"],
                        e["perturb"]["offset_mm"], e["perturb"]["tilt_deg"],
                        e["sha256"]["arrays.npz"], e["sha256"]["rgb_frames"]])

    print("FROZEN episodes=%d frames=%d bytes=%d success=%d (%.2f%%)" % (
        manifest["episodes"], manifest["total_frames"], manifest["total_bytes"],
        manifest["success"], 100.0 * manifest["success_rate"]))
    print("dataset_sha256", manifest["dataset_sha256"])
    print("splits train=%d val=%d test=%d" % (len(train), len(val), len(test)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
