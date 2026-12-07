#!/usr/bin/env python3
"""M3.13 / T4 - minimal reproduction of the renderer BLOCKER on m361-lab.

Two facts, each one command away:

  (1) The only working camera renderer on this host is isaaclab_newton's NewtonWarpRenderer,
      and it hard-requires Newton physics: newton_warp_renderer.py calls
      NewtonManager.get_model() / NewtonManager.get_state() and therefore cannot run under the
      PhysX backend (RTX, the alternative, fails at the driver/NVML boundary on this host).

  (2) The official Factory PegInsert task spawns its hole fixture as an Articulation whose
      PhysicsArticulationRootAPI is authored ON a PhysicsFixedJoint.  Newton's USD importer
      counts that as ZERO articulations, so isaaclab_newton's ArticulationView cannot resolve
      it and gym.make() raises
          KeyError: No articulations matching pattern
                    '/World/envs/env_*/FixedAsset/forge_hole_8mm/FixedJoint'

This script reproduces (2) WITHOUT the Isaac app (a few seconds, no GPU GUI), by parsing the
real USD assets with Newton directly.  The full-app reproduction is probe_newton_factory.py.

    python repro_hole_articulation.py [--out results/.../repro_hole_articulation.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

FACTORY = Path("/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/"
               "Assets/Isaac/6.0/Isaac/IsaacLab/Factory")
ASSETS = {
    "hole_8mm": FACTORY / "factory_hole_8mm.usd",
    "peg_8mm": FACTORY / "factory_peg_8mm.usd",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import newton
    from newton._src.utils.import_usd import parse_usd

    out = {"newton_version": getattr(newton, "__version__", "unknown"), "assets": {}}
    for name, path in ASSETS.items():
        b = newton.ModelBuilder()
        parse_usd(b, str(path))
        m = b.finalize()
        out["assets"][name] = {
            "usd": str(path),
            "exists": path.exists(),
            "n_articulations": int(m.articulation_count),
            "n_bodies": int(m.body_count),
            "n_joints": int(m.joint_count),
            "articulation_label": [str(x) for x in list(m.articulation_label)],
            "joint_type": ([int(x) for x in list(m.joint_type.numpy())] if m.joint_count else []),
            "body_label": [str(x) for x in list(m.body_label)],
        }
    hole = out["assets"]["hole_8mm"]
    peg = out["assets"]["peg_8mm"]
    out["verdict"] = {
        "hole_parses_as_articulation": hole["n_articulations"] > 0,
        "peg_parses_as_articulation": peg["n_articulations"] > 0,
        "blocked_reason": (
            "the Factory hole USD roots its body on a PhysicsFixedJoint carrying "
            "PhysicsArticulationRootAPI; Newton drops FIXED-rooted bodies, so the hole yields 0 "
            "articulations while IsaacLab's factory_env constructs it as an Articulation "
            "(Articulation(self.cfg_task.fixed_asset)) with an ArticulationView lookup that then "
            "has nothing to bind to"),
        "consequence": (
            "IsaacContrib-Factory-PegInsert-Direct cannot be instantiated under Newton physics, "
            "so the NewtonWarpRenderer cannot render it, so no camera image of THIS task can be "
            "produced on this host"),
    }
    print(json.dumps(out, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0 if (not out["verdict"]["hole_parses_as_articulation"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
