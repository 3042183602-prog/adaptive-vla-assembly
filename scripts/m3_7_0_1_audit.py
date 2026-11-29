#!/usr/bin/env python3
"""M3.7.0.1 audit: frozen assets, action semantics, Z-bias direction, seed history.

Four independent checks, each of which must pass before the constant-bias experiment is allowed
to run:

  assets     SHA-256 of every frozen artefact (VLA-BC, PPO player, innovation predictor)
  semantics  the ACTUAL action pipeline of the Isaac Lab Factory PegInsert task, quoted from the
             installed source with file:line references, plus the derived statement about which
             sign of action[2] moves the TCP up and which moves it down
  direction   a physical probe: does +0.153 on action[2] move the peg down (toward the hole) or
             up?  Two independent probes are used: a pure kinematic one (no policy, scripted
             Z-only action) and one through the exact code path of the bias arm at the L1 state
  seeds      which seeds have already been consumed by any previous milestone on this host

Nothing here trains or modifies a policy, and nothing here writes into a formal data directory.

Usage
  python scripts/m3_7_0_1_audit.py --mode assets
  python scripts/m3_7_0_1_audit.py --mode semantics
  python scripts/m3_7_0_1_audit.py --mode seeds
  python scripts/m3_7_0_1_audit.py --mode direction --python ~/IsaacLab/env_isaaclab/bin/python
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "scripts" / "m3_3_eval.py"
OUT = ROOT / "data" / "m3_7_0_1"
AUDIT = OUT / "audit"

VLA_BC_SHA256 = "0e786590542e0730aca76bf04b1f6aff15dbed270fce26cff0e7f4f492a77d51"
PPO_SHA256 = "6c0a36020f2fd553cc709a1ab69312f786e0d377c34b13e9d3e6038add61b124"
PREDICTOR_SHA16 = "0d8c5382832423cb"

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="all",
                choices=["assets", "semantics", "direction", "seeds", "all"])
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--ckpt-dir", default=str(ROOT / "models" / "m3_3_2"))
ap.add_argument("--ppo-ckpt", default=str(Path.home() / "IsaacLab" / "logs" / "rl_games" / "Factory"
                                          / "2026-11-27_19-38-27" / "nn" / "Factory.pth"))
ap.add_argument("--predictor", default=str(ROOT / "models" / "innovation" / "m3_2_4"
                                          / "armC_seed2" / "ckpt.pt"))
ap.add_argument("--isaaclab-root", default=str(Path.home() / "IsaacLab"))
ap.add_argument("--gain", default="1.15")
ap.add_argument("--probe-scene", default="0:0")
ap.add_argument("--probe-seed", type=int, default=425)
ap.add_argument("--probe-bias", type=float, default=0.153)
ap.add_argument("--probe-hold-steps", type=int, default=10)
ap.add_argument("--probe-run-steps", type=int, default=15)
ap.add_argument("--vlm", default="~/models/Qwen3-VL-4B-Instruct")
ap.add_argument("--agent-cfg", default="~/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib"
                                        "/factory/agents/rl_games_ppo_cfg.yaml")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()


def log(*xs):
    print(*xs, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(name, obj):
    AUDIT.mkdir(parents=True, exist_ok=True)
    p = AUDIT / name
    p.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    log("WROTE " + str(p))
    return p


# --------------------------------------------------------------------------- 1. assets
def check_assets():
    res = {}
    ckpt = Path(args.ckpt_dir) / "final_policy" / "ckpt.pt"
    if not ckpt.exists():
        raise SystemExit("frozen VLA-BC checkpoint missing: %s" % ckpt)
    got = sha256(ckpt)
    res["vla_bc"] = {"path": str(ckpt), "sha256": got, "expected": VLA_BC_SHA256,
                     "ok": got == VLA_BC_SHA256}
    twin = Path(args.ckpt_dir).parent / "m3_3_1" / "bc" / "ckpt.pt"
    if twin.exists():
        t = sha256(twin)
        res["vla_bc_twin"] = {"path": str(twin), "sha256": t, "ok": t == VLA_BC_SHA256}
    ppo = Path(os.path.expanduser(args.ppo_ckpt))
    if ppo.exists():
        p = sha256(ppo)
        res["ppo"] = {"path": str(ppo), "sha256": p, "expected": PPO_SHA256,
                      "ok": p == PPO_SHA256}
    else:
        res["ppo"] = {"path": str(ppo), "ok": None, "note": "not found on this host"}
    pred = Path(args.predictor)
    if pred.exists():
        h = hashlib.sha256(pred.read_bytes()).hexdigest()
        res["innovation_predictor"] = {"path": str(pred), "sha256_16": h[:16],
                                       "expected_sha16": PREDICTOR_SHA16,
                                       "ok": h[:16].startswith(PREDICTOR_SHA16),
                                       "note": "frozen but NOT used by any arm of M3.7.0.1"}
    bad = [k for k, v in res.items() if v.get("ok") is False]
    res["_verdict"] = "PASS" if not bad else ("FAIL:" + ",".join(bad))
    dump("AUDIT_ASSETS.json", res)
    for k, v in res.items():
        if k.startswith("_"):
            continue
        log("ASSET %-20s ok=%s sha=%s" % (k, v.get("ok"), str(v.get("sha256")
                                                              or v.get("sha256_16"))[:16]))
    if bad:
        raise SystemExit("asset audit failed: %s" % bad)
    return res


# ------------------------------------------------------------------------ 2. semantics
GLOBS = [
    "source/isaaclab_tasks/isaaclab_tasks/contrib/factory/factory_env.py",
    "source/isaaclab_tasks/isaaclab_tasks/contrib/factory/factory_env_cfg.py",
]


def grab(text, pattern, flags=0):
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if re.search(pattern, line, flags):
            out.append({"line": i, "text": line.rstrip()})
    return out


def check_semantics():
    root = Path(args.isaaclab_root)
    res = {"isaaclab_root": str(root), "sources": {}}
    env_py = root / GLOBS[0]
    cfg_py = root / GLOBS[1]
    if not env_py.exists() or not cfg_py.exists():
        raise SystemExit("Isaac Lab factory sources not found under %s" % root)
    etxt = env_py.read_text(encoding="utf-8", errors="ignore")
    ctxt = cfg_py.read_text(encoding="utf-8", errors="ignore")
    res["sources"]["env"] = {"path": str(env_py), "sha256": sha256(env_py)}
    res["sources"]["cfg"] = {"path": str(cfg_py), "sha256": sha256(cfg_py)}

    thr = re.search(r"pos_action_threshold\s*=\s*\[([^\]]+)\]", ctxt)
    rthr = re.search(r"rot_action_threshold\s*=\s*\[([^\]]+)\]", ctxt)
    bounds = re.search(r"pos_action_bounds\s*=\s*\[([^\]]+)\]", ctxt)
    ema = re.search(r"ema_factor\s*=\s*([0-9.]+)", ctxt)
    res["pos_action_threshold_m"] = ([float(x) for x in thr.group(1).split(",")] if thr else None)
    res["rot_action_threshold_rad"] = ([float(x) for x in rthr.group(1).split(",")] if rthr else None)
    res["pos_action_bounds_m"] = ([float(x) for x in bounds.group(1).split(",")] if bounds else None)
    res["ema_factor"] = float(ema.group(1)) if ema else None
    res["ema_line"] = grab(ctxt, r"ema_factor")
    res["pos_threshold_line"] = grab(ctxt, r"pos_action_threshold|pos_action_bounds")
    # the two lines that decide the sign of action[2]
    res["action_to_target"] = grab(etxt, r"pos_actions = .*pos_threshold")
    res["target_assembly"] = grab(etxt, r"ctrl_target_fingertip_midpoint_pos = self\.fingertip"
                                       r"|ctrl_target_fingertip_midpoint_pos = fixed_pos_action_frame"
                                       r"|pos_error_clipped = torch\.clip")
    res["ema_application"] = grab(etxt, r"self\.actions = self\.ema_factor")
    res["prev_actions_line"] = grab(etxt, r"self\.prev_actions = self\.actions\.clone\(\)")
    res["frame"] = grab(etxt, r"self\.fingertip_midpoint_pos = |self\.fixed_pos = ")

    # derived statement (arithmetic only, no empirical claim)
    thr_z = res["pos_action_threshold_m"][2] if res["pos_action_threshold_m"] else None
    res["derived"] = {
        "action_index_translation": [0, 1, 2],
        "action_index_rotation_axis_angle": [3, 4, 5],
        "z_channel_index": 2,
        "metres_per_action_unit": thr_z,
        "target_is_world_frame": True,
        "world_z_points_up": True,
        "statement": (
            "ctrl_target_fingertip_midpoint_pos = fingertip_midpoint_pos + action[0:3] * "
            "pos_action_threshold, both in the world frame, so a POSITIVE action[2] raises the "
            "TCP target by 0.02 m per unit and a NEGATIVE action[2] lowers it. "
            "Since obs_policy[2] = fingertip_midpoint_pos[2] - fixed_pos[2] (peg tip frame) and "
            "the L1 gate requires that value to be > 8 mm, descending into the hole DECREASES "
            "obs_policy[2], i.e. it corresponds to a NEGATIVE action[2]."),
        "expected_sign_of_plus_bias": "up (less downward command)",
    }
    dump("AUDIT_ACTION_SEMANTICS.json", res)
    log("SEMANTICS pos_threshold=%s rot_threshold=%s bounds=%s ema=%s"
        % (res["pos_action_threshold_m"], res["rot_action_threshold_rad"],
           res["pos_action_bounds_m"], res["ema_factor"]))
    for row in res["action_to_target"] + res["target_assembly"]:
        log("  env.py:%d  %s" % (row["line"], row["text"].strip()))
    return res


# ------------------------------------------------------------------------ 3. direction
def eval_cmd(extra, tag):
    cmd = [args.python, str(EVAL), "--policies", "bc", "--out", str(OUT / "raw"),
           "--gain-sweep", args.gain, "--tag", tag, "--ckpt-dir", str(ROOT / "data" / "m3_7_0_1"
                                                                     / "ckpt_link")]
    if args.vlm:
        cmd += ["--vlm", os.path.expanduser(args.vlm)]
    if args.agent_cfg:
        cmd += ["--agent-cfg", os.path.expanduser(args.agent_cfg)]
    if args.ppo_ckpt:
        cmd += ["--ppo-ckpt", os.path.expanduser(args.ppo_ckpt)]
    return cmd + extra


def run(cmd, tag):
    logfile = OUT / "logs" / ("probe_%s.log" % tag)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        log("DRY-RUN " + " ".join(cmd))
        return
    log("RUN " + " ".join(cmd))
    with open(logfile, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = logfile.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-15:]
        log("\n".join(tail))
        raise SystemExit("probe failed (%d): %s" % (proc.returncode, logfile))
    for line in logfile.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-3:]:
        log("   " + line)


def check_direction():
    """Two probes. Returns a dict with the verdict on the sign of action[2]."""
    import numpy as np

    AUDIT.mkdir(parents=True, exist_ok=True)
    # the evaluator expects <dir>/bc/ckpt.pt
    link = OUT / "ckpt_link" / "bc"
    link.mkdir(parents=True, exist_ok=True)
    final = Path(args.ckpt_dir) / "final_policy" / "ckpt.pt"
    tgt = link / "ckpt.pt"
    if not tgt.exists():
        tgt.symlink_to(final.resolve())
    if sha256(tgt) != VLA_BC_SHA256:
        raise SystemExit("symlinked probe checkpoint differs from the frozen artefact")

    scenes = args.probe_scene
    res = {"gain": args.gain, "probe_seed": args.probe_seed, "bias": args.probe_bias,
           "kinematic": {}, "in_window": {}}

    # ---- probe 1: pure kinematics, no policy ----
    for label, delta in (("zero", 0.0), ("plus", args.probe_bias), ("minus", -args.probe_bias)):
        tag = "m3701_probe_kin_%s" % label
        run(eval_cmd(["--arm", "probe", "--groups", scenes,
                      "--seeds", str(args.probe_seed),
                      "--probe-hold-steps", str(args.probe_hold_steps),
                      "--probe-delta", "%.6f" % delta,
                      "--probe-z-delta", "%.6f" % delta,
                      "--max-steps", str(args.probe_hold_steps + args.probe_run_steps + 1)],
                     tag), tag)
        d = OUT / "raw" / tag / "bc" / ("xy%02dmm_tilt%02ddeg"
                                        % tuple(int(x) for x in scenes.split(":"))) / (
            "seed_%d_gain%s" % (args.probe_seed, args.gain))
        z = np.load(d / "arrays.npz")
        rel = np.asarray(z["rel_xyz"], dtype=np.float64) * 1000.0
        h = int(args.probe_hold_steps)
        res["kinematic"][label] = {
            "delta": delta,
            "z_at_hold_mm": float(rel[h - 1, 2]),
            "z_end_mm": float(rel[-1, 2]),
            "dz_mm": float(rel[-1, 2] - rel[h - 1, 2]),
            "dxy_mm": float(np.linalg.norm(rel[-1, :2] - rel[h - 1, :2])),
            "steps": int(len(rel)),
        }
        log("KINEMATIC %-5s delta=%+.3f  dz=%+8.3f mm  dxy=%6.3f mm"
            % (label, delta, res["kinematic"][label]["dz_mm"],
               res["kinematic"][label]["dxy_mm"]))

    # ---- probe 2: the exact bias-arm code path at the L1 state ----
    for label, bias in (("zero", 0.0), ("plus", args.probe_bias), ("minus", -args.probe_bias)):
        tag = "m3701_probe_win_%s" % label
        run(eval_cmd(["--arm", "bias", "--groups", scenes,
                      "--seeds", str(args.probe_seed),
                      "--z-bias", "%.6f" % bias,
                      "--l1-takeover-steps", str(args.probe_run_steps),
                      "--stop-after-window", "--max-steps", "220",
                      "--probe-z-delta", "%.6f" % bias], tag), tag)
        d = OUT / "raw" / tag / "bc" / ("xy%02dmm_tilt%02ddeg"
                                        % tuple(int(x) for x in scenes.split(":"))) / (
            "seed_%d_gain%s" % (args.probe_seed, args.gain))
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        zt = np.load(d / "arrays.npz")
        rel = np.asarray(zt["rel_xyz"], dtype=np.float64) * 1000.0
        K = int(meta["l1_window_start"])
        n = int(meta["bias_steps_executed"])
        res["in_window"][label] = {
            "bias": bias, "l1_step": K, "bias_steps": n,
            "z_at_l1_mm": (float(rel[K, 2]) if K >= 0 else None),
            "dz_window_mm": (float(rel[K + n, 2] - rel[K, 2]) if (K >= 0 and K + n <= len(rel) - 1)
                             else None),
            "dxy_window_mm": (float(np.linalg.norm(rel[K + n, :2] - rel[K, :2]))
                              if (K >= 0 and K + n <= len(rel) - 1) else None),
            "n_rows": int(len(rel)),
            "dz_after_window_plus_bc_mm": (float(rel[-1, 2] - rel[K, 2]) if K >= 0 else None),
        }
        log("IN-WINDOW %-5s bias=%+.3f  L1=%d n=%d  dz=%+8.3f mm"
            % (label, bias, K, n,
               res["in_window"][label]["dz_window_mm"]
               if res["in_window"][label]["dz_window_mm"] is not None else float("nan")))

    kin = res["kinematic"]
    win = res["in_window"]
    res["slope_z_mm_per_action_unit"] = (
        (kin["plus"]["dz_mm"] - kin["minus"]["dz_mm"]) / (2.0 * args.probe_bias)
        if args.probe_bias else None)
    res["kinematic_sign"] = ("POSITIVE_action2_raises_TCP" if kin["plus"]["dz_mm"] > kin["zero"]["dz_mm"]
                             else "POSITIVE_action2_lowers_TCP")
    win_ok = (win["plus"]["dz_window_mm"] is not None
              and win["zero"]["dz_window_mm"] is not None)
    res["in_window_sign"] = (
        ("plus_bias_descends_more" if win["plus"]["dz_window_mm"] < win["zero"]["dz_window_mm"]
         else "plus_bias_descends_less") if win_ok else "undetermined")
    consistent = (res["kinematic_sign"] == "POSITIVE_action2_raises_TCP")
    res["_verdict"] = ("CONSISTENT_WITH_SOURCE: +0.153 raises the Z target (i.e. it is NOT a stronger "
                       "downward press)" if consistent else
                       "CONTRADICTS_SOURCE: the physical probe disagrees with the code reading; "
                       "stop and report, do not flip the sign")
    dump("AUDIT_DIRECTION.json", res)
    log("DIRECTION " + res["_verdict"])
    log("  kinematic slope = %s mm per action unit" % res["slope_z_mm_per_action_unit"])
    log("  in-window: %s" % res["in_window_sign"])
    return res


# ---------------------------------------------------------------------------- 4. seeds
def check_seeds():
    pat = re.compile(r"seed_(\d+)")
    roots = [ROOT / "data", ROOT / "coordination", ROOT / "configs", ROOT / "docs"]
    hits = {}
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*"):
            if p.is_dir():
                m = pat.search(p.name)
                if m:
                    hits.setdefault(int(m.group(1)), []).append(str(p.relative_to(ROOT)))
            elif p.suffix in (".json", ".csv", ".md", ".yaml", ".yml"):
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                for key in ('"seed"', '"seeds"', '"control"', '"treatment"', '"control_seeds"',
                            '"treatment_seeds"', '"pilot_seeds"'):
                    for m in re.finditer(re.escape(key) + r"\s*:\s*([0-9,\s\[\]]+)", txt):
                        for num in re.findall(r"\d+", m.group(1)):
                            hits.setdefault(int(num), []).append(str(p.relative_to(ROOT)))
    candidates = {"formal": list(range(400, 410)), "pilot": [410, 411],
                  "probe": [425, 426], "replacement_pool": list(range(415, 425))}
    used = set(hits)
    res = {"candidate_sets": candidates,
           "already_used": {str(k): sorted(set(v))[:6] for k, v in sorted(hits.items())},
           "n_used_seed_values": len(used),
           "conflicts": {},
           "clear": True}
    for name, seeds in candidates.items():
        bad = [s for s in seeds if s in used]
        res["conflicts"][name] = bad
        if bad:
            res["clear"] = False
    res["_verdict"] = "CLEAR" if res["clear"] else "CONFLICT"
    dump("AUDIT_SEEDS.json", res)
    log("SEEDS used values: %s" % sorted(used))
    log("SEEDS conflicts: %s" % res["conflicts"])
    log("SEEDS " + res["_verdict"])
    return res


if __name__ == "__main__":
    if args.mode in ("assets", "all"):
        check_assets()
    if args.mode in ("semantics", "all"):
        check_semantics()
    if args.mode in ("seeds", "all"):
        check_seeds()
    if args.mode == "direction":
        check_direction()
    log("AUDIT_DONE mode=%s" % args.mode)
