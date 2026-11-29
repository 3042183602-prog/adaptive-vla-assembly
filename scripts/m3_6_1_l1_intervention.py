#!/usr/bin/env python3
"""M3.6.1 - L1 early-intervention effectiveness test (control vs 15-step frozen-PPO window).

Runs entirely through the already-verified closed-loop evaluator
scripts/m3_3_eval.py (one Isaac Sim instance, serial, no re-implementation of the
observation / action / physics chain). This file only:

  1. verifies the SHA-256 of every frozen asset before doing anything,
  2. fixes the seed -> arm assignment for the two scenes (seeds 300-319, 10+10),
  3. runs the mechanism pilot (4 episodes) and gates on it,
  4. runs the formal 40 episodes only if the pilot passed,
  5. computes the per-scene paired statistics with a stratified bootstrap CI.

Nothing here trains, fine-tunes or modifies any policy. The L1 detector, the action
semantics, the EMA and the success criterion are untouched.

Usage (on the Isaac Lab host):
    python scripts/m3_6_1_l1_intervention.py --mode all \
        --ckpt-dir models/m3_3_2 --gain-sweep 1.15 \
        --ppo-ckpt ~/IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "scripts" / "m3_3_eval.py"
OUT = ROOT / "data" / "m3_6_1"

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="all",
                choices=["pilot", "gate", "formal", "all", "analyze"],
                help="pilot = run the 4 mechanism episodes; gate = re-evaluate the 9 pilot "
                     "checks on existing pilot output only; formal = 40 episodes; all = pilot "
                     "then formal; analyze = statistics on existing output")
ap.add_argument("--python", default=sys.executable, help="interpreter that has Isaac Lab")
ap.add_argument("--ckpt-dir", default=str(ROOT / "models" / "m3_3_2"))
ap.add_argument("--gain-sweep", default="1.15")
ap.add_argument("--ppo-ckpt", default="")
ap.add_argument("--agent-cfg", default="")
ap.add_argument("--vlm", default="")
ap.add_argument("--predictor", default="")
ap.add_argument("--scenes", default="0:0,3:3")
ap.add_argument("--l1-takeover-steps", type=int, default=15)
ap.add_argument("--control-seeds", type=int, default=10)
ap.add_argument("--treatment-seeds", type=int, default=10)
ap.add_argument("--assignment-seed", type=int, default=20261129)
ap.add_argument("--bootstrap", type=int, default=10000)
ap.add_argument("--bootstrap-seed", type=int, default=7)
ap.add_argument("--dry-run", action="store_true", help="print the exact commands, run nothing")
args = ap.parse_args()

VLA_BC_SHA256 = "0e786590542e0730aca76bf04b1f6aff15dbed270fce26cff0e7f4f492a77d51"
PPO_SHA256 = "6c0a36020f2fd553cc709a1ab69312f786e0d377c34b13e9d3e6038add61b124"


def log(*xs):
    print(*xs, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_assets():
    """Hard gate: every frozen asset must hash to the recorded value."""
    out = {}
    ckpt = Path(args.ckpt_dir) / "final_policy" / "ckpt.pt"
    if not ckpt.exists():
        raise SystemExit("frozen VLA-BC checkpoint not found: %s" % ckpt)
    vla_sha = sha256(ckpt)
    out["vla_bc"] = {"path": str(ckpt), "sha256": vla_sha, "expected": VLA_BC_SHA256,
                     "ok": vla_sha == VLA_BC_SHA256}
    if args.ppo_ckpt:
        p = Path(os.path.expanduser(args.ppo_ckpt))
        if not p.exists():
            raise SystemExit("frozen PPO checkpoint not found: %s" % p)
        ppo_sha = sha256(p)
        out["ppo"] = {"path": str(p), "sha256": ppo_sha, "expected": PPO_SHA256,
                      "ok": ppo_sha == PPO_SHA256}
        out["ppo"]["ok"] = bool(out["ppo"]["ok"])
    else:
        out["ppo"] = {"path": None, "ok": None,
                      "note": "not given on the command line; the evaluator uses its default"}
    twin = Path(args.ckpt_dir).parent / "m3_3_1" / "bc" / "ckpt.pt"
    if twin.exists():
        tsha = sha256(twin)
        out["vla_bc_twin"] = {"path": str(twin), "sha256": tsha, "expected": vla_sha,
                              "ok": tsha == vla_sha,
                              "note": "models/m3_3_1/bc/ckpt.pt must be byte-identical to the frozen "
                                      "final_policy copy; the evaluator's <dir>/bc/ckpt.pt layout "
                                      "resolves to it as well"}
    bad = [k for k, v in out.items() if v["ok"] is False]
    if bad:
        raise SystemExit("SHA-256 mismatch for frozen asset(s): %s -> refusing to run" % bad)
    for k, v in out.items():
        log("ASSET %-7s ok=%s sha256=%s" % (k, v["ok"], (v.get("sha256") or "")[:16]))
    return out


def scenes():
    out = []
    for chunk in args.scenes.split(","):
        xy, tilt = chunk.split(":")
        out.append((int(xy), int(tilt)))
    return out


def scene_key(xy, tilt):
    return "xy%02dmm_tilt%02ddeg" % (int(xy), int(tilt))


def make_assignment():
    """Fixed before the experiment: seeds 300-319 per scene, split into the two arms."""
    rng = np.random.default_rng(args.assignment_seed)
    assign = {"assignment_seed": args.assignment_seed,
              "rule": ("per scene: 300-319 shuffled once with the recorded seed; the first "
                       "%d seeds become control, the next %d become treatment"
                       % (args.control_seeds, args.treatment_seeds)),
              "scenes": {}}
    for (xy, tilt) in scenes():
        perm = rng.permutation(np.arange(300, 320))
        assign["scenes"][scene_key(xy, tilt)] = {
            "xy_mm": xy, "tilt_deg": tilt,
            "control": [int(x) for x in perm[:args.control_seeds]],
            "treatment": [int(x) for x in perm[args.control_seeds:args.control_seeds + args.treatment_seeds]],
        }
    return assign


def eval_ckpt_dir():
    """Directory layout the evaluator expects: <dir>/bc/ckpt.pt.

    The frozen artefact lives at models/m3_3_2/final_policy/ckpt.pt and there is no directory
    literally named "bc" there, so when only the final_policy layout is present a symlink tree
    is built and used. The bytes are asserted identical by SHA-256, so this is a path-layout
    detail, never a different policy.
    """
    d = Path(args.ckpt_dir)
    if (d / "bc" / "ckpt.pt").exists():
        return str(d)
    final = d / "final_policy" / "ckpt.pt"
    if not final.exists():
        raise SystemExit("no frozen policy under %s (looked for bc/ckpt.pt and final_policy/ckpt.pt)" % d)
    link_root = OUT / "ckpt_link"
    (link_root / "bc").mkdir(parents=True, exist_ok=True)
    target = link_root / "bc" / "ckpt.pt"
    if not target.exists():
        target.symlink_to(final.resolve())
    elif sha256(target) != sha256(final):
        raise SystemExit("symlinked checkpoint differs from the frozen artefact")
    return str(link_root)


def eval_cmd(arm, scene_list, seeds, tag):
    ckpt_arg = eval_ckpt_dir()
    cmd = [args.python, str(EVAL),
           "--policies", "bc",
           "--arm", arm,
           "--l1-takeover-steps", str(args.l1_takeover_steps),
           "--groups", ",".join("%d:%d" % (xy, tilt) for (xy, tilt) in scene_list),
           "--seeds", ",".join(str(s) for s in seeds),
           "--ckpt-dir", ckpt_arg,
           "--out", str(OUT / "raw"),
           "--gain-sweep", args.gain_sweep,
           "--dump-visual",
           "--tag", tag]
    if args.ppo_ckpt:
        cmd += ["--ppo-ckpt", os.path.expanduser(args.ppo_ckpt)]
    if args.agent_cfg:
        cmd += ["--agent-cfg", args.agent_cfg]
    if args.vlm:
        cmd += ["--vlm", args.vlm]
    if args.predictor:
        cmd += ["--predictor", args.predictor]
    return cmd


def run(cmd, tag):
    logfile = OUT / "logs" / ("%s.log" % tag)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        log("DRY-RUN " + " ".join(cmd))
        return
    log("RUN " + " ".join(cmd))
    with open(logfile, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit("evaluator failed (%d); see %s" % (proc.returncode, logfile))
    tail = logfile.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-3:]
    for line in tail:
        log("   " + line)


def episode_dir(raw_root, tag, skey, seed, gain):
    suffix = "seed_%d" % seed if gain == 1.0 else "seed_%d_gain%.2f" % (seed, gain)
    return raw_root / tag / "bc" / skey / suffix


def load_episodes(raw_root, tag, seed_map, keep_arrays=True):
    eps = []
    gain = float(args.gain_sweep.split(",")[0])
    for skey, info in seed_map["scenes"].items():
        for arm in ("control", "treatment"):
            for seed in info[arm]:
                d = episode_dir(raw_root, tag, skey, seed, gain)
                meta_p, arr_p = d / "meta.json", d / "arrays.npz"
                if not (meta_p.exists() and arr_p.exists()):
                    raise SystemExit("missing episode output: %s" % d)
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if keep_arrays:
                    with np.load(arr_p) as z:
                        meta["_arrays"] = {k: z[k] for k in z.files}
                meta["_arm"] = arm
                meta["_scene"] = skey
                eps.append(meta)
    return eps


def pilot_seed_map(assign):
    """Only the first assigned seed of each arm per scene: the 4-episode mechanism pilot."""
    out = {"assignment_seed": assign["assignment_seed"], "rule": "pilot: first seed of each arm per scene",
           "scenes": {}}
    for skey, info in assign["scenes"].items():
        out["scenes"][skey] = {"xy_mm": info["xy_mm"], "tilt_deg": info["tilt_deg"],
                               "control": info["control"][:1], "treatment": info["treatment"][:1]}
    return out


# ------------------------------------------------------------------ pilot gate
def pilot_checks(eps):
    """Engineering-only acceptance: does the mechanism behave as specified?"""
    checks = {}

    def add(name, ok, detail):
        checks[name] = {"ok": bool(ok), "detail": detail}

    add("l1_triggered_both_arms", all(e.get("l1_ref_step", -1) >= 0 for e in eps),
        {"%s/seed%d" % (e["_arm"], e["seed"]): e.get("l1_ref_step") for e in eps})

    treat = [e for e in eps if e["_arm"] == "treatment"]
    add("treatment_exactly_N_ppo_steps",
        all(e.get("ppo_steps_executed") == args.l1_takeover_steps for e in treat),
        {"seed%d" % e["seed"]: e.get("ppo_steps_executed") for e in treat})

    contig = {}
    for e in treat:
        actor = np.asarray(e["_arrays"]["actor"])
        start = int(e.get("l1_window_start", -1))
        ok = bool(start >= 0 and start + args.l1_takeover_steps <= len(actor)
                  and np.all(actor[start:start + args.l1_takeover_steps] == 1.0)
                  and (start == 0 or actor[start - 1] == 0.0))
        contig["seed%d" % e["seed"]] = ok
    add("ppo_window_contiguous", all(contig.values()), contig)

    resumed = {}
    for e in treat:
        actor = np.asarray(e["_arrays"]["actor"])
        end = int(e.get("l1_window_end_exclusive", -1))
        resumed["seed%d" % e["seed"]] = bool((end <= 0) or (end >= len(actor)) or actor[end] == 0.0)
    add("bc_resumed_after_window", all(resumed.values()), resumed)

    gru = {}
    for e in treat:
        h = e["_arrays"].get("hidden")
        start = int(e.get("l1_window_start", -1))
        if h is None or h.size == 0 or start < 0:
            gru["seed%d" % e["seed"]] = False
            continue
        win = h[start:start + args.l1_takeover_steps + 1]
        gru["seed%d" % e["seed"]] = bool(win.shape[0] >= 2
                                         and float(np.abs(np.diff(win, axis=0)).max()) > 0.0)
    add("gru_hidden_updates_during_window", all(gru.values()), gru)

    scaling = {}
    for e in eps:
        act = np.asarray(e["_arrays"]["action"])
        bc = np.asarray(e["_arrays"]["action_bc_clip_gain"])
        actor = np.asarray(e["_arrays"]["actor"])
        mask = actor == 0.0
        scaling["%s/seed%d" % (e["_arm"], e["seed"])] = bool(
            mask.any() and np.allclose(act[mask], bc[mask], atol=1e-6))
    add("bc_action_identity_no_double_scaling", all(scaling.values()), scaling)

    add("wall_ts_monotonic", all(e.get("wall_ts_monotonic") is not False for e in eps),
        {"seed%d" % e["seed"]: e.get("wall_ts_monotonic") for e in eps})
    add("no_nan_inf", all(e.get("all_finite") is not False for e in eps),
        {"seed%d" % e["seed"]: e.get("all_finite") for e in eps})
    add("window_completed", (not treat) or all(e.get("window_completed") for e in treat),
        {"seed%d" % e["seed"]: e.get("window_completed") for e in treat})

    checks["PASS"] = all(v["ok"] for k, v in checks.items() if k != "PASS")
    return checks


# ------------------------------------------------------------------ statistics
def diff_ci(control, treat, n_boot, rng):
    """Bootstrap CI of mean(treatment) - mean(control), resampling inside each arm."""
    if control.size == 0 or treat.size == 0:
        return {"n_control": int(control.size), "n_treatment": int(treat.size),
                "diff": None, "ci95": None}
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        c = control[rng.integers(0, control.size, control.size)]
        t = treat[rng.integers(0, treat.size, treat.size)]
        diffs[i] = t.mean() - c.mean()
    return {"n_control": int(control.size), "n_treatment": int(treat.size),
            "mean_control": float(control.mean()), "mean_treatment": float(treat.mean()),
            "diff": float(treat.mean() - control.mean()),
            "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "boot_two_sided_p_approx": float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))}


def summarise(eps):
    rng = np.random.default_rng(args.bootstrap_seed)
    out = {"scenes": {}, "pooled": None,
           "notes": {"unit": "episode",
                     "definition": "dXY_15 = XY(t+15) - XY(t), t = first L1 trigger step",
                     "ci": "bootstrap, %d resamples, resampling inside each arm" % args.bootstrap,
                     "frozen": "no policy trained or modified; L1 thresholds untouched"}}
    for skey in sorted({e["_scene"] for e in eps}):
        rows = [e for e in eps if e["_scene"] == skey]
        per_arm = {}
        for arm in ("control", "treatment"):
            sub = [e for e in rows if e["_arm"] == arm]
            dxy = np.array([e["delta_xy_15_mm"] for e in sub if e.get("delta_xy_15_mm") is not None])
            dz = np.array([e["delta_z_15_mm"] for e in sub if e.get("delta_z_15_mm") is not None])
            dt = np.array([e["delta_tilt_15_deg"] for e in sub if e.get("delta_tilt_15_deg") is not None])
            succ = np.array([1.0 if e["success"] else 0.0 for e in sub])
            per_arm[arm] = {
                "episodes": len(sub),
                "l1_triggered": int(sum(1 for e in sub if e.get("l1_ref_step", -1) >= 0)),
                "window_completed": int(sum(1 for e in sub if e.get("window_completed"))),
                "delta_xy_15_mm_mean": float(dxy.mean()) if dxy.size else None,
                "delta_xy_15_mm_median": float(np.median(dxy)) if dxy.size else None,
                "delta_z_15_mm_mean": float(dz.mean()) if dz.size else None,
                "delta_tilt_15_deg_mean": float(dt.mean()) if dt.size else None,
                "success": int(succ.sum()), "success_rate": float(succ.mean()) if succ.size else None,
                "mean_reward": float(np.mean([e["reward_sum"] for e in sub])) if sub else None,
                "mean_steps": float(np.mean([e["steps"] for e in sub])) if sub else None,
                "action_saturation_mean": (
                    float(np.mean([e["action_saturation_ratio"] for e in sub
                                   if e.get("action_saturation_ratio") is not None]))
                    if sub else None),
                "failure_types": {ft: sum(1 for e in sub if e.get("failure_type") == ft)
                                  for ft in sorted({str(e.get("failure_type")) for e in sub})},
                "_dxy": dxy, "_dz": dz, "_dt": dt, "_succ": succ}
        c, t = per_arm["control"], per_arm["treatment"]
        out["scenes"][skey] = {
            "control": {k: v for k, v in c.items() if not k.startswith("_")},
            "treatment": {k: v for k, v in t.items() if not k.startswith("_")},
            "delta_xy_15_mm": diff_ci(c["_dxy"], t["_dxy"], args.bootstrap, rng),
            "delta_z_15_mm": diff_ci(c["_dz"], t["_dz"], args.bootstrap, rng),
            "delta_tilt_15_deg": diff_ci(c["_dt"], t["_dt"], args.bootstrap, rng),
            "success_rate_diff": diff_ci(c["_succ"], t["_succ"], args.bootstrap, rng),
        }
    c_all = np.array([e["delta_xy_15_mm"] for e in eps
                      if e["_arm"] == "control" and e.get("delta_xy_15_mm") is not None])
    t_all = np.array([e["delta_xy_15_mm"] for e in eps
                      if e["_arm"] == "treatment" and e.get("delta_xy_15_mm") is not None])
    out["pooled"] = {"delta_xy_15_mm": diff_ci(c_all, t_all, args.bootstrap, rng),
                     "warning": "pooled numbers are secondary; both scenes must be reported separately"}
    return out


def write_markdown(summary, pilot, path):
    lines = ["# M3.6.1 - L1 intervention results", "", "## Pilot mechanism gate", "",
             "| check | result |", "|---|---|"]
    for k, v in pilot.items():
        if k == "PASS":
            continue
        lines.append("| %s | %s |" % (k, "PASS" if v["ok"] else "**FAIL**"))
    lines += ["", "**Pilot: %s**" % ("PASS" if pilot.get("PASS") else "FAIL"), ""]
    for skey, s in summary["scenes"].items():
        lines += ["## Scene %s" % skey, "",
                  "| metric | control | treatment | diff [95% CI] |", "|---|---|---|---|"]
        for label, key in (("dXY_15 (mm)", "delta_xy_15_mm"),
                           ("dZ_15 (mm)", "delta_z_15_mm"),
                           ("dtilt_15 (deg)", "delta_tilt_15_deg"),
                           ("success rate", "success_rate_diff")):
            d = s[key]
            ci = d.get("ci95")
            lines.append("| %s | %s | %s | %s |" % (
                label,
                ("%.4f" % d["mean_control"]) if d.get("mean_control") is not None else "-",
                ("%.4f" % d["mean_treatment"]) if d.get("mean_treatment") is not None else "-",
                ("%+.4f [%+.4f, %+.4f]" % (d["diff"], ci[0], ci[1]))
                if (d.get("diff") is not None and ci) else "-"))
        lines += ["", "| arm | n | success | mean reward | saturation | failures |",
                  "|---|---|---|---|---|---|"]
        for arm in ("control", "treatment"):
            a = s[arm]
            lines.append("| %s | %d | %d (%.0f%%) | %s | %s | %s |" % (
                arm, a["episodes"], a["success"], 100.0 * (a["success_rate"] or 0.0),
                ("%.2f" % a["mean_reward"]) if a["mean_reward"] is not None else "-",
                ("%.3f" % a["action_saturation_mean"]) if a["action_saturation_mean"] is not None else "-",
                json.dumps(a["failure_types"], ensure_ascii=False)))
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assets = verify_assets()
    assign = make_assignment()
    (OUT / "assignment.json").write_text(
        json.dumps({"assets": assets, **assign}, indent=1), encoding="utf-8")
    log("ASSIGNMENT " + json.dumps({k: {a: v[a] for a in ("control", "treatment")}
                                    for k, v in assign["scenes"].items()}))

    raw_root = OUT / "raw"
    pilot_tag, formal_tag = "m361_pilot", "m361_formal"

    if args.mode in ("pilot", "all") and not args.dry_run:
        if (raw_root / pilot_tag).exists():
            raise SystemExit("pilot output already exists (%s); refusing to overwrite history"
                             % (raw_root / pilot_tag))

    if args.mode in ("pilot", "all"):
        for arm in ("control", "treatment"):
            for (xy, tilt) in scenes():
                skey = scene_key(xy, tilt)
                seed = assign["scenes"][skey][arm][0]
                run(eval_cmd(arm, [(xy, tilt)], [seed], pilot_tag),
                    "%s_%s_%s_s%d" % (pilot_tag, arm, skey, seed))
        if args.dry_run:
            return 0
        eps = load_episodes(raw_root, pilot_tag, pilot_seed_map(assign))
        pilot = pilot_checks(eps)
        (OUT / "pilot_check.json").write_text(json.dumps(pilot, indent=1, default=str),
                                              encoding="utf-8")
        log("PILOT " + json.dumps({k: v.get("ok") if isinstance(v, dict) else v
                                   for k, v in pilot.items()}, default=str))
        if not pilot["PASS"]:
            log("PILOT FAILED -> formal run not started (designed stop)")
            return 2

    if args.mode == "gate":
        eps = load_episodes(raw_root, pilot_tag, pilot_seed_map(assign))
        pilot = pilot_checks(eps)
        (OUT / "pilot_check.json").write_text(json.dumps(pilot, indent=1, default=str),
                                              encoding="utf-8")
        log("PILOT " + json.dumps({k: v.get("ok") if isinstance(v, dict) else v
                                   for k, v in pilot.items()}, default=str))
        return 0 if pilot["PASS"] else 2

    if args.mode in ("formal", "all"):
        if (raw_root / formal_tag).exists():
            raise SystemExit("formal output already exists (%s); refusing to overwrite history"
                             % (raw_root / formal_tag))
        # The seed -> arm assignment is PER SCENE, so each arm runs one scene at a time;
        # taking the union of the two scenes' seed lists would put a seed into an arm it was
        # not assigned to in the other scene.
        for arm in ("control", "treatment"):
            for (xy, tilt) in scenes():
                skey = scene_key(xy, tilt)
                seeds = sorted(assign["scenes"][skey][arm])
                run(eval_cmd(arm, [(xy, tilt)], seeds, formal_tag),
                    "%s_%s_%s" % (formal_tag, arm, skey))
        if args.dry_run:
            return 0

    tag = formal_tag if (raw_root / formal_tag).exists() else pilot_tag
    seed_map = assign if tag == formal_tag else pilot_seed_map(assign)
    eps = load_episodes(raw_root, tag, seed_map, keep_arrays=False)
    summary = summarise(eps)
    summary["source_tag"] = tag
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    keys = ("_scene", "_arm", "seed", "steps", "success", "reward_sum", "l1_ref_step",
            "ppo_steps_executed", "delta_xy_15_mm", "delta_z_15_mm", "delta_tilt_15_deg",
            "final_xy_mm", "final_z_mm", "failure_type", "action_saturation_ratio",
            "window_completed")
    per_ep = [{k: e.get(k) for k in keys} for e in eps]
    (OUT / "episodes.json").write_text(json.dumps(per_ep, indent=1), encoding="utf-8")
    pilot_p = OUT / "pilot_check.json"
    pilot = json.loads(pilot_p.read_text(encoding="utf-8")) if pilot_p.exists() else {}
    write_markdown(summary, pilot, OUT / "M3.6.1_RESULTS.md")
    log("SUMMARY " + json.dumps({k: {a: {"diff": s[a].get("diff"), "ci95": s[a].get("ci95")}
                                     for a in ("delta_xy_15_mm", "success_rate_diff")}
                                 for k, s in summary["scenes"].items()}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

