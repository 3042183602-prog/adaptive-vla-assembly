#!/usr/bin/env python3
"""M3.7.0.1 - constant Z bias null baseline (four roles, matched blocks).

Roles (identical L1 detector and identical 15-step window in all of them)
  A   frozen VLA-BC, no intervention. Also records the pre-L1 prefix (actions + policy state).
  A2  frozen VLA-BC replayed from A's prefix and then continued live: the run-to-run noise
      reference. Never used in any primary test.
  B   frozen VLA-BC, executed action[2] += 0.153 for the 15 control steps after L1.
  C   frozen official PPO player takes the 15 control steps after L1.

Why the prefix replay exists: two rollouts of the same seed inside one process do not agree from
control step 0 (see the comment in scripts/m3_3_eval.py), because the camera frame the frozen
VLA policy reads is not a deterministic function of the physics state. The physics engine, in
contrast, is bit-exact given an action sequence. Replaying the recorded pre-L1 action sequence
therefore puts every role in exactly the same pre-intervention state, which is what the
matched-block design requires; the replay is verified at runtime and the run aborts if it is not
exact.

Modes
  pilot   acceptance episodes (2 scenes x 1 seed x A/A2/B/C) + the full acceptance gate
  gate    re-run the acceptance gate on the pilot output that already exists
  formal  10 pre-registered seeds per scene, only if the pilot gate passed
  verify  pairing / noise / integrity audit on an existing tag set

Usage (on the Isaac Lab host)
  python scripts/m3_7_0_1_constant_bias.py --mode pilot
  python scripts/m3_7_0_1_constant_bias.py --mode formal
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
OUT = ROOT / "data" / "m3_7_0_1"
PREREG = ROOT / "configs" / "m3_7_0_1_prereg.json"

VLA_BC_SHA256 = "0e786590542e0730aca76bf04b1f6aff15dbed270fce26cff0e7f4f492a77d51"
PPO_SHA256 = "6c0a36020f2fd553cc709a1ab69312f786e0d377c34b13e9d3e6038add61b124"
PREREG_SHA256 = "3b1da51fb9175e754d59e907138ab6fc6e5b8e60d162abf9a70515ef79b21146"

# role -> (evaluator --arm, writes the prefix, reads the prefix)
ROLES = [("A", "control", True, False),
         ("A2", "control", False, True),
         ("B", "bias", False, True),
         ("C", "treatment", False, True)]
PRIMARY = ("A", "B", "C")


def log(*xs):
    print(*xs, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="pilot", choices=["pilot", "gate", "verify", "formal", "all"])
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--ckpt-dir", default=str(ROOT / "models" / "m3_3_2"))
ap.add_argument("--gain", default="1.15")
ap.add_argument("--ppo-ckpt", default=str(Path.home() / "IsaacLab" / "logs" / "rl_games" / "Factory"
                                          / "2026-11-27_19-38-27" / "nn" / "Factory.pth"))
ap.add_argument("--vlm", default="~/models/Qwen3-VL-4B-Instruct")
ap.add_argument("--agent-cfg", default="~/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib"
                                        "/factory/agents/rl_games_ppo_cfg.yaml")
ap.add_argument("--tag-prefix", default="")
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--allow-existing", action="store_true")
ap.add_argument("--resume", action="store_true",
                help="skip a role whose episodes are all already on disk (used by the overnight "
                     "chain script so an interrupted run can be continued)")
args = ap.parse_args()


def load_prereg():
    p = json.loads(PREREG.read_text(encoding="utf-8"))
    got = sha256(PREREG)
    if PREREG_SHA256 and got != PREREG_SHA256:
        raise SystemExit("pre-registration file changed after it was frozen (%s)" % got)
    log("PREREG sha256=%s" % got[:16])
    return p


def verify_assets():
    ckpt = Path(args.ckpt_dir) / "final_policy" / "ckpt.pt"
    if not ckpt.exists():
        raise SystemExit("frozen VLA-BC checkpoint missing: %s" % ckpt)
    v = sha256(ckpt)
    ppo = Path(os.path.expanduser(args.ppo_ckpt))
    p = sha256(ppo) if ppo.exists() else None
    log("ASSET vla_bc ok=%s sha=%s" % (v == VLA_BC_SHA256, v[:16]))
    log("ASSET ppo    ok=%s sha=%s" % (p == PPO_SHA256, (p or "")[:16]))
    if v != VLA_BC_SHA256 or p != PPO_SHA256:
        raise SystemExit("frozen asset hash mismatch -> refusing to run")
    return {"vla_bc": v, "ppo": p}


def eval_ckpt_dir():
    d = Path(args.ckpt_dir)
    if (d / "bc" / "ckpt.pt").exists():
        return str(d)
    final = d / "final_policy" / "ckpt.pt"
    link_root = OUT / "ckpt_link"
    (link_root / "bc").mkdir(parents=True, exist_ok=True)
    tgt = link_root / "bc" / "ckpt.pt"
    if tgt.is_symlink() and sha256(tgt) == sha256(final):
        return str(link_root)
    if tgt.exists() or tgt.is_symlink():
        tgt.unlink()
    tgt.symlink_to(final.resolve())
    return str(link_root)


def ep_dir(tag, scene_key, seed, gain):
    return OUT / "raw" / tag / "bc" / scene_key / ("seed_%d_gain%s" % (seed, gain))


def prefix_path(root, scene_key, seed, gain):
    return Path(root) / scene_key / ("seed_%d_gain%2.2f.npz" % (seed, gain))


def build_cmd(arm_flag, scenes, seeds, tag, write_prefix="", prefix_dir=""):
    cmd = [args.python, str(EVAL), "--policies", "bc", "--arm", arm_flag,
           "--out", str(OUT / "raw"), "--tag", tag,
           "--ckpt-dir", eval_ckpt_dir(), "--gain-sweep", args.gain,
           "--groups", ",".join("%d:%d" % (s["xy_mm"], s["tilt_deg"]) for s in scenes),
           "--seeds", ",".join(str(s) for s in seeds),
           "--l1-takeover-steps", "15",
           "--stag-xy-max-mm", "5.0", "--stag-z-min-mm", "8.0", "--stag-z-tol-mm", "0.5",
           "--vlm", os.path.expanduser(args.vlm),
           "--agent-cfg", os.path.expanduser(args.agent_cfg),
           "--ppo-ckpt", os.path.expanduser(args.ppo_ckpt),
           "--sim-reset",
           "--z-bias", "0.153"]
    if write_prefix:
        cmd += ["--write-prefix", str(write_prefix)]
    if prefix_dir:
        cmd += ["--prefix-dir", str(prefix_dir)]
    return cmd


def run_role(role, arm_flag, scenes, seeds, tag_prefix, prefix_root):
    tag = "%s_%s" % (tag_prefix, role)
    complete = all((ep_dir(tag, s["key"], seed, args.gain) / "arrays.npz").exists()
                   for s in scenes for seed in seeds)
    if args.resume and complete:
        log("SKIP role %s (all %d episodes already present)" % (role, len(scenes) * len(seeds)))
        return tag
    if not args.allow_existing:
        existing = [str(ep_dir(tag, s["key"], seed, args.gain)) for s in scenes for seed in seeds
                    if (ep_dir(tag, s["key"], seed, args.gain) / "arrays.npz").exists()]
        if existing:
            raise SystemExit("output already exists for tag %s (refusing to overwrite): %s"
                             % (tag, existing[:2]))
    writes = role == "A"
    reads = role != "A"
    cmd = build_cmd(arm_flag, scenes, seeds, tag,
                    write_prefix=(prefix_root if writes else ""),
                    prefix_dir=(prefix_root if reads else ""))
    logfile = OUT / "logs" / ("%s.log" % tag)
    logfile.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        log("DRY-RUN " + " ".join(cmd))
        return tag
    log("RUN " + " ".join(cmd))
    with open(logfile, "w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = logfile.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[-20:]
        log("\n".join(tail))
        raise SystemExit("evaluator failed for role %s (%d): %s"
                         % (role, proc.returncode, logfile))
    txt = logfile.read_text(encoding="utf-8", errors="ignore")
    n_rep = txt.count("REPLAY ")
    bad = [ln for ln in txt.splitlines() if "does not reproduce" in ln]
    if bad:
        raise SystemExit("role %s produced a non-exact prefix replay: %s" % (role, bad[:2]))
    log("   role %s ok, replay lines=%d" % (role, n_rep))
    return tag


def load_tag(tag, scenes, seeds, gain):
    eps = {}
    for s in scenes:
        for seed in seeds:
            d = ep_dir(tag, s["key"], seed, gain)
            if not (d / "arrays.npz").exists():
                raise SystemExit("missing episode: %s" % d)
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            with np.load(d / "arrays.npz") as z:
                arr = {k: z[k] for k in z.files}
            eps[(s["key"], seed)] = {"meta": meta, "arr": arr, "dir": str(d),
                                     "scene": s["key"], "seed": seed}
    return eps


def blocks_for(tag_prefix, scenes, seeds):
    eps = {role: load_tag("%s_%s" % (tag_prefix, role), scenes, seeds, args.gain)
           for (role, _a, _w, _r) in ROLES}
    out = {}
    for s in scenes:
        for seed in seeds:
            out[(s["key"], seed)] = {role: eps[role][(s["key"], seed)] for (role, *_x) in ROLES}
    return out


ENV_FIELDS = [("rel_xyz", "privileged", 21, 24), ("fingertip_pos", "privileged", 14, 17),
              ("fingertip_quat", "privileged", 17, 21), ("held_pos", "privileged", 7, 10),
              ("held_quat", "privileged", 10, 14), ("fixed_pos", "privileged", 0, 3),
              ("fixed_quat", "privileged", 3, 7), ("joint_pos", "proprio", 0, 7),
              ("joint_vel", "proprio", 7, 14)]


def pairing_report(blocks, prefix_root):
    report = {"blocks": {}, "tolerances": {"env_state_at_L1": 1e-9,
                                           "prefix_rows": 0.0,
                                           "replay_state": 1e-9},
              "n_blocks": len(blocks), "n_no_trigger": 0}
    worst = 0.0
    for (skey, seed), roles in blocks.items():
        A = roles["A"]
        K = int(A["meta"]["l1_ref_step"])
        row = {"seed": seed, "scene": skey, "l1_ref_step": K, "max_abs_diff": {},
               "passed": True, "notes": []}
        if K < 0:
            row["no_intervention"] = True
            row["notes"].append("L1 never fired in arm A: all roles run plain frozen-BC, the block "
                               "is retained but carries no intervention")
            report["n_no_trigger"] += 1
            report["blocks"]["%s_seed%d" % (skey, seed)] = row
            continue
        for role in ("A2", "B", "C"):
            R = roles[role]
            KR = int(R["meta"]["l1_ref_step"])
            row["l1_ref_step_%s" % role] = KR
            if KR != K:
                row["passed"] = False
                row["notes"].append("l1_ref_step differs for %s (%d vs %d)" % (role, KR, K))
            rep = R["meta"].get("prefix_replay") or {}
            if rep.get("missing"):
                row["passed"] = False
                row["notes"].append("%s ran without a prefix record" % role)
                continue
            d = rep.get("max_abs_diff") or {}
            for k, v in d.items():
                key = "replay_%s_at_L1_%s" % (role, k)
                row["max_abs_diff"][key] = float(v)
                worst = max(worst, float(v))
            # rows 0..K-1 must be the very same arrays (copied from the shared prefix record)
            for k in ("action", "proprio", "privileged", "rel_xyz"):
                a = np.asarray(A["arr"][k])[:K]
                b = np.asarray(R["arr"][k])[:K]
                key = "prefix_rows_%s_%s" % (role, k)
                if a.shape != b.shape:
                    row["max_abs_diff"][key] = "shape_mismatch"
                    row["passed"] = False
                    continue
                val = float(np.abs(a - b).max()) if a.size else 0.0
                row["max_abs_diff"][key] = val
                worst = max(worst, val)
            # the environment state at the branch point must be identical across roles
            for (name, src, i0, i1) in ENV_FIELDS:
                a = np.asarray(A["arr"][src])[K, i0:i1]
                b = np.asarray(R["arr"][src])[KR, i0:i1]
                key = "state_at_L1_%s_%s" % (role, name)
                val = float(np.abs(a - b).max())
                row["max_abs_diff"][key] = val
                worst = max(worst, val)
        # apply tolerances
        for key, val in row["max_abs_diff"].items():
            if not isinstance(val, float):
                continue
            tol = 1e-9
            if key.startswith("prefix_rows_"):
                tol = 0.0
            if val > tol:
                row["passed"] = False
                row["notes"].append("%s=%.3e exceeds tol %.0e" % (key, val, tol))
        report["blocks"]["%s_seed%d" % (skey, seed)] = row
    report["worst_overall_max_abs_diff"] = worst
    report["all_blocks_passed"] = all(b["passed"] for b in report["blocks"].values())
    report["prefix_root"] = str(prefix_root)
    return report


def noise_report(blocks):
    """A vs A2: the run-to-run noise of the pipeline at the same branch point."""
    rows = []
    for (skey, seed), roles in blocks.items():
        A, A2 = roles["A"], roles["A2"]
        K = int(A["meta"]["l1_ref_step"])
        aa = np.asarray(A["arr"]["action"], dtype=np.float64)
        bb = np.asarray(A2["arr"]["action"], dtype=np.float64)
        ra = np.asarray(A["arr"]["rel_xyz"], dtype=np.float64)
        rb = np.asarray(A2["arr"]["rel_xyz"], dtype=np.float64)
        row = {"scene": skey, "seed": seed, "l1_ref_step": K,
               "success_A": bool(A["meta"]["success"]),
               "success_A2": bool(A2["meta"]["success"]),
               "success_disagreement": bool(A["meta"]["success"]) != bool(A2["meta"]["success"]),
               "delta_z_15_A_mm": A["meta"].get("delta_z_15_mm"),
               "delta_z_15_A2_mm": A2["meta"].get("delta_z_15_mm")}
        if K >= 0 and len(aa) > K and len(bb) > K:
            m = min(len(aa), len(bb)) - K
            row["first_post_branch_action_diff"] = float(np.abs(aa[K] - bb[K]).max())
            row["post_branch_action_max_diff"] = float(np.abs(aa[K:K + m] - bb[K:K + m]).max())
            row["post_branch_rel_xyz_max_diff_mm"] = float(
                np.abs(ra[K:K + m] - rb[K:K + m]).max() * 1000.0)
        rows.append(row)
    n = len(rows)
    return {"blocks": rows,
            "success_disagreement_rate": (sum(r["success_disagreement"] for r in rows) / n if n else None),
            "n_blocks": n,
            "note": "A and A2 start from the same branch point; any difference is pipeline noise, "
                    "not an effect of the intervention"}


def integrity_report(blocks):
    out = {"per_episode": {}, "anomalies": []}
    for (skey, seed), roles in blocks.items():
        for role, ep in roles.items():
            m, a = ep["meta"], ep["arr"]
            act = np.asarray(a["action"], dtype=np.float64)
            bc = np.asarray(a["action_bc_clip_gain"], dtype=np.float64)
            ex = np.asarray(a["action_expert_raw"], dtype=np.float64)
            inw = np.asarray(a["in_window"]).astype(bool)
            zb = np.asarray(a["z_bias"], dtype=np.float64)
            n = len(act)
            chk = {"role": role, "scene": skey, "seed": seed}
            chk["steps_match"] = bool(n == int(m["steps"]) == len(a["reward"])
                                      == len(a["success_step"]) == len(a["rel_xyz"]))
            chk["all_finite"] = bool(np.isfinite(act).all() and np.isfinite(a["proprio"]).all())
            chk["window_steps"] = int(inw.sum())
            chk["window_within_limit"] = bool(int(inw.sum()) <= 15)
            chk["stopped_early"] = bool(m.get("stopped_early"))
            prop = np.asarray(a["proprio"], dtype=np.float64)
            if n > 1:
                ema = 0.2 * act[:-1] + 0.8 * prop[:-1, 24:30]
                chk["prev_actions_max_err"] = float(np.abs(prop[1:, 24:30] - ema).max())
            else:
                chk["prev_actions_max_err"] = 0.0
            chk["prev_actions_ok"] = bool(chk["prev_actions_max_err"] < 1e-5)
            if role == "B":
                outw = np.abs(act[~inw] - bc[~inw]).max() if (~inw).any() else 0.0
                inz = (np.abs(act[inw][:, [0, 1, 3, 4, 5]] - bc[inw][:, [0, 1, 3, 4, 5]]).max()
                       if inw.any() else 0.0)
                dz = (act[inw][:, 2] - bc[inw][:, 2]) if inw.any() else np.zeros(1)
                chk["outside_window_equals_bc"] = float(outw)
                chk["inside_xy_rot_equals_bc"] = float(inz)
                chk["inside_z_offset_mean"] = float(dz.mean())
                chk["inside_z_offset_max_dev"] = float(np.abs(dz - 0.153).max())
                chk["bias_semantics_ok"] = bool(outw < 1e-7 and inz < 1e-7
                                                and chk["inside_z_offset_max_dev"] < 1e-6)
                chk["z_bias_column_ok"] = bool(np.all(zb[inw] == 0.153)
                                               and np.all(zb[~inw] == 0.0))
            elif role == "C":
                chk["inside_equals_expert"] = (float(np.abs(act[inw] - ex[inw]).max())
                                               if inw.any() else 0.0)
                chk["inside_equals_expert_scaled"] = (float(np.abs(act[inw] - ex[inw] * 1.15).max())
                                                     if inw.any() else 0.0)
                chk["ppo_semantics_ok"] = bool(chk["inside_equals_expert"] < 1e-7)
            else:
                chk["equals_bc_everywhere"] = float(np.abs(act - bc).max())
                chk["no_intervention_ok"] = bool(chk["equals_bc_everywhere"] < 1e-7
                                                 and int(inw.sum()) == 0)
            h = np.asarray(a["hidden"]) if "hidden" in a else np.zeros(0)
            if h.size and int(m["l1_window_start"]) >= 0:
                K = int(m["l1_window_start"])
                seg = h[K:K + 16]
                if len(seg) > 1:
                    chk["hidden_step_norm_min"] = float(
                        np.linalg.norm(np.diff(seg, axis=0), axis=1).min())
                    chk["hidden_updates_in_window"] = bool(chk["hidden_step_norm_min"] > 0.0)
            chk["saturation_recorded"] = bool(np.isfinite(np.asarray(a["action_saturated"])).all())
            chk["saturation_ratio"] = m.get("action_saturation_ratio")
            chk["l1_thresholds"] = m.get("stag_params")
            chk["l1_takeover_steps"] = int(m["l1_takeover_steps"])
            chk["window_completed"] = bool(m.get("window_completed"))
            chk["failure_type"] = m.get("failure_type")
            chk["success"] = bool(m.get("success"))
            out["per_episode"]["%s_seed%d_%s" % (skey, seed, role)] = chk
            if chk["stopped_early"]:
                out["anomalies"].append("%s_seed%d_%s stopped_early" % (skey, seed, role))
            if not (chk["all_finite"] and chk["steps_match"]):
                out["anomalies"].append("%s_seed%d_%s integrity" % (skey, seed, role))
    return out


def pilot_gate(blocks, pairing, integ, noise, direction):
    checks = {}
    eps = list(integ["per_episode"].values())
    thr = {}
    for e in eps:
        thr[str(e["l1_thresholds"])] = thr.get(str(e["l1_thresholds"]), 0) + 1
    checks["01_l1_definition_identical"] = bool(len(thr) == 1)
    B = [e for e in eps if e["role"] == "B"]
    C = [e for e in eps if e["role"] == "C"]
    checks["02_bias_touches_only_z"] = bool(all(e["bias_semantics_ok"] and e["z_bias_column_ok"]
                                                for e in B))
    checks["03_bias_direction_established"] = bool(
        direction and abs(direction.get("slope_z_mm_per_action_unit") or 0.0) > 1.0)
    checks["03_detail_kinematic_sign"] = (direction or {}).get("kinematic_sign")
    checks["03_detail_slope_mm_per_unit"] = (direction or {}).get("slope_z_mm_per_action_unit")
    checks["04_teacher_uses_raw_action"] = bool(all(e["ppo_semantics_ok"] for e in C))
    checks["05_intervention_at_most_15_steps"] = bool(
        all(e["window_within_limit"] for e in B + C))
    checks["06_pre_intervention_state_identical"] = bool(pairing["all_blocks_passed"])
    checks["06_detail_worst_diff"] = pairing["worst_overall_max_abs_diff"]
    checks["07_gru_updates_during_window"] = bool(
        all(e.get("hidden_updates_in_window", False) for e in B + C))
    checks["08_prev_actions_track_executed"] = bool(all(e["prev_actions_ok"] for e in eps))
    checks["09_no_anomaly"] = bool(not integ["anomalies"]
                                   and all(e["all_finite"] and e["steps_match"] for e in eps))
    checks["10_saturation_recorded"] = bool(all(e["saturation_recorded"] for e in eps))
    checks["11_noise_reference_measured"] = bool(noise and noise["n_blocks"] > 0)
    checks["11_detail_noise_success_disagreement_rate"] = noise.get("success_disagreement_rate")
    hard = ["01_l1_definition_identical", "02_bias_touches_only_z",
            "03_bias_direction_established", "04_teacher_uses_raw_action",
            "05_intervention_at_most_15_steps", "06_pre_intervention_state_identical",
            "07_gru_updates_during_window", "08_prev_actions_track_executed",
            "09_no_anomaly", "10_saturation_recorded", "11_noise_reference_measured"]
    checks["PASSED"] = bool(all(checks[k] for k in hard))
    checks["failed_checks"] = [k for k in hard if not checks[k]]
    return checks


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    log("WROTE " + str(path))


def direction_payload():
    p = OUT / "audit" / "AUDIT_DIRECTION.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_all_roles(scenes, seeds, tag_prefix, prefix_root):
    for (role, arm_flag, writes, reads) in ROLES:
        run_role(role, arm_flag, scenes, seeds, tag_prefix, prefix_root)


def audit_and_gate(scenes, seeds, tag_prefix, prefix_root, gate_name):
    blocks = blocks_for(tag_prefix, scenes, seeds)
    pairing = pairing_report(blocks, prefix_root)
    noise = noise_report(blocks)
    integ = integrity_report(blocks)
    checks = pilot_gate(blocks, pairing, integ, noise, direction_payload())
    save(OUT / ("%s_pairing.json" % gate_name), pairing)
    save(OUT / ("%s_noise.json" % gate_name), noise)
    save(OUT / ("%s_integrity.json" % gate_name), integ)
    save(OUT / ("%s_check.json" % gate_name), checks)
    log("%s pairing all_passed=%s worst=%.3e no_trigger=%d noise_disagree=%s"
        % (gate_name.upper(), pairing["all_blocks_passed"],
           pairing["worst_overall_max_abs_diff"], pairing["n_no_trigger"],
           noise["success_disagreement_rate"]))
    log("%s checks %s" % (gate_name.upper(),
                          json.dumps({k: v for k, v in checks.items() if isinstance(v, bool)})))
    return checks


def main():
    p = load_prereg()
    scenes = p["scenes"]
    prefix_root = OUT / "prefix"

    if args.mode in ("pilot", "all"):
        verify_assets()
        seeds = sorted(p["seeds"]["pilot"])
        run_all_roles(scenes, seeds, "m3701_pilot", prefix_root)
        checks = audit_and_gate(scenes, seeds, "m3701_pilot", prefix_root, "pilot")
        if not checks["PASSED"]:
            raise SystemExit("PILOT FAILED -> the formal experiment must not run")

    if args.mode == "gate":
        seeds = sorted(p["seeds"]["pilot"])
        checks = audit_and_gate(scenes, seeds, "m3701_pilot", prefix_root, "pilot")
        if not checks["PASSED"]:
            raise SystemExit("PILOT FAILED")

    if args.mode in ("formal", "all"):
        gate = OUT / "pilot_check.json"
        if not gate.exists():
            raise SystemExit("no pilot_check.json: run --mode pilot first")
        if not json.loads(gate.read_text(encoding="utf-8")).get("PASSED"):
            raise SystemExit("pilot gate did not pass: refusing to run the formal experiment")
        verify_assets()
        seeds = sorted(p["seeds"]["formal"])
        run_all_roles(scenes, seeds, "m3701_formal", prefix_root)
        checks = audit_and_gate(scenes, seeds, "m3701_formal", prefix_root, "formal")
        if not checks["PASSED"]:
            raise SystemExit("FORMAL blocks failed the audit -> report, do not analyse")

    if args.mode == "verify":
        prefix = args.tag_prefix or "m3701_formal"
        seeds = sorted(p["seeds"]["formal"] if "formal" in prefix else p["seeds"]["pilot"])
        audit_and_gate(scenes, seeds, prefix, prefix_root, prefix.replace("m3701_", ""))
    log("M3701_DONE mode=%s" % args.mode)


if __name__ == "__main__":
    main()
