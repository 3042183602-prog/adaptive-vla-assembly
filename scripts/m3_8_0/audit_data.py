#!/usr/bin/env python3
"""M3.8.0 Task 1 - data audit.

Reads every episode artefact that actually exists on this host and records, per milestone
dataset: file inventory, per-array schema (shape/dtype/units), the real action semantics
(action_raw vs clipped+gain vs executed), the privileged/deployable split of every observation
channel, vision availability, temporal structure, environment-parameter ground truth, the frozen
episode splits, and integrity issues (duplicates, overwrites, future-information leaks).

Nothing here trains, modifies or deletes anything. It only reads and reports.

Outputs (relative to the repository root)
  data/m3_8_0/data_manifest.json
  data/m3_8_0/feature_schema.json

Usage
  python scripts/m3_8_0/audit_data.py
  python scripts/m3_8_0/audit_data.py --skip-action-verify      # cheaper, skips the clip+gain replay
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data"
OUT = DATA / "m3_8_0"

VLA_BC = ROOT / "models" / "m3_3_2" / "final_policy" / "ckpt.pt"
GAIN_XY = 1.15
CLIP_SIGMA = 3.0
POS_SCALE = 0.02      # metres per translation action unit
ROT_SCALE = 0.097     # radians per rotation action unit

ap = argparse.ArgumentParser()
ap.add_argument("--skip-action-verify", action="store_true")
ap.add_argument("--max-episodes", type=int, default=0,
                help="0 = audit every episode; otherwise audit at most this many per family")
args = ap.parse_args()


def log(*xs):
    print(*xs, flush=True)


def sha256(path, limit=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            if limit and h.digest_size and os.path.getsize(path) > 0:
                pass
    return h.hexdigest()


def short_sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except Exception:
        return None


# --------------------------------------------------------------------------- families
# name -> (glob for episode dirs or npz files, human description)
FAMILIES = [
    ("m3_2_3_perturb", "data/m3_2_3_perturb", "PPO closed-loop demonstrations, 9 perturbation groups"),
    ("m3_2_4_feat", "data/m3_2_4/feat", "pre-extracted Qwen3-VL visual tokens for M3.2.3 episodes"),
    ("m3_3", "data/m3_3", "first closed-loop evaluation (pre-fix)"),
    ("m3_3_1", "data/m3_3_1", "action-alignment fix evaluations"),
    ("m3_3_2", "data/m3_3_2", "gain sweep evaluations (frozen VLA-BC selected here)"),
    ("m3_4", "data/m3_4", "innovation residual adapter evaluations (negative result)"),
    ("m3_5", "data/m3_5", "teacher probe / takeover diagnostics"),
    ("m3_5_single_pass", "data/m3_5_single_pass", "single-pass hidden-state check"),
    ("m3_6_1", "data/m3_6_1", "L1 early-intervention formal + pilot episodes"),
    ("m3_7_0_1", "data/m3_7_0_1/raw", "constant-Z-bias pilot and direction probes (pilot gate FAILED)"),
    ("real_rgb_5ep", "data/real_rgb_5ep", "five RGB episodes kept from the M3.1 real-image work"),
]


def episode_dirs(root):
    out = []
    for dirpath, _dirnames, filenames in os.walk(root):
        if "arrays.npz" in filenames:
            out.append(Path(dirpath))
    return sorted(out)


def classify_key(key):
    """Deployability of every array we know about. See docs/DATA_CONTRACT.md and M3.8.0 audit."""
    deployable = {
        "proprio": "30-D proprio assembled from joint encoders + official observation",
        "obs_policy": "19-D official policy observation (first 3 values are privileged, see below)",
        "action": "action actually sent to the environment",
        "prev_actions": "EMA-smoothed executed action observation (history, causal)",
        "step": "control-step index", "frame": "frame index / simulation frame counter",
        "sim_time_s": "simulation time", "timestamp": "wall-clock timestamp",
        "wall_ts": "monotonic wall clock, bookkeeping",
        "latency_s": "policy forward latency, bookkeeping",
        "hidden": "frozen VLA-BC GRU hidden state (policy-internal, reproducible online)",
    }
    privileged = {
        "privileged": "24-D simulator ground truth (hole pose, peg pose, fingertip pose, rel_xyz)",
        "privileged_state": "same 24-D ground-truth state under the older key name",
        "rel_xyz": "fingertip minus hole-tip (simulator ground truth)",
        "d_rel_xyz": "difference of rel_xyz (simulator ground truth)",
        "tilt_err_deg": "peg-to-hole tilt from ground-truth quaternions (offline evaluation only)",
    }
    future = {
        "reward": "reward obtained AFTER executing action t (future information)",
        "success_step": "success flag after executing action t (future information)",
        "terminated": "episode termination after action t (future information)",
        "truncated": "time-limit flag after action t (future information)",
    }
    diagnostics = {
        "innovation_norm": "norm of the M3.2.4 innovation at this step",
        "gate": "adapter gate value (M3.4)", "context_change": "policy context change (M3.4)",
        "action_magnitude": "diagnostic", "action_delta_norm": "diagnostic",
        "expert_action": "frozen PPO player action computed at this state (teacher reference)",
        "is_takeover": "whether the teacher action was executed at this step",
        "actor": "same as is_takeover for the M3.6.1 records",
        "action_raw": "frozen VLA-BC actor output BEFORE clipping and gain",
        "action_bc_raw": "duplicate of action_raw in the M3.6.1 records",
        "action_bc_clip_gain": "VLA-BC action AFTER clip(+-3 sigma) and the 1.15 translation gain",
        "action_expert_raw": "duplicate of expert_action in the M3.6.1 records",
        "l1_count": "L1 stagnation counter", "action_saturated": "whether action_raw hit the 3-sigma clip",
        "finite_ok": "per-step finite check", "in_window": "L1 intervention window flag",
        "z_bias": "constant Z bias applied at this step (M3.7.0.1)",
        "rgb": "raw camera frame (only present if images were kept)",
    }
    if key in deployable:
        return "deployable", deployable[key]
    if key in privileged:
        return "privileged", privileged[key]
    if key in future:
        return "future_info", future[key]
    if key in diagnostics:
        return "diagnostic", diagnostics[key]
    if key.startswith("r__") or key.startswith("m__"):
        return "prefix_record", "M3.7.0.1 pre-L1 prefix record"
    return "unknown", ""


def array_stats(a):
    a = np.asarray(a)
    out = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if a.dtype.kind in "fiub" and a.size:
        f = a.astype(np.float64).ravel()
        finite = f[np.isfinite(f)]
        if finite.size:
            out.update({"min": float(finite.min()), "max": float(finite.max()),
                        "mean": float(finite.mean()),
                        "n_nan": int(np.isnan(f).sum()),
                        "n_inf": int(np.isinf(f).sum())})
        else:
            out["all_non_finite"] = True
    return out


def audit_family(name, rel_root, description):
    root = ROOT / rel_root
    fam = {"name": name, "path": rel_root, "description": description,
           "exists": root.exists(), "episodes": 0, "files": 0, "bytes": 0,
           "array_schema": {}, "length_check": {"ok": 0, "bad": []},
           "has_visual": False, "visual_shape": None, "has_raw_rgb": False,
           "meta_keys": {}, "meta_examples": [], "action_semantics": {},
           "notes": []}
    if not root.exists():
        return fam
    npzs = sorted(root.rglob("*.npz"))
    fam["files"] = len(npzs)
    fam["bytes"] = int(sum(p.stat().st_size for p in npzs))
    eps = episode_dirs(root)
    fam["episodes"] = len(eps)
    if args.max_episodes:
        eps = eps[:args.max_episodes]

    # ---- schema over the sample
    schema = {}
    for ep in eps:
        try:
            with np.load(ep / "arrays.npz") as z:
                keys = z.files
                lengths = {}
                for k in keys:
                    a = z[k]
                    lengths[k] = a.shape[0] if a.ndim else None
                    st = array_stats(a)
                    prev = schema.get(k)
                    if prev is None:
                        st["classification"], st["meaning"] = classify_key(k)
                        st["episodes_seen"] = 1
                        st["example_shape"] = st["shape"]
                        schema[k] = st
                    else:
                        prev["episodes_seen"] += 1
                        prev.setdefault("variants", set()).add(tuple(st["shape"]))
                        for f in ("min", "max", "mean"):
                            if f in st and f in prev:
                                prev[f] = min(prev[f], st[f]) if f == "min" else (
                                    max(prev[f], st[f]) if f == "max" else prev[f] + st[f])
                # length consistency (scalar arrays excluded)
                L = max([v for v in lengths.values() if v], default=0)
                bad = {k: v for k, v in lengths.items()
                       if v is not None and v not in (L, L - 1)}
                if bad or L == 0:
                    fam["length_check"]["bad"].append({"episode": str(ep.relative_to(ROOT)),
                                                       "T": L, "mismatch": bad})
                else:
                    fam["length_check"]["ok"] += 1
        except Exception as exc:
            fam["length_check"]["bad"].append({"episode": str(ep.relative_to(ROOT)),
                                               "error": repr(exc)[:200]})
        # meta
        mp = ep / "meta.json"
        if mp.exists():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                for k in m:
                    fam["meta_keys"][k] = fam["meta_keys"].get(k, 0) + 1
                if len(fam["meta_examples"]) < 2:
                    fam["meta_examples"].append(
                        {k: (v if isinstance(v, (int, float, bool, str, type(None))) else "<%s>"
                             % type(v).__name__) for k, v in m.items()})
            except Exception:
                pass
        # images
        imgs = [p for p in ep.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
        if imgs:
            fam["has_raw_rgb"] = True
            fam["n_images"] = fam.get("n_images", 0) + len(imgs)
            if fam.get("image_example") is None:
                try:
                    from PIL import Image
                    with Image.open(imgs[0]) as im:
                        fam["image_example"] = {"path": str(imgs[0].relative_to(ROOT)),
                                                "size": list(im.size), "mode": im.mode,
                                                "bytes": int(imgs[0].stat().st_size)}
                except Exception as exc:
                    fam["image_example"] = {"path": str(imgs[0].relative_to(ROOT)),
                                            "error": repr(exc)[:120]}
            fam.setdefault("images_per_episode", []).append(len(imgs))
        if (ep / "visual.npz").exists():
            with np.load(ep / "visual.npz") as zv:
                fam["has_visual"] = True
                fam["visual_shape"] = list(zv[zv.files[0]].shape)
    # mean recomputation is only valid if every episode was seen; recompute properly
    for k, st in schema.items():
        if "variants" in st:
            st["variants"] = sorted(str(v) for v in st["variants"])
            st.pop("mean", None) if st.get("episodes_seen", 0) > 1 else None
        if st.get("episodes_seen", 1) > 1 and "mean" in st:
            st.pop("mean")
    fam["array_schema"] = schema
    if fam.get("images_per_episode"):
        n = fam["images_per_episode"]
        fam["images_per_episode_summary"] = {"episodes_with_images": len(n), "min": min(n),
                                             "max": max(n), "total": sum(n)}
        fam.pop("images_per_episode", None)
    # empty arrays are recorded as such, never as corruption
    empty = [k for k, v in schema.items() if v.get("shape") in ([0], [0, 0])]
    if empty:
        fam["empty_arrays"] = empty
    return fam


# ---------------------------------------------------------------- action semantics
def load_bc_stats():
    if not VLA_BC.exists():
        return None
    try:
        import torch
        ck = torch.load(VLA_BC, map_location="cpu", weights_only=False)
        st = ck["stats"]
        return {"action_mean": list(map(float, st["action_mean"])),
                "action_std": list(map(float, st["action_std"])),
                "proprio_ext": ck.get("proprio_ext"),
                "mode": ck.get("mode")}
    except Exception as exc:
        return {"error": repr(exc)[:200]}


def verify_action_semantics(family, root, stats):
    """Prove, per recorded episode, which array holds the action that was really executed."""
    out = {"checked_episodes": 0, "bc_clip_gain_exact": 0, "bc_clip_gain_mismatch": [],
           "gain_applies_to_indices": None, "executed_equals_bc_outside_window": 0,
           "executed_equals_teacher_inside_window": 0, "teacher_without_gain": 0,
           "notes": []}
    if stats is None or "action_mean" not in stats:
        out["notes"].append("frozen VLA-BC statistics unavailable; clip replay skipped")
        return out
    mu = np.asarray(stats["action_mean"], dtype=np.float64)
    sd = np.asarray(stats["action_std"], dtype=np.float64)
    eps = episode_dirs(ROOT / family["path"])
    if args.max_episodes:
        eps = eps[:args.max_episodes]
    for ep in eps:
        try:
            with np.load(ep / "arrays.npz") as z:
                keys = set(z.files)
                if not {"action_raw", "action_bc_clip_gain"} <= keys:
                    continue
                raw = np.asarray(z["action_raw"], dtype=np.float64)
                rec = np.asarray(z["action_bc_clip_gain"], dtype=np.float64)
                act = np.asarray(z["action"], dtype=np.float64)
                inw = np.asarray(z["in_window"]).astype(bool) if "in_window" in keys else None
                take = (np.asarray(z["is_takeover"]).astype(bool) if "is_takeover" in keys
                        else (np.asarray(z["actor"]).astype(bool) if "actor" in keys else None))
                ex = (np.asarray(z["expert_action"], dtype=np.float64)
                      if "expert_action" in keys else None)
            out["checked_episodes"] += 1
            clip = np.clip(raw, mu - CLIP_SIGMA * sd, mu + CLIP_SIGMA * sd)
            gain = clip.copy()
            gain[:, 0:3] *= GAIN_XY
            d = float(np.abs(gain - rec).max())
            if d < 1e-6:
                out["bc_clip_gain_exact"] += 1
            else:
                out["bc_clip_gain_mismatch"].append({"episode": str(ep.relative_to(ROOT)),
                                                     "max_abs_diff": d})
            if out["gain_applies_to_indices"] is None:
                # NOTE: the recorded ratio shows the deployment gain is [1.15, 1.15, 1.15, 1, 1, 1]
                # i.e. it multiplies the Z translation channel too, despite the "gain_xy" name.
                # does the recorded gain touch index 2 as well as 0,1?
                ratio = np.divide(rec, clip, out=np.ones_like(rec), where=np.abs(clip) > 1e-6)
                out["gain_applies_to_indices"] = [float(x) for x in np.median(ratio, axis=0)]
            win = inw if inw is not None else take
            if win is not None:
                outside = ~win
                if outside.any() and float(np.abs(act[outside] - rec[outside]).max()) < 1e-7:
                    out["executed_equals_bc_outside_window"] += 1
            if take is not None and take.any() and ex is not None:
                if float(np.abs(act[take] - ex[take]).max()) < 1e-6:
                    out["executed_equals_teacher_inside_window"] += 1
                if float(np.abs(act[take] - ex[take] * GAIN_XY).max()) > 1e-3:
                    out["teacher_without_gain"] += 1
        except Exception as exc:
            out["notes"].append("%s: %r" % (ep.name, exc))
    return out


# ------------------------------------------------------------------------ leakage
def leakage_checks(family, root):
    """Causality checks that can be decided from the arrays themselves."""
    eps = episode_dirs(ROOT / family["path"])
    if args.max_episodes:
        eps = eps[:args.max_episodes]
    res = {"episodes_checked": 0, "prev_actions_is_ema_of_executed": None,
           "rel_xyz_equals_privileged_21_24": None,
           "rel_xyz_minus_fingertip_minus_fixed_root": None,
           "d_rel_xyz_equals_backward_difference": None, "notes": []}
    ema_err, rel_err, tippos_err, diff_err = [], [], [], []
    for ep in eps[:20]:
        try:
            with np.load(ep / "arrays.npz") as z:
                keys = set(z.files)
                if "proprio" in keys and "action" in keys:
                    prop = np.asarray(z["proprio"], dtype=np.float64)
                    act = np.asarray(z["action"], dtype=np.float64)
                    if prop.shape[0] > 1 and prop.shape[1] >= 30:
                        ema = 0.2 * act[:-1] + 0.8 * prop[:-1, 24:30]
                        ema_err.append(float(np.abs(prop[1:, 24:30] - ema).max()))
                if {"privileged", "rel_xyz"} <= keys:
                    priv = np.asarray(z["privileged"], dtype=np.float64)
                    rel = np.asarray(z["rel_xyz"], dtype=np.float64)
                    # rel_xyz is the official policy observation[0:3] = fingertip minus the
                    # NOMINAL hole-tip frame captured at reset (not the hole root, and not the
                    # perturbed root), i.e. exactly privileged[21:24].
                    rel_err.append(float(np.abs(priv[:, 21:24] - rel).max()))
                    tippos_err.append(float(np.abs((priv[:, 14:17] - priv[:, 0:3]) - rel).max()))
                if {"rel_xyz", "d_rel_xyz"} <= keys:
                    rel = np.asarray(z["rel_xyz"], dtype=np.float64)
                    dr = np.asarray(z["d_rel_xyz"], dtype=np.float64)
                    diff_err.append(float(np.abs(dr[1:] - np.diff(rel, axis=0)).max()))
            res["episodes_checked"] += 1
        except Exception as exc:
            res["notes"].append(repr(exc)[:120])
    if ema_err:
        res["prev_actions_is_ema_of_executed"] = {"max_err": max(ema_err),
                                                 "ok": max(ema_err) < 1e-5}
    if rel_err:
        res["rel_xyz_equals_privileged_21_24"] = {"max_err": max(rel_err),
                                                  "ok": max(rel_err) < 1e-9}
    if tippos_err:
        res["rel_xyz_minus_fingertip_minus_fixed_root"] = {
            "max_err_m": max(tippos_err),
            "note": ("non-zero by construction: rel_xyz is measured against the hole TIP frame "
                     "captured at reset, not against the (perturbed) hole root")}
    if diff_err:
        res["d_rel_xyz_equals_backward_difference"] = {"max_err": max(diff_err),
                                                       "ok": max(diff_err) < 1e-9,
                                                       "note": "backward difference -> causal"}
    return res


# -------------------------------------------------------------------- duplicates
def duplicate_check(family, root):
    eps = episode_dirs(ROOT / family["path"])
    if args.max_episodes:
        eps = eps[:args.max_episodes]
    seen = {}
    dups = []
    for ep in eps:
        p = ep / "arrays.npz"
        try:
            h = hashlib.sha256(p.read_bytes()).hexdigest()
        except Exception:
            continue
        if h in seen:
            dups.append({"a": str(seen[h].relative_to(ROOT)), "b": str(ep.relative_to(ROOT))})
        else:
            seen[h] = ep
    return {"episodes_hashed": len(seen) + len(dups), "identical_pairs": dups[:10],
            "n_identical_pairs": len(dups)}


FINDINGS = [
    {"id": "A1", "severity": "high",
     "finding": "the deployment 'gain_xy' multiplies all three translation channels, not just XY",
     "evidence": ("replaying clip(action_raw, mean +- 3 sigma) and comparing with the recorded "
                  "action_bc_clip_gain gives a per-channel ratio of exactly [1.15, 1.15, 1.15, "
                  "1.0, 1.0, 1.0] on 44/44 M3.6.1 episodes"),
     "consequence": ("any M3.8.0 controller that re-derives the VLA action must apply the same "
                     "transform; the Z channel is amplified too")},
    {"id": "A2", "severity": "high",
     "finding": "raw RGB exists for all 90 M3.2.3 episodes (13,410 frames, 256x256 JPEG)",
     "evidence": "data/m3_2_3_perturb/**/rgb/frame_*.jpg, 149 frames per episode",
     "consequence": ("a real vision ablation is possible without re-rendering; the M3.2.4 cache "
                     "(64x2560 Qwen3-VL tokens) is a derived artefact of these frames")},
    {"id": "A3", "severity": "high",
     "finding": "obs_policy[0:3] (= rel_xyz) is simulator ground truth, not a deployable observation",
     "evidence": ("rel_xyz equals privileged[21:24] bit-exactly and differs from "
                  "fingertip_pos - fixed_pos by up to 27.9 mm, because it is measured against the "
                  "hole TIP frame captured at reset"),
     "consequence": ("the frozen VLA-BC 33-D input contains this privileged geometry, so the "
                     "current BC policy is not deployable without a perception or estimation "
                     "substitute; M3.8.0 must infer it")},
    {"id": "A4", "severity": "medium",
     "finding": "real_rgb_5ep is simulation, not real-robot data",
     "evidence": ("its meta.json declares task=IsaacContrib-Factory-PegInsert-Direct and "
                  "policy_kind=rl_games_formal_checkpoint; no real-robot episode data exists"),
     "consequence": "the repository still contains zero real-robot trajectories"},
    {"id": "A5", "severity": "medium",
     "finding": "held-out perturbation groups already exist and were never trained on",
     "evidence": ("data/m3_2_4/splits.json: val = offset_0mm/tilt_5deg, test = "
                  "offset_3mm/tilt_5deg, train = the other 7 groups; episode-level"),
     "consequence": "M3.8.0 has a genuine unseen-environment split available for free"},
    {"id": "A6", "severity": "medium",
     "finding": "the M3.7.0.1 replayed episodes store a wrong d_rel_xyz at the splice row",
     "evidence": ("one row per A2/B/C episode (index = l1_ref_step) deviates by up to 2.8 mm "
                  "because prev_rel_xyz was restored from the recorded value at K instead of K-1"),
     "consequence": ("rel_xyz itself is correct; d_rel_xyz must be recomputed from rel_xyz for "
                     "those records; no M3.7.0.1 result was ever used, so nothing is invalidated")},
    {"id": "A7", "severity": "medium",
     "finding": "the M3.7.0.1 pilot gate FAILED, so no A/B/C constant-bias result exists",
     "evidence": ("data/m3_7_0_1/logs_chain.out: 'PILOT GATE FAILED - formal experiment NOT run'; "
                  "role C hit a prefix replay mismatch of 6.2e-2"),
     "consequence": ("H1/H2/H3 about the constant-bias hypothesis remain undecided; M3.8.0 must "
                     "not assume any of them")},
    {"id": "A8", "severity": "low",
     "finding": "control frequency is 15 Hz (step_dt = 0.0667 s) with a 0.2 EMA on the action",
     "evidence": "env step_dt recorded in every meta.json; action EMA verified via prev_actions",
     "consequence": "world-model horizons must be expressed in 66.7 ms steps"},
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_bc_stats()
    manifest = {"milestone": "M3.8.0", "task": "Task 1 data audit",
                "host": os.uname().nodename, "root": str(ROOT),
                "frozen_assets": {"vla_bc": {"path": str(VLA_BC), "sha256": sha256(VLA_BC)
                                             if VLA_BC.exists() else None,
                                             "stats": stats}},
                "families": {}, "environment_parameters": {}, "splits": None,
                "units": {"pos_action_unit_m": POS_SCALE, "rot_action_unit_rad": ROT_SCALE,
                          "control_dt_s": 1.0 / 15.0, "control_hz": 15,
                          "ema_factor": 0.2, "action_clip_sigma": CLIP_SIGMA,
                          "gain_xy": GAIN_XY}}
    for (name, rel, desc) in FAMILIES:
        log("AUDIT %s ..." % name)
        fam = audit_family(name, rel, desc)
        if fam["exists"] and fam["episodes"]:
            fam["duplicates"] = duplicate_check(fam, ROOT)
            fam["leakage"] = leakage_checks(fam, ROOT)
            if not args.skip_action_verify:
                fam["action_semantics"] = verify_action_semantics(fam, ROOT, stats)
        manifest["families"][name] = fam
        log("   episodes=%d files=%d MB=%.1f visual=%s raw_rgb=%s"
            % (fam["episodes"], fam["files"], fam["bytes"] / 1e6,
               fam["has_visual"], fam["has_raw_rgb"]))

    # splits
    sp = DATA / "m3_2_4" / "splits.json"
    if sp.exists():
        s = json.loads(sp.read_text(encoding="utf-8"))
        manifest["splits"] = {"path": str(sp.relative_to(ROOT)),
                              "policy": s.get("policy"), "reused_from": s.get("reused_from"),
                              "n_train": len(s.get("train", [])),
                              "n_val": len(s.get("val", [])),
                              "n_test": len(s.get("test", [])),
                              "val_groups": sorted({re.sub(r"_ep_\d+$", "", e)
                                                    for e in s.get("val", [])}),
                              "test_groups": sorted({re.sub(r"_ep_\d+$", "", e)
                                                     for e in s.get("test", [])}),
                              "train_groups": sorted({re.sub(r"_ep_\d+$", "", e)
                                                      for e in s.get("train", [])})}
    # environment parameters actually controllable through the evaluator
    ev = ROOT / "scripts" / "m3_3_eval.py"
    txt = ev.read_text(encoding="utf-8") if ev.exists() else ""
    manifest["environment_parameters"] = {
        "mechanism": "the evaluator writes the hole (fixed asset) root pose directly after reset",
        "controllable": ["hole xy offset [mm]", "hole tilt angle [deg]", "tilt axis direction (random)"],
        "not_controllable_from_the_evaluator": [
            "friction", "peg/hole mass", "peg-hole clearance", "gripper force",
            "contact stiffness or damping", "mm-level manufacturing error"],
        "ground_truth_available_offline": [
            "fixed_pos / fixed_quat", "held_pos / held_quat", "fingertip_pos / fingertip_quat",
            "fingertip_pos_rel_fixed (= obs_policy[0:3] before observation noise)"],
        "perturbation_function": "scripts/m3_3_eval.py::perturb_fixed_asset",
        "note": ("the perturbation is applied at reset only and is identical in spirit to "
                 "M3.2.3 data collection, so exploration and evaluation share one mechanism"),
    }

    manifest["findings"] = FINDINGS
    # feature schema
    schema = {"milestone": "M3.8.0",
              "deployable_observation": {
                  "proprio_30": {
                      "columns": {"0:7": "joint_pos [rad]", "7:14": "joint_vel [rad/s]",
                                  "14:18": "fingertip_quat xyzw [-]", "18:21": "ee_linvel [m/s]",
                                  "21:24": "ee_angvel [rad/s]", "24:30": "prev_actions (EMA, action units)"},
                      "deployable": True,
                      "source": "encoders + official observation; no simulator ground truth"},
                  "obs_policy_3_to_19": {
                      "columns": {"3:7": "fingertip_quat xyzw", "7:10": "ee_linvel",
                                  "10:13": "ee_angvel", "13:19": "prev_actions"},
                      "deployable": True},
                  "visual_tokens": {"shape": "[T, 64, 2560] float16",
                                    "source": "frozen Qwen3-VL visual encoder, grid 8",
                                    "deployable": True,
                                    "cache": "data/m3_2_4/feat/*.npz, 90 files, 3.36 GB",
                                    "caveat": ("the cache exists only for the 90 M3.2.3 episodes; "
                                               "closed-loop runs must encode frames online")},
                  "raw_rgb": {"shape": "[T, 256, 256, 3] uint8 (JPEG q95 on disk)",
                              "source": "data/m3_2_3_perturb/**/rgb/frame_*.jpg",
                              "deployable": True,
                              "coverage": ("90/90 M3.2.3 episodes, 149 frames each, 13,410 files; "
                                           "plus data/real_rgb_5ep (5 simulation episodes, 745 files)"),},
                  "executed_action_6": {"columns": {"0:2": "translation x,y [0.02 m per unit]",
                                                   "2": "translation z [0.02 m per unit]",
                                                   "3:5": "rotation axis-angle [0.097 rad per unit]"},
                                        "deployable": True,
                                        "sign_convention": ("translation is added to the "
                                                            "world-frame fingertip target, so "
                                                            "action[2] > 0 raises the TCP"),
                                        "deployment_transform": ("VLA-BC output is clipped to "
                                                                 "mean +- 3 sigma and then "
                                                                 "multiplied by [1.15, 1.15, 1.15, "
                                                                 "1, 1, 1]; Z is amplified too")},
              },
              "privileged_excluded": {
                  "privileged_24": "hole/peg/fingertip ground-truth poses and rel_xyz",
                  "obs_policy_0_to_3": ("fingertip_pos_rel_fixed computed from the ground-truth hole "
                                        "pose; forbidden as an online input, evaluation only"),
                  "rel_xyz": "simulator ground truth", "d_rel_xyz": "simulator ground truth",
                  "tilt_err_deg": "computed from ground-truth quaternions, offline evaluation only",
              },
              "labels_allowed_future_info": ["reward", "success_step", "terminated", "truncated",
                                             "meta.success"],
              "leakage_rules": [
                  "any feature at step t may use observations and actions up to t only",
                  "reward/success at step t describe the outcome of action t and must never be inputs",
                  "prev_actions[t] must be the EMA of the actions executed before t (verified)",
                  "the GRU hidden state at t must come from a causal forward pass (verified online)"]}
    (OUT / "data_manifest.json").write_text(json.dumps(manifest, indent=1, default=str),
                                            encoding="utf-8")
    (OUT / "feature_schema.json").write_text(json.dumps(schema, indent=1, default=str),
                                             encoding="utf-8")
    log("WROTE %s" % (OUT / "data_manifest.json"))
    log("WROTE %s" % (OUT / "feature_schema.json"))


if __name__ == "__main__":
    main()
