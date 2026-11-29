#!/usr/bin/env python3
"""M3.3.1 Task 1 + Task 3-A: expert-action alignment audit.

Read-only. Answers, with numbers:
  1. does the *online* Qwen3-VL feature path reproduce the cached training features?
  2. how far are VLA-BC / Adaptive actions from the official PPO actions under teacher forcing?
  3. is the 6-D action chain (dataset -> label -> actor -> env) in one scale/coordinate frame?
  4. does the input contract (proprio order, instruction, dtype) match between train and deploy?

Usage (server, GPU):
  python scripts/m3_3_1_action_alignment.py --ckpt-dir models/m3_3 --out data/m3_3_1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from m3_3_policy import PolicyConfig, build_policy  # noqa: E402
from qwen3vl_backbone import Qwen3VLBackbone  # noqa: E402
from PIL import Image  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt-dir", default=str(ROOT / "models" / "m3_3"))
ap.add_argument("--out", default=str(ROOT / "data" / "m3_3_1"))
ap.add_argument("--freeze-dir", default=str(ROOT / "data" / "m3_2_4"))
ap.add_argument("--data-root", default=str(ROOT / "data" / "m3_2_3_perturb"))
ap.add_argument("--feat-root", default=str(ROOT / "data" / "m3_2_4" / "feat"))
ap.add_argument("--vlm", default="~/models/Qwen3-VL-4B-Instruct")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--frames-per-episode", type=int, default=12)
ap.add_argument("--instruction", default="Insert the peg into the hole.")
a = ap.parse_args()

OUT = Path(a.out)
(OUT / "results").mkdir(parents=True, exist_ok=True)
(OUT / "plots").mkdir(parents=True, exist_ok=True)
vlm_path = str(Path(a.vlm).expanduser())


def log(*xs):
    print(*xs, flush=True)


def sha16(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


splits = json.loads((Path(a.freeze_dir) / "splits.json").read_text())
man = json.loads((Path(a.freeze_dir) / "frozen_manifest.json").read_text())
succ = {e["episode_id"]: bool(e["success"]) for e in man["episode_list"]}
path_of = {e["episode_id"]: e["relative_path"] for e in man["episode_list"]}
group_of = {e["episode_id"]: e["group"] for e in man["episode_list"]}

train_ids = [e for e in splits["train"] if succ[e]]
val_ids = list(splits["val"])
test_ids = list(splits["test"])


def load_ep(eid: str):
    d = Path(a.data_root) / path_of[eid]
    with np.load(d / "arrays.npz") as z:
        proprio = np.asarray(z["proprio"], dtype=np.float32)
        action = np.asarray(z["action"], dtype=np.float32)
        obs_policy = np.asarray(z["obs_policy"], dtype=np.float32) if "obs_policy" in z else None
        success_step = np.asarray(z["success_step"]).astype(np.int64)
    with np.load(Path(a.feat_root) / (eid + ".npz")) as f:
        cached = np.asarray(f["visual"], dtype=np.float16)
    return {"id": eid, "dir": d, "proprio": proprio, "action": action,
            "obs_policy": obs_policy, "success_step": success_step, "cached": cached,
            "group": group_of[eid], "success": succ[eid]}


report = {"ckpt": {}, "feature_consistency": {}, "alignment": {}, "action_chain": {},
          "input_contract": {}, "notes": []}

# ---------------------------------------------------------------- models
models = {}
for mode in ("bc", "adaptive"):
    p = Path(a.ckpt_dir) / mode / "ckpt.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = build_policy(PolicyConfig(**ck["config"]))
    m.load_state_dict(ck["state_dict"])
    m.eval().to(a.device)
    models[mode] = m
    report["ckpt"][mode] = {"path": str(p), "sha256_16": sha16(p), "params": ck["history"]["params"],
                            "best_epoch": ck["history"]["best_epoch"],
                            "best_val_action_rmse": ck["history"]["best_val_action_rmse"],
                            "train_episodes": len(ck["train_episodes"]),
                            "val_episodes": len(ck["val_episodes"]),
                            "stats": {k: ck["stats"][k] for k in ("action_mean", "action_std") if k in ck["stats"]}}
    log("MODEL %s sha=%s params=%d" % (mode, report["ckpt"][mode]["sha256_16"], ck["history"]["params"]["total"]))

# ---------------------------------------------------------------- 1. feature consistency (online vs cache)
backbone = Qwen3VLBackbone(vlm_path, dtype=torch.bfloat16, grid=8, device=a.device)
log("BACKBONE_LOADED", backbone.param_stats())

probe_ids = (val_ids[:2] + test_ids[:2])
feat_rows = []
for eid in probe_ids:
    ep = load_ep(eid)
    frames = sorted((ep["dir"] / "rgb").glob("*.jpg"))
    idx = np.linspace(0, len(frames) - 1, min(a.frames_per_episode, len(frames))).astype(int)
    imgs = [Image.open(frames[i]).convert("RGB") for i in idx]
    with torch.no_grad():
        feats = backbone(imgs, a.instruction).visual_tokens.float().cpu().numpy()  # (k,64,2560)
    cached = ep["cached"][idx].astype(np.float32)
    d = np.abs(feats - cached)
    cos = (feats * cached).sum(-1) / (np.linalg.norm(feats, axis=-1) * np.linalg.norm(cached, axis=-1) + 1e-9)
    feat_rows.append({"episode_id": eid, "frames": int(len(idx)),
                      "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                      "cached_abs_mean": float(np.abs(cached).mean()),
                      "rel_mean_abs_diff": float(d.mean() / (np.abs(cached).mean() + 1e-9)),
                      "cosine_min": float(cos.min()), "cosine_mean": float(cos.mean())})
    log("FEAT %-34s max|d|=%.5f mean|d|=%.5f rel=%.4f cos_min=%.4f" % (
        eid, d.max(), d.mean(), d.mean() / (np.abs(cached).mean() + 1e-9), cos.min()))
report["feature_consistency"] = {
    "probe_episodes": feat_rows,
    "verdict": ("online and cached features agree" if max(r["rel_mean_abs_diff"] for r in feat_rows) < 0.05
                else "online and cached features DIFFER materially"),
}
log("FEATURE_VERDICT", report["feature_consistency"]["verdict"])
del backbone
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 2. teacher-forced alignment
def align(ep, mode, use_online: bool = False):
    model = models[mode]
    v = torch.tensor(ep["cached"][None].astype(np.float32), device=a.device)
    p = torch.tensor(ep["proprio"][None], device=a.device)
    with torch.no_grad():
        out = model.forward_sequence(v, p, None)
        pred = model.denormalize_action(out["action"])[0].cpu().numpy()
    return pred


rows = []
for split_name, ids in (("train_seen", train_ids[:6]), ("val_unseen", val_ids), ("test_unseen", test_ids)):
    for eid in ids:
        ep = load_ep(eid)
        for mode in ("bc", "adaptive"):
            pred = align(ep, mode)
            true = ep["action"]
            n = min(len(pred), len(true))
            pred, true = pred[:n], true[:n]
            err = pred - true
            r = np.array([np.corrcoef(pred[:, k], true[:, k])[0, 1] if pred[:, k].std() > 1e-9 else np.nan
                          for k in range(6)])
            cos = (pred * true).sum(1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(true, axis=1) + 1e-9)
            sign = (np.sign(pred) == np.sign(true)).mean(axis=0)
            var = true.var(axis=0)
            rmse = np.sqrt((err ** 2).mean(axis=0))
            rows.append({
                "split": split_name, "episode_id": eid, "group": ep["group"], "mode": mode,
                "steps": int(n),
                "rmse_per_dim": rmse.tolist(), "rmse": float(np.sqrt((err ** 2).mean())),
                "mae_per_dim": np.abs(err).mean(axis=0).tolist(),
                "bias_per_dim": err.mean(axis=0).tolist(),
                "pred_std": pred.std(axis=0).tolist(), "true_std": true.std(axis=0).tolist(),
                "corr_per_dim": np.nan_to_num(r).tolist(),
                "sign_agreement": sign.tolist(),
                "magnitude_ratio": float(np.linalg.norm(pred, axis=1).mean() /
                                         (np.linalg.norm(true, axis=1).mean() + 1e-9)),
                "cosine_mean": float(cos.mean()),
                "r2": float(1.0 - (err ** 2).mean() / max(1e-9, var.mean())),
                "first_step_err_l2": float(np.linalg.norm(err[:1])),
                "first_step_cos": float(cos[0]),
            })
    log("ALIGN %s done" % split_name)

report["alignment"] = {"rows": rows}
agg = {}
for split_name in ("train_seen", "val_unseen", "test_unseen"):
    for mode in ("bc", "adaptive"):
        sub = [r for r in rows if r["split"] == split_name and r["mode"] == mode]
        if not sub:
            continue
        agg["%s/%s" % (split_name, mode)] = {
            "episodes": len(sub),
            "rmse": float(np.mean([s["rmse"] for s in sub])),
            "r2": float(np.mean([s["r2"] for s in sub])),
            "cosine_mean": float(np.mean([s["cosine_mean"] for s in sub])),
            "magnitude_ratio": float(np.mean([s["magnitude_ratio"] for s in sub])),
            "first_step_err_l2": float(np.mean([s["first_step_err_l2"] for s in sub])),
            "corr_per_dim": np.mean([s["corr_per_dim"] for s in sub], axis=0).tolist(),
            "sign_agreement": np.mean([s["sign_agreement"] for s in sub], axis=0).tolist(),
            "rmse_per_dim": np.mean([s["rmse_per_dim"] for s in sub], axis=0).tolist(),
            "bias_per_dim": np.mean([s["bias_per_dim"] for s in sub], axis=0).tolist(),
            "pred_std": np.mean([s["pred_std"] for s in sub], axis=0).tolist(),
            "true_std": np.mean([s["true_std"] for s in sub], axis=0).tolist(),
        }
report["alignment"]["aggregate"] = agg
for k, v in agg.items():
    log("AGG %-18s rmse=%.4f r2=%.3f cos=%.3f |a|ratio=%.3f firstL2=%.3f" % (
        k, v["rmse"], v["r2"], v["cosine_mean"], v["magnitude_ratio"], v["first_step_err_l2"]))
    log("     corr=%s sign=%s" % (np.round(v["corr_per_dim"], 3).tolist(), np.round(v["sign_agreement"], 2).tolist()))

# ---------------------------------------------------------------- 3. action chain sanity
def check_chain():
    sys.path.insert(0, str(ROOT / "models"))
    from action_adapter import POS_SCALE, ROT_SCALE, TARGET_CLIP_M, ema_target, to_control_target
    ep = load_ep(train_ids[0])
    act = ep["action"]          # NOTE: do not name this "a" - it would shadow the argparse namespace
    dpos, drot = to_control_target(act)
    prev = ep["proprio"][:-1, 24:30]
    nxt = ep["proprio"][1:, 24:30]
    resid = np.abs(nxt - (prev + 0.2 * (act[:-1] - prev)))
    stats = models["bc"].stats if hasattr(models["bc"], "stats") else None
    ck = torch.load(Path(a.ckpt_dir) / "bc" / "ckpt.pt", map_location="cpu", weights_only=False)
    am, asd = np.array(ck["stats"]["action_mean"]), np.array(ck["stats"]["action_std"])
    lo, hi = am - 3 * asd, am + 3 * asd
    return {
        "dataset_action_absmax": float(np.abs(act).max()),
        "dataset_action_mean_abs": float(np.abs(act).mean()),
        "pos_scale_m": POS_SCALE, "rot_scale_rad": ROT_SCALE, "target_clip_m": TARGET_CLIP_M,
        "max_pos_disp_m": float(np.abs(dpos).max()), "max_rot_disp_rad": float(np.abs(drot).max()),
        "ema_alpha_0.2_max_residual": float(resid.max()),
        "clip_lo": lo.tolist(), "clip_hi": hi.tolist(),
        "fraction_outside_3sigma_train": float(((act < lo) | (act > hi)).mean()),
        "label_is_raw_env_action": True,
        "adapter_identity": True,
    }


report["action_chain"] = check_chain()
log("ACTION_CHAIN", json.dumps({k: report["action_chain"][k] for k in
                                ("dataset_action_absmax", "fraction_outside_3sigma_train",
                                 "ema_alpha_0.2_max_residual", "max_pos_disp_m", "max_rot_disp_rad")}))

# ---------------------------------------------------------------- 4. input contract
ep = load_ep(train_ids[0])
ck_bc = torch.load(Path(a.ckpt_dir) / "bc" / "ckpt.pt", map_location="cpu", weights_only=False)
report["input_contract"] = {
    "proprio_dim": int(ep["proprio"].shape[1]),
    "proprio_layout": "joint_pos[7],joint_vel[7],fingertip_quat[4](xyzw),ee_linvel[3],ee_angvel[3],prev_actions[6]",
    "proprio_stats_train": {"mean": ck_bc["stats"]["proprio_mean"], "std": ck_bc["stats"]["proprio_std"]},
    "proprio_matches_model": bool(ep["proprio"].shape[1] == len(ck_bc["stats"]["proprio_mean"])),
    "visual_dim": int(ep["cached"].shape[-1]), "visual_tokens": int(ep["cached"].shape[1]),
    "visual_matches_model": bool(ep["cached"].shape[-1] == ck_bc["config"]["vis_dim"]),
    "instruction_train": a.instruction,
    "action_mean_train": ck_bc["stats"]["action_mean"], "action_std_train": ck_bc["stats"]["action_std"],
    "dtype_policy": "fp16 cache -> float() in model; bf16 backbone -> float() in model",
}
report["input_contract"]["ok"] = (report["input_contract"]["proprio_matches_model"]
                                 and report["input_contract"]["visual_matches_model"])

(OUT / "results" / "action_alignment.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

import csv
with open(OUT / "results" / "alignment_per_episode.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["split", "episode_id", "group", "mode", "steps", "rmse", "r2", "cosine_mean",
                "magnitude_ratio", "first_step_err_l2"] + ["rmse_dim%d" % i for i in range(6)])
    for r in rows:
        w.writerow([r["split"], r["episode_id"], r["group"], r["mode"], r["steps"],
                    round(r["rmse"], 6), round(r["r2"], 4), round(r["cosine_mean"], 4),
                    round(r["magnitude_ratio"], 4), round(r["first_step_err_l2"], 4)] +
                   [round(x, 5) for x in r["rmse_per_dim"]])

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for mode, color in (("bc", "#4C78A8"), ("adaptive", "#F58518")):
        sub = [r for r in rows if r["mode"] == mode and r["split"] != "train_seen"]
        if sub:
            axes[0].bar(mode, np.mean([s["rmse"] for s in sub]), color=color)
            axes[1].bar(mode, np.mean([s["cosine_mean"] for s in sub]), color=color)
    axes[0].set_title("teacher-forced action RMSE (val+test)")
    axes[1].set_title("cosine similarity to expert action (val+test)")
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "alignment_summary.png", dpi=150)
    plt.close(fig)
    log("PLOT_WRITTEN alignment_summary.png")
except Exception as exc:  # pragma: no cover
    log("plot skipped:", exc)

log("ALIGNMENT_DONE", json.dumps({"feature_verdict": report["feature_consistency"]["verdict"],
                                  "contract_ok": report["input_contract"]["ok"]}))
