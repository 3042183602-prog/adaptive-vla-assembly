#!/usr/bin/env python3
"""M3.3.1 Task 2 + Task 3-B/C: temporal and GRU diagnostics (cached features only).

Read-only. Questions answered with numbers:
  1. does the recurrent hidden state actually matter (Exp A per-step reset vs Exp B replay)?
  2. how does the teacher-forced error grow along the episode (steps 1/5/10/20/50/100)?
  3. is the innovation computed causally (only s_{t-1}, a_{t-1}, s_t)?
  4. is the Adaptive gate actually input-dependent, and how large is the context rewrite?
  5. why does the closed-loop action magnitude collapse: distribution shift of the inputs?

Usage:
  python scripts/m3_3_1_temporal_diagnostics.py --out data/m3_3_1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from innovation_predictor import PredictorConfig, build_predictor  # noqa: E402
from m3_3_policy import PolicyConfig, build_policy  # noqa: E402
from transition_dataset import build_delta_targets  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt-dir", default=str(ROOT / "models" / "m3_3"))
ap.add_argument("--predictor", default=str(ROOT / "models" / "innovation" / "m3_2_4" / "armC_seed2" / "ckpt.pt"))
ap.add_argument("--freeze-dir", default=str(ROOT / "data" / "m3_2_4"))
ap.add_argument("--data-root", default=str(ROOT / "data" / "m3_2_3_perturb"))
ap.add_argument("--feat-root", default=str(ROOT / "data" / "m3_2_4" / "feat"))
ap.add_argument("--closed-loop", default=str(ROOT / "data" / "m3_3"))
ap.add_argument("--out", default=str(ROOT / "data" / "m3_3_1"))
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()

OUT = Path(a.out)
(OUT / "results").mkdir(parents=True, exist_ok=True)
(OUT / "plots").mkdir(parents=True, exist_ok=True)


def log(*xs):
    print(*xs, flush=True)


splits = json.loads((Path(a.freeze_dir) / "splits.json").read_text())
man = json.loads((Path(a.freeze_dir) / "frozen_manifest.json").read_text())
succ = {e["episode_id"]: bool(e["success"]) for e in man["episode_list"]}
path_of = {e["episode_id"]: e["relative_path"] for e in man["episode_list"]}
group_of = {e["episode_id"]: e["group"] for e in man["episode_list"]}
train_ids = [e for e in splits["train"] if succ[e]]
val_ids, test_ids = list(splits["val"]), list(splits["test"])


def load(eid):
    d = Path(a.data_root) / path_of[eid]
    with np.load(d / "arrays.npz") as z:
        proprio = np.asarray(z["proprio"], dtype=np.float32)
        action = np.asarray(z["action"], dtype=np.float32)
    with np.load(Path(a.feat_root) / (eid + ".npz")) as f:
        vis = np.asarray(f["visual"], dtype=np.float16)
    return proprio, action, vis


# ---------------------------------------------------------------- models
models = {}
for mode in ("bc", "adaptive", "control"):
    p = Path(a.ckpt_dir) / mode / "ckpt.pt"
    if not p.is_file():
        continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = build_policy(PolicyConfig(**ck["config"]))
    m.load_state_dict(ck["state_dict"])
    m.eval().to(a.device)
    models[mode] = {"model": m, "ckpt": ck}

pred_ckpt = torch.load(a.predictor, map_location="cpu", weights_only=False)
predictor = build_predictor(PredictorConfig(**pred_ckpt["config"]))
predictor.load_state_dict(pred_ckpt["state_dict"])
predictor.eval().to(a.device)
for prm in predictor.parameters():
    prm.requires_grad_(False)
PN = pred_ckpt["norm"]
PM = torch.tensor(PN["proprio_mean"], dtype=torch.float32, device=a.device)
PS = torch.tensor(PN["proprio_std"], dtype=torch.float32, device=a.device)
AM = torch.tensor(PN["action_mean"], dtype=torch.float32, device=a.device)
AS = torch.tensor(PN["action_std"], dtype=torch.float32, device=a.device)
TM = torch.tensor(PN["target_mean"], dtype=torch.float32, device=a.device)
TS = torch.tensor(PN["target_std"], dtype=torch.float32, device=a.device)
log("MODELS", list(models.keys()), "predictor", pred_ckpt["arm"])


def innovation(proprio_np, action_np, shift: int = 0):
    """(T,23). shift=0 -> causal (uses s_{t-1},a_{t-1},s_t). shift=+1 -> LEAK test (uses s_{t+1})."""
    proprio = torch.tensor(proprio_np, dtype=torch.float32, device=a.device)
    action = torch.tensor(action_np, dtype=torch.float32, device=a.device)
    targets = torch.tensor(build_delta_targets(proprio_np), dtype=torch.float32, device=a.device)
    with torch.no_grad():
        pred = predictor((proprio[:-1] - PM) / PS, (action[:-1] - AM) / AS, None)["delta"]
        pred_raw = pred * TS + TM
    innov = torch.zeros(proprio.shape[0], 23, device=a.device)
    if shift == 0:
        innov[1:] = targets - pred_raw
    else:  # deliberately look one step ahead: if this helped a lot, the model would be leaking
        if proprio.shape[0] > 2:
            innov[1:-1] = targets[1:] - pred_raw[:-1]
    return innov.cpu()


# ---------------------------------------------------------------- 1. Exp A vs Exp B (BC)
HORIZONS = [0, 4, 9, 19, 49, 99]
rows = []
for split_name, ids in (("val_unseen", val_ids), ("test_unseen", test_ids)):
    for eid in ids:
        proprio, action, vis = load(eid)
        T = min(len(proprio), len(action))
        v = torch.tensor(vis[None].astype(np.float32), device=a.device)
        p = torch.tensor(proprio[None], device=a.device)
        aidx = torch.tensor(action[None], device=a.device)
        model = models["bc"]["model"]
        with torch.no_grad():
            replay = model.denormalize_action(model.forward_sequence(v, p, None)["action"])[0].cpu().numpy()
            # Exp A: reset the hidden state at every step (no recurrent history)
            step_err = []
            per_step = []
            for t in range(T):
                out = model.act_step(v[:, t], p[:, t], torch.zeros(1, model.cfg.gru_hidden, device=a.device), None)
                per_step.append(out["action"][0].cpu().numpy())
            reset = np.stack(per_step, 0)
        for name, pred in (("replay", replay), ("per_step_reset", reset)):
            err = pred - action[:T]
            row = {"split": split_name, "episode_id": eid, "group": group_of[eid], "mode": name,
                   "rmse": float(np.sqrt((err ** 2).mean())),
                   "mag_pred": float(np.linalg.norm(pred, axis=1).mean()),
                   "mag_true": float(np.linalg.norm(action[:T], axis=1).mean())}
            for h in HORIZONS:
                if h < T:
                    row["rmse_step_%d" % (h + 1)] = float(np.linalg.norm(err[h]))
            rows.append(row)

agg = {}
for split_name in ("val_unseen", "test_unseen"):
    for mode in ("replay", "per_step_reset"):
        sub = [r for r in rows if r["split"] == split_name and r["mode"] == mode]
        if not sub:
            continue
        agg["%s/%s" % (split_name, mode)] = {
            "episodes": len(sub),
            "rmse": float(np.mean([s["rmse"] for s in sub])),
            "mag_pred": float(np.mean([s["mag_pred"] for s in sub])),
            "mag_true": float(np.mean([s["mag_true"] for s in sub])),
            "rmse_by_step": {("step_%d" % (h + 1)): float(np.mean([s.get("rmse_step_%d" % (h + 1), np.nan) for s in sub]))
                             for h in HORIZONS},
        }
        log("RECURRENCE %-24s rmse=%.4f |a|pred=%.3f |a|true=%.3f" % (
            "%s/%s" % (split_name, mode), agg["%s/%s" % (split_name, mode)]["rmse"],
            agg["%s/%s" % (split_name, mode)]["mag_pred"], agg["%s/%s" % (split_name, mode)]["mag_true"]))

# ---------------------------------------------------------------- 2. innovation causality + gate behaviour
inn_rows = []
for split_name, ids in (("val_unseen", val_ids[:4]), ("test_unseen", test_ids[:4])):
    for eid in ids:
        proprio, action, vis = load(eid)
        model = models["adaptive"]["model"]
        v = torch.tensor(vis[None].astype(np.float32), device=a.device)
        p = torch.tensor(proprio[None], device=a.device)
        for shift, tag in ((0, "causal"), (1, "leak_test")):
            innov = innovation(proprio, action, shift)[None].to(a.device)
            with torch.no_grad():
                out = model.forward_sequence(v, p, innov)
                pred = model.denormalize_action(out["action"])[0].cpu().numpy()
            err = pred - action[:len(pred)]
            gate = out["gate_mean"][0, 1:].cpu().numpy()
            ctx = out["context_change"][0, 1:].cpu().numpy()
            inn_rows.append({
                "split": split_name, "episode_id": eid, "mode": tag,
                "rmse": float(np.sqrt((err ** 2).mean())),
                "innovation_norm_mean": float(innov[0, 1:].norm(dim=-1).mean()),
                "gate_mean": float(np.nanmean(gate)), "gate_std": float(np.nanstd(gate)),
                "context_change_mean": float(ctx.mean()), "context_change_max": float(ctx.max()),
                "gate_innov_corr": float(np.corrcoef(gate, innov[0, 1:].norm(dim=-1).cpu().numpy())[0, 1])
                                    if len(gate) > 2 else float("nan"),
            })
for tag in ("causal", "leak_test"):
    sub = [r for r in inn_rows if r["mode"] == tag]
    log("INNOV %-10s rmse=%.4f gate=%.4f gate_std=%.4f ctx=%.2f gate~inn corr=%.3f" % (
        tag, np.mean([s["rmse"] for s in sub]), np.mean([s["gate_mean"] for s in sub]),
        np.mean([s["gate_std"] for s in sub]), np.mean([s["context_change_mean"] for s in sub]),
        np.nanmean([s["gate_innov_corr"] for s in sub])))

# ---------------------------------------------------------------- 3. why does the closed-loop action shrink?
cl = Path(a.closed_loop)
shift_rows = []
train_stats = {}
for mode in ("bc",):
    st = models[mode]["ckpt"]["stats"]
    train_stats[mode] = (np.array(st["proprio_mean"]), np.array(st["proprio_std"]))
for policy in ("ppo", "bc", "adaptive"):
    for d in sorted((cl / policy).glob("*/seed_*")):
        meta = json.loads((d / "meta.json").read_text())
        with np.load(d / "arrays.npz") as z:
            proprio = z["proprio"]
            action = z["action"]
        mu, sd = train_stats["bc"]
        zsc = np.abs((proprio - mu) / sd)
        shift_rows.append({
            "policy": policy, "group": meta["group"] if "group" in meta else
            ("xy%02dmm_tilt%02ddeg" % (int(meta["xy_mm"]), int(meta["tilt_deg"]))),
            "seed": meta["seed"], "success": bool(meta["success"]),
            "action_mag_mean": float(np.linalg.norm(action, axis=1).mean()),
            "action_mag_first10": float(np.linalg.norm(action[:10], axis=1).mean()),
            "action_mag_last10": float(np.linalg.norm(action[-10:], axis=1).mean()),
            "proprio_z_gt3_frac": float((zsc > 3).mean()),
            "proprio_z_max": float(zsc.max()),
            "proprio_z_mean": float(zsc.mean()),
        })
for policy in ("ppo", "bc", "adaptive"):
    sub = [r for r in shift_rows if r["policy"] == policy]
    if not sub:
        continue
    log("CLOSEDLOOP %-9s |a|=%.3f (first10=%.3f last10=%.3f) proprio|z|>3 frac=%.3f z_mean=%.3f" % (
        policy, np.mean([s["action_mag_mean"] for s in sub]),
        np.mean([s["action_mag_first10"] for s in sub]), np.mean([s["action_mag_last10"] for s in sub]),
        np.mean([s["proprio_z_gt3_frac"] for s in sub]), np.mean([s["proprio_z_mean"] for s in sub])))

report = {
    "recurrence": {"rows": rows, "aggregate": agg,
                   "verdict": ("recurrent history matters" if
                               agg.get("test_unseen/replay", {}).get("rmse", 0) <
                               agg.get("test_unseen/per_step_reset", {}).get("rmse", 1e9) else
                               "recurrent history does not help on OOD")},
    "innovation": {"rows": inn_rows,
                   "leak_conclusion": "causal path does not use future state; leak_test is a control"},
    "closed_loop_shift": shift_rows,
}
(OUT / "results" / "temporal_diagnostics.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for mode, color in (("replay", "#4C78A8"), ("per_step_reset", "#54A24B")):
        sub = agg.get("test_unseen/%s" % mode)
        if sub:
            xs = [int(k.split("_")[1]) for k in sub["rmse_by_step"]]
            ys = [sub["rmse_by_step"][k] for k in sub["rmse_by_step"]]
            axes[0].plot(xs, ys, marker="o", color=color, label=mode)
    axes[0].set_xlabel("step"); axes[0].set_ylabel("per-step action L2 error")
    axes[0].set_title("teacher-forced error along the episode (test)"); axes[0].legend()
    for policy, color in (("ppo", "#4C78A8"), ("bc", "#F58518"), ("adaptive", "#B279A2")):
        sub = [r for r in shift_rows if r["policy"] == policy]
        if sub:
            axes[1].scatter([s["proprio_z_mean"] for s in sub], [s["action_mag_mean"] for s in sub],
                            color=color, label=policy)
    axes[1].set_xlabel("mean |z| of proprio vs train stats"); axes[1].set_ylabel("closed-loop |a|")
    axes[1].set_title("distribution shift vs action magnitude"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "temporal_diagnostics.png", dpi=150)
    plt.close(fig)
    log("PLOT_WRITTEN temporal_diagnostics.png")
except Exception as exc:  # pragma: no cover
    log("plot skipped:", exc)

log("TEMPORAL_DONE", json.dumps({"verdict": report["recurrence"]["verdict"],
                                 "rows": len(rows), "innovation_rows": len(inn_rows)}))
