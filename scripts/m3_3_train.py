#!/usr/bin/env python3
"""M3.3 training: VLA-BC / Adaptive VLA / capacity control, from real successful episodes.

Rules enforced here
  * only SUCCESSFUL episodes of the frozen train split are used for fitting;
  * all normalisation statistics come from those training successes only;
  * val (held-out perturbation group) is used for epoch selection, never test;
  * the frozen Qwen3-VL features are read from the M3.2.4 cache (no backbone training);
  * the M3.2.4 arm-C innovation predictor is frozen and only supplies the innovation
    vector; it is never updated here;
  * innovation at step t uses (s_{t-1}, a_{t-1}, s_t) only -> same definition as deployment.

Usage
  python3 scripts/m3_3_train.py --mode bc
  python3 scripts/m3_3_train.py --mode adaptive
  python3 scripts/m3_3_train.py --mode control
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))

from innovation_predictor import PredictorConfig, build_predictor  # noqa: E402
from m3_3_policy import MODES, PolicyConfig, build_policy  # noqa: E402
from transition_dataset import build_delta_targets  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="bc", choices=list(MODES))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--batch-episodes", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--weight-decay", type=float, default=1e-4)
ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--predictor", default=str(ROOT / "models" / "innovation" / "m3_2_4" / "armC_seed2" / "ckpt.pt"))
ap.add_argument("--data-root", default=str(ROOT / "data" / "m3_2_3_perturb"))
ap.add_argument("--feat-root", default=str(ROOT / "data" / "m3_2_4" / "feat"))
ap.add_argument("--freeze-dir", default=str(ROOT / "data" / "m3_2_4"))
ap.add_argument("--out", default=str(ROOT / "models" / "m3_3"))
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--limit-episodes", type=int, default=0, help="smoke test only")
ap.add_argument("--proprio-ext", default="none", choices=["none", "rel_pos"],
                help="M3.3.1: append fingertip_pos_rel_fixed[3] from the OFFICIAL 19-D policy "
                     "observation (obs_policy[0:3]) to the 30-D proprio -> 33-D input")
a = ap.parse_args()

torch.manual_seed(a.seed)
np.random.seed(a.seed)
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)


def log(*xs):
    print(*xs, flush=True)


# ---------------------------------------------------------------- frozen inputs
splits = json.loads((Path(a.freeze_dir) / "splits.json").read_text(encoding="utf-8"))
manifest = json.loads((Path(a.freeze_dir) / "frozen_manifest.json").read_text(encoding="utf-8"))
success = {e["episode_id"]: bool(e["success"]) for e in manifest["episode_list"]}
path_of = {e["episode_id"]: e["relative_path"] for e in manifest["episode_list"]}
group_of = {e["episode_id"]: e["group"] for e in manifest["episode_list"]}

train_ids = [e for e in splits["train"] if success[e]]
val_ids = list(splits["val"])
if a.limit_episodes:
    train_ids = train_ids[: a.limit_episodes]
    val_ids = val_ids[:2]
log("DATA train_success=%d (of %d train) val=%d test=%d" % (
    len(train_ids), len(splits["train"]), len(val_ids), len(splits["test"])))


def load_episode(episode_id: str, with_visual: bool = True):
    ep_dir = Path(a.data_root) / path_of[episode_id]
    with np.load(ep_dir / "arrays.npz") as z:
        proprio = np.asarray(z["proprio"], dtype=np.float32)
        action = np.asarray(z["action"], dtype=np.float32)
        obs_policy = np.asarray(z["obs_policy"], dtype=np.float32)
    proprio_raw = proprio.copy()   # the 30-D contract vector used by the innovation predictor
    if a.proprio_ext == "rel_pos":
        # obs_policy[0:3] is the official policy observation of the peg-hole relative
        # position. It is NOT part of the 24-D privileged array we exclude, it is an
        # ordinary (current-step) observation, and it is what the PPO expert consumes.
        proprio = np.concatenate([proprio, obs_policy[:, 0:3]], axis=1).astype(np.float32)
    visual = None
    if with_visual:
        with np.load(Path(a.feat_root) / (episode_id + ".npz")) as zf:
            visual = torch.from_numpy(np.asarray(zf["visual"], dtype=np.float16))
        if visual.shape[0] != proprio.shape[0]:
            raise RuntimeError("visual/proprio length mismatch for %s" % episode_id)
    return {"id": episode_id, "proprio": proprio, "proprio_raw": proprio_raw,
            "action": action, "visual": visual}


train_eps = [load_episode(e) for e in train_ids]
val_eps = [load_episode(e) for e in val_ids]

# --------------------------------------------------------------- frozen predictor
pred_ckpt = torch.load(a.predictor, map_location="cpu", weights_only=False)
if pred_ckpt["arm"] != "C":
    raise SystemExit("expected the arm-C predictor, got %s" % pred_ckpt["arm"])
predictor = build_predictor(PredictorConfig(**pred_ckpt["config"]))
predictor.load_state_dict(pred_ckpt["state_dict"])
predictor.eval().to(a.device)
for p in predictor.parameters():
    p.requires_grad_(False)
PN = pred_ckpt["norm"]
P_MEAN = torch.tensor(PN["proprio_mean"], dtype=torch.float32, device=a.device)
P_STD = torch.tensor(PN["proprio_std"], dtype=torch.float32, device=a.device)
A_MEAN = torch.tensor(PN["action_mean"], dtype=torch.float32, device=a.device)
A_STD = torch.tensor(PN["action_std"], dtype=torch.float32, device=a.device)
T_MEAN = torch.tensor(PN["target_mean"], dtype=torch.float32, device=a.device)
T_STD = torch.tensor(PN["target_std"], dtype=torch.float32, device=a.device)
log("PREDICTOR arm=%s predictor_sha=%s" % (
    pred_ckpt["arm"], hashlib.sha256(Path(a.predictor).read_bytes()).hexdigest()[:16]))


@torch.no_grad()
def innovation_for(ep, device):
    """(T,23) innovation: zeros at t=0, else alpha_{t-1->t} - pred(s_{t-1}, a_{t-1})."""
    proprio = torch.tensor(ep["proprio_raw"], dtype=torch.float32, device=device)   # 30-D contract
    action = torch.tensor(ep["action"], dtype=torch.float32, device=device)
    targets = torch.tensor(build_delta_targets(ep["proprio_raw"]), dtype=torch.float32, device=device)
    pred = predictor((proprio[:-1] - P_MEAN) / P_STD,
                     (action[:-1] - A_MEAN) / A_STD, None)["delta"]
    pred_raw = pred * T_STD + T_MEAN
    innov = torch.zeros(proprio.shape[0], 23, device=device)
    innov[1:] = targets - pred_raw
    return innov.cpu()


for ep in train_eps + val_eps:
    ep["innov"] = innovation_for(ep, a.device)

# ------------------------------------------------------------------------ stats
proprio_all = np.concatenate([e["proprio"] for e in train_eps], axis=0)
action_all = np.concatenate([e["action"] for e in train_eps], axis=0)
innov_all = torch.cat([e["innov"] for e in train_eps], 0).numpy()
sum_v = torch.zeros(2560, dtype=torch.float64)
sumsq_v = torch.zeros(2560, dtype=torch.float64)
n_v = 0
for e in train_eps:
    flat = e["visual"].float().reshape(-1, e["visual"].shape[-1])
    sum_v += flat.sum(dim=0, dtype=torch.float64)
    sumsq_v += (flat ** 2).sum(dim=0, dtype=torch.float64)
    n_v += flat.shape[0]
vis_mean = (sum_v / n_v).float()
vis_std = (torch.sqrt(torch.clamp(sumsq_v / n_v - (sum_v / n_v) ** 2, min=1e-12)) + 1e-6).float()
stats = {
    "proprio_mean": proprio_all.mean(0).tolist(), "proprio_std": (proprio_all.std(0) + 1e-6).tolist(),
    "action_mean": action_all.mean(0).tolist(), "action_std": (action_all.std(0) + 1e-6).tolist(),
    "innov_mean": innov_all.mean(0).tolist(), "innov_std": (innov_all.std(0) + 1e-6).tolist(),
    "vis_mean": vis_mean.tolist(), "vis_std": vis_std.tolist(),
    "samples": int(action_all.shape[0]),
    "source": "successful episodes of the frozen train split only",
}
log("STATS samples=%d action_std_range=[%.3f, %.3f]" % (
    stats["samples"], min(stats["action_std"]), max(stats["action_std"])))

# ------------------------------------------------------------------------ model
cfg = PolicyConfig.for_mode(a.mode, proprio_dim=int(train_eps[0]["proprio"].shape[1]))
model = build_policy(cfg).to(a.device)
model.set_stats(**{k: torch.tensor(v, dtype=torch.float32, device=a.device)
                   for k, v in stats.items() if k.endswith(("_mean", "_std")) and k != "samples"})
params = model.param_count()
log("MODEL mode=%s params=%s" % (a.mode, params))

opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
steps_per_epoch = max(1, (len(train_eps) + a.batch_episodes - 1) // a.batch_episodes)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * steps_per_epoch,
                                                  eta_min=a.lr * 0.01)


def pack(eps):
    """Stack one split into device tensors once (the visual cache is only 2.3 GB)."""
    return {
        "vis": torch.stack([e["visual"] for e in eps], 0).to(a.device).float(),      # (N,T,64,D)
        "prop": torch.tensor(np.stack([e["proprio"] for e in eps], 0), dtype=torch.float32, device=a.device),
        "act": torch.tensor(np.stack([e["action"] for e in eps], 0), dtype=torch.float32, device=a.device),
        "innov": torch.stack([e["innov"] for e in eps], 0).to(a.device),
    }


TRAIN = pack(train_eps)
VAL = pack(val_eps)
log("PACKED train=%s val=%s vis_GB=%.2f" % (
    {k: tuple(v.shape) for k, v in TRAIN.items()}, {k: tuple(v.shape) for k, v in VAL.items()},
    TRAIN["vis"].numel() * TRAIN["vis"].element_size() / 1e9))


def run_eval(data, idx=None) -> dict:
    model.eval()
    sq, n = np.zeros(6), 0
    total = data["act"].shape[0] if idx is None else len(idx)
    with torch.no_grad():
        for i in range(0, total, a.batch_episodes):
            sl = slice(i, min(total, i + a.batch_episodes)) if idx is None else idx[i:i + a.batch_episodes]
            vis, prop, act, innov = data["vis"][sl], data["prop"][sl], data["act"][sl], data["innov"][sl]
            out = model.forward_sequence(vis, prop, innov)
            pred = model.denormalize_action(out["action"])
            sq += ((pred - act) ** 2).sum(dim=(0, 1)).cpu().numpy()
            n += act.shape[0] * act.shape[1]
    rmse = np.sqrt(sq / max(1, n))
    return {"action_rmse": float(np.sqrt((rmse ** 2).mean())), "per_dim_rmse": rmse.tolist()}


history = {"mode": a.mode, "seed": a.seed, "epochs": [], "params": params,
           "train_episodes": len(train_eps), "val_episodes": len(val_eps)}
gen = torch.Generator().manual_seed(a.seed)
best_val = float("inf")
best_epoch = -1
best_state = None
t0 = time.time()
for epoch in range(a.epochs):
    model.train()
    order = torch.randperm(len(train_eps), generator=gen).tolist()
    tot, nb = 0.0, 0
    for i in range(0, len(order), a.batch_episodes):
        idx = torch.tensor(order[i:i + a.batch_episodes], dtype=torch.long, device=a.device)
        vis, prop, act, innov = TRAIN["vis"][idx], TRAIN["prop"][idx], TRAIN["act"][idx], TRAIN["innov"][idx]
        out = model.forward_sequence(vis, prop, innov)
        target = (act - model.action_mean) / model.action_std
        loss = torch.mean((out["action"] - target) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        sched.step()
        tot += float(loss.item())
        nb += 1
    val = run_eval(VAL)
    if epoch % 5 == 0 or epoch == a.epochs - 1:
        train_rmse = run_eval(TRAIN)["action_rmse"]
    else:  # the train RMSE is only a monitoring number; keep the epoch cheap
        train_rmse = history["epochs"][-1]["train_action_rmse"] if history["epochs"] else float("nan")
    history["epochs"].append({"epoch": epoch, "train_loss": tot / max(1, nb),
                              "val_action_rmse": val["action_rmse"],
                              "train_action_rmse": train_rmse})
    if val["action_rmse"] < best_val:
        best_val = val["action_rmse"]
        best_epoch = epoch
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_dims = val["per_dim_rmse"]
    if epoch % 10 == 0 or epoch == a.epochs - 1:
        log("epoch %3d train_loss=%.5f train_rmse=%.5f val_rmse=%.5f best@%d" % (
            epoch, tot / max(1, nb), train_rmse, val["action_rmse"], best_epoch))
if best_state is not None:
    model.load_state_dict(best_state)
history["best_epoch"] = best_epoch
history["best_val_action_rmse"] = best_val
history["best_val_per_dim_rmse"] = best_dims
history["train_seconds"] = round(time.time() - t0, 1)
history["final_train_eval"] = run_eval(TRAIN)
history["val_eval"] = run_eval(VAL)

out_dir = OUT / a.mode
out_dir.mkdir(parents=True, exist_ok=True)
ckpt_path = out_dir / "ckpt.pt"
torch.save({
    "mode": a.mode,
    "config": cfg.to_dict(),
    "state_dict": {k: v for k, v in model.state_dict().items()},
    "stats": stats,
    "history": history,
    "predictor_path": str(a.predictor),
    "predictor_arm": pred_ckpt["arm"],
    "proprio_ext": a.proprio_ext,
    "train_episodes": train_ids,
    "val_episodes": val_ids,
    "args": vars(a),
    "action_semantics": "official Isaac Lab Factory 6-D action (raw env units)",
}, ckpt_path)
log("SAVED %s sha256=%s params=%s val_rmse=%.5f best_epoch=%d" % (
    ckpt_path, hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:16],
    params["total"], best_val, best_epoch))
log("PER_DIM val_rmse=%s" % [round(x, 5) for x in best_dims])
