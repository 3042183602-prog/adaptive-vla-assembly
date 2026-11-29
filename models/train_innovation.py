#!/usr/bin/env python3
"""Task2: supervised training of the Innovation Predictor on real transitions.

Labels come from real consecutive steps only: (s_t, a_t) -> s_{t+1}.
  d_proprio (30) = proprio[t+1] - proprio[t]
  d_ee (3)       = fingertip_pos[t+1] - fingertip_pos[t]   [privileged, supervision only]
  progress (1)   = rel_pos_z[t+1] (privileged)  -> insertion progress proxy
Contact / jam targets are NOT fabricated: with 5 fully successful episodes there
are no contact/jam labels, so those heads are left unsupervised (reported as such).
Split is by episode (3 train / 1 val / 1 test): no adjacent-frame leakage.
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn
from innovation_predictor import InnovationPredictor

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="/home/student4/m3_2_2/feat_cache")
ap.add_argument("--out", default="/home/student4/m3_2_2/innov")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = "cuda:1" if torch.cuda.is_available() and torch.cuda.device_count() > 1 else ("cuda:0" if torch.cuda.is_available() else "cpu")

eps = sorted(f for f in os.listdir(a.cache) if f.endswith(".npz"))
data = {}
for f in eps:
    d = np.load(os.path.join(a.cache, f))
    vis = d["visual"].astype(np.float32).mean(1)            # (T,2560) spatial mean of the 64 tokens
    T = vis.shape[0]
    prop = d["proprio"].astype(np.float32)
    act = d["action"].astype(np.float32)
    priv = d["privileged"].astype(np.float32)
    fpos = priv[:, 14:17]                                    # fingertip_pos in privileged layout
    relz = priv[:, 21:22]                                    # fingertip_pos_rel_fixed z
    x = np.concatenate([vis[:-1], prop[:-1], act[:-1]], axis=1)
    y = np.concatenate([prop[1:] - prop[:-1], fpos[1:] - fpos[:-1], relz[1:]], axis=1)
    data[f[:-4]] = (x, y)
names = list(data.keys())
tr, va, te = names[:3], names[3:4], names[4:5]
def cat(split):
    xs = np.concatenate([data[n][0] for n in split], 0)
    ys = np.concatenate([data[n][1] for n in split], 0)
    return torch.tensor(xs), torch.tensor(ys)
Xt, Yt = cat(tr); Xv, Yv = cat(va); Xe, Ye = cat(te)
in_dim = Xt.shape[1]
print("SPLIT", {"train": tr, "val": va, "test": te}, "in_dim", in_dim,
      "samples", (len(Xt), len(Xv), len(Xe)))

model = InnovationPredictor(in_dim, 6, 256, 30).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
loss_dp = nn.MSELoss(); loss_de = nn.MSELoss(); loss_pr = nn.MSELoss()
log = []
for ep in range(a.epochs):
    model.train(); perm = torch.randperm(len(Xt))
    tl = 0.0
    for i in range(0, len(Xt), a.batch):
        idx = perm[i:i + a.batch]
        xb, yb = Xt[idx].to(dev), Yt[idx].to(dev)
        out = model(xb, torch.zeros(len(idx), 6, device=dev))
        l = loss_dp(out["d_proprio"], yb[:, 0:30]) + loss_de(out["d_ee"], yb[:, 30:33]) + loss_pr(out["progress"], yb[:, 33])
        opt.zero_grad(); l.backward(); opt.step(); tl += float(l) * len(idx)
    model.eval()
    with torch.no_grad():
        ov = model(Xv.to(dev), torch.zeros(len(Xv), 6, device=dev))
        lv = float(loss_dp(ov["d_proprio"], Yv[:, 0:30].to(dev)) + loss_de(ov["d_ee"], Yv[:, 30:33].to(dev)) + loss_pr(ov["progress"], Yv[:, 33].to(dev)))
        oe = model(Xe.to(dev), torch.zeros(len(Xe), 6, device=dev))
        te_dp = float(torch.sqrt(loss_dp(oe["d_proprio"], Ye[:, 0:30].to(dev))))
        te_de = float(torch.sqrt(loss_de(oe["d_ee"], Ye[:, 30:33].to(dev))))
        base_dp = float(torch.sqrt(loss_dp(torch.zeros_like(Ye[:, 0:30]).to(dev), Ye[:, 0:30].to(dev))))
        base_de = float(torch.sqrt(loss_de(torch.zeros_like(Ye[:, 30:33]).to(dev), Ye[:, 30:33].to(dev))))
    log.append({"epoch": ep, "train": round(tl / len(Xt), 6), "val": round(lv, 6),
                "test_rmse_dproprio": round(te_dp, 6), "test_rmse_dee": round(te_de, 6)})
    if ep % 10 == 0 or ep == a.epochs - 1:
        print("EP", log[-1])
torch.save({"model": model.state_dict(), "in_dim": in_dim}, os.path.join(a.out, "innov_predictor.pt"))
summary = {"device": dev, "split": {"train": tr, "val": va, "test": te},
           "samples": {"train": len(Xt), "val": len(Xv), "test": len(Xe)},
           "final": log[-1], "baseline_zero_pred": {"rmse_dproprio": round(base_dp, 6), "rmse_dee": round(base_de, 6)},
           "unsupervised_heads": ["contact_logit", "jam_logit (no contact/jam labels in 5 successful episodes)"],
           "ckpt": os.path.join(a.out, "innov_predictor.pt")}
json.dump({"summary": summary, "log": log}, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
print("SUMMARY " + json.dumps(summary))
