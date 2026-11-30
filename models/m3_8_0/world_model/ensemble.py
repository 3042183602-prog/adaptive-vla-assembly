#!/usr/bin/env python3
"""M3.8.0 Task 3.1 - small probabilistic MLP ensemble for the action-conditioned world model.

y_hat_{t+1} = f_psi(o_t, a_t, theta)      with a heteroscedastic Gaussian head

Each member is an independent 2x128 SiLU MLP with weight decay, trained on its own episode-level
bootstrap resample and early-stopped on the held-out group. The ensemble reports

    mu_bar      = mean of the member means
    var_model   = variance of the member means        (disagreement, NOT a Bayesian posterior)
    var_noise   = mean of the member variances        (aleatoric / predictive noise)
    var_total   = var_model + var_noise

Usage is through train_world_model.py; nothing here touches the simulator.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

VAR_FLOOR = 1e-6
LOGVAR_MIN, LOGVAR_MAX = -10.0, 6.0


class Member(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * out_dim))

    def forward(self, x):
        out = self.net(x)
        mu, logvar = out[:, :out.shape[1] // 2], out[:, out.shape[1] // 2:]
        logvar = torch.clamp(logvar, LOGVAR_MIN, LOGVAR_MAX)
        return mu, torch.exp(logvar) + VAR_FLOOR


def gaussian_nll(mu, var, y):
    return 0.5 * (torch.log(2 * math.pi * var) + (y - mu) ** 2 / var)


@dataclass
class TrainConfig:
    hidden: int = 128
    n_members: int = 5
    epochs: int = 300
    batch: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 25
    seed: int = 0
    note: str = ""


@dataclass
class Ensemble:
    members: list = field(default_factory=list)
    cfg: TrainConfig = None
    in_dim: int = 0
    out_dim: int = 0
    history: list = field(default_factory=list)

    def predict(self, Xn: np.ndarray):
        x = torch.as_tensor(Xn, dtype=torch.float32)
        mus, vars_ = [], []
        with torch.no_grad():
            for m in self.members:
                mu, v = m(x)
                mus.append(mu.numpy())
                vars_.append(v.numpy())
        mu = np.stack(mus)                 # [M, N, D]
        var = np.stack(vars_)              # [M, N, D]
        mu_bar = mu.mean(0)
        var_model = mu.var(0)
        var_noise = var.mean(0)
        return {"mu_members": mu, "var_members": var, "mu": mu_bar,
                "var_model": var_model, "var_noise": var_noise,
                "var_total": var_model + var_noise}

    def predict_theta(self, Xn: np.ndarray, theta: np.ndarray, theta_slice):
        """replace the theta block of every input row by a fixed candidate theta."""
        Xc = np.array(Xn, copy=True)
        Xc[:, theta_slice] = theta
        return self.predict(Xc)


def train_member(Xtr, Ytr, Xva, Yva, cfg: TrainConfig, seed: int, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Member(Xtr.shape[1], Ytr.shape[1], cfg.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor(Ytr, dtype=torch.float32)
    xv = torch.as_tensor(Xva, dtype=torch.float32)
    yv = torch.as_tensor(Yva, dtype=torch.float32)
    best = (float("inf"), None, -1)
    hist = []
    bad = 0
    for ep in range(cfg.epochs):
        net.train()
        perm = rng.permutation(len(xt))
        tot = 0.0
        nb = 0
        for s in range(0, len(xt), cfg.batch):
            idx = perm[s:s + cfg.batch]
            mu, var = net(xt[idx])
            loss = gaussian_nll(mu, var, yt[idx]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item())
            nb += 1
        net.eval()
        with torch.no_grad():
            mu, var = net(xv)
            vloss = float(gaussian_nll(mu, var, yv).mean().item())
        hist.append({"epoch": ep, "train_nll": tot / max(nb, 1), "val_nll": vloss})
        if vloss < best[0] - 1e-6:
            best = (vloss, {k: v.clone() for k, v in net.state_dict().items()}, ep)
            bad = 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    net.load_state_dict(best[1])
    net.eval()
    log("      member seed=%d best_val_nll=%.4f at epoch %d" % (seed, best[0], best[2]))
    return net, hist


def train_ensemble(Xtr, Ytr, ep_tr, Xva, Yva, cfg: TrainConfig, log=print) -> Ensemble:
    ens = Ensemble(cfg=cfg, in_dim=Xtr.shape[1], out_dim=Ytr.shape[1])
    uniq = np.unique(ep_tr)
    for k in range(cfg.n_members):
        rng = np.random.default_rng(cfg.seed + 1000 * k)
        boot_eps = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([np.where(ep_tr == e)[0] for e in boot_eps])
        net, hist = train_member(Xtr[rows], Ytr[rows], Xva, Yva, cfg, cfg.seed + 1000 * k, log)
        ens.members.append(net)
        ens.history.append({"member": k, "n_rows": int(len(rows)),
                            "unique_episodes": int(len(np.unique(ep_tr[rows]))),
                            "history": hist[-5:]})
    return ens


def save_ensemble(ens: Ensemble, out_dir: Path, normalizer: dict, extra: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dicts": [m.state_dict() for m in ens.members],
                "cfg": ens.cfg.__dict__, "in_dim": ens.in_dim, "out_dim": ens.out_dim},
               out_dir / "members.pt")
    (out_dir / "normalizer.json").write_text(json.dumps(normalizer, indent=1), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(
        {"cfg": ens.cfg.__dict__, "in_dim": ens.in_dim, "out_dim": ens.out_dim,
         "extra": extra, "history": ens.history}, indent=1, default=str), encoding="utf-8")


def load_ensemble(out_dir: Path) -> Ensemble:
    blob = torch.load(out_dir / "members.pt", map_location="cpu", weights_only=False)
    cfg = TrainConfig(**blob["cfg"])
    ens = Ensemble(cfg=cfg, in_dim=blob["in_dim"], out_dim=blob["out_dim"])
    for sd in blob["state_dicts"]:
        net = Member(blob["in_dim"], blob["out_dim"], cfg.hidden)
        net.load_state_dict(sd)
        net.eval()
        ens.members.append(net)
    return ens
