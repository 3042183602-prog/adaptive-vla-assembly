#!/usr/bin/env python3
"""M3.10.0 - latent-context world model, gradient adaptation, learned updater, offline replay.

Everything here replays the EXISTING 60 sustained-contact episodes of M3.9.0; nothing is collected
and no M3.9.0 artefact is modified.

Latent variable model
  f(o, a, z) -> (mu, sigma)          world model, z in R^8
  q(history) -> z                    causal history encoder (GRU), trained jointly
  z_t = z_prior                      start of every episode

Online methods compared on identical episodes / history length / targets
  frozen_wm, history_encoder, grad_adaptation, learned_updater, oracle_context
negative controls
  shuffled_pe (prediction error permuted), zero_pe (error forced to zero)

Usage
  python scripts/m3_10_0/offline_cognition.py --horizon 4
  python scripts/m3_10_0/offline_cognition.py --all-horizons
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data" / "m3_9_0" / "raw" / "formal"
RES = ROOT / "data" / "m3_10_0"
MODELS = ROOT / "models" / "m3_10_0"
HORIZONS = (1, 2, 4, 8, 15)
STATE_DIM, ACTION_DIM, LATENT, OUT = 30, 6, 8, 6
NBOOT, SEED = 5000, 11

ap = argparse.ArgumentParser()
ap.add_argument("--horizon", type=int, default=4)
ap.add_argument("--all-horizons", action="store_true")
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--eta", type=float, default=0.05)
ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--z-clip", type=float, default=5.0)
args = ap.parse_args()


def log(*xs):
    print(*xs, flush=True)


def rotvec(q0, q1):
    q0 = q0 / np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 = q1 / np.linalg.norm(q1, axis=-1, keepdims=True)
    x0, y0, z0, w0 = q0[..., 0], q0[..., 1], q0[..., 2], q0[..., 3]
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    dq = np.stack([w1 * (-x0) + x1 * w0 + y1 * (-z0) - z1 * (-y0),
                   w1 * (-y0) - x1 * (-z0) + y1 * w0 + z1 * (-x0),
                   w1 * (-z0) + x1 * (-y0) - y1 * (-x0) + z1 * w0,
                   w1 * w0 - x1 * (-x0) - y1 * (-y0) - z1 * (-z0)], axis=-1)
    dq = dq / np.linalg.norm(dq, axis=-1, keepdims=True)
    dq = np.where(dq[..., 3:4] < 0, -dq, dq)
    n = np.linalg.norm(dq[..., :3], axis=-1)
    ang = 2.0 * np.arctan2(n, np.clip(dq[..., 3], -1.0, 1.0))
    return dq[..., :3] * np.where(n > 1e-9, ang / np.maximum(n, 1e-12), 0.0)[..., None]


def load_episodes(H):
    """one sequence per episode: the 24-step sustained-contact phase."""
    eps = []
    for d in sorted(RAW.rglob("ep_*")):
        if not (d / "arrays.npz").exists():
            continue
        z = np.load(d / "arrays.npz")
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        priv = np.asarray(z["privileged"], np.float64)
        prop = np.asarray(z["proprio"], np.float64)
        act = np.asarray(z["action"], np.float64)
        ph = np.asarray(z["phase"]).astype(str)
        idx = [i for i, p in enumerate(ph) if p.startswith("contact")]
        if len(idx) < H + 2:
            continue
        O, A, Y = [], [], []
        for i in idx:
            if i + H >= len(priv):
                continue
            dp = (priv[i + H, 14:17] - priv[i, 14:17]) * 1000.0
            dr = rotvec(priv[i:i + 1, 17:21], priv[i + H:i + H + 1, 17:21])[0] * 1000.0
            O.append(prop[i]); A.append(act[i]); Y.append(np.concatenate([dp, dr]))
        if len(Y) < 2:
            continue
        theta = np.asarray(m["theta_true_alpha_deg"], float)
        eps.append({"id": "%s/ep%03d" % (m["cell"], m["episode_index"]),
                    "block": "A" if m["episode_index"] < 10 else "B",
                    "cell": m["cell"], "tilt": float(np.linalg.norm(theta)),
                    "theta": theta, "O": np.asarray(O, np.float32),
                    "A": np.asarray(A, np.float32), "Y": np.asarray(Y, np.float32)})
    return eps


class WorldModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(STATE_DIM + ACTION_DIM + LATENT, 128), nn.SiLU(),
                                  nn.Linear(128, 128), nn.SiLU())
        self.head = nn.Linear(128, 2 * OUT)

    def forward(self, o, a, z):
        h = self.body(torch.cat([o, a, z], -1))
        mu, logvar = self.head(h).chunk(2, -1)
        return mu, torch.exp(torch.clamp(logvar, -8, 4)) + 1e-4


class HistoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(STATE_DIM + ACTION_DIM + OUT, 64, batch_first=True)
        self.head = nn.Linear(64, LATENT)

    def forward(self, o, a, y):
        inp = torch.cat([o, a, y], -1)
        h, _ = self.gru(inp)
        return self.head(h)


class Updater(nn.Module):
    """g(z, e, o, a) -> dz ; a small GRU keeps a running summary of the error history."""
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(OUT + STATE_DIM + ACTION_DIM + LATENT, 64)
        self.head = nn.Linear(64, LATENT)
        self.h = None

    def reset(self, bs=1):
        self.h = torch.zeros(bs, 64)

    def forward(self, z, e, o, a):
        x = torch.cat([e, o, a, z], -1)
        self.h = self.gru(x, self.h)
        return self.head(self.h)


def oracle_latent(theta_deg):
    """fixed encoding of the TRUE tilt - training/upper-bound only, never an online input."""
    th = np.radians(np.asarray(theta_deg, float))
    a, b = th[0], th[1]
    return np.array([np.sin(a), np.cos(a), np.sin(b), np.cos(b),
                     math.hypot(a, b) / math.radians(5.0), 0.0, 0.0, 0.0], np.float32)


def gauss_nll(mu, var, y):
    return 0.5 * (torch.log(2 * math.pi * var) + (y - mu) ** 2 / var)


def to_t(eps, key):
    return [torch.as_tensor(e[key]) for e in eps]


def main():
    horizons = HORIZONS if args.all_horizons else (args.horizon,)
    MODELS.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    summary = {"hyperparameters": {"eta": args.eta, "lambda": args.lam,
                                   "z_clip": args.z_clip, "latent": LATENT,
                                   "epochs": args.epochs},
               "horizons": {}}
    for H in horizons:
        t0 = time.time()
        eps = load_episodes(H)
        if not eps:
            log("H=%d: no episodes" % H); continue
        tr = [e for e in eps if e["block"] == "A"]
        te = [e for e in eps if e["block"] == "B"]
        Otr, Atr, Ytr = to_t(tr, "O"), to_t(tr, "A"), to_t(tr, "Y")
        Ote, Ate, Yte = to_t(te, "O"), to_t(te, "A"), to_t(te, "Y")
        ym = torch.cat(Ytr).mean(0); ys = torch.cat(Ytr).std(0) + 1e-8
        om = torch.cat(Otr).mean(0); os_ = torch.cat(Otr).std(0) + 1e-8
        am = torch.cat(Atr).mean(0); as_ = torch.cat(Atr).std(0) + 1e-8

        def norm_o(o):
            return (o - om) / os_
        def norm_a(a):
            return (a - am) / as_
        def norm_y(y):
            return (y - ym) / ys

        torch.manual_seed(0)
        wm, enc = WorldModel(), HistoryEncoder()
        opt = torch.optim.Adam(list(wm.parameters()) + list(enc.parameters()), lr=1e-3,
                               weight_decay=1e-4)
        # ---------------- joint training: encoder produces z, world model consumes it
        for ep in range(args.epochs):
            opt.zero_grad()
            loss = 0.0
            for i in range(len(tr)):
                o, a, y = norm_o(Otr[i]), norm_a(Atr[i]), norm_y(Ytr[i])
                z = enc(o, a, y)                      # causal: y up to the current step only
                mu, var = wm(o, a, z)
                loss = loss + gauss_nll(mu, var, y).mean()
            (loss / len(tr)).backward()
            opt.step()
        wm.eval(); enc.eval()

        # ---------------- Task 1: latent sensitivity of the trained model
        with torch.no_grad():
            o0, a0 = norm_o(Ote[0]), norm_a(Ate[0])
            z_prior = torch.zeros(LATENT)
            base = wm(o0[:1], a0[:1], z_prior[None, :])[0]
            deltas = []
            for k in range(LATENT):
                zp = z_prior.clone(); zp[k] = 2.0
                deltas.append(float((wm(o0[:1], a0[:1], zp[None, :])[0] - base).abs().max()))
        # gradient magnitude of the prediction loss wrt z (needs the autograd graph, so it must run
        # outside the no_grad block above)
        zz = z_prior.clone().requires_grad_(True)
        with torch.enable_grad():
            mu, var = wm(o0, a0, zz[None, :].expand(len(o0), LATENT))
            l = gauss_nll(mu, var, norm_y(Yte[0])).mean()
            g, = torch.autograd.grad(l, zz)
        with torch.no_grad():
            sens = {"per_dim_prediction_change_unit_z": deltas,
                    "max_change": float(max(deltas)), "mean_change": float(np.mean(deltas)),
                    "grad_norm": float(g.norm()), "grad_abs_max": float(g.abs().max()),
                    "pred_std_mm": float(torch.sqrt(var.mean()).item() * ys.mean().item())}

        # ---------------- Task 2/3: online replay of every method
        def run_method(ep_list, method, extra=None):
            errs, zs, ecurve = [], [], []
            for e in ep_list:
                o = norm_o(torch.as_tensor(e["O"])); a = norm_a(torch.as_tensor(e["A"]))
                y = norm_y(torch.as_tensor(e["Y"]))
                z = torch.zeros(LATENT)
                if method == "oracle_context":
                    z = torch.as_tensor(oracle_latent(e["theta"]))
                else:
                    z = z.clone()
                per_step = []
                upd_h = None
                if method in ("learned_updater", "shuffled_pe", "zero_pe"):
                    upd_h = Updater()
                    upd_h.load_state_dict(extra)
                    upd_h.reset(1)
                    upd_h.eval()
                errs_ep, zs_ep = [], []
                for t in range(len(o)):
                    if method == "history_encoder":
                        with torch.no_grad():
                            zt = enc(o[:t + 1][None, :, :], a[:t + 1][None, :, :],
                                     y[:t + 1][None, :, :])[0, -1]
                        z = zt
                    with torch.no_grad():
                        mu, var = wm(o[t:t + 1], a[t:t + 1], z[None, :])
                    err = float(((mu[0] - y[t]) ** 2).mean())
                    per_step.append(err)
                    errs_ep.append(err); zs_ep.append(z.detach().numpy().copy())
                    # ---- update using ONLY what is observable at step t
                    if method in ("frozen_wm", "oracle_context"):
                        pass
                    elif method == "grad_adaptation":
                        zz = z.clone().requires_grad_(True)
                        with torch.enable_grad():
                            mu2, var2 = wm(o[t:t + 1], a[t:t + 1], zz[None, :])
                            loss = (gauss_nll(mu2, var2, y[t:t + 1]).mean()
                                    + args.lam * ((zz - 0.0) ** 2).sum())
                            g, = torch.autograd.grad(loss, zz)
                        z = torch.clamp(z - args.eta * g, -args.z_clip, args.z_clip).detach()
                    elif method in ("learned_updater", "shuffled_pe", "zero_pe"):
                        e_vec = (y[t] - mu[0])
                        if method == "zero_pe":
                            e_vec = torch.zeros_like(e_vec)
                        elif method == "shuffled_pe":
                            j = (t + 7) % len(o)
                            with torch.no_grad():
                                muj, _ = wm(o[j:j + 1], a[j:j + 1], z[None, :])
                            e_vec = (y[j] - muj[0])
                        with torch.no_grad():
                            dz = upd_h(z[None, :], e_vec[None, :], o[t:t + 1], a[t:t + 1])
                        z = torch.clamp(z + dz[0], -args.z_clip, args.z_clip)
                errs.append(per_step)
                zs.append(np.asarray(zs_ep))
                ecurve.append(float(np.mean(per_step[:1])) if per_step else None)
            return {"per_episode_step_err": errs, "latents": zs}

        torch.manual_seed(1)
        # ---------------- train the learned updater on block A (truncated BPTT over the episode)
        upd = Updater()
        opt_u = torch.optim.Adam(upd.parameters(), lr=1e-3, weight_decay=1e-4)
        for ep_it in range(min(200, args.epochs // 2)):
            opt_u.zero_grad()
            tot = 0.0
            for e in tr:
                o = norm_o(torch.as_tensor(e["O"])); a = norm_a(torch.as_tensor(e["A"]))
                y = norm_y(torch.as_tensor(e["Y"]))
                upd.reset(1)
                z = torch.zeros(1, LATENT)
                losses = []
                for t in range(len(o)):
                    mu, var = wm(o[t:t + 1], a[t:t + 1], z)
                    losses.append(gauss_nll(mu, var, y[t:t + 1]).mean())
                    e_vec = (y[t:t + 1] - mu).detach()
                    dz = upd(z, e_vec, o[t:t + 1], a[t:t + 1])
                    z = torch.clamp(z + dz, -args.z_clip, args.z_clip)
                tot = tot + torch.stack(losses).mean()
            (tot / len(tr)).backward()
            opt_u.step()
        upd.eval()
        upd_state = {k: v.detach().clone() for k, v in upd.state_dict().items()}

        methods = {}
        for m in ("frozen_wm", "history_encoder", "grad_adaptation", "learned_updater",
                  "oracle_context", "shuffled_pe", "zero_pe"):
            methods[m] = run_method(te, m, extra=upd_state if "learned" in m or "pe" in m else None)
        frozen_ep = np.array([np.mean(p) for p in methods["frozen_wm"]["per_episode_step_err"]])
        res = {"n_test_episodes": len(te), "n_train_episodes": len(tr),
               "steps_per_episode_mean": float(np.mean([len(e["Y"]) for e in te])),
               "latent_sensitivity": sens, "methods": {}}
        for m, v in methods.items():
            ep_mean = np.array([np.mean(p) for p in v["per_episode_step_err"]])
            rng = np.random.default_rng(SEED)
            idx = rng.integers(0, len(ep_mean), size=(NBOOT, len(ep_mean)))
            d = frozen_ep - ep_mean
            bs = d[idx].mean(1)
            res["methods"][m] = {
                "mean_step_mse": float(ep_mean.mean()),
                "delta_vs_frozen": float(d.mean()),
                "delta_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "p_delta_le0": float((bs <= 0).mean()),
                "relative_reduction_vs_frozen": float(d.mean() / max(frozen_ep.mean(), 1e-12)),
                "err_curve_mean_by_step": np.asarray(v["per_episode_step_err"]).mean(0).tolist(),
                "latent_final_mean": np.asarray([z[-1] for z in v["latents"]]).mean(0).tolist(),
                "latent_final_std": np.asarray([z[-1] for z in v["latents"]]).std(0).tolist()}
        # latent separability by environment (auxiliary only)
        for m in ("history_encoder", "grad_adaptation", "learned_updater", "oracle_context"):
            L = np.asarray([z.mean(0) for z in methods[m]["latents"]])
            tilts = np.asarray([np.round(e["tilt"]) for e in te])
            sep = {}
            for k in np.unique(tilts):
                if (tilts == k).sum() > 1:
                    sep[str(int(k))] = L[tilts == k].mean(0).tolist()
            res["methods"][m]["latent_group_mean"] = sep
            if len(sep) > 1 and (tilts == 0).sum() > 1 and (tilts == 5).sum() > 1:
                res["methods"][m]["latent_between_env_dist"] = float(
                    np.linalg.norm(np.asarray(sep["0"]) - np.asarray(sep["5"])))
                within = [np.linalg.norm(L[tilts == k] - L[tilts == k].mean(0), axis=1).mean()
                          for k in np.unique(tilts) if (tilts == k).sum() > 1]
                res["methods"][m]["latent_within_env_dist"] = float(np.mean(within))
        res["wall_s"] = round(time.time() - t0, 1)
        summary["horizons"][str(H)] = res
        torch.save({"world_model": wm.state_dict(), "history_encoder": enc.state_dict(),
                    "updater": upd_state,
                    "normaliser": {"om": om.tolist(), "os": os_.tolist(), "am": am.tolist(),
                                   "as": as_.tolist(), "ym": ym.tolist(), "ys": ys.tolist()},
                    "horizon": H}, MODELS / ("H%d.pt" % H))
        log("H=%2d  latent sens max=%.3f grad=%.3f | frozen=%.4f  grad_adapt=%.4f (%+.1f%%)  "
            "learned=%.4f (%+.1f%%)  oracle=%.4f  hist=%.4f"
            % (H, sens["max_change"], sens["grad_norm"],
               res["methods"]["frozen_wm"]["mean_step_mse"],
               res["methods"]["grad_adaptation"]["mean_step_mse"],
               100 * res["methods"]["grad_adaptation"]["relative_reduction_vs_frozen"],
               res["methods"]["learned_updater"]["mean_step_mse"],
               100 * res["methods"]["learned_updater"]["relative_reduction_vs_frozen"],
               res["methods"]["oracle_context"]["mean_step_mse"],
               res["methods"]["history_encoder"]["mean_step_mse"]))
    (RES / "offline_results.json").write_text(json.dumps(summary, indent=1, default=str),
                                              encoding="utf-8")
    log("WROTE %s" % (RES / "offline_results.json"))


if __name__ == "__main__":
    main()
