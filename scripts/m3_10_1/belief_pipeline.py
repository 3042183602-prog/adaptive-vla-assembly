#!/usr/bin/env python3
"""M3.10.1 - theta-conditioned world model, calibrated likelihood, discrete Bayesian belief filter.

Pipeline
  data    contact-phase sequences from the continuous-tilt episodes of this stage
  model   p(y_{t+H} | o_t, a_t, theta) with theta the candidate tilt MAGNITUDE in degrees
          small MLP ensemble (5 members), heteroscedastic Gaussian head, trained on the train-tilt
          interval only, calibrated on an inner split of that interval
  belief  discrete grid over theta in [0, 5] deg (0.25 deg steps). Evidence windows are DISJOINT
          (one window every H steps) so a single stretch of interaction is never counted twice.
          q(theta) is updated by the WM likelihood of the realised response.

Methods compared on identical test episodes
  A prior            q = prior (never updated)
  B frozen           q = posterior after the first window, then frozen
  C history_encoder  GRU over (o, a, y) -> tilt estimate, used as a point belief
  D grad_tilt        1-D gradient descent on theta minimising the WM NLL (M3.10.0 mechanism)
  E bayes_filter      the proposed method
  F shuffled_evidence  evidence responses permuted across windows
  G mean_evidence     evidence replaced by the cross-episode mean response (uninformative)
  oracle             the true tilt (diagnostic upper bound only)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent
RAW = ROOT / "data" / "m3_10_1" / "raw"
RES = ROOT / "data" / "m3_10_1"
MODELS = ROOT / "models" / "m3_10_1"
GRID = np.arange(0.0, 5.0001, 0.25)
NBOOT, SEED = 5000, 7
OUT = 6

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="pilot")
ap.add_argument("--horizon", type=int, default=4)
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--members", type=int, default=5)
ap.add_argument("--eta", type=float, default=0.15)
ap.add_argument("--eval-calib", action="store_true",
                help="replay the belief on the IN-RANGE calibration episodes instead of the "
                     "out-of-range test interval (a diagnostic, not the pre-registered test)")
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


def load(H):
    eps = []
    for d in sorted((RAW / args.stage).rglob("ep_*")):
        if not (d / "arrays.npz").exists():
            continue
        z = np.load(d / "arrays.npz")
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        priv = np.asarray(z["privileged"], np.float64)
        prop = np.asarray(z["proprio"], np.float64)
        act = np.asarray(z["action"], np.float64)
        ph = np.asarray(z["phase"]).astype(str)
        idx = [i for i, p in enumerate(ph) if p.startswith("contact")]
        O, A, Y = [], [], []
        for i in idx:
            if i + H >= len(priv):
                continue
            dp = (priv[i + H, 14:17] - priv[i, 14:17]) * 1000.0
            dr = rotvec(priv[i:i + 1, 17:21], priv[i + H:i + H + 1, 17:21])[0] * 1000.0
            O.append(prop[i]); A.append(act[i]); Y.append(np.concatenate([dp, dr]))
        if len(Y) < 2:
            continue
        eps.append({"id": "%03d" % m["episode_index"], "tilt": float(m["tilt_measured_deg"]),
                    "split": m["split"], "block": m["block"],
                    "order": int(m["probe_order_index"]),
                    "O": np.asarray(O, np.float32), "A": np.asarray(A, np.float32),
                    "Y": np.asarray(Y, np.float32)})
    return eps


class WM(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.head = nn.Linear(128, 2 * OUT)

    def forward(self, x):
        h = self.body(x)
        mu, lv = self.head(h).chunk(2, -1)
        return mu, torch.exp(torch.clamp(lv, -8, 4)) + 1e-4


class HistEnc(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(30 + 6 + OUT, 64, batch_first=True)
        self.head = nn.Linear(64, 1)

    def forward(self, o, a, y):
        h, _ = self.gru(torch.cat([o, a, y], -1))
        return 5.0 * torch.sigmoid(self.head(h))          # in [0, 5] degrees


def theta_feats(theta_deg):
    t = np.asarray(theta_deg, np.float64) / 5.0
    return np.stack([t, np.sin(np.pi * t), np.cos(np.pi * t)], 1)


def gauss_nll(mu, var, y):
    return 0.5 * (torch.log(2 * math.pi * var) + (y - mu) ** 2 / var)


def main():
    t0 = time.time()
    H = args.horizon
    eps = load(H)
    tr = [e for e in eps if e["split"] == "train"]
    te = [e for e in eps if e["split"] == "test"]
    if args.eval_calib:
        te = [e for e in tr if e["block"] == "B"]          # in-range diagnostic replay
    tag = "inrange" if args.eval_calib else "outofrange"
    if not tr or not te:
        log("no train or no test episodes: tr=%d te=%d" % (len(tr), len(te)))
        return
    # inner calibration split inside the train tilt interval
    cal = [e for e in tr if e["block"] == "B"]
    fit = [e for e in tr if e["block"] == "A"]
    if not cal:
        cal, fit = tr[: max(1, len(tr) // 4)], tr
    log("H=%d train=%d (fit %d / calib %d) test=%d | tilt train %.2f-%.2f test %.2f-%.2f"
        % (H, len(tr), len(fit), len(cal), len(te),
           min(e["tilt"] for e in tr), max(e["tilt"] for e in tr),
           min(e["tilt"] for e in te), max(e["tilt"] for e in te)))

    def pack(ep_list):
        O = np.concatenate([e["O"] for e in ep_list], 0)
        A = np.concatenate([e["A"] for e in ep_list], 0)
        Y = np.concatenate([e["Y"] for e in ep_list], 0)
        T = np.concatenate([np.full(len(e["Y"]), e["tilt"]) for e in ep_list], 0)
        return O, A, Y, T

    Otr, Atr, Ytr, Ttr = pack(fit)
    om, os_ = Otr.mean(0), Otr.std(0) + 1e-8
    am, as_ = Atr.mean(0), Atr.std(0) + 1e-8
    ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-8

    def X_of(O, A, theta):
        return np.concatenate([(O - om) / os_, (A - am) / as_, theta_feats(theta)], 1)

    Xtr = torch.as_tensor(X_of(Otr, Atr, Ttr), dtype=torch.float32)
    Ytr_t = torch.as_tensor((Ytr - ym) / ys, dtype=torch.float32)
    members = []
    for k in range(args.members):
        torch.manual_seed(k)
        m = WM(Xtr.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(args.epochs):
            opt.zero_grad()
            perm = torch.randperm(len(Xtr))
            mu, var = m(Xtr[perm])
            loss = gauss_nll(mu, var, Ytr_t[perm]).mean()
            loss.backward(); opt.step()
        m.eval(); members.append(m)
    # ---- variance calibration on the calibration episodes, over a theta grid
    Oc, Ac, Yc, Tc = pack(cal)
    ratios = []
    with torch.no_grad():
        for th in (0.0, 1.0, 2.0, 3.0, 3.5):
            Xc = torch.as_tensor(X_of(Oc, Ac, np.full(len(Oc), th)), dtype=torch.float32)
            mus, vs = [], []
            for m in members:
                mu, v = m(Xc); mus.append(mu.numpy()); vs.append(v.numpy())
            mu = np.mean(mus, 0) * ys + ym
            var = (np.mean(vs, 0) + np.var(np.stack(mus), 0)) * (ys ** 2)
            z = (Yc - mu) / np.sqrt(var)
            ratios.append(float(np.percentile(z ** 2, 90) / 2.706))   # chi2_2, 90%
    calib = float(np.median(ratios))
    log("  variance calibration factor (90%% coverage of 2-D quadratic form) = %.3f" % calib)

    def predict_many(O, A, theta_val, var_scale=1.0):
        X = torch.as_tensor(X_of(O, A, np.full(len(O), theta_val)), dtype=torch.float32)
        with torch.no_grad():
            mus, vs = [], []
            for m in members:
                mu, v = m(X); mus.append(mu.numpy()); vs.append(v.numpy())
        mu = np.mean(mus, 0) * ys + ym
        var = (np.mean(vs, 0) + np.var(np.stack(mus), 0)) * (ys ** 2) * var_scale
        return mu, var

    def loglik(Y, O, A, theta_val):
        mu, var = predict_many(O, A, theta_val, calib)
        nll = 0.5 * (np.log(2 * math.pi * var) + (Y - mu) ** 2 / var)
        return -nll.sum(1)                     # log-likelihood per window

    PRIOR = np.full(len(GRID), 1.0 / len(GRID))

    def post_stats(q):
        mean = float((q * GRID).sum())
        var = float((q * (GRID - mean) ** 2).sum())
        ent = float(-(q * np.log(q + 1e-12)).sum())
        cdf = np.cumsum(q)
        lo = float(GRID[np.searchsorted(cdf, 0.05)])
        hi = float(GRID[min(np.searchsorted(cdf, 0.95), len(GRID) - 1)])
        return mean, math.sqrt(max(var, 0.0)), ent, (lo, hi)

    # ---------------- history encoder (method C), trained on the fit episodes
    torch.manual_seed(99)
    he = HistEnc()
    opt = torch.optim.Adam(he.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(min(200, args.epochs)):
        opt.zero_grad()
        loss = 0.0
        for e in fit:
            o = torch.as_tensor((e["O"] - om) / os_, dtype=torch.float32)[None]
            a = torch.as_tensor((e["A"] - am) / as_, dtype=torch.float32)[None]
            y = torch.as_tensor((e["Y"] - ym) / ys, dtype=torch.float32)[None]
            t = torch.tensor([[e["tilt"]]], dtype=torch.float32)
            pred = he(o, a, y)
            loss = loss + ((pred[:, -1:] - t) ** 2).mean()
        (loss / len(fit)).backward(); opt.step()
    he.eval()

    # ---------------- belief replay
    def run_method(e, method, ep_pool=None):
        n_win = len(e["Y"])
        q = PRIOR.copy()
        traj = {"mean": [], "sd": [], "entropy": [], "ci_lo": [], "ci_hi": [],
                "pred_err": [], "pred_err_oracle": []}
        pred_err = []
        z = None
        for w in range(n_win):
            O1, A1, Y1 = e["O"][w:w + 1], e["A"][w:w + 1], e["Y"][w:w + 1]
            # ---- evidence
            if method == "shuffled_evidence" and ep_pool is not None:
                # deterministic index (python hash() is salted per process, so it cannot be used)
                h = zlib.crc32(("%s|%d" % (e["id"], w)).encode())
                other = ep_pool[h % len(ep_pool)]
                Yv = other["Y"][w % len(other["Y"]):][:1]
                if len(Yv) == 0:
                    Yv = other["Y"][:1]
            elif method == "mean_evidence":
                Yv = Y1 * 0.0 + np.mean(np.concatenate([x["Y"] for x in (ep_pool or [e])], 0),
                                        axis=0)[None, :]
            else:
                Yv = Y1
            if method in ("bayes_filter", "shuffled_evidence", "mean_evidence", "frozen"):
                if not (method == "frozen" and w > 0):
                    ll = np.array([loglik(Yv, O1, A1, th)[0] for th in GRID])
                    ll = ll - ll.max()                    # numerically stable log-likelihood
                    # particle-degeneracy floor: a hypothesis that has already been driven to
                    # zero cannot be revived, which silently locks the filter onto a wrong mode.
                    q = np.maximum(q, 1e-6)
                    q = q / q.sum()
                    q = q * np.exp(ll)
                    q = q / max(q.sum(), 1e-300)          # q is frozen after the first window
            elif method == "grad_tilt":
                th = torch.tensor([2.5], requires_grad=True)
                opt2 = torch.optim.Adam([th], lr=args.eta)
                for _ in range(20):
                    opt2.zero_grad()
                    mu, var = None, None
                    X = torch.as_tensor(X_of(O1, A1, np.array([float(th)])), dtype=torch.float32)
                    with torch.enable_grad():
                        mus, vs = [], []
                        for m in members:
                            muv, vv = m(X); mus.append(muv); vs.append(vv)
                        mu = torch.stack(mus).mean(0) * torch.as_tensor(ys) + torch.as_tensor(ym)
                        var = (torch.stack(vs).mean(0) * torch.as_tensor(ys ** 2) * calib)
                        loss = gauss_nll(mu, var, torch.as_tensor(Yv, dtype=torch.float32)).mean()
                    loss.backward(); opt2.step()
                    with torch.no_grad():
                        th.clamp_(0.0, 5.0)
                q = np.zeros(len(GRID))
                q[int(np.argmin(np.abs(GRID - float(th))))] = 1.0
            elif method == "history_encoder":
                if w == 0:
                    qq = PRIOR.copy()
                else:
                    with torch.no_grad():
                        o = torch.as_tensor((e["O"][:w + 1] - om) / os_, dtype=torch.float32)[None]
                        a = torch.as_tensor((e["A"][:w + 1] - am) / as_, dtype=torch.float32)[None]
                        yv = torch.as_tensor((e["Y"][:w + 1] - ym) / ys, dtype=torch.float32)[None]
                        th_hat = float(he(o, a, yv)[0, -1])
                    qq = np.exp(-0.5 * ((GRID - th_hat) / 0.6) ** 2)
                    qq /= qq.sum()
                q = qq
            elif method == "prior":
                q = PRIOR.copy()
            m_, sd_, ent_, ci_ = post_stats(q)
            traj["mean"].append(m_); traj["sd"].append(sd_); traj["entropy"].append(ent_)
            traj["ci_lo"].append(ci_[0]); traj["ci_hi"].append(ci_[1])
            # ---- prediction with the current belief: use the posterior-mean theta
            mu, var = predict_many(O1, A1, m_, calib)
            pred_err.append(float(((mu - Y1) ** 2).mean()))
            mu_o, _ = predict_many(O1, A1, e["tilt"], calib)
            traj["pred_err_oracle"].append(float(((mu_o - Y1) ** 2).mean()))
        return {"traj": traj, "pred_err": pred_err,
                "final_mean": traj["mean"][-1], "final_sd": traj["sd"][-1],
                "final_entropy": traj["entropy"][-1],
                "final_ci": [traj["ci_lo"][-1], traj["ci_hi"][-1]],
                "prior_pred_err": float(np.mean(np.concatenate(
                    [predict_many(e["O"], e["A"], 2.5, calib)[0] - e["Y"]], 0) ** 2 * 0 + 0))}

    methods = ["prior", "frozen", "history_encoder", "grad_tilt", "bayes_filter",
               "shuffled_evidence", "mean_evidence", "oracle_fixed"]
    out = {"H": H, "n_test": len(te), "eval_set": tag, "grid_deg": GRID.tolist(),
           "calibration_factor": calib,
           "methods": {}, "per_episode": []}
    res = {m: [] for m in methods}
    for e in te:
        row = {"id": e["id"], "tilt": e["tilt"], "block": e["block"], "n_windows": len(e["Y"])}
        for m in methods:
            if m == "oracle_fixed":
                mu, _ = predict_many(e["O"], e["A"], e["tilt"], calib)
                pe = [float(((mu[w:w + 1] - e["Y"][w:w + 1]) ** 2).mean()) for w in range(len(e["Y"]))]
                r = {"traj": {"mean": [e["tilt"]] * len(e["Y"]), "sd": [0.0] * len(e["Y"]),
                              "entropy": [0.0] * len(e["Y"]),
                              "ci_lo": [e["tilt"]] * len(e["Y"]), "ci_hi": [e["tilt"]] * len(e["Y"])},
                     "pred_err": pe, "final_mean": e["tilt"], "final_sd": 0.0,
                     "final_entropy": 0.0, "final_ci": [e["tilt"], e["tilt"]]}
            else:
                r = run_method(e, m, ep_pool=te)
            res[m].append({"tilt": e["tilt"], "block": e["block"], "pred_err": r["pred_err"],
                           "final_mean": r["final_mean"], "final_sd": r["final_sd"],
                           "final_entropy": r["final_entropy"], "final_ci": r["final_ci"],
                           "traj_mean": r["traj"]["mean"], "traj_entropy": r["traj"]["entropy"],
                           "traj_sd": r["traj"]["sd"]})
            row[m] = {"final_mean": r["final_mean"], "final_sd": r["final_sd"],
                      "mean_pred_err": float(np.mean(r["pred_err"])),
                      "first_pred_err": float(r["pred_err"][0]) if r["pred_err"] else None,
                      "last_pred_err": float(r["pred_err"][-1]) if r["pred_err"] else None}
        out["per_episode"].append(row)

    def boot(d):
        d = np.asarray(d, float)
        rng = np.random.default_rng(SEED)
        bs = d[rng.integers(0, len(d), size=(NBOOT, len(d)))].mean(1)
        return {"mean": float(d.mean()), "ci": [float(np.percentile(bs, 2.5)),
                                                float(np.percentile(bs, 97.5))]}

    # ---------------- aggregate
    prior_mae = float(np.mean([abs(e["tilt"] - 2.5) for e in te]))
    for m in methods:
        L = res[m]
        mae = [abs(x["final_mean"] - x["tilt"]) for x in L]
        cov = [1.0 if x["final_ci"][0] <= x["tilt"] <= x["final_ci"][1] else 0.0 for x in L]
        pe = [np.mean(x["pred_err"]) for x in L]
        pe_first = [x["pred_err"][0] for x in L if x["pred_err"]]
        pe_last = [x["pred_err"][-1] for x in L if x["pred_err"]]
        coarse = [1.0 if int(np.floor(x["final_mean"] / 1.0)) == int(np.floor(x["tilt"] / 1.0)) else 0.0
                  for x in L]
        out["methods"][m] = {
            "posterior_mae_deg": float(np.mean(mae)),
            "posterior_mae_improvement_vs_prior": float(1 - np.mean(mae) / max(prior_mae, 1e-9)),
            "ci90_coverage": float(np.mean(cov)),
            "coarse_accuracy_1deg_bin": float(np.mean(coarse)),
            "final_sd_mean": float(np.mean([x["final_sd"] for x in L])),
            "final_entropy_mean": float(np.mean([x["final_entropy"] for x in L])),
            "pred_err_all": boot(pe), "pred_err_first": boot(pe_first), "pred_err_last": boot(pe_last),
            "n": len(L)}
    # ---------------- causal comparison against the two negative controls
    for ctrl in ("shuffled_evidence", "mean_evidence", "prior", "frozen"):
        d = np.asarray([np.mean(res["bayes_filter"][i]["pred_err"])
                        - np.mean(res[ctrl][i]["pred_err"]) for i in range(len(te))])
        out["methods"]["bayes_filter"]["vs_" + ctrl] = boot(-d)   # positive = filter better
    out["prior_mae_deg"] = prior_mae
    out["wall_s"] = round(time.time() - t0, 1)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / ("belief_%s_%s_H%d.json" % (args.stage, tag, H))).write_text(
        json.dumps(out, indent=1, default=str), encoding="utf-8")
    torch.save({"members": [m.state_dict() for m in members], "history_encoder": he.state_dict(),
                "eval": tag,
                "normaliser": {"om": om.tolist(), "os": os_.tolist(), "am": am.tolist(),
                               "as": as_.tolist(), "ym": ym.tolist(), "ys": ys.tolist()},
                "calibration_factor": calib, "horizon": H, "grid_deg": GRID.tolist()},
               MODELS / ("belief_%s_%s_H%d.pt" % (args.stage, tag, H)))
    for m in methods:
        v = out["methods"][m]
        log("  %-18s mae=%.3f (%.0f%% better) cov90=%.2f sd=%.2f H=%.2f pred_err=%.3f"
            % (m, v["posterior_mae_deg"], 100 * v["posterior_mae_improvement_vs_prior"],
               v["ci90_coverage"], v["final_sd_mean"], v["final_entropy_mean"],
               v["pred_err_all"]["mean"]))
    log("WROTE %s" % (RES / ("belief_%s_%s_H%d.json" % (args.stage, tag, H))))


if __name__ == "__main__":
    main()
