#!/usr/bin/env python3
"""M3.10.2 - evidence-calibrated world model + prerequisite gate (Task 2/3/7).

Three models per horizon, identical budget, identical episode split:
  theta          [proprio(30), action(6), theta_features(3)]
  theta_free     [proprio(30), action(6)]
  shuffled_theta [proprio, action, theta] with theta permuted ACROSS EPISODES (the theta->response
                 pairing is destroyed while the theta marginal is unchanged)

Predictive distribution = full Gaussian MIXTURE over the 5 members, so the epistemic disagreement is
kept instead of being averaged away:
    p(y) = 1/M * sum_m N(mu_m, sigma_m^2)
NLL, CRPS, coverage and PIT are all computed for the mixture.

Variance calibration (never on the test block): a global temperature is fitted on an inner
validation slice of the training block, then a per-band temperature with shrinkage toward the
global value, lambda_band = n_band / (n_band + n0).

Prerequisite gate (Task 7): the theta-conditioned model must beat BOTH theta_free and
shuffled_theta on held-out NLL with an episode-level bootstrap CI excluding 0, in BOTH directions
(train A -> test B and train B -> test A). If it does not, the stage stops before the belief filter.

Usage
  python scripts/m3_10_2/wm_and_belief.py --stage formal
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent.parent
DATA = ROOT / "data" / "m3_10_2"
RAW = DATA / "raw"
RES = DATA / "results"
MODELS = ROOT / "models" / "m3_10_2"
OUT = 6
HORIZONS = (1, 4, 8, 15)
NBOOT, SEED = 5000, 13
N0_SHRINK = 20.0

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="formal")
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--members", type=int, default=5)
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
                    "band": int(m["band"]), "block": m["block"],
                    "O": np.asarray(O, np.float32), "A": np.asarray(A, np.float32),
                    "Y": np.asarray(Y, np.float32)})
    return eps


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.head = nn.Linear(128, 2 * OUT)

    def forward(self, x):
        h = self.net(x)
        mu, lv = self.head(h).chunk(2, -1)
        return mu, torch.exp(torch.clamp(lv, -8, 3)) + 1e-4


def tfeat(t):
    u = np.asarray(t, np.float64) / 5.0
    return np.stack([u, np.sin(np.pi * u), np.cos(np.pi * u)], 1)


def gauss_nll(mu, var, y):
    return 0.5 * (torch.log(2 * math.pi * var) + (y - mu) ** 2 / var)


# ---- mixture predictive distribution utilities
def mix_nll(mus, vars_, y):
    """NLL of an equal-weight Gaussian mixture, summed over the 6 response components.

    mus, vars_: (M, N, D); returns (N,). Implemented in the log domain with a max shift so a
    single very peaked member cannot overflow.
    """
    v = np.clip(vars_, 1e-8, 1e8)
    comp = 0.5 * (np.log(2 * math.pi * v) + (y[None] - mus) ** 2 / v)   # (M,N,D)
    neg = -comp
    mx = neg.max(0)                                   # (N,D) - no keepdims, so the M axis collapses
    lse = mx + np.log(np.exp(neg - mx).sum(0))        # (N,D)
    return (math.log(mus.shape[0]) - lse).sum(-1)                        # (N,)



def _a(mu, sigma):
    z = mu / sigma
    from math import erf, exp, pi, sqrt
    phi = np.exp(-0.5 * z ** 2) / sqrt(2 * pi)
    Phi = 0.5 * (1.0 + np.vectorize(erf)(z / sqrt(2.0)))
    return 2 * sigma * phi + mu * (2 * Phi - 1.0)


def mix_crps(mus, vars_, y):
    """CRPS of an equal-weight Gaussian mixture (closed form), summed over the 6 components."""
    M = mus.shape[0]
    vars_ = np.clip(vars_, 1e-8, 1e8)
    sig = np.sqrt(vars_)
    term1 = _a(y[None] - mus, sig).mean(0)
    pair = 0.0
    for i in range(M):
        for j in range(M):
            pair = pair + _a(mus[i] - mus[j], np.sqrt(vars_[i] + vars_[j]))
    term2 = 0.5 * pair / (M * M)
    return (term1 - term2).sum(-1)                                       # (N,)


def fit_block(Xtr, Ytr, cfg_seed):
    torch.manual_seed(cfg_seed)
    m = MLP(Xtr.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.as_tensor(Xtr, dtype=torch.float32)
    yt = torch.as_tensor(Ytr, dtype=torch.float32)
    for _ in range(args.epochs):
        opt.zero_grad()
        perm = torch.randperm(len(xt))
        mu, var = m(xt[perm])
        loss = gauss_nll(mu, var, yt[perm]).mean()
        loss.backward(); opt.step()
    m.eval()
    return m


def predict(models, X, y_mean, y_std):
    x = torch.as_tensor(X, dtype=torch.float32)
    mus, vs = [], []
    with torch.no_grad():
        for m in models:
            mu, v = m(x)
            mus.append(mu.numpy() * y_std + y_mean)
            vs.append(v.numpy() * (y_std ** 2))
    return np.stack(mus), np.stack(vs)


def calibrate(mus, vs, Y, bands, n0=N0_SHRINK):
    """global then per-band variance temperature, fitted by matching 90% coverage; shrinkage to the
    global value. All fits happen on the validation slice only."""
    def cov90(mus, vs, Y, k):
        z = np.abs(Y - mus.mean(0)) / np.sqrt(vs.mean(0) * k)
        return float((z <= 1.645).mean())
    lo, hi = 0.05, 500.0
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        if cov90(mus, vs, Y, mid) < 0.90:
            lo = mid
        else:
            hi = mid
    glob = math.sqrt(lo * hi)
    per_band = {}
    for b in np.unique(bands):
        m = bands == b
        if m.sum() < 10:
            per_band[int(b)] = glob
            continue
        lo, hi = 0.05, 500.0
        for _ in range(30):
            mid = math.sqrt(lo * hi)
            if cov90(mus[:, m], vs[:, m], Y[m], mid) < 0.90:
                lo = mid
            else:
                hi = mid
        local = math.sqrt(lo * hi)
        w = m.sum() / (m.sum() + n0)
        per_band[int(b)] = math.exp(w * math.log(local) + (1 - w) * math.log(glob))
    return {"global": glob, "per_band": per_band}


def band_scale(calib, bands):
    return np.array([calib["per_band"].get(int(b), calib["global"]) for b in bands])


def boot(v, seed=SEED):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(NBOOT, len(v)))].mean(1)
    return {"mean": float(v.mean()), "ci": [float(np.percentile(bs, 2.5)),
                                            float(np.percentile(bs, 97.5))],
            "p_le0": float((bs <= 0).mean()), "n": int(len(v))}


def main():
    t0 = time.time()
    RES.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    summary = {"stage": args.stage, "horizons": {},
               "gate_criteria": {"theta_must_beat_theta_free": True,
                                 "theta_must_beat_shuffled_theta": True,
                                 "both_blocks": True, "episode_bootstrap_ci_excludes_0": True}}
    for H in HORIZONS:
        eps = load(H)
        if len(eps) < 20:
            log("H=%d only %d episodes, skipping" % (H, len(eps)))
            continue
        A_eps = [e for e in eps if e["block"] == "A"]
        B_eps = [e for e in eps if e["block"] == "B"]
        res = {"H": H, "n_A": len(A_eps), "n_B": len(B_eps),
               "tilt_A": [min(e["tilt"] for e in A_eps), max(e["tilt"] for e in A_eps)],
               "tilt_B": [min(e["tilt"] for e in B_eps), max(e["tilt"] for e in B_eps)],
               "directions": {}}
        for (tr_eps, te_eps, tag) in ((A_eps, B_eps, "A_to_B"), (B_eps, A_eps, "B_to_A")):
            # inner validation slice of the TRAIN block (never the test block)
            n_val = max(6, len(tr_eps) // 4)
            val_eps = tr_eps[-n_val:]
            fit_eps = tr_eps[:-n_val]
            O = np.concatenate([e["O"] for e in fit_eps], 0)
            Aa = np.concatenate([e["A"] for e in fit_eps], 0)
            Y = np.concatenate([e["Y"] for e in fit_eps], 0)
            T = np.concatenate([np.full(len(e["Y"]), e["tilt"]) for e in fit_eps])
            om, os_ = O.mean(0), O.std(0) + 1e-8
            am, as_ = Aa.mean(0), Aa.std(0) + 1e-8
            ym, ys = Y.mean(0), Y.std(0) + 1e-8
            rng_t = np.random.default_rng(SEED + H)
            ep_tilts = np.array([e["tilt"] for e in fit_eps])
            perm_tilts = rng_t.permutation(ep_tilts)
            T_shuf = np.concatenate([np.full(len(e["Y"]), perm_tilts[i])
                                     for i, e in enumerate(fit_eps)])

            def build(view, O_, A_, T_):
                base = np.concatenate([(O_ - om) / os_, (A_ - am) / as_], 1)
                if view == "theta_free":
                    return base
                if view == "theta":
                    return np.concatenate([base, tfeat(T_)], 1)
                return np.concatenate([base, tfeat(T_)], 1)

            Xtr = {v: build(v, O, Aa, T) for v in ("theta", "theta_free")}
            Xtr["shuffled_theta"] = build("theta", O, Aa, T_shuf)
            Xtr["theta_free"] = build("theta_free", O, Aa, T)
            Yn = (Y - ym) / ys
            views = {}
            norm = {"om": om.tolist(), "os": os_.tolist(), "am": am.tolist(), "as": as_.tolist(),
                    "ym": ym.tolist(), "ys": ys.tolist()}
            for v in ("theta", "theta_free", "shuffled_theta"):
                views[v] = [fit_block(Xtr[v], Yn, 1000 * H + i + (0 if v == "theta" else
                                                                 (7 if v == "theta_free" else 13))
                                      ) for i in range(args.members)]
            if tag == "A_to_B":
                torch.save({"views": {v: [m.state_dict() for m in views[v]] for v in views},
                            "normaliser": norm, "horizon": H, "direction": tag},
                           MODELS / ("H%d_A_to_B.pt" % H))
            # ---- calibration on the inner validation slice (band-wise shrinkage)
            Ov = np.concatenate([e["O"] for e in val_eps], 0)
            Av = np.concatenate([e["A"] for e in val_eps], 0)
            Yv = np.concatenate([e["Y"] for e in val_eps], 0)
            Tv = np.concatenate([np.full(len(e["Y"]), e["tilt"]) for e in val_eps])
            Bv = np.concatenate([np.full(len(e["Y"]), e["band"]) for e in val_eps])
            calib = {}
            for v in views:
                Xv = build(v, Ov, Av, Tv)
                mus, vs = predict(views[v], Xv, ym, ys)
                calib[v] = calibrate(mus, vs, Yv, Bv)
            # ---- evaluation on the held-out block
            Oe = np.concatenate([e["O"] for e in te_eps], 0)
            Ae = np.concatenate([e["A"] for e in te_eps], 0)
            Ye = np.concatenate([e["Y"] for e in te_eps], 0)
            Te = np.concatenate([np.full(len(e["Y"]), e["tilt"]) for e in te_eps])
            Be = np.concatenate([np.full(len(e["Y"]), e["band"]) for e in te_eps])
            eidx = np.concatenate([np.full(len(e["Y"]), i) for i, e in enumerate(te_eps)])
            out = {}
            for v in views:
                Xe = build(v, Oe, Ae, Te)
                mus, vs = predict(views[v], Xe, ym, ys)
                k = band_scale(calib[v], Be)[None, :, None]
                vs = vs * k
                nll = mix_nll(mus, vs, Ye)
                crps = mix_crps(mus, vs, Ye)
                rmse = np.sqrt(((mus.mean(0) - Ye) ** 2).mean(1))
                z = np.abs(Ye - mus.mean(0)) / np.sqrt(vs.mean(0))
                per_ep_nll = np.array([nll[eidx == i].mean() for i in range(len(te_eps))])
                per_ep_rmse = np.array([rmse[eidx == i].mean() for i in range(len(te_eps))])
                per_ep_crps = np.array([crps[eidx == i].mean() for i in range(len(te_eps))])
                out[v] = {"nll": float(nll.mean()), "crps": float(crps.mean()),
                          "rmse": float(rmse.mean()),
                          "coverage50": float((z <= 0.674).mean()),
                          "coverage80": float((z <= 1.282).mean()),
                          "coverage90": float((z <= 1.645).mean()),
                          "pit_hist": np.histogram(
                              np.clip(np.vectorize(lambda q: q)(0.5 * (1 + np.vectorize(
                                  math.erf)((Ye - mus.mean(0)) / np.sqrt(2 * vs.mean(0))))), 0, 1),
                              bins=10, range=(0, 1))[0].tolist(),
                          "calibration": calib[v],
                          "per_episode_nll": per_ep_nll.tolist(),
                          "per_episode_rmse": per_ep_rmse.tolist(),
                          "per_episode_crps": per_ep_crps.tolist(),
                          "per_band_rmse": {str(int(b)): float(np.sqrt(
                              ((mus.mean(0)[Be == b] - Ye[Be == b]) ** 2).mean()))
                              for b in np.unique(Be)}}
            arr = lambda k, f: np.asarray([o[k][f] for o in out.values()]) if False else None
            d_nll_free = (np.asarray(out["theta_free"]["per_episode_nll"])
                          - np.asarray(out["theta"]["per_episode_nll"]))
            d_nll_shuf = (np.asarray(out["shuffled_theta"]["per_episode_nll"])
                          - np.asarray(out["theta"]["per_episode_nll"]))
            d_rmse_free = (np.asarray(out["theta_free"]["per_episode_rmse"])
                           - np.asarray(out["theta"]["per_episode_rmse"]))
            res["directions"][tag] = {"views": out,
                                      "theta_beats_theta_free_nll": boot(d_nll_free),
                                      "theta_beats_shuffled_nll": boot(d_nll_shuf),
                                      "theta_beats_theta_free_rmse": boot(d_rmse_free)}
            log("H=%-2d %-6s theta nll=%.4f rmse=%.3f crps=%.3f cov90=%.2f | free nll=%.4f "
                "rmse=%.3f | shuf nll=%.4f | dNLL(free-theta)=%+.4f CI[%+.4f,%+.4f] "
                "dNLL(shuf-theta)=%+.4f CI[%+.4f,%+.4f]"
                % (H, tag, out["theta"]["nll"], out["theta"]["rmse"], out["theta"]["crps"],
                   out["theta"]["coverage90"], out["theta_free"]["nll"],
                   out["theta_free"]["rmse"], out["shuffled_theta"]["nll"],
                   res["directions"][tag]["theta_beats_theta_free_nll"]["mean"],
                   res["directions"][tag]["theta_beats_theta_free_nll"]["ci"][0],
                   res["directions"][tag]["theta_beats_theta_free_nll"]["ci"][1],
                   res["directions"][tag]["theta_beats_shuffled_nll"]["mean"],
                   res["directions"][tag]["theta_beats_shuffled_nll"]["ci"][0],
                   res["directions"][tag]["theta_beats_shuffled_nll"]["ci"][1]))
        summary["horizons"][str(H)] = res
    # ---------------- prerequisite gate
    def passes(dir_key, key):
        v = summary["horizons"]
        hs = [h for h in v if dir_key in v[h]["directions"]]
        if not hs:
            return False
        return all(v[h]["directions"][dir_key][key]["ci"][0] > 0 for h in hs)
    gate = {"theta_beats_free_A_to_B": passes("A_to_B", "theta_beats_theta_free_nll"),
            "theta_beats_free_B_to_A": passes("B_to_A", "theta_beats_theta_free_nll"),
            "theta_beats_shuffled_A_to_B": passes("A_to_B", "theta_beats_shuffled_nll"),
            "theta_beats_shuffled_B_to_A": passes("B_to_A", "theta_beats_shuffled_nll")}
    gate["per_horizon_pass_counts"] = {
        "theta_beats_free": sum(1 for h in summary["horizons"]
                                if "A_to_B" in summary["horizons"][h]["directions"]
                                and summary["horizons"][h]["directions"]["A_to_B"]
                                ["theta_beats_theta_free_nll"]["ci"][0] > 0),
        "n_horizons": len(summary["horizons"])}
    gate["PASS"] = bool(all(gate.values()))
    gate["note"] = ("the CI of dNLL(control - theta) must be strictly positive at EVERY horizon in "
                    "BOTH directions")
    summary["prerequisite_gate"] = gate
    summary["wall_s"] = round(time.time() - t0, 1)
    (RES / "wm_gate.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    log("\nPREREQUISITE GATE PASS = %s" % gate["PASS"])
    log(json.dumps(gate, indent=1))
    log("WROTE %s" % (RES / "wm_gate.json"))


if __name__ == "__main__":
    main()
