#!/usr/bin/env python3
"""M3.11.1 - shared library: belief dataset, Innovation-Gated Recurrent Belief Updater, metrics.

Everything the named entry-point scripts do is implemented here so the numbers cannot drift
between them.  Only deployable quantities enter the model; the privileged angle is carried
alongside purely as the supervised target.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m3_11_0"))

M11 = ROOT / "data" / "m3_11_0" / "results"
RES = ROOT / "data" / "m3_11_1"
HORIZONS = (1, 4, 8, 15)
RELIABLE_H = (4, 8)
FIVE = ("insertion_depth_mm", "lateral_offset_x_mm", "lateral_offset_y_mm",
        "axis_error_x_deg", "axis_error_y_deg")
# index 0 of the 5 outcome components is insertion depth: the only one that M3.11.0 passes
DEPTH = 0


# -------------------------------------------------------------------------------- geometry
def theta_from_axis(a):
    a = np.asarray(a, float)
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
    return np.degrees(np.arcsin(np.clip(a[..., :2], -1.0, 1.0)))


# -------------------------------------------------------------------------------- dataset
def load_belief_dataset(stage="formal", wm_variant="multimodal"):
    """Returns a dict of per-step arrays plus per-episode labels.

    Per step t of an episode, the innovation for horizon h is
        r(t, h) = Y_obs(t) - Yhat_wm(t | t-h)
    where Yhat_wm(t|t-h) is the M3.11.0 prediction produced at step t-h by the model that was
    NOT trained on this episode's block.  Y_obs(t) is the deployable observer outcome.
    """
    d = dict(np.load(M11 / ("wm_dataset_%s.npz" % stage), allow_pickle=True))
    ds = dict(np.load(M11 / ("outcome_dataset_%s.npz" % stage), allow_pickle=True))
    P = np.load(M11 / ("wm_predictions_%s.npz" % stage), allow_pickle=True)
    O = dict(np.load(M11 / "observer_geometric.npz", allow_pickle=True))

    ep = d["episode"].astype(int)
    n = len(ep)
    ep_ids = d["episode_index"].astype(int)
    lengths = d["length"].astype(int)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(int)
    t_in_ep = d["t"].astype(int)
    block_of = dict(zip([int(x) for x in ep_ids], [str(x) for x in d["block"]]))
    band_of = dict(zip([int(x) for x in ep_ids], [int(x) for x in d["band"]]))
    blocks = np.array([block_of[int(e)] for e in ep])
    bands = np.array([band_of[int(e)] for e in ep])

    theta_gt_ep, theta_obs_ep, obs_spread = {}, {}, {}
    for i, e in enumerate(ep_ids):
        theta_gt_ep[int(e)] = theta_from_axis(ds["hole_axis_gt"][offsets[i]].astype(float))
    for e in np.unique(O["episode"].astype(int)):
        m = (O["episode"].astype(int) == e) & O["valid"].astype(bool) & np.isfinite(O["est_ax"])
        if m.sum() == 0:
            m = (O["episode"].astype(int) == e) & np.isfinite(O["est_ax"])
        if m.sum() == 0:
            continue
        axes = np.stack([O["est_ax"][m], O["est_ay"][m], O["est_az"][m]], 1)
        ax = np.median(axes, 0)
        ax = ax / (np.linalg.norm(ax) + 1e-12)
        theta_obs_ep[int(e)] = theta_from_axis(ax)
        obs_spread[int(e)] = float(np.std(np.degrees(np.arccos(np.clip(axes @ ax, -1, 1)))))

    # innovations, per horizon, using the cross-block model
    innov = {h: np.full((n, 5), np.nan, np.float32) for h in HORIZONS}
    innov_gt = {h: np.full((n, 5), np.nan, np.float32) for h in HORIZONS}
    sigma = {h: np.full((n, 5), np.nan, np.float32) for h in HORIZONS}
    validmask = {h: np.zeros(n, bool) for h in HORIZONS}
    meas_obs = d["Yhat"].astype(np.float64)
    meas_gt = d["Y_now"].astype(np.float64)
    for h in HORIZONS:
        for direction in ("A_to_B", "B_to_A"):
            kmu = "%s|%s|H%d||mu" % (wm_variant, direction, h)
            ksd = "%s|%s|H%d||sd" % (wm_variant, direction, h)
            if kmu not in P.files:
                continue
            mu = P[kmu]
            sd = P[ksd] if ksd in P.files else np.full_like(mu, np.nan)
            want_block = "B" if direction == "A_to_B" else "A"
            for i in range(n - h):
                if ep[i] != ep[i + h] or blocks[i] != want_block:
                    continue
                innov[h][i + h] = meas_obs[i + h] - mu[i]
                innov_gt[h][i + h] = meas_gt[i + h] - mu[i]
                sigma[h][i + h] = sd[i]
                validmask[h][i + h] = True
        validmask[h] &= np.isfinite(innov[h]).all(1)

    # context: deployable only.  joint velocities, ee velocities, applied action, observer outcome
    obs = d["obs"].astype(np.float32)
    ctx = np.concatenate([obs[:, 7:13], d["action"].astype(np.float32),
                          d["Yhat"].astype(np.float32)], 1)
    theta_gt = np.stack([theta_gt_ep[int(e)] for e in ep])
    theta_obs = np.stack([theta_obs_ep.get(int(e), [np.nan, np.nan]) for e in ep])
    return {"episode": ep, "episode_index": ep_ids, "length": lengths, "offsets": offsets,
            "t": t_in_ep, "block": blocks, "band": bands, "n": n,
            "theta_gt": theta_gt, "theta_obs": theta_obs,
            "theta_gt_ep": theta_gt_ep, "theta_obs_ep": theta_obs_ep,
            "obs_spread": obs_spread, "innov": innov, "innov_gt": innov_gt, "sigma": sigma,
            "valid": validmask, "ctx": ctx, "phase": d["phase"]}


def episode_rows(D):
    """Iterate (episode_id, slice) for every episode in the dataset."""
    for i, e in enumerate(D["episode_index"]):
        s, T = int(D["offsets"][i]), int(D["length"][i])
        yield int(e), slice(s, s + T)


# -------------------------------------------------------------------------------- features
def feature_block(D, mode, H_reliable=RELIABLE_H):
    """mode in {reliable, full, zero, none}.  Returns (X_step, mask_step)."""
    n = D["n"]
    if mode == "none":
        # method C carries no innovation at all; a single constant column keeps the same tensor
        # shape so the architecture is otherwise identical
        return np.zeros((n, 1), np.float32), np.ones(n, bool)
    if mode == "full":
        hs = HORIZONS
    else:
        hs = H_reliable
    cols, masks = [], []
    for h in hs:
        r = D["innov"][h].copy()
        s = D["sigma"][h].copy()
        if mode == "zero":
            r = np.zeros_like(r)
        # normalise the innovation by the world-model predictive spread so that a step whose
        # prediction was already uncertain does not shout
        r = r / np.maximum(s, 1e-6)
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
        cols += [r, s]
        masks.append(D["valid"][h])
    X = np.concatenate(cols, 1).astype(np.float32)
    m = np.any(np.stack(masks, 1), 1)
    return X, m


# -------------------------------------------------------------------------------- model
def torch_model(x_dim, ctx_dim, hidden=16):
    import torch
    import torch.nn as nn

    class Updater(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(x_dim, hidden), nn.Tanh(),
                                     nn.Linear(hidden, hidden), nn.Tanh())
            self.gate = nn.Sequential(nn.Linear(x_dim + hidden, 1), nn.Sigmoid())
            self.ctx = nn.Sequential(nn.Linear(ctx_dim, hidden), nn.Tanh())
            self.gru = nn.GRUCell(hidden, hidden)
            self.head_mu = nn.Linear(hidden, 2)
            self.head_L = nn.Linear(hidden, 3)      # lower-triangular Cholesky, log-diag
            self.register_buffer("log_floor", torch.tensor(-5.0))

        def step(self, x, c, hprev):
            e = self.enc(x)
            w = self.gate(torch.cat([x, hprev], 1))
            inp = e + self.ctx(c)
            hn = self.gru(inp, hprev)
            # the reliability gate decides how much of the new evidence reaches the belief
            hnew = hprev + w * (hn - hprev)
            dmu = self.head_mu(hnew)
            t = self.head_L(hnew)
            logd0 = self.log_floor + torch.nn.functional.softplus(t[:, 0])
            logd1 = self.log_floor + torch.nn.functional.softplus(t[:, 1])
            return hnew, dmu, logd0, t[:, 2], w

        def forward(self, x, c):
            B, T, _ = x.shape
            h = torch.zeros(B, self.gru.hidden_size, dtype=x.dtype, device=x.device)
            mus, logd0, logd1, off, ws = [], [], [], [], []
            for k in range(T):
                h, dmu, a0, a1, w = self.step(x[:, k], c[:, k], h)
                mus.append(dmu); logd0.append(a0); logd1.append(a1); off.append(a1); ws.append(w)
            return (torch.stack(mus, 1), torch.stack(logd0, 1), torch.stack(logd1, 1),
                    torch.stack(off, 1), torch.stack(ws, 1))

    return Updater()


def unpack_cov(logd0, logd1, off):
    """Cholesky -> (sigma_major, sigma_minor, rho) for a 2x2 covariance."""
    import torch
    s0 = torch.exp(logd0)
    s1 = torch.exp(logd1)
    nrm = torch.sqrt(s0 * s0 + s1 * s1)
    c = off / (1.0 + off.abs())
    return s0, s1, c


def nll_2d(dmu, logd0, logd1, off, target):
    import torch
    s0 = torch.exp(logd0)
    s1 = torch.exp(logd1)
    c = off / (1.0 + off.abs())
    a = dmu[:, :, 0] - target[:, :, 0]
    b = dmu[:, :, 1] - target[:, :, 1]
    d0 = (a - c * b) / (s0 * torch.sqrt(1.0 - c * c))
    d1 = b / s1
    quad = d0 * d0 + d1 * d1
    logdet = 2.0 * (logd0 + logd1) + torch.log(1.0 - c * c)
    return 0.5 * (quad + logdet + 2.0 * math.log(2.0 * math.pi))


# -------------------------------------------------------------------------------- training
def build_sequences(D, ids, X, mask, ctx_mu=None, ctx_sd=None, stride=1):
    """Pad sequences of equal length; return (X_seq, C_seq, M_seq, Y_seq, OBS_seq).

    With stride > 1 the replay visits every stride-th step plus the episode's last step.  The
    measured lag-1 autocorrelation of the innovation is 0.998, so this is a faithful subsampling
    of a smooth signal, not a change of experiment; see field_contract.json.
    """
    ridx = {int(e): i for i, e in enumerate(D["episode_index"])}
    lens = []
    for e in ids:
        L0 = int(D["length"][ridx[int(e)]])
        n = (L0 - 1) // stride + 1
        lens.append(n + (1 if (L0 - 1) % stride else 0))
    T = max(lens)
    B = len(ids)
    xd = X.shape[1]
    Xs = np.zeros((B, T, xd), np.float32)
    Cs = np.zeros((B, T, D["ctx"].shape[1]), np.float32)
    Ms = np.zeros((B, T), bool)
    Ys = np.zeros((B, T, 2), np.float32)
    OBs = np.zeros((B, T, 2), np.float32)
    for b, e in enumerate(ids):
        i = ridx[int(e)]
        s, L = int(D["offsets"][i]), int(D["length"][i])
        idx = np.arange(0, L, stride)
        if idx[-1] != L - 1:
            idx = np.append(idx, L - 1)
        rows = s + idx
        n = len(rows)
        Xs[b, :n] = X[rows]
        c = D["ctx"][rows]
        if ctx_mu is not None:
            c = (c - ctx_mu) / ctx_sd
        Cs[b, :n] = c
        Ms[b, :n] = True
        Ys[b, :n] = D["theta_gt"][rows]
        OBs[b, :n] = D["theta_obs"][rows]
    return Xs, Cs, Ms, Ys, OBs


def train_one(Xs, Cs, Ms, Ys, OBs, seed=0, hidden=16, epochs=60, lr=2e-3, wd=1e-4,
              batch_ep=8, init_jitter=1.0, verbose=False):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    B, T, xd = Xs.shape
    model = torch_model(xd, Cs.shape[2], hidden=hidden)
    # the head predicts a CORRECTION on top of the initial observer estimate, so mu_0 = theta_obs
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.as_tensor(Xs, dtype=torch.float32)
    Ct = torch.as_tensor(Cs, dtype=torch.float32)
    Yt = torch.as_tensor(Ys, dtype=torch.float32)
    OBt = torch.as_tensor(OBs, dtype=torch.float32)
    Mt = torch.as_tensor(Ms)
    idx = np.arange(B)
    for ep in range(epochs):
        model.train()
        rng.shuffle(idx)
        for i in range(0, B, batch_ep):
            b = idx[i:i + batch_ep]
            dmu, ld0, ld1, off, _w = model(Xt[b], Ct[b])
            mu = OBt[b] + dmu
            nll = nll_2d(mu, ld0, ld1, off, Yt[b])
            w = Mt[b].float()
            # episode-normalised: each episode contributes equally regardless of its length
            per_ep = (nll * w).sum(1) / w.sum(1).clamp_min(1.0)
            loss = per_ep.mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
    model.eval()
    return model


def predict(model, Xs, Cs, OBs):
    import torch
    with torch.no_grad():
        dmu, ld0, ld1, off, w = model(torch.as_tensor(Xs, dtype=torch.float32),
                                      torch.as_tensor(Cs, dtype=torch.float32))
    mu = np.asarray(OBs) + dmu.numpy()
    s0 = np.exp(ld0.numpy()); s1 = np.exp(ld1.numpy())
    c = off.numpy() / (1.0 + np.abs(off.numpy()))
    return {"mu": mu, "s0": s0, "s1": s1, "rho": c, "gate": w.numpy()[:, :, 0]}


# -------------------------------------------------------------------------------- metrics
def cov_mat(s0, s1, rho):
    c0 = s0 ** 2
    c1 = s1 ** 2
    cc = rho * s0 * s1
    return np.stack([np.stack([c0, cc], -1), np.stack([cc, c1], -1)], -2)


def inv2(S):
    a, b, c, d = S[..., 0, 0], S[..., 0, 1], S[..., 1, 0], S[..., 1, 1]
    det = a * d - b * c
    det = np.where(np.abs(det) < 1e-18, 1e-18, det)
    return np.stack([np.stack([d, -b], -1), np.stack([-c, a], -1)], -2) / det[..., None, None]


def gaussian_nll(mu, S, y):
    d = (y - mu)[..., None]
    Si = inv2(S)
    quad = np.einsum("...i,...ij,...j->...", (y - mu), Si, (y - mu))
    sign, logdet = np.linalg.slogdet(S)
    return 0.5 * (quad + logdet + 2.0 * math.log(2.0 * math.pi))


def interior_coverage(mu, S, y, level):
    from math import sqrt
    z = sqrt(2.0) * _erfinv(level)
    d = y - mu
    Si = inv2(S)
    quad = np.einsum("...i,...ij,...j->...", d, Si, d)
    # per-axis interval coverage is what the preregistration asks for (50% / 90% credible
    # intervals per component), so both are reported
    maha = np.sqrt(np.maximum(quad, 0.0))
    chi2_2 = -2.0 * math.log(1.0 - level)
    joint = float(np.mean(maha <= math.sqrt(chi2_2)))
    per_axis = []
    for k in range(2):
        per_axis.append(float(np.mean(np.abs(d[..., k]) <= z * np.sqrt(S[..., k, k]))))
    return {"joint": joint, "axis0": per_axis[0], "axis1": per_axis[1]}


def _erfinv(x):
    a = 0.147
    ln = math.log(1 - x * x)
    t = 2 / (math.pi * a) + ln / 2
    return math.copysign(math.sqrt(math.sqrt(t * t - ln / a) - t), x)


def rmse2(pred, true):
    return float(np.sqrt(np.mean(np.sum((pred - true) ** 2, -1))))


def trim_episodes(D, ids, mode="final"):
    """Final-step index per episode (causal: the last step of the episode)."""
    out = {}
    for e in ids:
        i = int(np.where(D["episode_index"] == e)[0][0])
        s, L = int(D["offsets"][i]), int(D["length"][i])
        out[e] = s + L - 1 if mode == "final" else s
    return out


def episode_bootstrap_paired(a_vals, b_vals, n=5000, seed=0):
    """Episode-level paired bootstrap of mean(b) - mean(a) on per-episode scalars."""
    rng = np.random.default_rng(seed)
    a = np.asarray(a_vals, float); b = np.asarray(b_vals, float)
    d = b - a
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return {"mean_delta": float(d.mean()),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n_episodes": int(len(d))}
