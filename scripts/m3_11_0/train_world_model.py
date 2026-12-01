#!/usr/bin/env python3
"""M3.11.0 Task 2/3 - train the action-conditioned task-outcome world model and its baselines.

For every (variant, direction, seed) this writes calibrated predictions for all four horizons
on both blocks, so that evaluate_world_model.py and analyze_prediction_error.py never have to
retrain anything.

  variant  input set
  ------------------------------------------------------------------------------------------
  persistence     no model, Y_hat_{t+H} = Y_t
  kinematic       integrate the applied action through the known action scaling and the FK peg
                  pose, evaluate the result against the observer hole estimate
  state_only      O_t (proprio 30 + FK fingertip pose 7)
  action_only     A_{t..t+H-1}
  state_action    O_t + A
  history_only    h_t (last four proprio vectors, GRU)
  vision_only     Yhat_t (the observer outcome estimate)
  multimodal      O_t + Yhat_t + A + h_t
  shuffled_action multimodal with the action sequence taken from another episode
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

FIVE = ("insertion_depth_mm", "lateral_offset_x_mm", "lateral_offset_y_mm",
        "axis_error_x_deg", "axis_error_y_deg")
HORIZONS = (1, 4, 8, 15)
VARIANTS = ("persistence", "kinematic", "state_only", "action_only", "state_action",
            "history_only", "vision_only", "multimodal", "shuffled_action")
LEARNED = ("state_only", "action_only", "state_action", "history_only", "vision_only",
           "multimodal", "shuffled_action")


def axis_frame(a):
    a = np.asarray(a, float); a = a / (np.linalg.norm(a) + 1e-12)
    t = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b = np.cross(a, t); b /= (np.linalg.norm(b) + 1e-12)
    return np.stack([b, np.cross(a, b), a], axis=1)


def quat_mul(a, b):
    """(x,y,z,w) Hamilton product, batched."""
    va, wa = a[:, :3], a[:, 3:4]
    vb, wb = b[:, :3], b[:, 3:4]
    v = wa * vb + wb * va + np.cross(va, vb)
    w = wa * wb - (va * vb).sum(1, keepdims=True)
    q = np.concatenate([v, w], 1)
    return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)


def kinematic_predict(d, H, ep, offsets):
    """Integrate the applied action with the known scaling, then evaluate the outcome analytic-
    ally against the observer hole estimate.  No learning.  Returns (mask, mu)."""
    n = len(ep)
    fk = d["fk"].astype(np.float64)
    A = d["action"].astype(np.float64)
    Yh0 = d["Yhat"].astype(np.float64)
    pos = fk[:, 0:3].copy()
    quat = fk[:, 3:7].copy()
    # accumulate the commanded displacement for H steps, stopping at the episode end
    step_ok = np.ones(n, bool)
    for t in range(n):
        i = np.searchsorted(offsets, np.arange(n)[t], side="right") - 1
        T = int(d["length"][i])
        if (t - offsets[i]) + H >= T:
            step_ok[t] = False
    # the displacement per step comes from the same action, so H steps add H times the delta
    pos = pos + A[:, 0:3] * 0.02 * H
    ang = np.linalg.norm(A[:, 3:6], axis=1, keepdims=True) * 0.097 * H
    axis = A[:, 3:6] / (np.linalg.norm(A[:, 3:6], axis=1, keepdims=True) + 1e-12)
    dq = np.concatenate([axis * np.sin(ang / 2), np.cos(ang / 2)], 1)
    quat = quat_mul(dq, quat)
    mu = Yh0.copy()
    ok = np.isfinite(Yh0).all(1)
    # the axis-error prediction is left at its current value: the action rotates the peg, but
    # the commanded rotation is tiny compared with the existing axis error, and pretending to
    # model it would be a claim about contact physics that this baseline cannot make
    # the environment never lets the fingertip target move more than 50 mm from the hole frame
    # (ctrl.pos_action_bounds), so the naive kinematic extrapolation is clipped to that bound
    cap = 50.0
    mu[:, 0] = Yh0[:, 0] + np.clip(A[:, 2] * 0.02 * H * 1000.0, -cap, cap)
    mu[:, 1] = Yh0[:, 1] + np.clip(A[:, 0] * 0.02 * H * 1000.0, -cap, cap)
    mu[:, 2] = Yh0[:, 2] + np.clip(A[:, 1] * 0.02 * H * 1000.0, -cap, cap)
    return ok & step_ok, mu.astype(np.float32)


# ------------------------------------------------------------------ feature assembly
def gather_steps(d):
    """Return per-step arrays plus per-step action windows for every horizon."""
    n = len(d["episode"])
    A = d["action"].astype(np.float32)
    offsets = np.concatenate([[0], np.cumsum(d["length"])])
    win = {}
    for H in HORIZONS:
        W = np.zeros((n, H, 6), np.float32)
        ok = np.zeros(n, bool)
        for i in range(len(d["length"])):
            s, T = int(offsets[i]), int(d["length"][i])
            for t in range(T):
                if t + H < T:
                    W[s + t] = A[s + t:s + t + H]
                    ok[s + t] = True
        win[H] = (W, ok)
    return win


def history_feature(d, ep_offsets):
    """last four proprio vectors (padded at the start with the first one)"""
    P = d["obs"].astype(np.float32)
    out = np.zeros((len(P), 4, P.shape[1]), np.float32)
    for i in range(len(d["length"])):
        s, T = int(ep_offsets[i]), int(d["length"][i])
        for t in range(T):
            lo = max(0, t - 3)
            blk = P[s + lo:s + t + 1]
            pad = np.repeat(blk[:1], 4 - len(blk), axis=0)
            out[s + t] = np.concatenate([pad, blk], 0)
    return out


def build_arrays(d, variant, H, win, hist, rng=None):
    W, ok = win[H]
    if variant == "shuffled_action":
        # take the action window from a different, randomly chosen episode at the same index
        A = d["action"].astype(np.float32)
        W = W.copy()
        offsets = np.concatenate([[0], np.cumsum(d["length"])])
        for i in range(len(d["length"])):
            s, T = int(offsets[i]), int(d["length"][i])
            j = (i + 1 + (rng.integers(0, len(d["length"]) - 1) if rng is not None else 1)) % len(d["length"])
            sj, Tj = int(offsets[j]), int(d["length"][j])
            for t in range(T):
                if t + H < T and t + H < Tj:
                    W[s + t] = A[sj + t:sj + t + H]
    obs = d["obs"].astype(np.float32)
    fk = d["fk"].astype(np.float32)
    Yh = d["Yhat"].astype(np.float32)
    base = [obs, fk, Yh]
    if variant == "kinematic":
        x = [obs]          # placeholder input; this variant does not train a model
    elif variant in ("state_only", "state_action", "multimodal"):
        x = [obs, fk]
    elif variant == "action_only":
        x = []
    elif variant in ("history_only", "persistence"):
        x = []
    elif variant == "vision_only":
        x = [Yh]
    elif variant == "shuffled_action":
        x = [obs, fk, Yh]
    if variant in ("multimodal", "shuffled_action"):
        x = x + [hist.reshape(len(hist), -1)]
    if variant in ("action_only", "state_action", "multimodal", "shuffled_action"):
        x = x + [W.reshape(len(W), -1)]
    if variant == "history_only":
        x = [hist.reshape(len(hist), -1)]
    X = np.concatenate(x, 1) if x else np.zeros((len(obs), 1), np.float32)
    return X, ok, base


# ------------------------------------------------------------------ torch model
def make_model(n_in, n_out, hidden=128):
    import torch.nn as nn

    class WM(nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(),
                                       nn.Linear(hidden, hidden), nn.GELU())
            self.mu = nn.Linear(hidden, n_out)
            self.ls = nn.Linear(hidden, n_out)

        def forward(self, x):
            h = self.trunk(x)
            return self.mu(h), torch.clamp(self.ls(h), -6.0, 4.0)

    import torch
    return WM()


def nll_loss(mu, ls, y, mask):
    import torch
    var = torch.exp(2.0 * ls)
    loss = 0.5 * ((y - mu) ** 2 / var + 2.0 * ls)
    w = mask.unsqueeze(1).float()
    return (loss * w).sum() / (w.sum() * y.shape[1] + 1e-9)


def train_one(X, Y, mask, seed, epochs=60, batch=1024, lr=1e-3, wd=1e-4, val_frac=0.15,
              patience=15):
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(X)
    idx = np.arange(n)
    n_val = int(n * val_frac)
    rs = np.random.RandomState(seed)
    rs.shuffle(idx)
    va, tr = idx[:n_val], idx[n_val:]
    model = make_model(X.shape[1], Y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    Yt = torch.as_tensor(Y, dtype=torch.float32)
    Mt = torch.as_tensor(mask)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        rs.shuffle(tr)
        for i in range(0, len(tr), batch):
            b = tr[i:i + batch]
            mu, ls = model(Xt[b])
            loss = nll_loss(mu, ls, Yt[b], Mt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            mu, ls = model(Xt[va])
            v = nll_loss(mu, ls, Yt[va], Mt[va]).item()
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, va


def predict(model, X):
    import torch
    with torch.no_grad():
        mu, ls = model(torch.as_tensor(X, dtype=torch.float32))
    return mu.numpy(), np.exp(ls.numpy())


# ------------------------------------------------------------------ calibration
def calibrate(mu, sd, y, mask):
    """Hierarchical temperature on the TRAINING block inner validation slice only.

    One global factor, then a per-component factor shrunk towards it with lambda = n/(n+20), the
    same rule as M3.10.2 so the results stay comparable.  Returns the per-component factors."""
    z = (y - mu) / np.maximum(sd, 1e-8)
    m = (z ** 2)[mask]
    glob = float(np.sqrt(np.mean(m))) if m.size else 1.0
    fac = [glob]
    for c in range(mu.shape[1]):
        zc = (z[:, c] ** 2)[mask]
        if zc.size < 30:
            fac.append(glob); continue
        raw = float(np.sqrt(np.mean(zc)))
        lam = zc.size / (zc.size + 20.0)
        fac.append(float(lam * raw + (1 - lam) * glob))
    return np.array(fac[1:], float), glob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--results", default=str(ROOT / "data" / "m3_11_0" / "results"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a = ap.parse_args()
    res = Path(a.results)
    d = dict(np.load(res / ("wm_dataset_%s.npz" % a.stage), allow_pickle=True))
    win = gather_steps(d)
    offsets = np.concatenate([[0], np.cumsum(d["length"])])
    hist = history_feature(d, offsets)
    ep = d["episode"]
    ep_block = dict(zip([int(x) for x in d["episode_index"]], [str(x) for x in d["block"]]))
    ep_band = dict(zip([int(x) for x in d["episode_index"]], [int(x) for x in d["band"]]))
    blocks = np.array([ep_block[int(e)] for e in ep])
    preds = {}
    t0 = time.time()
    for variant in a.variants:
        for direction, tr_block, te_block in (("A_to_B", "A", "B"), ("B_to_A", "B", "A")):
            for H in HORIZONS:
                Y = d["Y_H%d" % H].astype(np.float32)
                m = d["mask_H%d" % H]
                rng = np.random.default_rng(1234 + H)
                X, ok, base = build_arrays(d, variant, H, win, hist, rng)
                n = len(ep)
                tr_mask = (blocks == tr_block) & ok & m
                te_mask = (blocks == te_block) & ok & m
                key = "%s|%s|H%d" % (variant, direction, H)
                if variant == "persistence":
                    # reference baseline: forecast the future outcome from a PERFECT measurement of
                    # the current outcome.  Not deployable - it exists to say how much of Y_{t+H} is
                    # simply Y_t, so that a learned model beating it means something.
                    mu = d["Y_now"].astype(np.float32).copy()
                    sd = np.full_like(mu, np.nan)
                elif variant == "kinematic":
                    mu = kinematic_predict(d, H, ep, offsets)[1]
                    sd = np.full_like(mu, np.nan)
                else:
                    seed_pred = []
                    va_idx = None
                    for s in a.seeds:
                        model, va = train_one(X[tr_mask], Y[tr_mask], m[tr_mask],
                                             seed=100 * s + H, epochs=a.epochs, batch=a.batch)
                        mu_s, sd_s = predict(model, X)
                        seed_pred.append((mu_s, sd_s))
                        va_idx = va
                    mu = np.mean([p[0] for p in seed_pred], 0)
                    epi = np.std([p[0] for p in seed_pred], 0)
                    sd = np.sqrt(np.mean([p[1] ** 2 for p in seed_pred], 0) + epi ** 2)
                    # calibrate on the inner validation slice of the TRAINING block only
                    tr_idx = np.where(tr_mask)[0]
                    va_global = tr_idx[va_idx]
                    fac, glob = calibrate(mu[va_global], sd[va_global], Y[va_global],
                                          m[va_global])
                    sd = sd * fac[None, :]
                preds[key] = {"mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
                              "train_mask": tr_mask, "test_mask": te_mask}
                if variant in LEARNED and variant != "persistence":
                    pass
                rmse = np.sqrt(np.mean((mu[te_mask] - Y[te_mask]) ** 2)) if te_mask.any() else np.nan
                print("%-16s %-7s H=%2d  n_tr=%5d n_te=%5d  RMSE=%.4f  (%.0fs)"
                      % (variant, direction, H, int(tr_mask.sum()), int(te_mask.sum()), rmse,
                         time.time() - t0), flush=True)
    out = res / ("wm_predictions_%s.npz" % a.stage)
    flat = {}
    for k, v in preds.items():
        for kk, vv in v.items():
            flat["%s||%s" % (k, kk)] = vv
    np.savez_compressed(out, **flat)
    (res / ("wm_predictions_meta_%s.json" % a.stage)).write_text(json.dumps(
        {"stage": a.stage, "variants": list(a.variants), "horizons": list(HORIZONS),
         "seeds": list(a.seeds), "components": list(FIVE)}, indent=1), encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
