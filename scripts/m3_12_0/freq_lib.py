#!/usr/bin/env python3
"""M3.12.0-F shared library: dataset, spectral estimators, features, statistics.

Only deployable channels enter u(t) and y(t).  The environment angle theta is carried alongside
purely as an offline label.  All spectral settings come from configs/m3_12_0/signal_processing.yaml.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m3_11_0"))

M11 = ROOT / "data" / "m3_11_0" / "results"
M111 = ROOT / "data" / "m3_11_1"
OUT = ROOT / "data" / "m3_12_0"

FS = 15.0
NPERSEG = 32
NOVERLAP = 16
BANDS = ((0.5, 1.5), (1.5, 3.0), (3.0, 4.5), (4.5, 7.0))
INPUT_CHANNELS = ("pos_x", "pos_y", "pos_z", "rot_x", "rot_y", "rot_z")
OUTPUT_CHANNELS = ("insertion_depth_mm", "lateral_x_mm", "lateral_y_mm",
                   "axis_x_deg", "axis_y_deg", "ee_x_mm", "ee_y_mm", "ee_z_mm")


# ------------------------------------------------------------------ dataset
def theta_from_axis(a):
    a = np.asarray(a, float)
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
    return np.degrees(np.arcsin(np.clip(a[..., :2], -1.0, 1.0)))


def load_episodes(stage="formal"):
    """Build the per-episode time series from M3.11.0 / M3.11.1 derived data.

    u(t)  = env action after the EMA (what actually drove the fingertip target)
    y(t)  = observer outcomes (deployable) + FK end-effector motion (deployable)
    y_gt  = privileged outcomes, REFERENCE ONLY
    theta = bore axis angle, OFFLINE LABEL ONLY
    """
    d = dict(np.load(M11 / ("wm_dataset_%s.npz" % stage), allow_pickle=True))
    ds = dict(np.load(M11 / ("outcome_dataset_%s.npz" % stage), allow_pickle=True))
    O = dict(np.load(M111 / "predictions" / "belief_predictions.npz", allow_pickle=True))

    ep_ids = d["episode_index"].astype(int)
    lengths = d["length"].astype(int)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(int)
    ep = d["episode"].astype(int)

    # theta_obs from M3.11.1 (observer hole-axis estimate, static fixture, deployable)
    theta_obs = {int(e): O["%s|theta_obs" % blk][i]
                 for blk in ("A_to_B", "B_to_A")
                 for i, e in enumerate(O["%s|episode" % blk].astype(int))}

    block_of = {int(x): str(b) for x, b in zip(ep_ids, d["block"])}
    band_of = {int(x): int(b) for x, b in zip(ep_ids, d["band"])}
    eps = []
    for i, e in enumerate(ep_ids):
        s, T = offsets[i], int(lengths[i])
        fk = d["fk"][s:s + T].astype(np.float64)         # fingertip pos(3) + quat(4), FK
        Yh = d["Yhat"][s:s + T].astype(np.float64)        # observer outcome (deployable)
        Yg = d["Y_now"][s:s + T].astype(np.float64)       # privileged outcome (reference)
        u = d["action"][s:s + T].astype(np.float64)       # env.actions after EMA
        phase = np.asarray(d["phase"])[s:s + T]
        hole = np.asarray(ds["hole_axis_gt"])[s].astype(np.float64)
        ee = fk[:, 0:3] * 1000.0
        eps.append({
            "episode_id": int(e), "block": block_of[int(e)], "band": band_of[int(e)],
            "theta_gt": theta_from_axis(hole),
            "theta_obs": np.asarray(theta_obs.get(int(e), [np.nan, np.nan]), float),
            "t": np.arange(T) / FS, "T": T,
            "action_exec": u,
            "insertion_depth_mm": Yh[:, 0], "lateral_x_mm": Yh[:, 1], "lateral_y_mm": Yh[:, 2],
            "axis_x_deg": Yh[:, 3], "axis_y_deg": Yh[:, 4],
            "ee_x_mm": ee[:, 0], "ee_y_mm": ee[:, 1], "ee_z_mm": ee[:, 2],
            "insertion_depth_mm_gt": Yg[:, 0], "lateral_x_mm_gt": Yg[:, 1],
            "lateral_y_mm_gt": Yg[:, 2], "axis_x_deg_gt": Yg[:, 3], "axis_y_deg_gt": Yg[:, 4],
            "outcome_valid": np.asarray(d["in_view"])[s:s + T].astype(bool),
            "phase": phase,
            "sensor_source": "observer_outcome+FK",
            "sampling_rate": FS,
        })
    return eps


def channel(e, name):
    """Return (series, gt_series_or_None, valid_mask)."""
    if name in INPUT_CHANNELS:
        i = INPUT_CHANNELS.index(name)
        return e["action_exec"][:, i], None, np.ones(e["T"], bool)
    s = e[name]
    g = e.get(name + "_gt")
    return s, g, e["outcome_valid"]


# ------------------------------------------------------------------ representations
def apply_repr(x, kind):
    x = np.asarray(x, float)
    if kind == "raw":
        return x.copy()
    if kind == "demean":
        return x - np.nanmean(x)
    if kind == "detrend_linear":
        n = len(x)
        A = np.c_[np.arange(n), np.ones(n)]
        coef, *_ = np.linalg.lstsq(A, x, rcond=None)
        return x - A @ coef
    if kind == "diff1":
        return np.diff(x)
    raise ValueError(kind)


def autocorr(x, max_lag=20):
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    denom = float(x @ x) + 1e-12
    out = []
    for L in range(max_lag + 1):
        if L >= n:
            out.append(np.nan)
            continue
        out.append(float(x[:n - L] @ x[L:]) / denom)
    return np.asarray(out)


# ------------------------------------------------------------------ spectral estimators
def welch(x, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP):
    from scipy.signal import welch as _w
    x = np.asarray(x, float)
    if len(x) < nperseg:
        return None, None
    f, P = _w(x, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann",
              detrend="constant", scaling="density")
    return f, P


def csd(u, y, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP):
    from scipy.signal import csd as _c, welch as _w
    u = np.asarray(u, float); y = np.asarray(y, float)
    if len(u) < nperseg:
        return None
    f, Suy = _c(u, y, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann",
                detrend="constant", scaling="density")
    _, Suu = _w(u, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann",
                detrend="constant", scaling="density")
    _, Syy = _w(y, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann",
                detrend="constant", scaling="density")
    return f, Suy, Suu, Syy


def coherence(u, y, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP):
    out = csd(u, y, fs, nperseg, noverlap)
    if out is None:
        return None, None
    f, Suy, Suu, Syy = out
    denom = Suu * Syy
    g2 = np.where(denom > 0, np.abs(Suy) ** 2 / np.maximum(denom, 1e-30), 0.0)
    return f, np.clip(g2, 0.0, 1.0)


def csd_direct(u, y, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP):
    """One cross-spectrum call gives coherence and the closed-loop response at the same time."""
    out = csd(u, y, fs, nperseg, noverlap)
    if out is None:
        return None, None, None, None
    f, Suy, Suu, Syy = out
    denom = Suu * Syy
    g2 = np.clip(np.where(denom > 0, np.abs(Suy) ** 2 / np.maximum(denom, 1e-30), 0.0), 0.0, 1.0)
    H = Suy / np.maximum(Suu, 1e-30)
    return f, g2, np.abs(H), np.angle(H, deg=True)


def frequency_response(u, y, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP):
    """H(f) = S_yu / S_uu.  Closed-loop relation only, never a plant transfer function."""
    out = csd(u, y, fs, nperseg, noverlap)
    if out is None:
        return None, None, None
    f, Suy, Suu, Syy = out
    H = Suy / np.maximum(Suu, 1e-30)
    return f, np.abs(H), np.angle(H, deg=True)


# ------------------------------------------------------------------ features
def band_masks(f):
    return [(f >= lo) & (f < hi) for lo, hi in BANDS]


def psd_features(f, P):
    """Band powers (log10), centroid, entropy, and the fraction of energy in the lowest band."""
    if f is None or P is None:
        return {}
    m = f > 0
    f2, P2 = f[m], np.maximum(P[m], 1e-30)
    tot = P2.sum() + 1e-30
    out = {}
    for k, mk in enumerate(band_masks(f2)):
        v = float(P2[mk].mean()) if mk.any() else 1e-30
        out["b%d_log" % k] = float(np.log10(max(v, 1e-30)))
        out["b%d_frac" % k] = float(P2[mk].sum() / tot) if mk.any() else 0.0
    out["centroid_hz"] = float((f2 * P2).sum() / tot)
    p = P2 / tot
    out["entropy"] = float(-(p * np.log(p + 1e-30)).sum() / np.log(len(p)))
    return out


def coherence_features(f, g2):
    if f is None or g2 is None:
        return {}
    out = {}
    for k, mk in enumerate(band_masks(f)):
        out["g2_b%d" % k] = float(g2[mk].mean()) if mk.any() else 0.0
    m = f > 0
    out["g2_max"] = float(g2[m].max()) if m.any() else 0.0
    out["g2_peak_hz"] = float(f[m][int(np.argmax(g2[m]))]) if m.any() else 0.0
    return out


def response_features(f, mag, ph):
    if f is None or mag is None:
        return {}
    out = {}
    for k, mk in enumerate(band_masks(f)):
        if not mk.any():
            continue
        out["H_b%d_log" % k] = float(np.log10(max(mag[mk].mean(), 1e-30)))
        z = np.exp(1j * np.deg2rad(ph[mk]))
        out["H_b%d_phase" % k] = float(np.degrees(np.angle(z.mean())))
    return out


def time_features(x):
    x = np.asarray(x, float)
    d = np.diff(x)
    return {"std": float(np.std(x)), "diff_std": float(np.std(d)),
            "range": float(np.max(x) - np.min(x)),
            "acf1": float(autocorr(x, 1)[1]), "acf4": float(autocorr(x, 4)[4])}


def action_features(u):
    out = {}
    for i, nm in enumerate(INPUT_CHANNELS):
        v = u[:, i]
        out["%s_mean" % nm] = float(np.mean(v))
        out["%s_std" % nm] = float(np.std(v))
        out["%s_sat" % nm] = float(np.mean(np.abs(v) > 0.98))
        out["%s_zc" % nm] = float(np.mean(np.diff(np.sign(v)) != 0))
    return out


def static_features(e):
    return {"theta_obs_x": float(e["theta_obs"][0]), "theta_obs_y": float(e["theta_obs"][1]),
            "band": float(e["band"])}


# ------------------------------------------------------------------ statistics
def ridge_fit_predict(Xtr, Ytr, Xte, alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)):
    n = len(Xtr)
    k = max(1, int(0.2 * n))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    best, best_a = -1e18, alphas[0]
    for al in alphas:
        W = _ridge((Xtr[:-k] - mu) / sd, Ytr[:-k], al)
        p = ((Xtr[-k:] - mu) / sd) @ W
        sc = -float(((p - Ytr[-k:]) ** 2).mean())
        if sc > best:
            best, best_a = sc, al
    mu2, sd2 = Xtr.mean(0), Xtr.std(0) + 1e-9
    W = _ridge((Xtr - mu2) / sd2, Ytr, best_a)
    return ((Xte - mu2) / sd2) @ W, best_a


def _ridge(Z, Y, al):
    A = Z.T @ Z + al * np.eye(Z.shape[1])
    return np.linalg.solve(A, Z.T @ Y)


def r2(pred, y):
    return float(1.0 - ((pred - y) ** 2).sum() / max(1e-12, ((y - y.mean(0)) ** 2).sum()))


def rmse2(pred, y):
    return float(np.sqrt(np.mean(np.sum((pred - y) ** 2, -1))))


def direction_error_deg(pred, true):
    a = np.arctan2(pred[:, 1], pred[:, 0]); b = np.arctan2(true[:, 1], true[:, 0])
    d = np.degrees(np.abs(np.arctan2(np.sin(a - b), np.cos(a - b))))
    mag = np.minimum(np.linalg.norm(pred, axis=1), np.linalg.norm(true, axis=1))
    return np.where(mag > 0.3, d, np.nan)


def boot_paired(base, alt, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(alt, float) - np.asarray(base, float)
    d = d[np.isfinite(d)]
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return {"mean_delta": float(d.mean()),
            "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "p_one_sided": float((1 + np.sum(boots >= 0.0)) / (1 + len(boots)))}


def as_matrix(feat_dicts, exclude=()):
    keys = sorted({k for f in feat_dicts for k in f})
    keys = [k for k in keys if k not in exclude]
    X = np.array([[f.get(k, np.nan) for k in keys] for f in feat_dicts], float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, keys
