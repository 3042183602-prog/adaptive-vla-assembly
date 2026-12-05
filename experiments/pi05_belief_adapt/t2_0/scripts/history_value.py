#!/usr/bin/env python3
"""T2.0 / Task 0.2 - does history carry information the current observation cannot?

Five nested, DEPLOYABLE feature sets are compared on the same targets:

  A  current observation            proprio(t0) + image features(t0)                     [deployable]
  B  A + current action             + action_policy(t0)                                 [deployable]
  C  B + in-episode history         + window aggregates of delta_proprio and commands   [deployable]
  D  C + cross-episode history      + aggregates over the PREVIOUS episodes of the run  [deployable]
  E  D + interaction result         + achieved-vs-commanded motion residual             [deployable]

Targets are the realised physical environment, taken from the privileged pose record of frame 0
(SUPERVISION ONLY - never an input):
  realised tilt (deg), lateral offset direction (sin, cos), lateral offset magnitude (mm)

Two protocols, both environment-level (one episode = one environment here, verified in env_identity.json):
  1. the frozen split: fit on train(32), choose the ridge strength on val(8), report the test block(39)
  2. leave-one-tilt-band-out over all 120 environments (12 folds), mean +- sd
A permutation control (targets shuffled before fitting) runs for every feature set, so that a "gain" that
is just overfitting shows up as a negative control value.

Image features: 48x48 grayscale downsample of cam_a and cam_b at t0, projected on their own PCA basis
fitted on the TRAIN episodes only (no leakage).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw/formal"
OUT = Path.home() / "experiments/pi05_belief_adapt"
T2 = OUT / "t2_0"
SPLITS = Path.home() / "experiments/pi05_zerith_adapter/results/splits.json"
sys.path.insert(0, str(Path.home() / "adaptive_vla_assembly/scripts/m3_11_0"))
import geometry as G  # noqa: E402

IMG = 48
NPCA = 6
T0S = [0, 30, 60]
WINDOW = 8
HIST_EPISODES = 8


def load_image_features(ep: Path, t0: int):
    from PIL import Image
    feats = []
    for cam in ("cam_a", "cam_b"):
        p = ep / "rgb" / cam / ("f%04d.jpg" % t0)
        im = Image.open(p).convert("L").resize((IMG, IMG))
        a = np.asarray(im, dtype=np.float32) / 255.0
        feats.append(a.reshape(-1))
    return np.concatenate(feats)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(T2 / "results/history_value.json"))
    a = ap.parse_args()
    splits = json.loads(SPLITS.read_text())
    split_of = {}
    for k in ("train", "val"):
        for e in splits[k]:
            split_of[e] = k
    for e in splits["test_heldout"]:
        split_of[e] = "test"
    for e in splits["excluded_failures"]:
        split_of[e] = "failure"

    eps = sorted(p for p in SRC.glob("ep_*") if p.is_dir())
    per_ep = {}
    print(f"extracting per-episode features for t0 in {T0S} ...", flush=True)
    for ep in eps:
        m = json.loads((ep / "meta.json").read_text())
        z = np.load(ep / "arrays.npz")
        prop = z["proprio"].astype(np.float64)
        apol = z["action_policy"].astype(np.float64)
        aema = z["action_ema"].astype(np.float64)
        priv0 = z["privileged"][0].astype(np.float64)
        o = G.outcome_series_from_privileged(z["privileged"].astype(np.float64))
        a_h = G.quat_to_rotmat(priv0[3:7]) @ G.Z
        off = np.array([priv0[0], priv0[1]])
        per_ep[ep.name] = {
            "episode": ep.name, "split": split_of.get(ep.name), "band": int(m.get("band")),
            "success": bool(m.get("success")), "created": m.get("created_unix"),
            "prop": prop, "apol": apol, "aema": aema, "depth": o["insertion_depth_mm"],
            "y_tilt": float(np.degrees(np.arccos(np.clip(a_h @ G.Z, -1, 1)))),
            "y_dir": off / (np.linalg.norm(off) + 1e-12),
            "y_mag_mm": float(np.linalg.norm(off) * 1000.0),
            "img": {t: load_image_features(ep, t) for t in T0S},
        }
    order = sorted(per_ep, key=lambda k: per_ep[k]["created"])

    def window_feats(e, t0):
        lo = max(0, t0 - WINDOW)
        dp = np.diff(e["prop"][lo:t0 + 1], axis=0) if t0 > lo else np.zeros((1, 30))
        ac = e["apol"][lo:t0 + 1]
        acc = e["aema"][lo:t0 + 1]
        achieved = np.abs(dp[:, 18:21]).mean()
        commanded = np.abs(acc[:, :3]).mean() * 0.02
        return np.concatenate([dp.mean(0), dp.std(0), ac.mean(0)[[0, 1, 2, 5]],
                               [achieved, achieved / (commanded + 1e-9), np.abs(dp).mean()]])

    def interaction_signal(e, t0):
        """Achieved vs commanded motion over the window: a deployable proxy for how much the world
        resisted the command (contact / jamming). 0 = no motion obtained, 1 = the nominal scale."""
        lo = max(0, t0 - WINDOW)
        dp = np.diff(e["prop"][lo:t0 + 1], axis=0) if t0 > lo else np.zeros((1, 30))
        acc = e["aema"][lo:t0 + 1]
        achieved = float(np.abs(dp[:, 18:21]).mean())
        commanded = float(np.abs(acc[:, :3]).mean()) * 0.02
        return achieved / (commanded + 1e-9)

    def cross_ep_feats(name, t0, pca):
        idx = order.index(name)
        prev = order[max(0, idx - HIST_EPISODES):idx]
        if not prev:
            return np.zeros(30 + 2 * NPCA + 6 + 1 + 3)
        p0 = np.array([per_ep[k]["prop"][0] for k in prev]).mean(0)
        im = np.array([np.concatenate([pca[c].transform(per_ep[k]["img"][t0][c * IMG * IMG:(c + 1) * IMG * IMG][None, :])
                                       [0] for c in (0, 1)]) for k in prev]).mean(0)
        sat = np.abs(np.array([per_ep[k]["apol"] for k in prev])).reshape(len(prev), -1, 6).mean(1).mean(0)
        succ = np.array([float(per_ep[k]["success"]) for k in prev]).mean()
        motion = np.array([np.abs(per_ep[k]["prop"][:, 18:21]).mean(0) for k in prev]).mean(0)
        return np.concatenate([p0, im, sat, [succ], motion])

    class PCA:
        def __init__(self, k):
            self.k = k

        def fit(self, X):
            self.mu = X.mean(0)
            U, S, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
            self.comp = Vt[:self.k]
            return self

        def transform(self, X):
            return (X - self.mu) @ self.comp.T

    pca = {0: PCA(NPCA), 1: PCA(NPCA)}
    train_names = [k for k in order if per_ep[k]["split"] == "train"]
    for c, key in ((0, 0), (1, 1)):
        X = np.array([per_ep[k]["img"][T0S[0]][key * IMG * IMG:(key + 1) * IMG * IMG] for k in train_names])
        pca[key].fit(X)

    def image_pca(e, t0):
        return np.concatenate([pca[c].transform(e["img"][t0][c * IMG * IMG:(c + 1) * IMG * IMG][None, :])[0]
                               for c in (0, 1)])

    def build(name, t0, level):
        e = per_ep[name]
        A = np.concatenate([e["prop"][t0], image_pca(e, t0)])
        if level == "A":
            return A
        B = np.concatenate([A, e["apol"][t0]])
        if level == "B":
            return B
        C = np.concatenate([B, window_feats(e, t0)])
        if level == "C":
            return C
        D = np.concatenate([C, cross_ep_feats(name, t0, pca)])
        if level == "D":
            return D
        # E adds ONE genuinely new quantity, the interaction result: how much motion was actually
        # obtained per unit of commanded motion in this window (a deployable compliance / contact
        # signal).  It is deliberately a single dimension, because 32 training environments cannot
        # support more.
        E = np.concatenate([C, [interaction_signal(e, t0)]])
        return E

    def ridge_fit(X, y, alpha):
        Xb = np.hstack([X, np.ones((len(X), 1))])
        d = Xb.shape[1]
        R = alpha * np.eye(d)
        R[-1, -1] = 0.0
        return np.linalg.solve(Xb.T @ Xb + R, Xb.T @ y)

    def ridge_pred(w, X):
        return np.hstack([X, np.ones((len(X), 1))]) @ w

    def r2(y, p):
        ss_res = float(((y - p) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    targets = {"realised_tilt_deg": lambda e: np.array([e["y_tilt"]]),
               "offset_dir_sin": lambda e: np.array([e["y_dir"][0]]),
               "offset_dir_cos": lambda e: np.array([e["y_dir"][1]]),
               "offset_mag_mm": lambda e: np.array([e["y_mag_mm"]])}
    alphas = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
    levels = ["A", "B", "C", "D", "E"]
    rep = {"n_episodes": len(order), "decision_points": T0S, "window": WINDOW,
           "hist_episodes": HIST_EPISODES, "n_features": {}, "results": {}}
    for t0 in T0S:
        Xs = {lv: {k: build(k, t0, lv) for k in order} for lv in levels}
        for tgt_name, tf in targets.items():
            y = {k: tf(per_ep[k])[0] for k in order}
            for lv in levels:
                key = f"t0={t0}|{lv}|{tgt_name}"
                X = Xs[lv]
                rep["n_features"][f"{lv}@{t0}"] = int(X[order[0]].shape[0])
                # protocol 1: frozen split
                trn = [k for k in order if per_ep[k]["split"] == "train"]
                val = [k for k in order if per_ep[k]["split"] == "val"]
                tst = [k for k in order if per_ep[k]["split"] == "test"]
                best, best_a = -9e9, None
                for al in alphas:
                    w = ridge_fit(np.array([X[k] for k in trn]), np.array([y[k] for k in trn]), al)
                    s = r2(np.array([y[k] for k in val]),
                           ridge_pred(w, np.array([X[k] for k in val])))
                    if np.isfinite(s) and s > best:
                        best, best_a = s, al
                w = ridge_fit(np.array([X[k] for k in trn]), np.array([y[k] for k in trn]), best_a)
                test_r2 = r2(np.array([y[k] for k in tst]), ridge_pred(w, np.array([X[k] for k in tst])))
                # permutation control on the same protocol
                rng = np.random.default_rng(0)
                perm = []
                for _ in range(20):
                    yp = dict(y)
                    vals = np.array([y[k] for k in trn])
                    rng.shuffle(vals)
                    for k, v in zip(trn, vals):
                        yp[k] = v
                    wp = ridge_fit(np.array([X[k] for k in trn]), np.array([yp[k] for k in trn]), best_a)
                    perm.append(r2(np.array([y[k] for k in tst]),
                                   ridge_pred(wp, np.array([X[k] for k in tst]))))
                # protocol 2: leave-one-band-out over all 120
                bands = sorted({per_ep[k]["band"] for k in order})
                oof = {}
                for b in bands:
                    te_k = [k for k in order if per_ep[k]["band"] == b]
                    fi_k = [k for k in order if per_ep[k]["band"] != b]
                    ba, bs = -9e9, None
                    for al in alphas[:4]:
                        w2 = ridge_fit(np.array([X[k] for k in fi_k]), np.array([y[k] for k in fi_k]), al)
                        s2 = r2(np.array([y[k] for k in fi_k]),
                                ridge_pred(w2, np.array([X[k] for k in fi_k])))
                        if np.isfinite(s2) and s2 > ba:
                            ba, bs = s2, al
                    w2 = ridge_fit(np.array([X[k] for k in fi_k]), np.array([y[k] for k in fi_k]), bs)
                    p = ridge_pred(w2, np.array([X[k] for k in te_k]))
                    for k, pv in zip(te_k, p):
                        oof[k] = pv
                band_r2 = []
                for b in bands:
                    te_k = [k for k in order if per_ep[k]["band"] == b]
                    band_r2.append(r2(np.array([y[k] for k in te_k]),
                                      np.array([oof[k] for k in te_k])))
                rep["results"][key] = {
                    "n_features": rep["n_features"][f"{lv}@{t0}"],
                    "ridge_alpha_selected_on_val": best_a,
                    "val_r2": best,
                    "test_r2": test_r2,
                    "test_r2_permutation_mean": float(np.mean(perm)),
                    "test_r2_permutation_max": float(np.max(perm)),
                    "leave_band_out_r2_mean": float(np.nanmean(band_r2)),
                    "leave_band_out_r2_sd": float(np.nanstd(band_r2)),
                    "leave_band_out_r2_per_band": [None if not np.isfinite(v) else round(float(v), 4)
                                                   for v in band_r2],
                }
            print(f"  t0={t0} target={tgt_name} done", flush=True)
    (T2 / "results").mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    # compact table
    print("\n%-22s %-3s %6s %8s %8s %8s" % ("target", "lv", "nfeat", "testR2", "permMean", "lboR2"))
    for t0 in T0S:
        for tgt_name in targets:
            for lv in levels:
                r = rep["results"][f"t0={t0}|{lv}|{tgt_name}"]
                print("%-22s %-3s %6d %8.4f %8.4f %8.4f" % (
                    f"t0={t0}:{tgt_name}"[:22], lv, r["n_features"],
                    r["test_r2"] if np.isfinite(r["test_r2"]) else float("nan"),
                    r["test_r2_permutation_mean"], r["leave_band_out_r2_mean"]))
    print("WROTE", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
