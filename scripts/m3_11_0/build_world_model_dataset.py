#!/usr/bin/env python3
"""M3.11.0 Task 2 - assemble the action-conditioned world-model dataset.

Sample (t, H):
    O_t          proprio 30 + FK fingertip pose 7          (deployable)
    Yhat_t       the observer outcome estimate at t        (deployable)
    A_{t..t+H-1} env action_ema 6 per step                 (what actually drove the target)
    h_t          last three actions + current rates        (deployable history)
    target       ground-truth outcome at t+H               (supervision only)

The observer hole estimate is treated as a static fixture inside an episode (the block does
not move during an episode - verified by the GT hole pose being constant to <0.1 mm), so the
per-step Yhat is the per-episode median of the per-frame geometric estimates composed with the
exactly-known FK peg pose.  Steps whose per-frame estimate was unavailable are still usable
because the composition only needs the FK peg pose.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as G  # noqa: E402

FIVE = ("insertion_depth_mm", "lateral_offset_x_mm", "lateral_offset_y_mm",
        "axis_error_x_deg", "axis_error_y_deg")
HORIZONS = (1, 4, 8, 15)


def axis_frame(a):
    a = np.asarray(a, float)
    a = a / (np.linalg.norm(a) + 1e-12)
    t = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b = np.cross(a, t); b /= (np.linalg.norm(b) + 1e-12)
    c = np.cross(a, b)
    return np.stack([b, c, a], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--results", default=str(ROOT / "data" / "m3_11_0" / "results"))
    a = ap.parse_args()
    res = Path(a.results)
    ds = np.load(res / ("outcome_dataset_%s.npz" % a.stage), allow_pickle=True)
    obs = np.load(res / "observer_geometric.npz", allow_pickle=True)

    # per-episode static hole estimate from the frame estimates where the bore was seen
    ep_ids = ds["episode_index"]
    lengths = ds["length"]
    hole_est = {}
    # The fixture does not move inside an episode (the GT hole pose is constant to <0.1 mm), so
    # the online outcome uses a hole estimate taken from the FIRST samples of the episode, when
    # the bore is unobstructed.  This is the deployable and honest policy: once the gripper is
    # within ~10 mm of the bore entrance it occludes the bore from both cameras and no per-frame
    # estimate is available (reported in observer_eval.json).
    for e in np.unique(obs["episode"]):
        m = (obs["episode"] == e) & obs["valid"] & np.isfinite(obs["est_cx"]) & (obs["t"] <= 40)
        if m.sum() < 1:
            m = (obs["episode"] == e) & np.isfinite(obs["est_cx"])
        if m.sum() < 1:
            continue
        c = np.median(np.stack([obs["est_cx"][m], obs["est_cy"][m], obs["est_cz"][m]], 1), 0)
        ax = np.median(np.stack([obs["est_ax"][m], obs["est_ay"][m], obs["est_az"][m]], 1), 0)
        ax = ax / (np.linalg.norm(ax) + 1e-12)
        hole_est[int(e)] = (c, ax)
    print("episodes with a vision-derived hole estimate: %d / %d" % (len(hole_est), len(ep_ids)))

    offsets = np.concatenate([[0], np.cumsum(lengths)])
    X_obs, X_fk, X_Y, X_A, X_ep, X_t, X_inv, X_now = [], [], [], [], [], [], [], []
    targets = {H: [] for H in HORIZONS}
    masks = {H: [] for H in HORIZONS}
    tgt_step = {H: np.full((0, 5), np.nan, np.float32) for H in HORIZONS}
    acc_t = {H: [] for H in HORIZONS}
    acc_m = {H: [] for H in HORIZONS}
    for i, e in enumerate(ep_ids):
        s, T = int(offsets[i]), int(lengths[i])
        prop = ds["proprio"][s:s + T]
        fk = ds["fingertip_pose_fk"][s:s + T]
        Y = np.stack([ds[k][s:s + T] for k in FIVE], 1)
        A = ds["action_ema"][s:s + T]
        inview = ds["in_view"][s:s + T]
        if int(e) in hole_est:
            c, ax = hole_est[int(e)]
            q = G.rotmat_to_quat(axis_frame(ax))
            E = G.outcome_from_pose(c - G.H_HOLE * ax, q, fk[:, 0:3], fk[:, 3:7])
            Yhat = np.stack([E[k] for k in FIVE], 1).astype(np.float32)
        else:
            Yhat = np.full((T, 5), np.nan, np.float32)
        for t in range(T):
            X_obs.append(prop[t]); X_fk.append(fk[t]); X_Y.append(Yhat[t]); X_A.append(A[t])
            X_ep.append(int(e)); X_t.append(t); X_inv.append(bool(inview[t]))
            X_now.append(Y[t])
        for H in HORIZONS:
            n = T - H
            Yt = np.full((T, 5), np.nan, np.float32)
            mt = np.zeros(T, bool)
            if n > 0:
                Yt[:n] = Y[H:H + n]
                # usable only if the observer had an estimate at t and the bore was in view at
                # both t and t+H; otherwise the label is not observable at all
                mt[:n] = np.isfinite(Yhat[:n]).all(1) & inview[:n] & inview[H:H + n]
            acc_t[H].append(Yt)
            acc_m[H].append(mt)

    X_obs = np.asarray(X_obs, np.float32)
    X_fk = np.asarray(X_fk, np.float32)
    X_Y = np.asarray(X_Y, np.float32)
    X_A = np.asarray(X_A, np.float32)
    X_ep = np.asarray(X_ep, np.int64)
    X_t = np.asarray(X_t, np.int64)
    X_inv = np.asarray(X_inv, bool)
    X_now = np.asarray(X_now, np.float32)
    print("steps: %d  with observer estimate: %d (%.3f)"
          % (len(X_ep), int(np.isfinite(X_Y).all(1).sum()), np.isfinite(X_Y).all(1).mean()))

    out = {"obs": X_obs, "fk": X_fk, "Yhat": X_Y, "action": X_A, "episode": X_ep, "Y_now": X_now,
           "t": X_t, "in_view": X_inv, "block": np.asarray(ds["block"]),
           "band": np.asarray(ds["band"]), "length": lengths, "episode_index": ep_ids,
           "tilt_label_deg": np.asarray(ds["tilt_label_deg"], np.float32),
           "phase": np.asarray(ds["phase"]), "success": np.asarray(ds["success"], np.float32)}
    for H in HORIZONS:
        out["Y_H%d" % H] = np.concatenate(acc_t[H]).astype(np.float32)
        out["mask_H%d" % H] = np.concatenate(acc_m[H])
    p = res / ("wm_dataset_%s.npz" % a.stage)
    np.savez_compressed(p, **out)
    summ = {"stage": a.stage, "n_steps": int(len(X_ep)),
            "n_episodes": int(len(ep_ids)),
            "observer_coverage": float(np.isfinite(X_Y).all(1).mean()),
            "holes": {str(H): {"n": int(out["mask_H%d" % H].sum()),
                               "frac": float(out["mask_H%d" % H].mean())} for H in HORIZONS}}
    (res / ("wm_dataset_summary_%s.json" % a.stage)).write_text(json.dumps(summ, indent=1),
                                                                encoding="utf-8")
    print(json.dumps(summ, indent=1))
    print("WROTE", p)


if __name__ == "__main__":
    main()
