#!/usr/bin/env python3
"""M3.11.1 Task 1 - field contract audit for the belief updater.

It does not re-audit M3.11.0.  It answers one class of question: for every quantity the belief
updater would consume, is it DEPLOYABLE at time t, is it causally legitimate (no future
information), and does it actually exist at the time it claims to describe?

The decisive issue it resolves: M3.11.0 built its world-model targets from the privileged pose
(Y_now / Y_H*), so the innovation it analysed offline was

    r_offline(t, h) = Y_gt(t) - Yhat_wm(t|t-h)

which uses an un-deployable measurement.  The online belief updater can only use

    r_online(t, h) = Y_obs(t) - Yhat_wm(t|t-h)

with Y_obs the observer outcome (episode-static hole estimate composed with the exact FK peg
pose).  Both are produced here and compared; only r_online may enter the updater.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "m3_11_0"))
import geometry as G  # noqa: E402

M11 = ROOT / "data" / "m3_11_0" / "results"
OUT = ROOT / "data" / "m3_11_1"
HORIZONS = (1, 4, 8, 15)


def theta_from_axis(a):
    """Yaw-free environment angle of a unit axis: asin of its world x/y components."""
    a = np.asarray(a, float)
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
    return np.degrees(np.arcsin(np.clip(a[..., :2], -1.0, 1.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="formal")
    ap.add_argument("--wm-variant", default="multimodal")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(M11 / ("wm_dataset_%s.npz" % a.stage), allow_pickle=True))
    ds = dict(np.load(M11 / ("outcome_dataset_%s.npz" % a.stage), allow_pickle=True))
    P = np.load(M11 / ("wm_predictions_%s.npz" % a.stage), allow_pickle=True)
    O = dict(np.load(M11 / "observer_geometric.npz", allow_pickle=True))

    ep = d["episode"].astype(int)
    n = len(ep)
    ep_ids = d["episode_index"].astype(int)
    lengths = d["length"].astype(int)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(int)
    ep_block = dict(zip([int(x) for x in ep_ids], [str(x) for x in d["block"]]))

    gt_axis = {int(e): ds["hole_axis_gt"][offsets[i]].astype(float) for i, e in enumerate(ep_ids)}
    theta_gt_ep = {e: theta_from_axis(v) for e, v in gt_axis.items()}

    est_by_ep = {}
    for e in np.unique(O["episode"].astype(int)):
        m = (O["episode"].astype(int) == e) & O["valid"].astype(bool) & np.isfinite(O["est_ax"])
        if m.sum() == 0:
            m = (O["episode"].astype(int) == e) & np.isfinite(O["est_ax"])
        if m.sum() == 0:
            continue
        axes = np.stack([O["est_ax"][m], O["est_ay"][m], O["est_az"][m]], 1)
        ax = np.median(axes, 0)
        ax = ax / (np.linalg.norm(ax) + 1e-12)
        spread = float(np.std(np.degrees(np.arccos(np.clip(axes @ ax, -1, 1)))))
        est_by_ep[int(e)] = (ax, spread, int(m.sum()))
    theta_obs_ep = {e: theta_from_axis(v[0]) for e, v in est_by_ep.items()}

    def build_innov(measure):
        out = {}
        for H in HORIZONS:
            r = np.full((n, 5), np.nan, np.float32)
            for direction in ("A_to_B", "B_to_A"):
                key = "%s|%s|H%d||mu" % (a.wm_variant, direction, H)
                if key not in P.files:
                    continue
                mu = P[key]
                for i in range(n - H):
                    if ep[i] != ep[i + H]:
                        continue
                    want = "A_to_B" if ep_block[int(ep[i])] == "B" else "B_to_A"
                    if direction != want:
                        continue
                    r[i + H] = measure[i + H] - mu[i]
            out[H] = r
        return out

    meas_online = d["Yhat"].astype(np.float64)
    meas_offline = d["Y_now"].astype(np.float64)
    r_on = build_innov(meas_online)
    r_off = build_innov(meas_offline)

    rep = {"stage": a.stage, "wm_variant": a.wm_variant, "n_steps": int(n),
           "n_episodes": int(len(ep_ids)), "fields": {}, "innovation_diag": {},
           "update_opportunities": {}, "theta_diag": {}}
    rep["fields"] = {
        "theta_gt": {"dim": 2, "unit": "deg",
                     "source": "privileged simulator hole axis", "deployable": False,
                     "inference_input": False,
                     "use": "supervision and error computation ONLY; yaw-free (asin of x,y)"},
        "theta_obs": {"dim": 2, "unit": "deg",
                      "source": "M3.11.0 geometric observer hole-axis estimate, early frames, "
                                "static-fixture assumption",
                      "deployable": True, "inference_input": True,
                      "use": "initial belief mean; ONE piece of evidence per episode"},
        "innovation_online": {"dim": "5 per horizon x 4 horizons = 20",
                              "source": "Y_obs(t) - Yhat_wm(t|t-h)", "deployable": True,
                              "inference_input": True,
                              "causality": "WM prediction made at t-h from O_{t-h}, Yhat_{t-h}, "
                                           "A_{t-h..t-1}; Y_obs(t) is measured at t"},
        "innovation_offline": {"dim": "20", "source": "Y_gt(t) - Yhat_wm(t|t-h)",
                               "deployable": False, "inference_input": False,
                               "use": "upper-bound comparison only (this is what M3.11.0 Task 4 "
                                      "actually analysed)"},
        "wm_sigma": {"dim": "5 per horizon", "deployable": True, "inference_input": True,
                     "note": "calibrated predictive spread of the world model, NOT a posterior "
                             "over environment parameters"},
    }
    for name, R in (("online", r_on), ("offline", r_off)):
        rep["innovation_diag"][name] = {
            "finite_frac": {str(H): float(np.isfinite(R[H]).all(1).mean()) for H in HORIZONS},
            "abs_mean_first_component": {str(H): float(np.nanmean(np.abs(R[H][:, 0])))
                                         for H in HORIZONS},
        }
    ac = {}
    for H in HORIZONS:
        v = r_on[H][:, 0]
        lags = []
        for L in (1, 4, 8):
            xs, ys = [], []
            for i in range(n - L):
                if ep[i] == ep[i + L] and np.isfinite(v[i]) and np.isfinite(v[i + L]):
                    xs.append(v[i]); ys.append(v[i + L])
            lags.append(float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 50 else float("nan"))
        ac[str(H)] = {"lag1": lags[0], "lag4": lags[1], "lag8": lags[2]}
    rep["innovation_diag"]["within_episode_autocorr_depth"] = ac
    rep["innovation_diag"]["note"] = (
        "within an episode the hole estimate error is constant, so every innovation carries the "
        "same systematic offset; the innovations are NOT independent evidence and must not be "
        "multiplied as independent likelihoods")

    opp = []
    for i, e in enumerate(ep_ids):
        s, T = offsets[i], int(lengths[i])
        fin = np.isfinite(r_on[4][s:s + T, 0])
        blocks, prev = 0, -10
        for k in np.where(fin)[0]:
            if k - prev > 4:
                blocks += 1
            prev = k
        opp.append({"episode": int(e), "valid_steps_H4": int(fin.sum()),
                    "separated_blocks_H4": int(blocks)})
    rep["update_opportunities"]["per_episode"] = opp
    cnt = np.array([o["separated_blocks_H4"] for o in opp])
    rep["update_opportunities"]["summary"] = {
        "episodes_with_ge2_blocks": int((cnt >= 2).sum()),
        "fraction_ge2_blocks": float((cnt >= 2).mean()),
        "median_blocks": float(np.median(cnt)), "min": int(cnt.min()), "max": int(cnt.max())}

    err = np.array([np.linalg.norm(theta_obs_ep[e] - theta_gt_ep[e]) for e in theta_obs_ep])
    amp_gt = np.array([np.linalg.norm(theta_gt_ep[e]) for e in theta_obs_ep])
    rep["theta_diag"] = {"n_episodes_with_theta_obs": int(len(err)),
                         "theta_obs_vs_gt_mean_deg": float(err.mean()),
                         "theta_obs_vs_gt_max_deg": float(err.max()),
                         "theta_gt_amplitude_mean_deg": float(amp_gt.mean()),
                         "relative_error": float(err.mean() / amp_gt.mean())}
    (OUT / "field_contract.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("FIELDS written")
    for name in ("online", "offline"):
        print(name, rep["innovation_diag"][name]["finite_frac"])
    print("autocorr H4 depth", ac["4"])
    print("opportunities", rep["update_opportunities"]["summary"])
    print("theta", rep["theta_diag"])
    print("WROTE", OUT / "field_contract.json")


if __name__ == "__main__":
    main()
