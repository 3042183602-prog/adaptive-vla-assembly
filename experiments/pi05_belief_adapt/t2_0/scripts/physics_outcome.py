#!/usr/bin/env python3
"""T2.0 / Task 0.1 + 0.2 (part 1) - realised environment geometry, and how outcomes depend on it.

1. The identity of an environment must be the REALISED geometry, not the requested perturbation: the
   block is dropped on the table and resettles, so the tilt that the simulator actually realises can
   differ from the tilt that was instructed. Both are computed and compared.
2. If success were a deterministic function of the recorded physical parameters, there would be nothing
   for a persistent belief to hold uncertainty about. This script measures how much of the outcome is
   explained by the physical parameters, with an honest held-out protocol.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SRC = Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw/formal"
OUT = Path.home() / "experiments/pi05_belief_adapt/t2_0/results"
sys.path.insert(0, str(Path.home() / "adaptive_vla_assembly/scripts/m3_11_0"))
import geometry as G  # noqa: E402

SPLITS = Path.home() / "experiments/pi05_zerith_adapter/results/splits.json"


def main() -> int:
    splits = json.loads(SPLITS.read_text())
    split_of = {}
    for k in ("train", "val"):
        for e in splits[k]:
            split_of[e] = k
    for e in splits["test_heldout"]:
        split_of[e] = "test"
    for e in splits["excluded_failures"]:
        split_of[e] = "failure"

    rows = []
    for ep in sorted(p for p in SRC.glob("ep_*") if p.is_dir()):
        m = json.loads((ep / "meta.json").read_text())
        z = np.load(ep / "arrays.npz")
        p0 = z["privileged"][0].astype(np.float64)
        o = G.outcome_series_from_privileged(z["privileged"].astype(np.float64))
        a_h = G.quat_to_rotmat(p0[3:7]) @ G.Z
        a_p = G.quat_to_rotmat(p0[10:14]) @ G.Z
        rows.append({
            "episode": ep.name, "split": split_of.get(ep.name), "success": bool(m.get("success")),
            "block": m.get("block"), "band": m.get("band"), "seed": m.get("seed"),
            # realised geometry at the first recorded frame
            "hole_x_mm": float(p0[0] * 1000), "hole_y_mm": float(p0[1] * 1000),
            "hole_z_mm": float(p0[2] * 1000),
            "realised_tilt_deg": float(np.degrees(np.arccos(np.clip(a_h @ G.Z, -1, 1)))),
            "hole_axis_horizontal": float(np.hypot(a_h[0], a_h[1])),
            # instructed perturbation
            "requested_tilt_deg": float((m.get("perturbation") or {}).get("tilt_deg_actual", np.nan)),
            # outcome
            "max_depth_mm": float(np.max(o["insertion_depth_mm"])),
            "final_depth_mm": float(o["insertion_depth_mm"][-1]),
            "min_lateral_mm": float(np.min(o["lateral_offset_mm"])),
            "final_axis_err_deg": float(o["axis_error_tot_deg"][-1]),
        })

    rep = {"n_episodes": len(rows), "rows": rows}
    # ---------------------------------------------------------------- realised geometry identity
    key = [(round(r["hole_x_mm"], 6), round(r["hole_y_mm"], 6), round(r["realised_tilt_deg"], 6),
            round(r["hole_axis_horizontal"], 6)) for r in rows]
    groups = {}
    for k, r in zip(key, rows):
        groups.setdefault(k, []).append(r["episode"])
    rep["realised_identity"] = {
        "definition": "identical realised hole position (x,y in mm) and realised tilt magnitude (deg) at "
                      "the first frame, to 1e-6",
        "n_distinct": len(groups), "n_with_more_than_one_episode": sum(1 for v in groups.values() if len(v) > 1),
        "largest_group": max(len(v) for v in groups.values()),
        "requested_vs_realised_tilt_max_abs_diff_deg": float(np.nanmax(
            [abs(r["requested_tilt_deg"] - r["realised_tilt_deg"]) for r in rows])),
        "requested_vs_realised_tilt_median_abs_diff_deg": float(np.nanmedian(
            [abs(r["requested_tilt_deg"] - r["realised_tilt_deg"]) for r in rows])),
        "verdict": ("the realised tilt differs from the instructed tilt because the block resettles; the "
                    "realised geometry is the physical environment and is used from here on"),
    }
    # tolerance curve in realised space
    xy = np.array([[r["hole_x_mm"], r["hole_y_mm"]] for r in rows])
    tl = np.array([r["realised_tilt_deg"] for r in rows])
    n = len(rows)
    d_xy, d_t = [], []
    for i in range(n):
        for j in range(i + 1, n):
            d_xy.append(np.linalg.norm(xy[i] - xy[j]))
            d_t.append(abs(tl[i] - tl[j]))
    d_xy, d_t = np.array(d_xy), np.array(d_t)
    curve = [{"offset_tol_mm": dx, "tilt_tol_deg": dt,
              "n_matched_pairs": int(np.sum((d_xy <= dx) & (d_t <= dt)))}
             for dx in (0.0, 0.01, 0.05, 0.1, 0.5, 1.0) for dt in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5)]
    rep["realised_identity"]["tolerance_curve"] = curve
    rep["realised_identity"]["min_pairwise_mm"] = float(d_xy.min())
    rep["realised_identity"]["min_pairwise_tilt_deg"] = float(d_t.min())

    # ---------------------------------------------------------------- outcome vs physics
    #
    # IMPORTANT STRUCTURAL FACT: the frozen splits (train 32 / val 8 / test 39) contain ONLY successful
    # episodes - the 41 failures are held outside them. So the frozen split cannot be used to study or
    # evaluate success prediction: the base rate is 1.0 in all three. All 120 episodes are used here,
    # grouped by tilt band for the cross-validation, and the block A/B membership is reported.
    tilt = np.array([r["realised_tilt_deg"] for r in rows])
    y = np.array([1.0 if r["success"] else 0.0 for r in rows])
    splits_of = np.array([r["split"] for r in rows])
    tr = np.ones(len(rows), dtype=bool)   # fit on all 120; evaluation is grouped CV below
    te = splits_of == "test"
    # does success separate along tilt at all?
    rep["outcome_vs_tilt"] = {
        "tilt_success_all120": {"mean": float(tilt[y == 1].mean()), "std": float(tilt[y == 1].std(ddof=1)),
                                "min": float(tilt[y == 1].min()), "max": float(tilt[y == 1].max()),
                                "n": int((y == 1).sum())},
        "tilt_failure_all120": {"mean": float(tilt[y == 0].mean()), "std": float(tilt[y == 0].std(ddof=1)),
                                "min": float(tilt[y == 0].min()), "max": float(tilt[y == 0].max()),
                                "n": int((y == 0).sum())},
        "tilt_ranges_overlap": [float(max(tilt[y == 1].min(), tilt[y == 0].min())),
                                float(min(tilt[y == 1].max(), tilt[y == 0].max()))],
        "split_success_rates": {s: {"n": int((splits_of == s).sum()),
                                    "success_rate": float(y[splits_of == s].mean())}
                                for s in ("train", "val", "test", "failure")},
        "note": ("train/val/test are success-only BY CONSTRUCTION, so the frozen split cannot evaluate "
                 "success prediction or success rate; all 120 episodes are used and grouped by tilt band"),
    }
    # point-biserial correlation and a simple monotone decision rule
    def auc(score, label):
        pos, neg = score[label == 1], score[label == 0]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())

    band_key = np.array([int(r["band"]) for r in rows])
    rep["outcome_separation"] = {
        "auc_tilt_only_all120": auc(-tilt, y),
        "success_rate_by_tilt_band": {str(b): {"n": int((band_key == b).sum()),
                                              "success_rate": float(y[band_key == b].mean())}
                                     for b in sorted(set(band_key.tolist()))},
        "note": "AUC of the single rule 'lower tilt -> more likely to succeed'; 0.5 = no separation",
    }
    # logistic fit on physics, held out on the test block
    def fit_logistic(X, y, l2=1.0, iters=400, lr=0.5):
        w = np.zeros(X.shape[1] + 1)
        Xb = np.hstack([X, np.ones((len(X), 1))])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-Xb @ w))
            g = Xb.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0] / len(y)
            w -= lr * g
        return w

    def predict(w, X):
        return 1 / (1 + np.exp(-(np.hstack([X, np.ones((len(X), 1))]) @ w)))

    X = np.column_stack([tilt, xy[:, 0], xy[:, 1]])
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    w = fit_logistic((X[tr] - mu) / sd, y[tr])
    p_test = predict(w, (X[te] - mu) / sd)
    # leave-one-out on the training environments
    # leave-one-tilt-band-out cross-validation over all 120 environments: the held-out fold is a whole
    # band (a region of physical parameter space), not a random episode
    bands = sorted(set(band_key.tolist()))
    oof = np.zeros(len(y))
    for b in bands:
        m_test = band_key == b
        if m_test.sum() == 0 or (y[m_test].min() == y[m_test].max() and len(set(y[m_test])) == 1):
            pass
        m_fit = ~m_test
        mu2, sd2 = X[m_fit].mean(0), X[m_fit].std(0) + 1e-9
        w2 = fit_logistic((X[m_fit] - mu2) / sd2, y[m_fit])
        oof[m_test] = predict(w2, (X[m_test] - mu2) / sd2)
    rep["outcome_model_physics"] = {
        "features": ["realised_tilt_deg", "hole_x_mm", "hole_y_mm"],
        "n_envs": int(len(y)),
        "auc_leave_band_out": auc(oof, y),
        "accuracy_leave_band_out_at_0.5": float(((oof > 0.5) == (y == 1)).mean()),
        "base_rate_all120": float(y.mean()),
        "auc_physics_plus_initial_robot_state": None,
        "note": ("if this held-out AUC is high, the recorded physics almost determines the outcome and a "
                 "belief has little uncertainty left to hold; if it is near the base rate, the outcome "
                 "depends on something the physics record does not contain"),
    }
    # ---------------------------------------------------------------- near-degenerate pairs across
    # outcomes: the sharpest evidence for or against determinism
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if d_xy[min(i, j) * n + max(i, j)] if False else True:
                pass
    dmat_xy = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
    dmat_t = np.abs(tl[:, None] - tl[None, :])
    for i in range(n):
        for j in range(i + 1, n):
            if dmat_xy[i, j] <= 0.1 and dmat_t[i, j] <= 0.1:
                pairs.append({"a": rows[i]["episode"], "b": rows[j]["episode"],
                              "dist_mm": float(dmat_xy[i, j]), "dtilt_deg": float(dmat_t[i, j]),
                              "success_a": rows[i]["success"], "success_b": rows[j]["success"],
                              "max_depth_a_mm": rows[i]["max_depth_mm"],
                              "max_depth_b_mm": rows[j]["max_depth_mm"],
                              "split_a": rows[i]["split"], "split_b": rows[j]["split"]})
    pairs.sort(key=lambda r: r["dist_mm"] + r["dtilt_deg"])
    rep["near_degenerate_pairs"] = {
        "criterion": "realised hole position within 0.1 mm AND realised tilt within 0.1 deg",
        "n_pairs": len(pairs), "pairs": pairs[:10],
        "outcome_disagreement": sum(1 for p in pairs if p["success_a"] != p["success_b"]),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "physics_outcome.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("realised_identity", "outcome_vs_tilt", "outcome_separation",
                                         "outcome_model_physics")}, indent=1)[:2600])
    print("NEAR-DEGENERATE:", json.dumps(rep["near_degenerate_pairs"], indent=1)[:1200])
    print("WROTE", OUT / "physics_outcome.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
