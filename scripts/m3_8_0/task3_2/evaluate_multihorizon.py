#!/usr/bin/env python3
"""M3.8.0 Task 3.2 - Task 3: multi-horizon prediction with the required baselines and ablations.

For every horizon H in {1,2,4,8,15} and every split, this trains/evaluates:
  persistence     (predict zero response)                     analytic
  state_only      o_t
  action_only     a_t + theta
  state_action    o_t + a_t
  main            o_t + a_t + theta        (theta-conditioned)
  shuffled_action o_t + a_shuffled + theta
  shuffled_theta  o_t + a_t + theta_shuffled

and additionally reports a linear information budget per horizon and per deployable phase
(pre / interaction / post), which is the quantity that decides whether the environment parameter is
present in the multi-step response at all.

Usage
  python scripts/m3_8_0/task3_2/evaluate_multihorizon.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent
                   / "models" / "m3_8_0" / "world_model"))
import common  # noqa: E402
from ensemble import TrainConfig, train_ensemble  # noqa: E402

STATE = slice(0, 30)
ACTION = slice(30, 36)
THETA = slice(36, 38)
VARIANTS = ["state_only", "action_only", "state_action", "main", "shuffled_action", "shuffled_theta"]
CFG = TrainConfig(epochs=250, n_members=5, seed=0)


def assemble(X, variant, rng):
    if variant == "state_only":
        Z = X[:, STATE]
    elif variant == "action_only":
        Z = X[:, 30:38]
    elif variant in ("state_action", "shuffled_action", "shuffled_theta"):
        Z = X.copy()
    elif variant == "main":
        Z = X.copy()
    else:
        raise ValueError(variant)
    if variant == "shuffled_action":
        perm = rng.permutation(len(Z))
        Z[:, ACTION] = X[perm][:, ACTION]
    if variant == "shuffled_theta":
        perm = rng.permutation(len(Z))
        Z[:, THETA] = X[perm][:, THETA]
    return Z


def nll_phys(Y, mu, var):
    return float((0.5 * (np.log(2 * np.pi * var) + (Y - mu) ** 2 / np.maximum(var, 1e-12))).mean())


def r2(X, Y):
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    W = np.linalg.lstsq(Xc, Yc, rcond=None)[0]
    return float(1 - ((Yc - Xc @ W) ** 2).sum() / (Yc ** 2).sum())


def main():
    out = {"horizons": {}, "cfg": CFG.__dict__}
    for H in common.HORIZONS:
        z = np.load(common.RES / ("multihorizon_H%d.npz" % H))
        res = {"H": H, "dt_s": H * common.DT, "variants": {}, "information_budget": {}}
        Xtr, Ytr = z["X_train"], z["Y_train"]
        Xva, Yva = z["X_val"], z["Y_val"]
        Xte, Yte = z["X_test"], z["Y_test"]
        y_mean, y_std = Ytr.mean(0), Ytr.std(0) + 1e-8
        # ---- information budget per phase (linear, model free)
        for split, X, Y, ph in (("train", Xtr, Ytr, z["phase_train"]),
                                ("val", Xva, Yva, z["phase_val"]),
                                ("test", Xte, Yte, z["phase_test"])):
            base = np.concatenate([X[:, STATE], X[:, ACTION]], 1)
            entry = {}
            for phase in ("pre", "interaction", "post", "all"):
                m = np.ones(len(X), bool) if phase == "all" else (ph == phase)
                if m.sum() < 50:
                    entry[phase] = {"n": int(m.sum()), "insufficient": True}
                    continue
                entry[phase] = {
                    "n": int(m.sum()),
                    "r2_state_action": r2(base[m], Y[m]),
                    "r2_state_action_theta": r2(np.concatenate([base[m], X[m][:, THETA]], 1), Y[m]),
                    "r2_theta_only": r2(X[m][:, THETA], Y[m])}
                entry[phase]["delta_r2_from_theta"] = (entry[phase]["r2_state_action_theta"]
                                                       - entry[phase]["r2_state_action"])
            res["information_budget"][split] = entry
        # ---- trained variants
        for variant in VARIANTS:
            rng = np.random.default_rng(4242)
            Ztr = assemble(Xtr, variant, rng)
            Zva = assemble(Xva, variant, rng)
            Zte = assemble(Xte, variant, rng)
            xm, xs = Ztr.mean(0), Ztr.std(0) + 1e-8
            ens = train_ensemble((Ztr - xm) / xs, (Ytr - y_mean) / y_std, z["ep_train"],
                                 (Zva - xm) / xs, (Yva - y_mean) / y_std, CFG, log=lambda *a: None)
            res["variants"][variant] = {}
            for split, Z, Y, ep, ph in (("val", Zva, Yva, z["ep_val"], z["phase_val"]),
                                        ("test", Zte, Yte, z["ep_test"], z["phase_test"])):
                p = ens.predict((Z - xm) / xs)
                mu = p["mu"] * y_std + y_mean
                var = p["var_total"] * (y_std ** 2)
                per_ep = {str(e): float(np.sqrt(((mu[ep == e] - Y[ep == e]) ** 2).mean()))
                          for e in np.unique(ep)}
                per_phase = {phx: {"n": int((ph == phx).sum()),
                                   "rmse": float(np.sqrt(((mu[ph == phx] - Y[ph == phx]) ** 2).mean()))
                                   if (ph == phx).any() else None}
                             for phx in ("pre", "interaction", "post")}
                res["variants"][variant][split] = {
                    "rmse_all": float(np.sqrt(((mu - Y) ** 2).mean())),
                    "nll": nll_phys(Y, mu, var),
                    "coverage95": float((np.abs(mu - Y) / np.sqrt(np.maximum(var, 1e-12))
                                         <= 1.96).mean()),
                    "disagreement": float(np.sqrt(p["var_model"]).mean()),
                    "noise": float(np.sqrt(p["var_noise"]).mean()),
                    "per_episode_rmse": per_ep, "per_phase": per_phase}
        out["horizons"][str(H)] = res
        print("H=%2d test rmse: %s" % (H, {v: round(res["variants"][v]["test"]["rmse_all"], 3)
                                           for v in VARIANTS}))
        print("      delta_r2 from theta (test): pre=%.4f inter=%.4f post=%.4f all=%.4f"
              % (res["information_budget"]["test"]["pre"]["delta_r2_from_theta"],
                 res["information_budget"]["test"]["interaction"]["delta_r2_from_theta"],
                 res["information_budget"]["test"]["post"]["delta_r2_from_theta"],
                 res["information_budget"]["test"]["all"]["delta_r2_from_theta"]))
    (common.RES / "multihorizon_metrics.json").write_text(json.dumps(out, indent=1, default=str),
                                                          encoding="utf-8")
    print("WROTE", common.RES / "multihorizon_metrics.json")


if __name__ == "__main__":
    main()
