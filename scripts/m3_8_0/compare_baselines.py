#!/usr/bin/env python3
"""M3.8.0 Task 3.1 - paired baseline comparison, causal action test, and the Gate table.

Everything is aggregated per EPISODE and compared with a paired episode-level bootstrap, because
transitions inside one episode are not independent samples.

Usage
  python scripts/m3_8_0/compare_baselines.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "m3_8_0"))
sys.path.insert(0, str(ROOT / "models" / "m3_8_0" / "world_model"))

from world_model_dataset import build  # noqa: E402
from ensemble import load_ensemble  # noqa: E402

RES = ROOT / "data" / "m3_8_0" / "results" / "task3_1"
WM = ROOT / "models" / "m3_8_0" / "world_model"
NBOOT = 5000
SEED = 7


def log(*xs):
    print(*xs, flush=True)


def boot_diff(a, b, nboot=NBOOT, seed=SEED):
    """paired bootstrap over episodes of mean(a - b). a, b: per-episode values in the same order."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(nboot, len(d)))
    means = d[idx].mean(1)
    return {"mean_diff": float(d.mean()),
            "ci_lo": float(np.percentile(means, 2.5)),
            "ci_hi": float(np.percentile(means, 97.5)),
            "p_better": float((means < 0).mean()),
            "n_episodes": int(len(d)),
            "per_episode_diff": d.tolist()}


def main():
    met = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
    out = {"bootstrap": {"n": NBOOT, "seed": SEED, "unit": "episode"}, "comparisons": {},
           "causal_action_test": {}, "gates": {}}

    for split in ("val", "test"):
        entries = {}
        for k, v in met["baselines"][split].items():
            entries[k] = v["per_episode_rmse"]
        for k, v in met["variants"].items():
            entries[k] = v[split]["per_episode_rmse"]
        keys = sorted({int(e) for e in entries["main"]})
        ref = [entries["main"][str(e)] if isinstance(list(entries["main"])[0], str)
               else entries["main"][e] for e in keys]
        cmp_split = {}
        for name, vals in entries.items():
            if name == "main":
                continue
            vec = [float(vals[str(e)] if str(e) in vals else vals[e]) for e in keys]
            cmp_split["main_vs_" + name] = boot_diff(ref, vec)
        out["comparisons"][split] = cmp_split
        log("COMPARE %-5s main=%.3f | best baseline kinematic_quad=%.3f | shuffled=%.3f | theta_free=%.3f"
            % (split, float(np.mean(ref)), np.mean([entries["kinematic_quad"][str(e)] for e in keys]),
               np.mean([entries["shuffled"][str(e)] for e in keys]),
               np.mean([entries["theta_free"][str(e)] for e in keys])))

    # ------------------------------------------------- causal action manipulation
    data = build()
    te = data["test"]
    ens = load_ensemble(WM / "main")
    nz = json.loads((WM / "main" / "normalizer.json").read_text(encoding="utf-8"))
    x_mean, x_std = np.asarray(nz["x_mean"]), np.asarray(nz["x_std"])
    y_mean, y_std = np.asarray(nz["y_mean"]), np.asarray(nz["y_std"])
    rng = np.random.default_rng(11)
    variants = {}
    base = te["X"].copy()
    variants["correct_action"] = base.copy()
    sh = base.copy()
    perm = rng.permutation(len(sh))
    sh[:, 30:36] = base[perm, 30:36]
    variants["shuffled_action"] = sh
    ze = base.copy()
    ze[:, 30:36] = 0.0
    variants["zero_action"] = ze
    ia = base.copy()
    ia[:, 30:36] = np.abs(base[:, 30:36])
    variants["abs_action"] = ia
    for name, X in variants.items():
        p = ens.predict((X - x_mean) / x_std)
        mu = p["mu"] * y_std + y_mean
        per_ep = {}
        for e in np.unique(te["ep"]):
            m = te["ep"] == e
            per_ep[int(e)] = float(np.sqrt(((mu[m] - te["Y"][m]) ** 2).mean()))
        out["causal_action_test"][name] = {
            "rmse_all": float(np.sqrt(((mu - te["Y"]) ** 2).mean())),
            "per_episode_rmse": per_ep}
    keys = sorted(out["causal_action_test"]["correct_action"]["per_episode_rmse"])
    for name in ("shuffled_action", "zero_action", "abs_action"):
        d = boot_diff([out["causal_action_test"][name]["per_episode_rmse"][e] for e in keys],
                      [out["causal_action_test"]["correct_action"]["per_episode_rmse"][e]
                       for e in keys])
        out["causal_action_test"][name]["vs_correct"] = d
    log("CAUSAL action: correct=%.3f shuffled=%.3f zero=%.3f abs=%.3f"
        % tuple(out["causal_action_test"][k]["rmse_all"]
                for k in ("correct_action", "shuffled_action", "zero_action", "abs_action")))

    # ---------------------------------------------------------------- Gates 2/3
    test = out["comparisons"]["test"]
    def worse_than(name):
        c = test["main_vs_" + name]
        return c["ci_hi"] < 0        # whole CI below zero -> main has strictly lower RMSE
    gates = {}
    gates["gate2_beats_persistence_zero"] = bool(worse_than("persistence_zero"))
    gates["gate2_beats_persistence_state"] = bool(worse_than("persistence_state"))
    gates["gate2_beats_kinematic_linear"] = bool(worse_than("kinematic_linear"))
    gates["gate2_beats_kinematic_quad"] = bool(worse_than("kinematic_quad"))
    gates["gate2_all"] = bool(all(gates["gate2_" + k] for k in
                                  ("beats_persistence_zero", "beats_persistence_state",
                                   "beats_kinematic_linear", "beats_kinematic_quad")))
    c_sh = test["main_vs_shuffled"]
    gates["gate3_beats_shuffled_action"] = bool(c_sh["ci_hi"] < 0)
    ct = out["causal_action_test"]["shuffled_action"]["vs_correct"]
    cz = out["causal_action_test"]["zero_action"]["vs_correct"]
    gates["gate3_degrades_with_corrupted_action"] = bool(ct["ci_lo"] > 0 and cz["ci_lo"] > 0)
    gates["gate3_all"] = bool(gates["gate3_beats_shuffled_action"]
                              and gates["gate3_degrades_with_corrupted_action"])
    out["gates"] = gates
    log("GATES " + json.dumps({k: v for k, v in gates.items() if isinstance(v, bool)}))
    for k, v in test.items():
        log("  %-28s diff=%+8.3f  CI[%+8.3f,%+8.3f]  p(main better)=%.3f"
            % (k, v["mean_diff"], v["ci_lo"], v["ci_hi"], v["p_better"]))
    (RES / "comparison.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    log("WROTE %s" % (RES / "comparison.json"))


if __name__ == "__main__":
    main()
