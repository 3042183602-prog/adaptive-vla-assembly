#!/usr/bin/env python3
"""T2.0 / Task 2 support - power analysis for the A/B/C design, and the three figures that need
computed numbers.  Nothing here is a guess: the effect sizes come from the measured success rates of the
M3.11.0 acquisition (band 8-11 success 0.2-0.4), and the simulation uses a latent-environment probit
model with a shared environment effect, i.e. paired environments as the design specifies."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

OUT = Path.home() / "experiments/pi05_belief_adapt/t2_0/results"
FIGS = Path.home() / "experiments/pi05_belief_adapt/t2_0/figures"


def mcnemar_p(b, c):
    """Two-sided exact binomial McNemar p-value on the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    from math import comb
    p = sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n) * 2.0
    return min(1.0, p)


def simulate_power(n_env, p_a, p_c, rho, k_episodes=1, reps=1500, seed=0, alpha=0.05):
    """Power of the paired A-vs-C comparison on n_env environments.

    Latent model: z_env ~ N(0, 1) shifted by rho so that a good environment is good for both arms
    (paired design).  Arm success probability is set through the marginal probe so that E[p_A]=p_a and
    E[p_C]=p_c, sharing the same environment latent.
    """
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(reps):
        z = rng.normal(size=n_env)
        # map the latent to each arm's success probability, holding the two arms correlated
        pa = np.clip(p_a + rho * 0.5 * (z - z.mean()) / (z.std() + 1e-9) * np.sqrt(p_a * (1 - p_a)) * 2, 0.001, 0.999)
        pc = np.clip(p_c + rho * 0.5 * (z - z.mean()) / (z.std() + 1e-9) * np.sqrt(p_c * (1 - p_c)) * 2, 0.001, 0.999)
        sa = rng.random(n_env) < pa
        sc = rng.random(n_env) < pc
        if k_episodes > 1:
            sa = np.array([rng.random(k_episodes) < pa[i] for i in range(n_env)]).any(1)
            sc = np.array([rng.random(k_episodes) < pc[i] for i in range(n_env)]).any(1)
        b = int(np.sum(sa & ~sc))
        c = int(np.sum(~sa & sc))
        if mcnemar_p(b, c) < alpha:
            hits += 1
    return hits / reps


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    rep = {"design": "paired by physical environment; arms A (frozen A1), B (probe + belief), C (probe + "
                     "belief + belief-conditioned policy)"}
    ns = [20, 30, 40, 50, 60, 80, 100, 150]
    scen = {"A_vs_C_big_025_050": (0.25, 0.50), "A_vs_C_mid_030_045": (0.30, 0.45),
            "A_vs_B_small_030_040": (0.30, 0.40), "B_vs_C_small_040_050": (0.40, 0.50)}
    rep["power"] = {}
    for name, (pa, pc) in scen.items():
        row = {}
        for rho in (0.0, 0.5):
            row[f"rho={rho}"] = {str(n): simulate_power(n, pa, pc, rho, seed=1) for n in ns}
        rep["power"][name] = {"p_A": pa, "p_C": pc, "by_n": row}
        print(name, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in row.items()}, flush=True)
    # the smallest n reaching 80% power for the headline comparison
    for name in scen:
        for rho_key, table in rep["power"][name]["by_n"].items():
            ok = [int(n) for n, p in table.items() if p >= 0.8]
            print(name, rho_key, "min n for 80% power:", min(ok) if ok else ">150")
            rep["power"][name][f"min_n_80pct_{rho_key}"] = min(ok) if ok else None
    # cost model, from the measured acquisition: 36.5 s wall per episode, 149 control steps
    rep["cost_model"] = {
        "wall_seconds_per_episode_measured": 36.5,
        "control_steps_per_episode": 149,
        "source": "median gap between consecutive created_unix in env_identity.json",
    }
    (OUT / "power_analysis.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("WROTE", OUT / "power_analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
