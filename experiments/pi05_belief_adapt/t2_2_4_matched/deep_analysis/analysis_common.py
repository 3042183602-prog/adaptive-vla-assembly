#!/usr/bin/env python3
"""Shared loaders and statistical helpers for the T2.2.4 deep attribution analysis.

This module NEVER loads a checkpoint and NEVER runs a forward pass.  Every number
comes from stored evaluation JSON/CSV, training curves, or the stored test targets
(used only for target-variance weights and environment attributes).
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# repo: .../adaptive_vla_assembly
REPO = Path(__file__).resolve().parents[4]
EXP = REPO / "experiments" / "pi05_belief_adapt"
T224 = EXP / "t2_2_4_matched"
T223 = EXP / "t2_2_3_state_matched"
DATA_NPZ = EXP / "t2_2_2_pretrain" / "dataset.npz"
UNIFIED = EXP / "unified"
OUT = REPO / "results" / "t2_2_4" / "deep"

# The task brief's T2.2.4 numbers (1.43%, -12.24%, +3.17/+3.35/-2.38, 17/5/15/6 dims,
# 5.8-7.0% content control) are exactly the b1d14fb run.  HEAD da740d0 re-ran with a
# different sequence construction.  Both are analysed so the discrepancy is explicit.
RUNS = {
    "b1d14fb_mask_identical": {
        "rev": "b1d14fb",
        "commit": "b1d14fb",
        "label": "T2.2.4 as cited in the task brief (mask-identical construction, commit b1d14fb)",
        "short": "BRIEF",
    },
    "head_da740d0_left_padded": {
        "rev": "HEAD",
        "commit": "da740d0",
        "label": "T2.2.4 at HEAD (left-padded B, current token always at index 32, commit da740d0)",
        "short": "HEAD",
    },
}

SEED = 20260702
N_BOOT = 10000
BOOT_METHOD = "environment-level paired bootstrap; 10,000 resamples; seed 20260702"
MODEL_A = "A_no_history"
MODEL_B = "B_history"

# proprio layout from unified/UNIFIED_INTERACTION_CONTRACT.json
PROPRIO_GROUPS = [
    ("joint_pos", 0, 7),
    ("joint_vel", 7, 14),
    ("fingertip_quat", 14, 18),
    ("ee_linvel", 18, 21),
    ("ee_angvel", 21, 24),
    ("prev_action_ema", 24, 30),
]


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_show(rev: str, relpath: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{rev}:{relpath}"], cwd=str(REPO))


def load_json_for_run(run: str, name: str) -> dict:
    rel = f"experiments/pi05_belief_adapt/t2_2_4_matched/{name}"
    if RUNS[run]["rev"] == "HEAD":
        return json.loads((REPO / rel).read_bytes())
    return json.loads(git_show(RUNS[run]["rev"], rel))


def load_csv_for_run(run: str, name: str) -> pd.DataFrame:
    rel = f"experiments/pi05_belief_adapt/t2_2_4_matched/{name}"
    if RUNS[run]["rev"] == "HEAD":
        return pd.read_csv(REPO / rel)
    return pd.read_csv(io.BytesIO(git_show(RUNS[run]["rev"], rel)))


def load_text_for_run(run: str, name: str) -> str:
    rel = f"experiments/pi05_belief_adapt/t2_2_4_matched/{name}"
    if RUNS[run]["rev"] == "HEAD":
        return (REPO / rel).read_text()
    return git_show(RUNS[run]["rev"], rel).decode()


def load_t223_eval() -> dict:
    return json.loads((T223 / "evaluation.json").read_bytes())


def target_std() -> np.ndarray:
    z = np.load(DATA_NPZ)
    return z["target_std"].astype(np.float64)


def load_dataset() -> dict:
    z = np.load(DATA_NPZ)
    return {k: z[k] for k in z.files}


def env_attributes() -> pd.DataFrame:
    """Environment attributes from the stored test targets and unified metadata."""
    z = load_dataset()
    ids = load_json_for_run("b1d14fb_mask_identical", "evaluation.json")["dataset"]["test_episode_ids"]
    epi = z["test_episode_index"].astype(int)
    tgt = z["test_target"].astype(np.float64)
    dec = z["test_decision"].astype(np.float64)
    std = z["target_std"].astype(np.float64)

    meta = pd.read_csv(UNIFIED / "episodes_index.csv").set_index("episode_id")
    rows = []
    for e, eid in enumerate(ids):
        sel = epi == e
        t = tgt[sel]
        cur = dec[sel, :30]
        act = dec[sel, 30:36]
        var_norm_d = t.var(axis=0, ddof=0)
        var_raw_d = (t * std).var(axis=0, ddof=0)
        rows.append({
            "episode_id": eid,
            "env_index": int(eid.split("_")[1]),
            "n_transitions": int(sel.sum()),
            "target_var_norm": float(var_norm_d.mean()),
            "target_var_raw": float(var_raw_d.mean()),
            "target_std_l2": float(np.linalg.norm(std)),
            "delta_l2_norm": float(np.linalg.norm(t - cur, axis=1).mean()),
            "delta_l2_norm_median": float(np.median(np.linalg.norm(t - cur, axis=1))),
            "action_l2_norm": float(np.linalg.norm(act, axis=1).mean()),
            "action_l2_norm_std": float(np.linalg.norm(act, axis=1).std(ddof=0)),
            "action_abs_mean": float(np.abs(act).mean()),
            "action_dim_std_mean": float(act.std(axis=0, ddof=0).mean()),
        })
    df = pd.DataFrame(rows).set_index("episode_id")
    cols = ["success", "steps", "band", "tilt_measured_deg", "offset_mm",
            "scene_seed", "repo_id", "max_insertion_depth_mm", "failure_stage",
            "n_transitions"]
    df = df.join(meta[cols], on="episode_id", rsuffix="_meta")
    df["success"] = df["success"].astype(int)
    df["source"] = np.where(df["repo_id"].str.contains("failure"), "failure_pool", "success_pool")
    return df


def env_matrices(ev: dict) -> dict:
    """Return seed x environment matrices for A and B, both scales."""
    ids = ev["dataset"]["test_episode_ids"]
    out = {"episode_ids": ids}
    for key, model in [("a", MODEL_A), ("b", MODEL_B)]:
        for metric in ["mse_normalized", "mse_raw", "mae_raw", "r2_raw"]:
            arr = []
            for s in range(3):
                rows = ev["models"][model]["seeds"][str(s)]["test_environment_metrics"]
                arr.append([r[metric] for r in rows])
            out[f"{key}_{metric}"] = np.asarray(arr, dtype=np.float64)
    # n transitions must agree
    n = np.asarray([r["n_transitions"] for r in
                    ev["models"][MODEL_A]["seeds"]["0"]["test_environment_metrics"]])
    out["n"] = n
    return out


def per_dim(ev: dict) -> dict:
    a = ev["per_dimension_summary"][MODEL_A]
    b = ev["per_dimension_summary"][MODEL_B]
    return {
        "mse_norm_a": np.asarray(a["per_dim_mse_normalized_mean_over_seeds"], float),
        "mse_norm_b": np.asarray(b["per_dim_mse_normalized_mean_over_seeds"], float),
        "mse_raw_a": np.asarray(a["per_dim_mse_raw_mean_over_seeds"], float),
        "mse_raw_b": np.asarray(b["per_dim_mse_raw_mean_over_seeds"], float),
        "mae_raw_a": np.asarray(a["per_dim_mae_raw_mean_over_seeds"], float),
        "mae_raw_b": np.asarray(b["per_dim_mae_raw_mean_over_seeds"], float),
        "r2_raw_a": np.asarray(a["per_dim_r2_raw_mean_over_seeds"], float),
        "r2_raw_b": np.asarray(b["per_dim_r2_raw_mean_over_seeds"], float),
    }


def bootstrap_paired(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT,
                     seed: int = SEED) -> dict:
    """Environment-level paired bootstrap of d = a - b (positive => b better)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired arrays must be 1-D and equal length")
    n = a.size
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, n, size=(n_boot, n))
    d = a - b
    bd = d[idx].mean(axis=1)
    ba = a[idx].mean(axis=1)
    bb = b[idx].mean(axis=1)
    rel = (ba - bb) / np.where(np.abs(ba) > 1e-30, ba, np.nan) * 100.0
    p_one = (1.0 + float((bd <= 0.0).sum())) / (n_boot + 1.0)
    ratio = d / np.where(np.abs(a) > 1e-30, a, np.nan)
    return {
        "n_environments": int(n),
        "n_bootstrap_resamples": int(n_boot),
        "bootstrap_seed": int(seed),
        "resampling_unit": "environment (24 test environments), paired A/B",
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_improvement_a_minus_b": float(d.mean()),
        "mean_improvement_pct_of_a": float(100.0 * d.mean() / a.mean()),
        "ci95_mean_improvement": np.percentile(bd, [2.5, 97.5]).tolist(),
        "ci95_relative_improvement_pct": np.nanpercentile(rel, [2.5, 97.5]).tolist(),
        "bootstrap_p_one_sided_b_not_better": float(p_one),
        "bootstrap_p_two_sided": float(min(1.0, 2.0 * min(p_one, 1.0 - p_one))),
        "n_environments_b_better": int((d > 0).sum()),
        "n_environments_a_better": int((d < 0).sum()),
        "fraction_environments_b_better": float((d > 0).mean()),
        "mean_per_environment_improvement_ratio": float(np.nanmean(ratio)),
        "median_per_environment_improvement_ratio": float(np.nanmedian(ratio)),
        "min_per_environment_improvement_ratio": float(np.nanmin(ratio)),
        "max_per_environment_improvement_ratio": float(np.nanmax(ratio)),
    }


def perm_spearman(x: np.ndarray, y: np.ndarray, n_perm: int = N_BOOT,
                  seed: int = SEED) -> dict:
    from scipy.stats import spearmanr
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    obs = float(spearmanr(x, y).statistic)
    rng = np.random.RandomState(seed)
    cnt = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        r = float(spearmanr(x, yp).statistic)
        if abs(r) >= abs(obs):
            cnt += 1
    return {"spearman_rho": obs, "spearman_perm_p": (1.0 + cnt) / (n_perm + 1.0),
            "n_permutations": n_perm, "permutation_seed": seed}


def perm_kendall(x: np.ndarray, y: np.ndarray, n_perm: int = N_BOOT,
                 seed: int = SEED) -> dict:
    from scipy.stats import kendalltau
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    obs = float(kendalltau(x, y).statistic)
    rng = np.random.RandomState(seed + 1)
    cnt = 0
    for _ in range(n_perm):
        yp = rng.permutation(y)
        r = float(kendalltau(x, yp).statistic)
        if abs(r) >= abs(obs):
            cnt += 1
    return {"kendall_tau": obs, "kendall_perm_p": (1.0 + cnt) / (n_perm + 1.0)}


def bh_fdr(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    n = p.size
    order = np.argsort(p)
    q = np.empty(n, float)
    prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = order[rank]
        val = p[i] * n / (rank + 1)
        prev = min(prev, val)
        q[i] = min(1.0, prev)
    return q.tolist()


def weighted_gain(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> dict:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    w = np.asarray(w, float)
    wa = float((w * a).sum() / w.sum())
    wb = float((w * b).sum() / w.sum())
    return {"mse_a": wa, "mse_b": wb,
            "improvement": wa - wb,
            "improvement_pct": 100.0 * (wa - wb) / wa}


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, indent=2, ensure_ascii=False, allow_nan=True)


def write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
