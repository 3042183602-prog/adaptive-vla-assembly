#!/usr/bin/env python3
"""Shared utilities for the T2.1.4 identification analysis.

All inputs under results/t2_1_4 are read-only.  Outputs go to
results/t2_1_4/identification.  No network, no Isaac Lab, no GPU.

Author: analysis sub-agent, 2026-12-06.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------------------
# Paths and frozen analysis constants
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[4]
DATA_DIR = REPO / "results" / "t2_1_4"
OUT_DIR = DATA_DIR / "identification"
REPORT_PATH = REPO / "docs" / "T2.1.4_IDENTIFICATION_REPORT.md"

LEVELS: Tuple[str, str, str] = ("tight", "nominal", "loose")
CLEARANCE_UM: Dict[str, float] = {"tight": 20.0, "nominal": 57.0, "loose": 150.0}
CONTACT_THRESHOLD_N = 0.04
SERVO_STIFFNESS_N_PER_UM = 0.08  # 80 000 N/m, from the frozen T2.1.4 config
STEP_UM = 5.0

# Stage budgets are acquisition prefixes, not fractions of an episode.  See
# docs/T2.1.4_IDENTIFICATION_REPORT.md section C for the rationale.
STAGES: Dict[str, float] = {"early": 40.0, "mid": 80.0, "full": 200.0}
STAGE_HOLDS: Dict[str, int] = {"early": 9, "mid": 17, "full": 41}

CV_SEED = 20241206
BOOTSTRAP_SEED = 20241206
N_BOOT = 10_000

# Numerical precision floor.  The raw CSV stores float64 values whose
# last bits differ between episodes that are otherwise bit-identical in the
# simulator.  Those epsilon differences are not physical information and must
# not be used by a classifier.  Values are rounded only at feature-extraction
# time; the raw files are never modified.
ROUND_UM = 6
ROUND_N = 6
ROUND_SLOPE = 8
ROUND_FRACTION = 8

FEATURE_SETS: Dict[str, List[str]] = {}
FEATURE_SET_DESCRIPTIONS: Dict[str, str] = {}


def ensure_out() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(obj):
    """Recursively convert numpy/pandas scalars, leave JSON-native types."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        if math.isnan(float(obj)):
            return None
        if math.isinf(float(obj)):
            return None
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(jsonable(obj), fh, ensure_ascii=False, indent=2, sort_keys=False)
        fh.write("\n")


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Raw data loading
# ---------------------------------------------------------------------------
def load_curve() -> pd.DataFrame:
    """Load the 900-row contact curve and add analysis-only metadata."""
    path = DATA_DIR / "contact_curve.csv"
    df = pd.read_csv(path)
    df["detected_bool"] = df["steady_force_n"].to_numpy(dtype=float) > CONTACT_THRESHOLD_N
    # Every ramp episode has a fixed maximum commanded offset.  The four
    # values are 40/80/160/200 um; the 200-um episodes are the only complete
    # 41-hold scans.
    amp = df.groupby("episode_id")["target_offset_um"].transform("max")
    df["amp_um"] = amp.astype(float)
    df["trace_id"] = df["level"].astype(str)  # all prefixes within a level are identical
    df["replicate_id"] = (
        df["level"].astype(str)
        + "_"
        + df["amp_um"].round(0).astype(int).astype(str)
    )
    df["is_full_scan"] = np.isclose(df["amp_um"], 200.0)
    df["is_zero_hold"] = np.isclose(df["target_offset_um"], 0.0)
    return df


def load_sweep_holds() -> pd.DataFrame:
    """Long table of the 36 ramp episodes' per-hold records from sweep JSON."""
    rows: List[dict] = []
    for level in LEVELS:
        doc = load_json(DATA_DIR / f"sweep_{level}_run1.json")
        for ep in doc["episodes"]:
            for h in ep["holds"]:
                rows.append(
                    {
                        "level": level,
                        "episode_id": ep["episode_id"],
                        "episode_index": ep["episode_index"],
                        "robot_reset_seed": ep["robot_reset_seed"],
                        "episode_seed": ep["episode_seed"],
                        "amp_um": float(ep["target_offset_um"]),
                        "hold_index": int(h["hold_index"]),
                        "phase": h["phase"],
                        "target_offset_um": float(h["target_offset_um"]),
                        "steady_force_n": float(h["steady_force_n"]),
                        "steady_force_std_n": float(h["steady_force_std_n"]),
                        "steady_actual_offset_um": float(h["steady_actual_offset_um"]),
                        "settled": bool(h["settled"]),
                        "settle_steps": int(h["settle_steps"]),
                        "peak_force_n": float(h["peak_force_n"]),
                        "n_contact_rows_last": int(h["n_contact_rows_last"]),
                        "wall": int(h["contact_class_counts"]["wall"]),
                        "bottom": int(h["contact_class_counts"]["bottom"]),
                        "edge": int(h["contact_class_counts"]["edge"]),
                        "undefined": int(h["contact_class_counts"]["undefined"]),
                    }
                )
    return pd.DataFrame(rows)


def load_zero_episodes() -> Tuple[pd.DataFrame, List[dict]]:
    """Summary rows for the nine zero-offset episodes, plus raw noise series."""
    rows: List[dict] = []
    all_series: List[dict] = []
    for level in LEVELS:
        doc = load_json(DATA_DIR / f"zero_{level}_run1.json")
        for ep in doc["episodes"]:
            noise = ep.get("noise") or {}
            rows.append(
                {
                    "level": level,
                    "episode_id": ep["episode_id"],
                    "episode_index": ep["episode_index"],
                    "robot_reset_seed": ep["robot_reset_seed"],
                    "episode_seed": ep["episode_seed"],
                    "target_offset_um": float(ep["target_offset_um"]),
                    "n_holds": len(ep.get("holds", [])),
                    "n_steps": int(ep.get("n_steps", 0)),
                    "max_force_n": float(ep.get("max_force_n", 0.0)),
                    "all_settled": bool(ep.get("all_settled", False)),
                    "noise_n_steps": int(noise.get("n_steps", 0)),
                    "noise_max_force_n": float(noise.get("max_force_n", 0.0)),
                    "noise_mean_force_n": float(noise.get("mean_force_n", 0.0)),
                    "noise_std_force_n": float(noise.get("std_force_n", 0.0)),
                    "noise_max_joint_p2p_um": float(noise.get("max_joint_pos_p2p_um", 0.0)),
                    "noise_max_body_speed_um_s": float(noise.get("max_body_speed_um_s", 0.0)),
                    "noise_max_contact_rows": int(noise.get("max_n_contact_rows", 0)),
                }
            )
            for s in noise.get("series", []):
                all_series.append(
                    {
                        "level": level,
                        "episode_id": ep["episode_id"],
                        "step_index": int(s.get("step_index", -1)),
                        "force_norm_n": float(s.get("force_norm_n", 0.0)),
                        "actual_offset_um": float(s.get("actual_offset_um", 0.0)),
                    }
                )
    return pd.DataFrame(rows), all_series


def load_contact_events() -> pd.DataFrame:
    """Aggregate raw contact-event geometry to episode/hold level.

    The JSONL event files contain one row per contact row per measured step.
    Only the wall normal angle is needed here.  All three levels produced wall
    contact only, so this feature is expected to be constant.
    """
    frames: List[pd.DataFrame] = []
    for level in LEVELS:
        path = DATA_DIR / f"contact_events_{level}_run1.jsonl"
        recs: List[dict] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                recs.append(
                    {
                        "level": level,
                        "episode_id": d["episode_id"],
                        "hold_index": int(d["hold_index"]),
                        "theta_deg": float(d["theta_deg"]),
                        "contact_class": d.get("contact_class", "undefined"),
                    }
                )
        frames.append(pd.DataFrame(recs))
    ev = pd.concat(frames, ignore_index=True)
    agg = (
        ev.groupby(["episode_id", "hold_index"], as_index=False)
        .agg(
            mean_theta_deg=("theta_deg", "mean"),
            min_theta_deg=("theta_deg", "min"),
            max_theta_deg=("theta_deg", "max"),
            n_events=("theta_deg", "size"),
            wall_events=("contact_class", lambda s: int((s == "wall").sum())),
            bottom_events=("contact_class", lambda s: int((s == "bottom").sum())),
            edge_events=("contact_class", lambda s: int((s == "edge").sum())),
        )
    )
    return agg


def load_store_footers() -> pd.DataFrame:
    """Read the 45 episode footers from the persistent-history store."""
    rows: List[dict] = []
    for level in LEVELS:
        for path in sorted((DATA_DIR / "store" / f"env0_{level}" / "episodes").glob("*.jsonl")):
            last = None
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if '"kind": "episode_footer"' in line:
                        last = json.loads(line)
            if last is None:
                continue
            rows.append(
                {
                    "level": level,
                    "episode_id": last["episode_id"],
                    "environment_id": last["environment_id"],
                    "episode_kind": last.get("episode_kind"),
                    "target_offset_um": last.get("target_offset_um"),
                    "n_holds": last.get("n_holds"),
                    "n_contact_holds": last.get("n_contact_holds"),
                    "final_force_n": last.get("final_force_n"),
                    "max_force_n": last.get("max_force_n"),
                    "all_settled": last.get("all_settled"),
                    "steps": last.get("steps"),
                    "file": path.name,
                }
            )
    return pd.DataFrame(rows).sort_values(["level", "episode_id"]).reset_index(drop=True)


def store_last10_means() -> pd.DataFrame:
    """Reconstruct the per-hold 10-step measurement from the raw JSONL store.

    This is deliberately independent of contact_curve.csv and of the sweep
    summary JSON: it reads every transition observation and averages the last
    ten steps of each hold.  The result is compared with the CSV in the
    integrity check.
    """
    rows: List[dict] = []
    for level in LEVELS:
        for path in sorted((DATA_DIR / "store" / f"env0_{level}" / "episodes").glob("*.jsonl")):
            by_hold: Dict[int, List[dict]] = {}
            ep_id = path.name.split("_", 1)[1].replace(".jsonl", "")
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if '"kind": "transition"' not in line:
                        continue
                    d = json.loads(line)
                    o = d.get("observation", {})
                    h = int(o.get("hold_index", -1))
                    by_hold.setdefault(h, []).append(o)
            for h, recs in sorted(by_hold.items()):
                recs = sorted(recs, key=lambda r: int(r.get("step_index", 0)))
                last = recs[-10:]
                rows.append(
                    {
                        "level": level,
                        "episode_id": ep_id,
                        "hold_index": h,
                        "store_last10_force_n": float(np.mean([r["force_norm_n"] for r in last])),
                        "store_last10_actual_offset_um": float(
                            np.mean([r["actual_offset_um"] for r in last])
                        ),
                        "store_n_steps": len(recs),
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Feature extraction (one row per episode prefix)
# ---------------------------------------------------------------------------
def _r(x: float, nd: int) -> float:
    if x is None:
        return float("nan")
    x = float(x)
    if math.isnan(x):
        return float("nan")
    return float(np.round(x, nd))


def _feature_dict(
    g: pd.DataFrame,
    events: Optional[pd.DataFrame],
    shuffle_offset: bool = False,
    shuffle_seed: int = 0,
) -> dict:
    g = g.sort_values("hold_index").reset_index(drop=True)
    target = g["target_offset_um"].to_numpy(dtype=float)
    actual = g["actual_offset_um"].to_numpy(dtype=float)
    force = g["steady_force_n"].to_numpy(dtype=float)
    detected = force > CONTACT_THRESHOLD_N
    n = len(g)

    first: Optional[int] = int(np.flatnonzero(detected)[0]) if detected.any() else None
    target_max = float(target[-1])
    actual_max = float(actual.max())

    # A censored value means "no contact occurred before the prefix ended".
    # Adding one grid step keeps the value ordered after the last observed
    # actual offset without inventing a contact.
    fc_target = float(target[first]) if first is not None else target_max + STEP_UM
    fc_actual = float(actual[first]) if first is not None else actual_max + STEP_UM
    fc_force = float(force[first]) if first is not None else 0.0

    target_fit = target.copy()
    if shuffle_offset and n > 1:
        rng = np.random.default_rng(shuffle_seed)
        target_fit = target[rng.permutation(n)]

    # Force-vs-commanded-offset fit over detected holds only.
    if detected.sum() >= 2 and np.ptp(target_fit[detected]) > 0:
        coef = np.polyfit(target_fit[detected], force[detected], 1)
        pred = np.polyval(coef, target_fit[detected])
        ss_res = float(np.sum((force[detected] - pred) ** 2))
        ss_tot = float(np.sum((force[detected] - force[detected].mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        slope, intercept = float(coef[0]), float(coef[1])
    else:
        slope, intercept, r2 = 0.0, 0.0, 0.0

    # Force-vs-penetration fit (the contact spring, independent of clearance).
    pen_um = g["penetration_mm"].to_numpy(dtype=float) * 1000.0
    if detected.sum() >= 2 and np.ptp(pen_um[detected]) > 0:
        coef_pen = np.polyfit(pen_um[detected], force[detected], 1)
        slope_pen = float(coef_pen[0])
    else:
        slope_pen = 0.0

    denom = float(
        g[["wall", "bottom", "edge", "undefined"]].to_numpy(dtype=float).sum()
    )
    wall_fraction = float(g["wall"].sum() / denom) if denom > 0 else 0.0

    mean_theta = float("nan")
    if events is not None and not events.empty:
        sub = events[events["episode_id"] == g["episode_id"].iloc[0]]
        if not sub.empty:
            sub = sub[sub["hold_index"].isin(g["hold_index"].tolist())]
            if not sub.empty:
                mean_theta = float(sub["mean_theta_deg"].mean())

    max_force = float(force.max())
    max_axial = float(g["axial_force_n"].max())
    max_radial = float(g["radial_force_n"].max())

    d = {
        "first_contact_target_um": _r(fc_target, ROUND_UM),
        "first_contact_actual_um": _r(fc_actual, ROUND_UM),
        "first_contact_force_n": _r(fc_force, ROUND_N),
        "first_contact_hold_index": float(first) if first is not None else float(n),
        "contact_flag": float(1.0 if first is not None else 0.0),
        "contact_journey_um": _r(
            float(actual[detected].max() - actual[first]) if first is not None else 0.0,
            ROUND_UM,
        ),
        "max_force_n": _r(max_force, ROUND_N),
        "end_force_n": _r(float(force[-1]), ROUND_N),
        "mean_contact_force_n": _r(
            float(force[detected].mean()) if detected.any() else 0.0, ROUND_N
        ),
        "max_radial_force_n": _r(max_radial, ROUND_N),
        "max_axial_force_n": _r(max_axial, ROUND_N),
        "axial_fraction": _r(max_axial / max_force if max_force > 0 else 0.0, ROUND_FRACTION),
        "max_actual_offset_um": _r(actual_max, ROUND_UM),
        "end_actual_offset_um": _r(float(actual[-1]), ROUND_UM),
        "total_travel_um": _r(float(actual_max - actual[0]), ROUND_UM),
        "n_contact_holds": float(int(detected.sum())),
        "contact_hold_fraction": _r(float(detected.mean()), ROUND_FRACTION),
        "slope_n_per_um": _r(slope, ROUND_SLOPE),
        "intercept_n": _r(intercept, ROUND_N),
        "r2": _r(r2, ROUND_FRACTION),
        "slope_pen_n_per_um": _r(slope_pen, ROUND_SLOPE),
        "wall_fraction": _r(wall_fraction, ROUND_FRACTION),
        "mean_theta_deg": _r(mean_theta, ROUND_UM),
        "n_unsettled": float(int((~g["settled"].astype(bool)).sum())),
        "max_settle_steps": float(g["settle_steps"].max()),
        "max_force_std_n": _r(float(g["steady_force_std_n"].max()), ROUND_N),
    }
    return d


ALL_FEATURES: List[str] = [
    "first_contact_target_um",
    "first_contact_actual_um",
    "first_contact_force_n",
    "first_contact_hold_index",
    "contact_flag",
    "contact_journey_um",
    "max_force_n",
    "end_force_n",
    "mean_contact_force_n",
    "max_radial_force_n",
    "max_axial_force_n",
    "axial_fraction",
    "max_actual_offset_um",
    "end_actual_offset_um",
    "total_travel_um",
    "n_contact_holds",
    "contact_hold_fraction",
    "slope_n_per_um",
    "intercept_n",
    "r2",
    "slope_pen_n_per_um",
    "wall_fraction",
    "mean_theta_deg",
]

FORCE_FEATURES = [
    "first_contact_force_n",
    "max_force_n",
    "end_force_n",
    "mean_contact_force_n",
    "max_radial_force_n",
    "max_axial_force_n",
    "axial_fraction",
]
FIRST_CONTACT_FEATURES = [
    "first_contact_target_um",
    "first_contact_actual_um",
    "first_contact_force_n",
    "first_contact_hold_index",
    "contact_flag",
    "contact_journey_um",
]
GEOMETRY_FEATURES = [
    "first_contact_target_um",
    "first_contact_actual_um",
    "max_actual_offset_um",
    "end_actual_offset_um",
    "total_travel_um",
    "contact_journey_um",
    "n_contact_holds",
    "contact_hold_fraction",
    "contact_flag",
    "first_contact_hold_index",
]
SLOPE_FEATURES = ["slope_n_per_um", "intercept_n", "r2", "slope_pen_n_per_um"]
QC_FEATURES = ["n_unsettled", "max_settle_steps", "max_force_std_n"]
ACTUAL_OFFSET_FEATURES = [
    "first_contact_actual_um",
    "contact_journey_um",
    "max_actual_offset_um",
    "end_actual_offset_um",
    "total_travel_um",
]
CONTACT_TIMING_FEATURES = [
    "first_contact_target_um",
    "first_contact_actual_um",
    "first_contact_force_n",
    "first_contact_hold_index",
    "contact_flag",
    "contact_journey_um",
    "n_contact_holds",
    "contact_hold_fraction",
]
ANGLE_FEATURES = ["wall_fraction", "mean_theta_deg"]

FEATURE_SETS["all"] = ALL_FEATURES
FEATURE_SETS["force_only"] = FORCE_FEATURES
FEATURE_SETS["geometry_only"] = GEOMETRY_FEATURES
FEATURE_SETS["first_contact_only"] = FIRST_CONTACT_FEATURES
FEATURE_SETS["slope_only"] = SLOPE_FEATURES
FEATURE_SETS["endpoint_only"] = ["max_actual_offset_um", "max_force_n", "contact_flag"]
FEATURE_SETS["no_force_magnitude"] = [f for f in ALL_FEATURES if f not in FORCE_FEATURES]
FEATURE_SETS["no_actual_offset"] = [f for f in ALL_FEATURES if f not in ACTUAL_OFFSET_FEATURES]
FEATURE_SETS["no_contact_angle"] = [f for f in ALL_FEATURES if f not in ANGLE_FEATURES]
FEATURE_SETS["no_contact_timing"] = [f for f in ALL_FEATURES if f not in CONTACT_TIMING_FEATURES]
FEATURE_SETS["qc_only"] = QC_FEATURES
FEATURE_SETS["shuffled_offset_alignment"] = ALL_FEATURES

FEATURE_SET_DESCRIPTIONS = {
    "all": "All 23 interpretable physical features (force, displacement, contact timing, slope, angle).",
    "force_only": "Force channels only; no displacement or contact timing.",
    "geometry_only": "Measured radial displacement and contact timing only; no force magnitudes.",
    "first_contact_only": "First-contact target/actual offset, first force, contact flag/journey.",
    "slope_only": "Linear fit slope/intercept/r2 and contact-spring slope.",
    "endpoint_only": "One endpoint summary: final max actual offset, max force, contact flag.",
    "no_force_magnitude": "All features except force magnitudes.",
    "no_actual_offset": "All features except measured actual-offset quantities.",
    "no_contact_angle": "All features except wall fraction and mean contact normal angle.",
    "no_contact_timing": "All features except first-contact timing/count features.",
    "qc_only": "Measurement-quality shortcuts only (unsettled count, settle steps, force std).",
    "shuffled_offset_alignment": "All features, but within-episode target-offset order is permuted before fitting slope/intercept/first-contact target.",
}


def extract_episode_features(
    g: pd.DataFrame,
    events: Optional[pd.DataFrame] = None,
    shuffle_offset: bool = False,
) -> dict:
    ep = str(g["episode_id"].iloc[0])
    seed = int(hashlib.sha256(ep.encode("utf-8")).hexdigest()[:8], 16)
    d = _feature_dict(g, events, shuffle_offset=shuffle_offset, shuffle_seed=seed + 991)
    d.update(
        {
            "episode_id": ep,
            "level": str(g["level"].iloc[0]),
            "clearance_um": float(g["clearance_um"].iloc[0]),
            "robot_reset_seed": int(g["robot_reset_seed"].iloc[0]),
            "amp_um": float(g["amp_um"].iloc[0]),
            "n_holds": int(len(g)),
        }
    )
    return d


def build_dataset(
    curve: pd.DataFrame,
    budget_um: float,
    events: Optional[pd.DataFrame] = None,
    feature_set: str = "all",
    cohort: str = "available",
    shuffle_offset: bool = False,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str], pd.DataFrame]:
    """Build one episode-level dataset at a commanded-offset prefix budget.

    cohort='available': every episode whose own maximum offset is >= budget.
    cohort='nested': only the 200-um episodes, evaluated at every budget.
    """
    if feature_set not in FEATURE_SETS:
        raise KeyError(feature_set)
    amp = curve.groupby("episode_id")["target_offset_um"].max()
    if cohort == "available":
        eligible = set(amp[amp >= budget_um - 1e-9].index)
    elif cohort == "nested":
        eligible = set(amp[np.isclose(amp, 200.0)].index)
    else:
        raise ValueError(cohort)

    rows: List[dict] = []
    for ep in sorted(eligible):
        g = curve[curve["episode_id"] == ep]
        g = g[g["target_offset_um"] <= budget_um + 1e-9]
        if g.empty:
            continue
        rows.append(
            extract_episode_features(g, events, shuffle_offset=shuffle_offset)
        )
    meta = pd.DataFrame(rows)
    if meta.empty:
        raise ValueError(f"empty dataset budget={budget_um} cohort={cohort}")
    cols = FEATURE_SETS[feature_set]
    X = meta[cols].copy()
    y = meta["level"].astype(str).copy()
    groups = meta["episode_id"].astype(str).copy()
    return X, y, groups, cols, meta


# ---------------------------------------------------------------------------
# Cross-validation, models, physical rules
# ---------------------------------------------------------------------------
def make_folds(
    y: Sequence[str], groups: Sequence[str], n_splits: Optional[int] = None
) -> List[Tuple[np.ndarray, np.ndarray]]:
    y_arr = np.asarray(y)
    counts = Counter(y_arr.tolist())
    max_by_class = min(counts.values()) if counts else 0
    n_groups = len(set(groups))
    if n_splits is None:
        n_splits = min(5, max_by_class, n_groups)
    n_splits = int(n_splits)
    if n_splits < 2:
        raise ValueError(f"cannot make grouped folds: n_splits={n_splits}")
    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=CV_SEED
    )
    return list(sgkf.split(np.zeros(len(y_arr)), y_arr, np.asarray(groups)))


def make_model(name: str):
    if name == "logreg":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=5000, random_state=CV_SEED, solver="lbfgs"
                    ),
                ),
            ]
        )
    if name == "svm_rbf":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=CV_SEED)),
            ]
        )
    if name == "random_forest":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=1,
                        random_state=CV_SEED,
                        n_jobs=1,
                    ),
                ),
            ]
        )
    if name == "gradient_boosting":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=2,
                        random_state=CV_SEED,
                    ),
                ),
            ]
        )
    if name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    raise KeyError(name)


MODEL_NAMES = ["dummy", "logreg", "svm_rbf", "random_forest", "gradient_boosting"]


def run_model_cv(
    X: pd.DataFrame,
    y: pd.Series,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    model_name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    y_arr = y.to_numpy(dtype=object)
    pred = np.empty(len(y_arr), dtype=object)
    fold_id = np.full(len(y_arr), -1, dtype=int)
    for k, (tr, te) in enumerate(folds):
        clf = make_model(model_name)
        clf.fit(X.iloc[tr], y_arr[tr])
        pred[te] = clf.predict(X.iloc[te])
        fold_id[te] = k
    return pred, fold_id


def _tie_representative(block: List[str]) -> str:
    """Deterministic tie rule: lower middle by fixed class order."""
    ordered = [c for c in LEVELS if c in block]
    if not ordered:
        return block[0]
    return ordered[(len(ordered) - 1) // 2]


def fit_ordered_threshold_rule(
    x_train: np.ndarray, y_train: np.ndarray, feature_name: str
) -> dict:
    """Fit an ordered, one-feature threshold rule using training data only.

    Classes with identical training medians are merged (the feature cannot
    separate them).  The merged block is assigned to a deterministic
    representative class.  Thresholds are midpoints between adjacent distinct
    medians.  There is no hand tuning and no use of test labels.
    """
    medians: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    for c in LEVELS:
        mask = y_train == c
        counts[c] = int(mask.sum())
        medians[c] = float(np.median(x_train[mask])) if mask.any() else float("nan")
    present = [c for c in LEVELS if counts[c] > 0]
    # Group exactly equal medians after feature rounding.
    groups: List[List[str]] = []
    for c in sorted(present, key=lambda z: (medians[z], LEVELS.index(z))):
        if groups and medians[groups[-1][0]] == medians[c]:
            groups[-1].append(c)
        else:
            groups.append([c])
    reps = [_tie_representative(grp) for grp in groups]
    group_medians = [medians[grp[0]] for grp in groups]
    thresholds = [
        float((group_medians[i] + group_medians[i + 1]) / 2.0)
        for i in range(len(group_medians) - 1)
    ]
    return {
        "feature": feature_name,
        "medians": medians,
        "counts": counts,
        "groups": groups,
        "representatives": reps,
        "group_medians": group_medians,
        "thresholds": thresholds,
    }


def apply_ordered_threshold_rule(rule: dict, x_test: np.ndarray) -> np.ndarray:
    thresholds = rule["thresholds"]
    reps = rule["representatives"]
    out = []
    for x in np.asarray(x_test, dtype=float):
        idx = 0
        while idx < len(thresholds) and x > thresholds[idx]:
            idx += 1
        out.append(reps[idx])
    return np.asarray(out, dtype=object)


def run_rule_cv(
    X: pd.DataFrame,
    y: pd.Series,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    feature_name: str,
) -> Tuple[np.ndarray, np.ndarray, List[dict]]:
    y_arr = y.to_numpy(dtype=object)
    pred = np.empty(len(y_arr), dtype=object)
    fold_id = np.full(len(y_arr), -1, dtype=int)
    rules: List[dict] = []
    for k, (tr, te) in enumerate(folds):
        rule = fit_ordered_threshold_rule(
            X.iloc[tr][feature_name].to_numpy(dtype=float), y_arr[tr], feature_name
        )
        rules.append(rule)
        pred[te] = apply_ordered_threshold_rule(
            rule, X.iloc[te][feature_name].to_numpy(dtype=float)
        )
        fold_id[te] = k
    return pred, fold_id, rules


# ---------------------------------------------------------------------------
# Metrics and bootstrap
# ---------------------------------------------------------------------------
def compute_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict:
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    labels = list(LEVELS)
    cm = confusion_matrix(yt, yp, labels=labels)
    p, r, f1, support = precision_recall_fscore_support(
        yt, yp, labels=labels, zero_division=0
    )
    out = {
        "n": int(len(yt)),
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "support": {c: int(support[i]) for i, c in enumerate(labels)},
    }
    for i, c in enumerate(labels):
        out[f"precision_{c}"] = float(p[i])
        out[f"recall_{c}"] = float(r[i])
        out[f"f1_{c}"] = float(f1[i])
    return out


_BOOT_CACHE: Dict[bytes, dict] = {}


def bootstrap_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    n_boot: int = N_BOOT,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Stratified episode bootstrap, resampling within each true class.

    The episode is the sampling unit.  Resampling is stratified by true class
    to keep all three classes present in every replicate.  The fixed seed and
    replicate count are returned in the result and in the report.
    """
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    codes_t = np.array([LEVELS.index(v) for v in yt], dtype=np.int8)
    codes_p = np.array([LEVELS.index(v) for v in yp], dtype=np.int8)
    key = codes_t.tobytes() + b"|" + codes_p.tobytes() + f"|{n_boot}|{seed}".encode()
    if key in _BOOT_CACHE:
        return _BOOT_CACHE[key]

    rng = np.random.default_rng(seed)
    idx_by_class = [np.flatnonzero(codes_t == k) for k in range(len(LEVELS))]
    macro = np.empty(n_boot, dtype=float)
    prec = np.empty((n_boot, len(LEVELS)), dtype=float)
    rec = np.empty((n_boot, len(LEVELS)), dtype=float)
    f1s = np.empty((n_boot, len(LEVELS)), dtype=float)
    for b in range(n_boot):
        parts = []
        for k in range(len(LEVELS)):
            ix = idx_by_class[k]
            parts.append(rng.choice(ix, size=len(ix), replace=True))
        idx = np.concatenate(parts)
        yt_b = codes_t[idx]
        yp_b = codes_p[idx]
        for k in range(len(LEVELS)):
            tp = float(np.sum((yt_b == k) & (yp_b == k)))
            fp = float(np.sum((yt_b != k) & (yp_b == k)))
            fn = float(np.sum((yt_b == k) & (yp_b != k)))
            pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f = 2 * pr * rc / (pr + rc) if (pr + rc) > 0 else 0.0
            prec[b, k] = pr
            rec[b, k] = rc
            f1s[b, k] = f
        macro[b] = float(np.mean(f1s[b]))

    def ci(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    out = {
        "n_boot": int(n_boot),
        "bootstrap_seed": int(seed),
        "bootstrap_unit": "episode",
        "bootstrap_scheme": "stratified by true class, resample within class with replacement",
        "macro_f1_ci": ci(macro),
    }
    for k, c in enumerate(LEVELS):
        out[f"precision_{c}_ci"] = ci(prec[:, k])
        out[f"recall_{c}_ci"] = ci(rec[:, k])
        out[f"f1_{c}_ci"] = ci(f1s[:, k])
    _BOOT_CACHE[key] = out
    return out


def flatten_metrics(
    stage: str,
    cohort: str,
    model: str,
    feature_set: str,
    metrics: dict,
    boot: dict,
    extra: Optional[dict] = None,
) -> dict:
    row = {
        "stage": stage,
        "cohort": cohort,
        "model": model,
        "feature_set": feature_set,
        "n": metrics["n"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "macro_f1_ci_low": boot["macro_f1_ci"][0],
        "macro_f1_ci_high": boot["macro_f1_ci"][1],
        "n_boot": boot["n_boot"],
        "bootstrap_seed": boot["bootstrap_seed"],
        "confusion_matrix": json.dumps(metrics["confusion_matrix"]),
    }
    for c in LEVELS:
        row[f"precision_{c}"] = metrics[f"precision_{c}"]
        row[f"recall_{c}"] = metrics[f"recall_{c}"]
        row[f"f1_{c}"] = metrics[f"f1_{c}"]
        row[f"precision_{c}_ci_low"], row[f"precision_{c}_ci_high"] = boot[
            f"precision_{c}_ci"
        ]
        row[f"recall_{c}_ci_low"], row[f"recall_{c}_ci_high"] = boot[
            f"recall_{c}_ci"
        ]
        row[f"f1_{c}_ci_low"], row[f"f1_{c}_ci_high"] = boot[f"f1_{c}_ci"]
    if extra:
        row.update(extra)
    return row


# ---------------------------------------------------------------------------
# Small helpers used by several scripts
# ---------------------------------------------------------------------------
def first_contact_table(curve: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ep, g in curve.groupby("episode_id", sort=True):
        g = g.sort_values("hold_index")
        force = g["steady_force_n"].to_numpy(dtype=float)
        det = np.flatnonzero(force > CONTACT_THRESHOLD_N)
        if len(det) == 0:
            rows.append(
                {
                    "level": g["level"].iloc[0],
                    "episode_id": ep,
                    "amp_um": float(g["target_offset_um"].max()),
                    "robot_reset_seed": int(g["robot_reset_seed"].iloc[0]),
                    "first_hold": None,
                    "first_target_um": None,
                    "first_actual_um": None,
                    "first_force_n": None,
                    "previous_hold": int(g["hold_index"].iloc[-1]),
                    "previous_target_um": float(g["target_offset_um"].iloc[-1]),
                    "previous_actual_um": float(g["actual_offset_um"].iloc[-1]),
                    "previous_force_n": float(force[-1]),
                }
            )
            continue
        i = int(det[0])
        rows.append(
            {
                "level": g["level"].iloc[0],
                "episode_id": ep,
                "amp_um": float(g["target_offset_um"].max()),
                "robot_reset_seed": int(g["robot_reset_seed"].iloc[0]),
                "first_hold": int(g["hold_index"].iloc[i]),
                "first_target_um": float(g["target_offset_um"].iloc[i]),
                "first_actual_um": float(g["actual_offset_um"].iloc[i]),
                "first_force_n": float(force[i]),
                "previous_hold": int(g["hold_index"].iloc[i - 1]) if i > 0 else None,
                "previous_target_um": float(g["target_offset_um"].iloc[i - 1]) if i > 0 else None,
                "previous_actual_um": float(g["actual_offset_um"].iloc[i - 1]) if i > 0 else None,
                "previous_force_n": float(force[i - 1]) if i > 0 else None,
            }
        )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Small dependency-free markdown table writer."""
    if df.empty:
        return "_(empty)_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |"]
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                if math.isnan(float(v)):
                    vals.append("")
                else:
                    vals.append(f"{float(v):{floatfmt}}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
