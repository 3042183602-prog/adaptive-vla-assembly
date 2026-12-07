#!/usr/bin/env python3
"""M3.14 R2 - multi-episode probing protocol primitives.

This module deliberately contains no Isaac / simulator imports.  It is shared by the
multi-episode driver and by the unit-test-only path, so the offset plan, the history
cache and the QC rules can be tested on a laptop without a GPU.

Protocol identity
-----------------
* The frozen clearance c is a *protocol* parameter, not a controller input.  The
  controller only receives a HistoryView; for group B that view is always empty.
* A signed gap offset d is chosen per episode, deterministically, from
  OFFSET_FRACTIONS.  The physical initial joint position is derived from d.
* The theoretical contact travel from the episode start is c + d + bias, where
  bias is the environment-specific contact-detection offset measured once in
  the pre-run calibration episode.  All quantities are joint-local micrometers.

Two execution modes
-------------------
allow_negative_probe=True
    strict specification: d < 0 starts on the -e1 side and probes -e1.
allow_negative_probe=False
    fallback used by the R2 run: the -e1 side of the shipped bore asset does not
    generate contact before the joint lower limit (see report), so every episode
    probes +e1.  The initial joint position is still varied (start = -d), which
    keeps the same geometric identity travel = c + d + bias for every episode.

No simulator state is hidden in this module: all episode records are plain dicts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

# ---- frozen protocol constants (same values as probe_closed_loop.py) ----
DETECT_N = 0.04       # N, frozen T2.1.4 contact-detection threshold
TARGET_N = 0.50       # N, probing target
SAFETY_N = 4.00       # N, hard cap
MAX_CMD_UM = 250.0    # um, command budget per episode
STEP_MIN_UM = 0.5
PHYSICS_DT_S = 1.0 / 120.0
STEPS_PER_CMD = 6

PROTOCOL_ID = "M3.14-R2-multiep-v1"
OFFSET_FRACTIONS = (0.5, -0.5, 0.25, -0.25, 0.0)

HISTORY_FIELDS = (
    "episode", "contact_onset_um", "peak_F_norm", "final_F_norm",
    "steps", "cmd_total_um", "actual_total_um", "reached_target",
)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_sha256(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


# ---------------------------------------------------------------------------
# offset plan
# ---------------------------------------------------------------------------
def make_offset_plan(clearance_um: float, n_episodes: int,
                     allow_negative_probe: bool = True) -> List[Dict[str, Any]]:
    """Return the deterministic, frozen per-episode offset plan.

    init_offset_um (d) is the signed *gap offset along the probe direction*:
    the probe-side wall is expected at travel c + d.  init_joint_um is the actual
    joint command used to place the peg before probing.  For d > 0 the peg starts on
    the -e1 side and probes +e1; for d < 0 the strict plan starts on the -e1 side and
    probes -e1, while the fallback starts on the +e1 side and still probes +e1.
    In every case, start + direction*(c+d) = direction*c: the detected contact is
    on the same physical wall and the travel differs only by the initial offset.
    """
    if clearance_um <= 0:
        raise ValueError("clearance_um must be positive")
    if n_episodes < 0:
        raise ValueError("n_episodes must be non-negative")
    plan: List[Dict[str, Any]] = []
    for ep in range(int(n_episodes)):
        frac = OFFSET_FRACTIONS[ep % len(OFFSET_FRACTIONS)]
        d = round(float(frac) * float(clearance_um), 6)
        requested = 1 if d >= 0.0 else -1
        if allow_negative_probe:
            start = round(-abs(d), 6)
            direction = requested
            fallback = False
        else:
            start = round(-d, 6)
            direction = 1
            fallback = bool(direction != requested)
        plan.append({
            "episode": ep,
            "offset_fraction": float(frac),
            "init_offset_um": d,
            "init_joint_um": start,
            "probe_direction_requested": requested,
            "probe_direction": direction,
            "fallback_positive": fallback,
        })
    return plan


def expected_geometry(clearance_um: float, episode_plan: Dict[str, Any],
                      bias_um: Optional[float]) -> Dict[str, Any]:
    """Expected contact travel and absolute contact position for one episode."""
    d = float(episode_plan["init_offset_um"])
    out: Dict[str, Any] = {
        "formula": "contact_onset = clearance + init_offset + bias",
        "clearance_um": float(clearance_um),
        "init_offset_um": d,
    }
    if bias_um is None:
        out.update({"predicted_contact_onset_um": None,
                    "predicted_contact_abs_um": None,
                    "bias_um": None})
    else:
        out.update({
            "bias_um": float(bias_um),
            "predicted_contact_onset_um": round(float(clearance_um) + d + float(bias_um), 6),
            "predicted_contact_abs_um": round(float(clearance_um) + float(bias_um), 6),
        })
    return out


# ---------------------------------------------------------------------------
# history cache - environment and group isolation is an API guarantee
# ---------------------------------------------------------------------------
class HistoryView:
    """Read-only, group-scoped view handed to a controller."""

    def __init__(self, env_id: str, group: str, episode: int,
                 records: Sequence[Dict[str, Any]], can_see_previous: bool):
        self.env_id = env_id
        self.group = group
        self.episode = int(episode)
        self.can_see_previous = bool(can_see_previous)
        self._records = [dict(r) for r in records]

    def records(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self._records]

    def episodes_seen(self) -> int:
        return len(self._records)

    def prior_contact_onsets_um(self) -> List[float]:
        return [float(r["contact_onset_um"]) for r in self._records
                if r.get("contact_onset_um") is not None]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "env_id": self.env_id,
            "group": self.group,
            "episode": self.episode,
            "can_see_previous": self.can_see_previous,
            "episodes_seen": self.episodes_seen(),
            "records": self.records(),
        }


class HistoryCache:
    """Explicit per-environment, per-group history.

    * select_environment clears *all* history as soon as the environment changes.
    * Group A and B never receive prior-episode records.  Group B has no API path to
      them: its view is constructed from an empty list by this class, not by a caller
      convention.
    * Group C sees only prior episodes of the current environment.  The true clearance
      is never stored in history.
    """

    def __init__(self) -> None:
        self._env_id: Optional[str] = None
        self._store: Dict[str, List[Dict[str, Any]]] = {}

    @property
    def current_environment(self) -> Optional[str]:
        return self._env_id

    def select_environment(self, env_id: str) -> None:
        env_id = str(env_id)
        if self._env_id != env_id:
            # a new environment is a hard boundary: no summary may survive it
            self._store.clear()
            self._env_id = env_id

    def _require_current(self, env_id: str) -> None:
        if self._env_id != str(env_id):
            raise RuntimeError(
                "history environment mismatch: current=%r requested=%r" %
                (self._env_id, env_id))

    def record_episode(self, env_id: str, group: str, record: Dict[str, Any]) -> None:
        self._require_current(env_id)
        group = str(group)
        ep = int(record["episode"])
        public = {k: record.get(k) for k in HISTORY_FIELDS}
        public["episode"] = ep
        # Never put the supervision-only true clearance into history.
        public.pop("clearance_um_true", None)
        bucket = self._store.setdefault(group, [])
        # deterministic replacement if a caller re-records the same episode
        bucket[:] = [r for r in bucket if int(r["episode"]) != ep]
        bucket.append(public)
        bucket.sort(key=lambda r: int(r["episode"]))

    def view(self, env_id: str, group: str, episode: int) -> HistoryView:
        self._require_current(env_id)
        group = str(group)
        if group == "C":
            records = [r for r in self._store.get("C", [])
                       if int(r["episode"]) < int(episode)]
            return HistoryView(env_id, group, episode, records, True)
        # A and B: current episode only; no previous episode is exposed.
        return HistoryView(env_id, group, episode, [], False)

    def clear(self) -> None:
        self._store.clear()
        self._env_id = None


# ---------------------------------------------------------------------------
# QC
# ---------------------------------------------------------------------------
def _finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def qc_episode(rec: Dict[str, Any], bias_um: Optional[float],
               geom_tol_um: float = 0.75, reverse_tol_um: float = 0.5) -> Dict[str, Any]:
    """Check one episode; never mutate or discard it.

    Checks: finite numbers, non-negative force, monotone free-space motion, budget,
    initialization accuracy, contact-sign, and the geometric identity
    contact_onset = clearance + init_offset + bias against the measured bracket
    [last free, first contact].  A genuine first-contact bracket can be wider than the
    A-group step (B uses 20 um pre-contact steps), so the bracket is the comparison
    object rather than a point estimate.
    """
    issues: List[str] = []
    traj = list(rec.get("traj") or [])

    for k in ("steps", "cmd_total_um", "actual_total_um", "final_F_norm",
              "peak_F_norm", "overshoot_N", "force_integral_ns",
              "init_joint_um", "init_error_um", "probe_direction"):
        if k in rec and not _finite_number(rec[k]):
            issues.append("nan_or_nonfinite:%s" % k)
    if rec.get("contact_onset_um") is not None and not _finite_number(rec["contact_onset_um"]):
        issues.append("nan_or_nonfinite:contact_onset_um")

    forces = [float(r.get("F_norm", 0.0)) for r in traj]
    if rec.get("final_F_norm") is not None:
        forces.append(float(rec["final_F_norm"]))
    if any((not math.isfinite(f)) or f < -1e-9 for f in forces):
        issues.append("force_negative_or_nonfinite")

    direction = int(rec.get("probe_direction", 1))
    if int(rec.get("steps", 0)) <= 0:
        issues.append("no_probe_steps")
    if float(rec.get("cmd_total_um", 0.0)) > MAX_CMD_UM + 1e-6:
        issues.append("command_budget_exceeded")
    if float(rec.get("actual_total_um", 0.0)) <= 0.0:
        issues.append("actual_total_not_along_probe")
    if abs(float(rec.get("init_error_um", 0.0))) > 0.5:
        issues.append("init_position_error_gt_0.5um")

    # motion direction: actual joint delta projected on the probe axis
    for r in traj:
        dlt = r.get("actual_delta_um")
        if dlt is None or not _finite_number(dlt):
            issues.append("nan_or_nonfinite:actual_delta_um")
            break
        if float(dlt) < -reverse_tol_um:
            issues.append("joint_motion_reversed_gt_%.2fum" % reverse_tol_um)
            break

    onset = rec.get("contact_onset_um")
    bracket = rec.get("contact_onset_bracket_um")
    if onset is None:
        issues.append("no_contact_detected")
    else:
        if not bracket or len(bracket) != 2:
            issues.append("contact_bracket_missing")
        elif bias_um is None:
            issues.append("geometry_bias_unavailable")
        else:
            pred = float(rec["clearance_um"]) + float(rec["init_offset_um"]) + float(bias_um)
            lo, hi = float(bracket[0]), float(bracket[1])
            if pred < lo - geom_tol_um or pred > hi + geom_tol_um:
                issues.append("geometry_residual_outside_bracket")
        ce = rec.get("contact_F_e1")
        if ce is None or not _finite_number(ce) or direction * float(ce) >= -1e-9:
            issues.append("contact_force_sign_wrong")

    if float(rec.get("peak_F_norm", 0.0)) > SAFETY_N + 1e-9:
        issues.append("peak_above_safety")

    return {
        "qc_pass": len(issues) == 0,
        "qc_issues": issues,
        "checks": {
            "finite": not any(i.startswith("nan_or_nonfinite") for i in issues),
            "force_nonnegative": "force_negative_or_nonfinite" not in issues,
            "motion_direction": not any(i.startswith("joint_motion_reversed") for i in issues),
            "budget": "command_budget_exceeded" not in issues,
            "init": "init_position_error_gt_0.5um" not in issues,
            "contact": onset is not None,
            "geometry": not any(i.startswith("geometry_") for i in issues),
            "contact_force_sign": "contact_force_sign_wrong" not in issues,
        },
    }


# ---------------------------------------------------------------------------
# metric aggregation - deliberately no composite score
# ---------------------------------------------------------------------------
def _stats(values: Iterable[Optional[float]]) -> Dict[str, Any]:
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(xs),
        "mean": round(statistics.mean(xs), 6),
        "median": round(statistics.median(xs), 6),
        "min": round(min(xs), 6),
        "max": round(max(xs), 6),
    }


def summarize_episodes(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Report each metric separately; never combine them into a score."""
    if not records:
        return {"n": 0}
    n = len(records)
    return {
        "n": n,
        "success_count": sum(1 for r in records if r.get("reached_target")),
        "success_rate": round(sum(1 for r in records if r.get("reached_target")) / n, 6),
        "qc_pass_count": sum(1 for r in records if (r.get("qc") or {}).get("qc_pass")),
        "qc_pass_rate": round(sum(1 for r in records
                                  if (r.get("qc") or {}).get("qc_pass")) / n, 6),
        "steps": _stats(r.get("steps") for r in records),
        "cmd_total_um": _stats(r.get("cmd_total_um") for r in records),
        "actual_total_um": _stats(r.get("actual_total_um") for r in records),
        "final_F_norm": _stats(r.get("final_F_norm") for r in records),
        "peak_F_norm": _stats(r.get("peak_F_norm") for r in records),
        "overshoot_N": _stats(r.get("overshoot_N") for r in records),
        "force_integral_ns": _stats(r.get("force_integral_ns") for r in records),
        "contact_onset_um": _stats(r.get("contact_onset_um") for r in records),
        "contact_onset_values_um": [r.get("contact_onset_um") for r in records],
        "reached_target_values": [bool(r.get("reached_target")) for r in records],
    }


# ---------------------------------------------------------------------------
# unit tests
# ---------------------------------------------------------------------------
def _test_offset_plan() -> str:
    c = 22.0
    strict = make_offset_plan(c, 10, allow_negative_probe=True)
    fallback = make_offset_plan(c, 10, allow_negative_probe=False)
    assert len(strict) == 10 and len(fallback) == 10
    assert [e["offset_fraction"] for e in strict] == list(OFFSET_FRACTIONS * 2)
    assert [e["init_offset_um"] for e in strict] == [11.0, -11.0, 5.5, -5.5, 0.0] * 2
    for e in strict:
        d = e["init_offset_um"]
        assert e["init_joint_um"] == round(-abs(d), 6)
        assert e["probe_direction"] == (1 if d >= 0 else -1)
        # contact is on the same wall: start + dir*(c+d) = dir*c
        lhs = e["init_joint_um"] + e["probe_direction"] * (c + d)
        rhs = e["probe_direction"] * c
        assert abs(lhs - rhs) < 1e-9, (e, lhs, rhs)
    for e in fallback:
        d = e["init_offset_um"]
        assert e["init_joint_um"] == round(-d, 6)
        assert e["probe_direction"] == 1
        lhs = e["init_joint_um"] + e["probe_direction"] * (c + d)
        assert abs(lhs - c) < 1e-9, (e, lhs)
    assert make_offset_plan(c, 7, False) == make_offset_plan(c, 7, False)
    return "10 episodes, fractions %r, two modes, deterministic" % (list(OFFSET_FRACTIONS * 2),)


def _test_geometry_identity() -> str:
    c = 22.0
    bias = 5.7
    for mode in (True, False):
        for e in make_offset_plan(c, 10, allow_negative_probe=mode):
            exp = expected_geometry(c, e, bias)
            lhs = e["init_joint_um"] + e["probe_direction"] * exp["predicted_contact_onset_um"]
            rhs = e["probe_direction"] * exp["predicted_contact_abs_um"]
            assert abs(lhs - rhs) < 1e-9, (mode, e, lhs, rhs)
    return "start + dir*(c+d+bias) = dir*(c+bias) for strict and fallback plans"


def _fake_history_record(ep: int, onset: float) -> Dict[str, Any]:
    return {
        "episode": ep,
        "contact_onset_um": onset,
        "peak_F_norm": 0.55,
        "final_F_norm": 0.51,
        "steps": 3,
        "cmd_total_um": 40.0,
        "actual_total_um": onset,
        "reached_target": True,
        "clearance_um_true": 22.0,
        "traj": [{"F_norm": 0.2}],
    }


def _test_history_isolation() -> str:
    cache = HistoryCache()
    cache.select_environment("envA")
    cache.record_episode("envA", "C", _fake_history_record(0, 27.0))
    cache.record_episode("envA", "C", _fake_history_record(1, 28.0))
    cache.record_episode("envA", "B", _fake_history_record(0, 99.0))
    cache.record_episode("envA", "B", _fake_history_record(1, 99.0))

    c_view = cache.view("envA", "C", 2)
    assert c_view.episodes_seen() == 2
    assert c_view.prior_contact_onsets_um() == [27.0, 28.0]
    assert all("clearance_um_true" not in r for r in c_view.records())

    b_view = cache.view("envA", "B", 2)
    assert b_view.episodes_seen() == 0, b_view.as_dict()
    assert b_view.can_see_previous is False
    assert b_view.prior_contact_onsets_um() == []

    a_view = cache.view("envA", "A", 5)
    assert a_view.episodes_seen() == 0

    cache.select_environment("envB")
    assert cache.current_environment == "envB"
    assert cache.view("envB", "C", 0).episodes_seen() == 0
    assert cache.view("envB", "B", 0).episodes_seen() == 0
    try:
        cache.view("envA", "C", 2)
    except RuntimeError:
        pass
    else:
        raise AssertionError("cross-environment read was not rejected")
    cache.record_episode("envB", "C", _fake_history_record(0, 31.0))
    assert cache.view("envB", "C", 1).prior_contact_onsets_um() == [31.0]
    return "env switch clears; B never sees prior; C sees only same-environment C"


def _good_record() -> Dict[str, Any]:
    c, d, bias = 22.0, 11.0, 5.7
    onset = c + d + bias
    return {
        "episode": 0,
        "clearance_um": c,
        "init_offset_um": d,
        "init_joint_um": -d,
        "init_error_um": 0.0,
        "probe_direction": 1,
        "steps": 5,
        "cmd_total_um": 25.0,
        "actual_total_um": onset,
        "final_F_norm": 0.52,
        "peak_F_norm": 0.55,
        "overshoot_N": 0.05,
        "force_integral_ns": 0.01,
        "contact_onset_um": onset,
        "contact_onset_bracket_um": [onset - 0.4, onset + 0.4],
        "contact_F_e1": -0.2,
        "traj": [
            {"F_norm": 0.0, "actual_delta_um": 5.0},
            {"F_norm": 0.1, "actual_delta_um": 5.0},
            {"F_norm": 0.3, "actual_delta_um": 0.2},
        ],
    }


def _test_qc() -> str:
    good = _good_record()
    q = qc_episode(good, bias_um=5.7)
    assert q["qc_pass"], q

    bad_force = dict(good)
    bad_force["traj"] = [dict(r) for r in good["traj"]]
    bad_force["traj"][0]["F_norm"] = -0.01
    assert "force_negative_or_nonfinite" in qc_episode(bad_force, 5.7)["qc_issues"]

    bad_nan = dict(good)
    bad_nan["final_F_norm"] = float("nan")
    assert any("nan" in x for x in qc_episode(bad_nan, 5.7)["qc_issues"])

    bad_dir = dict(good)
    bad_dir["traj"] = [dict(r) for r in good["traj"]]
    bad_dir["traj"][0]["actual_delta_um"] = -2.0
    assert any("joint_motion_reversed" in x for x in qc_episode(bad_dir, 5.7)["qc_issues"])

    bad_geom = dict(good)
    bad_geom["contact_onset_um"] = 10.0
    bad_geom["contact_onset_bracket_um"] = [9.5, 10.5]
    assert "geometry_residual_outside_bracket" in qc_episode(bad_geom, 5.7)["qc_issues"]

    bad_sign = dict(good)
    bad_sign["contact_F_e1"] = 0.2
    assert "contact_force_sign_wrong" in qc_episode(bad_sign, 5.7)["qc_issues"]

    no_contact = dict(good)
    no_contact["contact_onset_um"] = None
    no_contact["contact_onset_bracket_um"] = None
    assert "no_contact_detected" in qc_episode(no_contact, 5.7)["qc_issues"]
    return "good passes; negative force, NaN, reversal, geometry, sign, no-contact all fail"


def run_unit_tests() -> Dict[str, Any]:
    tests = []

    def run(name: str, fn) -> None:
        t0 = time.time()
        try:
            detail = fn()
            tests.append({"name": name, "passed": True, "detail": detail,
                          "elapsed_ms": round((time.time() - t0) * 1000.0, 3)})
        except Exception as exc:  # noqa: BLE001
            tests.append({"name": name, "passed": False,
                          "detail": "%s: %s" % (type(exc).__name__, exc),
                          "elapsed_ms": round((time.time() - t0) * 1000.0, 3)})

    run("offset_plan_deterministic", _test_offset_plan)
    run("geometry_identity", _test_geometry_identity)
    run("history_environment_and_group_isolation", _test_history_isolation)
    run("qc_rules", _test_qc)
    return {
        "schema": "m3.14.r2.protocol_tests.v1",
        "protocol_id": PROTOCOL_ID,
        "generated_utc": utc_now(),
        "constants": {
            "DETECT_N": DETECT_N, "TARGET_N": TARGET_N, "SAFETY_N": SAFETY_N,
            "MAX_CMD_UM": MAX_CMD_UM, "STEP_MIN_UM": STEP_MIN_UM,
            "PHYSICS_DT_S": PHYSICS_DT_S, "STEPS_PER_CMD": STEPS_PER_CMD,
        },
        "offset_fractions": list(OFFSET_FRACTIONS),
        "offset_plan_sha256": json_sha256(make_offset_plan(22.0, 10, False)),
        "code_sha256": sha256_file(os.path.abspath(__file__)),
        "tests": tests,
        "all_passed": all(t["passed"] for t in tests),
        "n_passed": sum(1 for t in tests if t["passed"]),
        "n_tests": len(tests),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="M3.14 R2 protocol primitives / self-test")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if not a.self_test:
        ap.error("nothing to do; pass --self-test")
    result = run_unit_tests()
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
