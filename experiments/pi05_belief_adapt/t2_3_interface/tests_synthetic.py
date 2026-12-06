#!/usr/bin/env python3
"""T2.3 - SYNTHETIC boundary tests for the physical belief interface.

ALL fixtures here are synthetic and every result file says synthetic=true. They test machinery
(causality, padding, masks, allowlists, isolation, restart recovery), never a belief and never a model.

Synthetic content encodes (environment, episode, timestep) into the numeric values, so any leakage in any
dimension is detectable by reading a value back.
    proprio      = [base]*24 + [base + 0.5]*6      (the last 6 dims are action_ema, per the contract)
    action_ema   = [base + 0.5]*6
    action_applied = [base + 1.5]*6                (= action_ema[t+1], the measured alignment)
    next proprio = [base + 1.0]*24 + [base + 1.5]*6
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # .../pi05_belief_adapt
sys.path.insert(0, str(HERE.parent / "t2_1"))

from t2_3_interface import _paths                                              # noqa: E402,F401
from t2_3_interface.adapter import (DecisionTimeAdapter, build_decision_time_batch,   # noqa: E402
                                    build_dynamics_batch, model_input_digest)
from t2_3_interface.allowlist import (ForbiddenFieldError, ModelInputAllowlistError,  # noqa: E402
                                      assert_row_is_completed, check_model_input,
                                      check_transition_row, model_input_view)
from t2_3_interface.belief_output import (BeliefOutputError, belief_from_head,         # noqa: E402
                                          measured_belief_output, predicted_belief_output,
                                          unavailable_belief_output, validate_belief_output)
from t2_3_interface.contract import PhysicalBeliefContract                            # noqa: E402
from t2_3_interface.environment_split import (describe_split_scope,                  # noqa: E402
                                              leakage_report, split_environments)
from t2_3_interface.harness import np_to_json, summary, write                          # noqa: E402
from t2_3_interface.integrity import check_store                                      # noqa: E402

from pe_lib.environment_lifecycle import EnvironmentLifecycle, InteractionRecorder    # noqa: E402
from pe_lib.persistent_history_store import HistoryIsolationError, PersistentHistoryStore  # noqa: E402
from t2_2.belief_head import BeliefHead                                              # noqa: E402
from t2_2.history_encoder import HistoryEncoder                                      # noqa: E402
from t2_2.history_sequence import FEATURE_DIM, HistorySequenceError                  # noqa: E402

OUT = _paths.RESULT_ROOT / "results" / "t2_3" / "tests"
SENTINEL = 12345.6789          # a physically absurd clearance planted in the privileged record


def build_fixture(root: Path) -> dict:
    """SYNTHETIC: 3 lifecycle environments + 1 directly-created environment with a sentinel label."""
    if root.exists():
        shutil.rmtree(root)
    lc = EnvironmentLifecycle(root)
    plan = {"envS0": (7, 0.0, (5, 4, 6)), "envS1": (8, 10000.0, (3, 3, 3)),
            "envS2": (9, 20000.0, (2,))}
    for env_id, (seed, off, lens) in plan.items():
        lc.create(env_id, environment_seed=seed)
        lc.switch_environment(env_id)
        for k, n in enumerate(lens, start=1):
            ep = lc.start_episode(robot_reset_seed=100 + k, episode_seed=200 + k)
            rec = InteractionRecorder(lc.store, env_id, ep["episode_id"], lc.current.physical_params())
            for t in range(n):
                base = off + k * 100 + t
                last = (t == n - 1)
                rec.add(t, t / 15.0,
                        {"proprio": [base] * 24 + [base + 0.5] * 6},
                        [base] * 6, [base + 0.5] * 6,
                        None if last else [base + 1.5] * 6,
                        None if last else {"proprio": [base + 1.0] * 24 + [base + 1.5] * 6},
                        None if last else {"achieved_over_commanded": base / 1e6})
            lc.finish_episode(ep["episode_id"], {"success": k != 2, "failure_stage": None})

    # an environment whose privileged record carries a sentinel, so label leakage is searchable
    st = lc.store
    st.create_environment("envSent", {"deployable": False, "clearance_m": SENTINEL,
                                      "clearance_level": "sentinel", "measurement_status": "MEASURED",
                                      "sentinel_value": SENTINEL}, 11)
    for k, n in enumerate((3, 4), start=1):
        ep_id = "envSent_ep%03d" % k
        st.begin_episode("envSent", ep_id, k, {"robot_reset_seed": 300 + k, "episode_seed": 400 + k})
        rec = InteractionRecorder(st, "envSent", ep_id, {"clearance_m": SENTINEL,
                                                         "deployable": False,
                                                         "measurement_status": "MEASURED"})
        for t in range(n):
            base = 30000.0 + k * 100 + t
            last = (t == n - 1)
            rec.add(t, t / 15.0, {"proprio": [base] * 24 + [base + 0.5] * 6},
                    [base] * 6, [base + 0.5] * 6,
                    None if last else [base + 1.5] * 6,
                    None if last else {"proprio": [base + 1.0] * 24 + [base + 1.5] * 6},
                    None if last else {"achieved_over_commanded": base / 1e6})
        st.end_episode("envSent", ep_id, {"success": True, "failure_stage": None})
    return {"store": st, "root": root, "plan": plan}


def scan_arrays(batch: dict, needle: float, tol: float = 1e-9) -> list:
    """Where (if anywhere) a forbidden magnitude appears inside the model-input arrays."""
    hits = []
    for k, v in model_input_view(batch).items():
        if isinstance(v, np.ndarray) and v.size:
            if np.isclose(np.abs(v.astype(np.float64)), abs(needle), atol=tol, rtol=0).any():
                hits.append(k)
    return hits


class FakeStore:
    """Returns a caller-supplied history; used to prove cross-environment rows are refused."""
    root = "/nonexistent"

    def __init__(self, history):
        self._history = history

    def get_history(self, environment_id, include_privileged=False):
        return self._history

    def load_environment_state(self, environment_id):
        return {"physical_params": {}}


def main() -> int:
    contract = PhysicalBeliefContract()
    root = OUT.parent / "_synthetic_store"
    fx = build_fixture(root)
    store = fx["store"]
    res = {}

    # ---------------------------------------------------------------- 1. empty history
    b0 = build_decision_time_batch(store, "envS0", 1, 0)
    enc = HistoryEncoder(feature_dim=FEATURE_DIM, hidden=32, seed=0)
    z0 = enc(b0)
    res["s1"] = write("s01_empty_history", {
        "pass": bool(b0["lengths"].tolist() == [0] and b0["mask"].sum() == 0
                     and b0["empty_history"].all() and b0["max_len"] >= 1
                     and np.abs(b0["features"]).sum() == 0.0
                     and np.abs(z0["z_history"]).sum() == 0.0
                     and np.isfinite(z0["z_history"]).all()),
        "synthetic": True,
        "detail": {"lengths": b0["lengths"].tolist(), "max_len": b0["max_len"],
                   "n_valid_rows": int(b0["mask"].sum()), "features_all_zero":
                   float(np.abs(b0["features"]).sum()),
                   "encoder_output_all_zero": float(np.abs(z0["z_history"]).sum()),
                   "current_proprio_0": float(b0["current_proprio"][0, 0]),
                   "note": "empty history is one fully masked slot so the unmodified T2.2 encoder "
                           "consumes it and returns exactly zeros"}})

    # ---------------------------------------------------------------- 2. single step
    b1 = build_decision_time_batch(store, "envS0", 1, 1)
    res["s2"] = write("s02_single_step", {
        "pass": bool(b1["lengths"].tolist() == [1] and b1["features"][0, 0, 0] == 100.0
                     and b1["current_proprio"][0, 0] == 101.0
                     and bool(b1["history_row_has_action"][0, 0])
                     and bool(b1["episode_boundary"][0, 0])
                     and not bool(b1["episode_last_completed_row"][0, 0])),
        "synthetic": True,
        "detail": {"lengths": b1["lengths"].tolist(),
                   "history_row_value": float(b1["features"][0, 0, 0]),
                   "current_proprio_value": float(b1["current_proprio"][0, 0]),
                   "boundary_flag": bool(b1["episode_boundary"][0, 0]),
                   "episode_last_completed_row": bool(b1["episode_last_completed_row"][0, 0])}})

    # ---------------------------------------------------------------- 3. variable length + padding/mask
    b3 = build_decision_time_batch(store, "envS0", 3)
    small = build_decision_time_batch(store, "envS0", 3, max_len=4)
    L3 = b3["lengths"].tolist()
    padded_rows = int((~b3["mask"]).sum())
    pad_zero = float(np.abs(b3["features"][~b3["mask"]]).sum()) if padded_rows else 0.0
    # mask correctness against the encoder: each decision, cropped to its own length, must give the
    # same hidden output as the padded batch (same weights, same call)
    z_full = enc(b3)["z_history"]
    z_crop = np.zeros_like(z_full)
    for i, L in enumerate(L3):
        if L == 0:
            z_crop[i] = z_full[i]                       # the masked-empty case is already exact
            continue
        crop = {"features": b3["features"][i:i + 1, :L], "mask": b3["mask"][i:i + 1, :L]}
        z_crop[i] = enc(crop)["z_history"][0]
    crop_ok = bool(np.abs(z_full - z_crop).max() <= 1e-6)
    res["s3"] = write("s03_variable_length_padding_mask", {
        "pass": bool(len(set(L3)) > 1 and padded_rows > 0 and pad_zero == 0.0 and crop_ok
                     and small["lengths"].max() <= 4),
        "synthetic": True,
        "detail": {"lengths": L3, "max_len": b3["max_len"], "padded_positions": padded_rows,
                   "sum_abs_padding": pad_zero, "encoder_crop_matches_padded": crop_ok,
                   "truncated_flags": b3["truncated"].tolist(),
                   "n_dropped_oldest": b3["n_dropped_oldest"].tolist(),
                   "max_len_4_lengths": small["lengths"].tolist()}})

    # ---------------------------------------------------------------- 4. episode boundaries preserved
    b4 = build_decision_time_batch(store, "envS0", 3, 2)
    ep_idx = b4["per_step_episode_index"][0].tolist()
    n_valid = int(b4["lengths"][0])
    ep_idx = ep_idx[:n_valid]
    steps = b4["step_index"][0][:n_valid].tolist()
    flags = b4["episode_boundary"][0][:n_valid].tolist()
    lastc = b4["episode_last_completed_row"][0][:n_valid].tolist()
    change = b4["episode_index_change"][0][:n_valid].tolist()
    expect_flags = [False, False, False, False, True, False, False, False, True, False, True]
    expect_lastc = [False, False, False, False, True, False, False, False, True, False, False]
    expect_change = [False, False, False, False, True, False, False, False, True, False, False]
    res["s4"] = write("s04_episode_boundaries_preserved", {
        "pass": bool(ep_idx == [1] * 5 + [2] * 4 + [3] * 2 and steps == list(range(5)) + list(range(4))
                     + [0, 1] and flags == expect_flags and lastc == expect_lastc
                     and change == expect_change),
        "synthetic": True,
        "detail": {"per_step_episode_index": ep_idx, "step_index": steps,
                   "inherited_boundary_flag": flags, "episode_last_completed_row": lastc,
                   "episode_index_change": change,
                   "n_episodes_represented": sorted(set(ep_idx)),
                   "rule": "the T2.2.1 flag is inherited unchanged; the two derived views say which "
                           "boundary is a real end-of-episode and where an episode changes"}})

    # ---------------------------------------------------------------- 5. causal ordering
    causal_ok = True
    checked = 0
    for k, t in [(3, 0), (3, 2), (3, 5), (2, 3)]:
        b = build_decision_time_batch(store, "envS0", k, t)
        L = int(b["lengths"][0])
        for j in range(L):
            ep_j, st_j = int(b["per_step_episode_index"][0, j]), int(b["step_index"][0, j])
            checked += 1
            if not (ep_j < k or (ep_j == k and st_j < t)):
                causal_ok = False
    guard = False
    try:
        assert_row_is_completed(3, 2, 3, 2)
    except ForbiddenFieldError:
        guard = True
    future_guard = False
    try:
        assert_row_is_completed(4, 0, 3, 5)
    except ForbiddenFieldError:
        future_guard = True
    res["s5"] = write("s05_causal_ordering", {
        "pass": bool(causal_ok and guard and future_guard and checked > 0),
        "synthetic": True,
        "detail": {"rows_checked": checked, "no_row_at_or_after_the_decision": causal_ok,
                   "guard_rejects_same_step": guard, "guard_rejects_later_episode": future_guard,
                   "rule": "(episode_index < k) or (episode_index == k and timestep < t)"}})

    # ---------------------------------------------------------------- 6. the future cannot change the past
    before = build_decision_time_batch(store, "envS0", 3, 2)
    fut_root = OUT.parent / "_synthetic_store_future"
    if fut_root.exists():
        shutil.rmtree(fut_root)
    shutil.copytree(root, fut_root)
    future_store = PersistentHistoryStore(fut_root)
    future_store.load_environment_state("envS0")     # a fresh reader must load the manifest first
    future_store.append_transition("envS0", {"episode_id": "envS0_ep003", "timestep": 99,
                                             "timestamp_s": 99 / 15.0,
                                             "proprio": [9e6] * 24 + [9e6] * 6,
                                             "action_policy": [9e6] * 6, "action_ema": [9e6] * 6,
                                             "action_applied": [9e6] * 6, "next_observation": None,
                                             "interaction_outcome": None, "transition_valid": False})
    after = build_decision_time_batch(future_store, "envS0", 3, 2)
    res["s6"] = write("s06_future_perturbation_does_not_change_past", {
        "pass": bool(model_input_digest(before) == model_input_digest(after)
                     and np.array_equal(before["features"], after["features"])),
        "synthetic": True,
        "detail": {"perturbed_timestep": 99, "digest_before": model_input_digest(before)[:16],
                   "digest_after": model_input_digest(after)[:16],
                   "identical": bool(np.array_equal(before["features"], after["features"]))}})

    # ---------------------------------------------------------------- 7. forbidden fields rejected
    b = build_decision_time_batch(store, "envS0", 2, 1)
    rejected = {}
    for key, val in (("action_policy_t", np.zeros((1, 6))), ("action_applied_t", np.zeros((1, 6))),
                     ("next_observation_t", {"proprio": [0.0] * 30}), ("interaction_outcome_t", 1.0),
                     ("physical_params", {"clearance_m": SENTINEL}), ("privileged", [0.0] * 24),
                     ("clearance_m", SENTINEL), ("success", True), ("scene_seed", 7),
                     ("insertion_depth_mm", 3.0), ("obs_policy", np.zeros((1, 19)))):
        probe = {k: v for k, v in b.items()}
        probe[key] = val
        try:
            check_model_input(probe, "decision_time", contract)
            rejected[key] = "NOT REJECTED"
        except ForbiddenFieldError as e:
            rejected[key] = str(e).split(":")[0]
    unknown_key = False
    try:
        probe = dict(b)
        probe["some_future_sensor"] = 1.0
        check_model_input(probe, "decision_time", contract)
    except ModelInputAllowlistError:
        unknown_key = True
    nested = False
    try:
        probe = dict(b)
        probe["vision_features"] = {"next_observation_t": np.zeros(3)}
        check_model_input(probe, "decision_time", contract)
    except ForbiddenFieldError:
        nested = True
    row_reject = False
    try:
        row = dict(store.get_history("envS0", include_privileged=True)["episodes"][0]["transitions"][0])
        check_transition_row(row, contract)
    except ForbiddenFieldError:
        row_reject = True
    all_rejected = all(v != "NOT REJECTED" for v in rejected.values())
    # the dynamics class allows action_applied_t and still rejects the target and the labels
    base_dyn = {"features": np.zeros((1, 3, FEATURE_DIM), dtype=np.float32),
                "mask": np.zeros((1, 3), dtype=bool)}
    dyn_rejected = {}
    for key, val in (("action_policy_t", [0.0] * 6), ("next_observation_t", {"proprio": [0.0] * 30}),
                     ("interaction_outcome_t", 1.0), ("clearance_m", SENTINEL),
                     ("success", True), ("insertion_depth_mm", 1.0)):
        probe = dict(base_dyn)
        probe[key] = val
        try:
            check_model_input(probe, "dynamics", contract)
            dyn_rejected[key] = "NOT REJECTED"
        except ForbiddenFieldError:
            dyn_rejected[key] = "rejected"
    dyn_accepts_action = True
    try:
        check_model_input({**base_dyn, "action_applied_t": np.zeros((1, 6), dtype=np.float32),
                           "action_valid": np.array([True])}, "dynamics", contract)
    except ForbiddenFieldError:
        dyn_accepts_action = False
    res["s7"] = write("s07_forbidden_field_rejection", {
        "pass": bool(all_rejected and unknown_key and nested and row_reject
                     and all(v == "rejected" for v in dyn_rejected.values()) and dyn_accepts_action),
        "synthetic": True,
        "detail": {"rejected": rejected, "unknown_key_rejected": unknown_key,
                   "nested_forbidden_rejected": nested,
                   "privileged_row_read_rejected": row_reject,
                   "dynamics_rejected": dyn_rejected,
                   "dynamics_accepts_action_applied_t": dyn_accepts_action}})

    # ---------------------------------------------------------------- 8. environments never mixed
    cross_write = False
    try:
        store.append_transition("envS0", {"episode_id": "envS1_ep001", "timestep": 0,
                                          "proprio": [0.0] * 30, "action_policy": [0.0] * 6,
                                          "action_ema": [0.0] * 6, "action_applied": None,
                                          "next_observation": None, "interaction_outcome": None})
    except HistoryIsolationError:
        cross_write = True
    mixed_history = {"environment_id": "envS0", "episodes": [
        {"episode_id": "envS1_ep001", "episode_index": 1, "transitions": [
            {"episode_id": "envS1_ep001", "timestep": 0, "timestamp_s": 0.0,
             "environment_id": "envS1", "proprio": [1.0] * 24 + [1.5] * 6,
             "action_policy": [1.0] * 6, "action_ema": [1.5] * 6, "action_applied": [2.5] * 6,
             "next_observation": None, "interaction_outcome": None, "transition_valid": False}]}]}
    cross_read = False
    try:
        DecisionTimeAdapter(FakeStore(mixed_history), "envS0").build_decision_time_batch(1, 0)
    except HistorySequenceError:
        cross_read = True
    vals_s0 = {float(v) for v in build_decision_time_batch(store, "envS0", 3, 1)["features"][0, :, 0]}
    vals_s1 = {float(v) for v in build_decision_time_batch(store, "envS1", 3, 1)["features"][0, :, 0]}
    res["s8"] = write("s08_environments_never_mixed", {
        "pass": bool(cross_write and cross_read and not (vals_s0 & vals_s1)),
        "synthetic": True,
        "detail": {"cross_environment_write_rejected": cross_write,
                   "cross_environment_read_rejected": cross_read,
                   "envS0_first_feature_values": sorted(vals_s0)[:4],
                   "envS1_first_feature_values": sorted(vals_s1)[:4],
                   "overlap": sorted(vals_s0 & vals_s1)}})

    # ---------------------------------------------------------------- 9. action time alignment
    d = build_dynamics_batch(store, "envS0", 2, 1)
    dec = build_decision_time_batch(store, "envS0", 2, 1)
    row_t = store.get_history("envS0")["episodes"][1]["transitions"][1]
    next_prop = np.asarray(row_t["next_observation"]["proprio"], dtype=np.float64)
    aa = np.asarray(row_t["action_applied"], dtype=np.float64)
    tgt = d["not_model_input"]["targets"]
    align_dyn = float(np.abs(aa - next_prop[24:30]).max())
    no_action_in_decision = "action_applied_t" not in model_input_view(dec)
    shared_equal = all(np.array_equal(np.asarray(d[k]), np.asarray(dec[k]))
                       for k in model_input_view(dec) if k != "decision_kind")
    last = build_dynamics_batch(store, "envS0", 2)          # every decision, including the last step
    res["s9"] = write("s09_action_time_alignment", {
        "pass": bool(d["action_valid"].all() and align_dyn <= 1e-9 and no_action_in_decision
                     and shared_equal and bool(last["action_valid"][-1]) is False
                     and float(np.abs(last["action_applied_t"][-1]).sum()) == 0.0
                     and d["not_model_input"]["provenance"]["source_decision_time_digest"]
                     == model_input_digest(dec)),
        "synthetic": True,
        "detail": {"action_applied_t": d["action_applied_t"][0].tolist()[:3],
                   "next_proprio_24_30": next_prop[24:30].tolist()[:3],
                   "max_abs_alignment_error": align_dyn,
                   "decision_batch_has_no_action_applied_t": no_action_in_decision,
                   "dynamics_equals_decision_plus_action": shared_equal,
                   "last_step_action_valid": bool(last["action_valid"][-1]),
                   "n_decisions": last["n_decisions"]}})

    # ---------------------------------------------------------------- 10. restart recovery
    fresh = PersistentHistoryStore(root)          # a second reader, as after a process restart
    d_before = model_input_digest(build_decision_time_batch(store, "envS0", 3, 3))
    d_after = model_input_digest(build_decision_time_batch(fresh, "envS0", 3, 3))
    ver = fresh.verify("envS0")
    res["s10"] = write("s10_restart_recovery", {
        "pass": bool(d_before == d_after and ver["ok"] and fresh.environments() == store.environments()),
        "synthetic": True,
        "detail": {"digest_before": d_before[:16], "digest_after": d_after[:16],
                   "environments": fresh.environments(), "sha256_verify_ok": ver["ok"],
                   "files": ver["files"]}})

    # ---------------------------------------------------------------- 11. environment-level split
    envs = store.environments()
    split = split_environments(envs, val_fraction=0.5, seed=0)
    ep_to_env = {}
    for e in envs:
        for ep in store.get_history(e)["episodes"]:
            ep_to_env[ep["episode_id"]] = e
    rep = leakage_report(split)
    leaked = False
    try:
        leakage_report({"train": split["train"], "val": split["train"] + split["val"]})
    except Exception:                                     # noqa: BLE001
        leaked = True
    scope = describe_split_scope(len(envs), {e: len(store.get_history(e)["episodes"]) for e in envs},
                                 n_with_label=1)
    res["s11"] = write("s11_environment_level_split", {
        "pass": bool(not (set(split["train"]) & set(split["val"])) and rep["ok"] and leaked
                     and split["unit"] == "environment_id" and not scope["supports_belief_training"]),
        "synthetic": True,
        "detail": {"split": {k: split[k] for k in ("train", "val")}, "unit": split["unit"],
                   "leakage_report": rep, "overlapping_folds_rejected": leaked,
                   "scope": scope, "episode_to_environment": ep_to_env}})

    # ---------------------------------------------------------------- 12. privileged labels are supervision only
    b = build_decision_time_batch(store, "envSent", 2, 1)
    sup = b["not_model_input"]["supervision"]
    hits = scan_arrays(b, SENTINEL)
    keys_with_label = sorted(k for k in model_input_view(b) if "clearance" in k or "physical" in k)
    res["s12"] = write("s12_privileged_labels_supervision_only", {
        "pass": bool(hits == [] and keys_with_label == [] and sup["privileged"] is True
                     and sup["deployable"] is False
                     and abs(float(sup["labels"]["clearance_m"]) - SENTINEL) < 1e-6
                     and sup["measured"] is True and sup["measurement_status"] == "MEASURED"),
        "synthetic": True,
        "detail": {"sentinel": SENTINEL, "sentinel_hits_in_model_input": hits,
                   "model_input_keys_mentioning_labels": keys_with_label,
                   "supervision_labels": sup["labels"],
                   "supervision_privileged": sup["privileged"],
                   "supervision_measured": sup["measured"],
                   "supervision_keys": sorted(sup)}})

    # ---------------------------------------------------------------- 13. integrity checker
    ok = check_store(store, contract)
    # tamper with one stored row: break the alignment and the SHA256, then re-check
    scratch = OUT.parent / "_synthetic_store_tampered"
    if scratch.exists():
        shutil.rmtree(scratch)
    shutil.copytree(root, scratch)
    tstore = PersistentHistoryStore(scratch)
    f = sorted((scratch / "envS0" / "episodes").glob("*.jsonl"))[0]
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    for r in rows:
        if r.get("kind") == "transition" and r.get("timestep") == 1 and r.get("action_applied"):
            r["action_applied"] = [999.0] * 6
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    bad = check_store(tstore, contract)
    codes = sorted({v["code"] for v in bad["violations"]})
    res["s13"] = write("s13_integrity_checker", {
        "pass": bool(ok["ok"] and ok["n_environments"] == 4 and ok["n_transitions"] > 0
                     and not bad["ok"] and "ACTION_ALIGNMENT" in codes and "SHA_MISMATCH" in codes),
        "synthetic": True,
        "detail": {"clean_store": {"ok": ok["ok"], "n_environments": ok["n_environments"],
                                   "n_episodes": ok["n_episodes"], "n_transitions": ok["n_transitions"],
                                   "n_violations": len(ok["violations"]),
                                   "checks": {k: v["pass"] for k, v in ok["checks"].items()}},
                   "tampered_store": {"ok": bad["ok"], "violation_codes": codes,
                                      "n_violations": len(bad["violations"])}}})

    # ---------------------------------------------------------------- 14. belief output contract
    mean_m, std_m = 5.93e-05, 4.0e-06
    pred = predicted_belief_output(mean_um=mean_m * 1e6, std_um=std_m * 1e6, history_length=13,
                                   timestamp_s=2 / 15.0, environment_id="envS0", untrained=True,
                                   nominal_config_value_um=57.0)
    v_pred = validate_belief_output(pred, contract)
    meas = measured_belief_output(57.3, "MEASURED", history_length=13, timestamp_s=2 / 15.0,
                                  source="synthetic fixture")
    v_meas = validate_belief_output(meas, contract)
    refused = {}
    for status, value in (("NOMINAL_ONLY", 57.0), ("BLOCKED", None), ("UNAVAILABLE", None),
                          ("PREDICTED", None)):
        try:
            measured_belief_output(value, status, 0, 0.0)
            refused[status] = "NOT REFUSED"
        except BeliefOutputError:
            refused[status] = "refused"
    conflated = json.loads(json.dumps(pred))
    conflated["radial_clearance_um"]["measured"] = True
    conflated["measured"] = True
    conflation_flags = validate_belief_output(conflated, contract)
    unavail = unavailable_belief_output("BLOCKED", "no backend", 0, 0.0, nominal_config_value_um=57.0)
    v_unavail = validate_belief_output(unavail, contract)
    res["s14"] = write("s14_belief_output_contract", {
        "pass": bool(v_pred == [] and v_meas == [] and v_unavail == []
                     and all(v == "refused" for v in refused.values())
                     and any("conflation" in x or "BOTH" in x for x in conflation_flags)
                     and pred["radial_clearance_um"]["predicted"] is True
                     and pred["radial_clearance_um"]["measured"] is False
                     and pred["measurement_status"] == "PREDICTED"
                     and meas["radial_clearance_um"]["measured"] is True
                     and meas["measurement_status"] == "MEASURED"
                     and pred["contact_state"]["value"] is None
                     and pred["contact_state"]["status"] == "UNAVAILABLE"),
        "synthetic": True,
        "detail": {"predicted": np_to_json(pred), "predicted_violations": v_pred,
                   "measured_clearance_um": meas["radial_clearance_um"],
                   "measured_violations": v_meas, "refusals": refused,
                   "conflation_violations": conflation_flags,
                   "unavailable": np_to_json(unavail), "unavailable_violations": v_unavail}})

    # ---------------------------------------------------------------- 15. encoder + head, unmodified, untrained
    b = build_decision_time_batch(store, "envS0", 3)
    enc = HistoryEncoder(feature_dim=FEATURE_DIM, hidden=32, seed=0)      # t2_2, unmodified
    z = enc(b)
    head = BeliefHead(input_dim=z["z_history"].shape[1], attributes=("clearance_m",), seed=0)
    p = head.predict(z["z_history"])                                     # predict only: NO fit
    belief = belief_from_head(p, history_length=int(b["lengths"][1]),
                             timestamp_s=float(b["current_timestamp_s"][1]),
                             environment_id="envS0", episode_index=int(b["current_episode_index"][1]),
                             timestep=int(b["current_timestep"][1]))
    v = validate_belief_output(belief, contract)
    res["s15"] = write("s15_encoder_and_head_unmodified", {
        "pass": bool(z["z_history"].shape == (b["n_decisions"], 64) and np.isfinite(z["z_history"]).all()
                     and z["vision_free"] and head.fitted is False and v == []
                     and belief["belief_head_trained"] is False
                     and p["predicted"] is True),
        "synthetic": True,
        "detail": {"z_shape": list(z["z_history"].shape), "vision_free": z["vision_free"],
                   "encoder": enc.name, "head": head.name, "head_fitted": head.fitted,
                   "belief_head_trained": belief.get("belief_head_trained"),
                   "belief_radial_clearance_um": belief["radial_clearance_um"],
                   "violations": v,
                   "note": "the head is UNTRAINED; this checks the interface, not an estimate"}})

    out = summary("PI05-BELIEF-ADAPT-T2.3", "synthetic_boundary_tests", res,
                  {"synthetic": True,
                   "fixture": {"environments": ["envS0", "envS1", "envS2", "envSent"],
                               "episode_lengths": {"envS0": [5, 4, 6], "envS1": [3, 3, 3],
                                                   "envS2": [2], "envSent": [3, 4]},
                               "note": "all values encode (environment, episode, timestep)"}})
    (OUT / "summary_synthetic.json").write_text(json.dumps(np_to_json(out), indent=1),
                                               encoding="utf-8")
    print(json.dumps({"n": out["n"], "n_pass": out["n_pass"], "tests": out["tests"]}, indent=1))
    return 0 if out["n_pass"] == out["n"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
