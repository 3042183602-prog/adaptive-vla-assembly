#!/usr/bin/env python3
"""T2.3 - tests on the REAL data that exists on the lab server.

Real data used here:
  * the 120-episode M3.11.0 unified interaction dataset (~/experiments/pi05_belief_adapt/unified/),
    ingested into a real PersistentHistoryStore. It is 120 ENVIRONMENTS with ONE EPISODE each, so it can
    only exercise single-episode causality - never cross-episode persistence;
  * every PersistentHistoryStore root that already exists on the machine (found at run time and listed
    in the results), which are real stores whose content was built from synthetic fixtures by earlier
    milestones;
  * the T2.1.4 quasi-static store, if it exists by now - reported as absent when it does not.

No Belief Head is trained. Every belief value written by this file is an UNTRAINED head's output and is
labelled as such.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "t2_1"))

from t2_3_interface import _paths                                                   # noqa: E402,F401
from t2_3_interface.adapter import (build_decision_time_batch, build_dynamics_batch,   # noqa: E402
                                    model_input_digest)
from t2_3_interface.belief_output import belief_from_head, validate_belief_output    # noqa: E402
from t2_3_interface.contract import PhysicalBeliefContract                            # noqa: E402
from t2_3_interface.discovery import (find_store_roots, find_t2_1_4_quasistatic,      # noqa: E402
                                      find_unified_root)
from t2_3_interface.environment_split import (describe_split_scope, leakage_report,   # noqa: E402
                                              split_environments)
from t2_3_interface.harness import np_to_json, summary, write                        # noqa: E402
from t2_3_interface.integrity import check_store, check_store_label_status           # noqa: E402
from t2_3_interface.unified_ingest import ingest_unified, load_manifest, verify_fidelity  # noqa: E402

from pe_lib.persistent_history_store import PersistentHistoryStore                   # noqa: E402
from t2_2.belief_head import BeliefHead                                              # noqa: E402
from t2_2.history_encoder import HistoryEncoder                                      # noqa: E402
from t2_2.history_sequence import FEATURE_DIM                                        # noqa: E402

OUT = _paths.RESULT_ROOT / "results" / "t2_3" / "tests"
DEFAULT_STORE = _paths.RESULT_ROOT / "results" / "t2_3" / "_unified_store_120"
SCRATCH = _paths.RESULT_ROOT / "results" / "t2_3" / "_scratch"


def real_detail(**kw):
    d = {"synthetic": False, "data_origin": "M3.11.0 unified interaction dataset (real)"}
    d.update(kw)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unified-root", default=None)
    ap.add_argument("--store", default=None)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--reuse-store", action="store_true",
                    help="reuse an already ingested store instead of re-ingesting")
    args = ap.parse_args(argv)

    contract = PhysicalBeliefContract()
    disc = find_unified_root() if args.unified_root is None else {"unified_root": args.unified_root,
                                                                 "found": True}
    if not disc.get("unified_root"):
        print("FAIL: the real unified dataset was not found; cannot run the real-data tests")
        return 2
    unified_root = Path(disc["unified_root"]).expanduser()
    manifest = load_manifest(unified_root)
    store_root = Path(args.store).expanduser() if args.store else DEFAULT_STORE
    res = {}

    # ---------------------------------------------------------------- ingest the real data
    if args.reuse_store and store_root.exists():
        store = PersistentHistoryStore(store_root)
        ingest = {"reused": True, "store_root": str(store_root),
                  "n_ingested": len(store.environments()), "unified_root": str(unified_root)}
    else:
        if store_root.exists():
            shutil.rmtree(store_root)
        ingest = ingest_unified(unified_root, store_root, max_episodes=args.max_episodes)
        store = PersistentHistoryStore(store_root)
    envs = store.environments()
    n_expected = args.max_episodes or manifest["n_episodes"]

    # ---------------------------------------------------------------- r01 ingest fidelity
    sample_ids = [e["episode_id"] for e in manifest["episodes"][:min(8, n_expected)]]
    fid = verify_fidelity(store, unified_root, episode_ids=sample_ids, tol=0.0)
    res["r01"] = write("r01_unified_ingest_fidelity", {
        "pass": bool(fid["ok"] and ingest.get("n_ingested", 0) == n_expected
                     and fid["checked"] == len(sample_ids)),
        **real_detail(ingest={k: v for k, v in ingest.items() if k != "episodes"},
                      fidelity_sample_episodes=len(sample_ids),
                      max_abs_diff_bit_exact=fid["max_abs_diff"],
                      mismatched=fid["mismatched"][:5],
                      n_transitions_in_store=sum(
                          len(store.get_history(e)["episodes"][0]["transitions"]) for e in envs[:3]),
                      note="tol=0.0: the store holds exactly the float32 values of the npz")})

    # ---------------------------------------------------------------- r02 action alignment
    max_align, max_ema, n_rows, n_aligned = 0.0, 0.0, 0, 0
    for env in envs:
        rows = sorted(store.get_history(env)["episodes"][0]["transitions"],
                      key=lambda r: r["timestep"])
        n_rows += len(rows)
        for i, r in enumerate(rows):
            ema = np.asarray(r["action_ema"], dtype=np.float64)
            prop = np.asarray(r["proprio"], dtype=np.float64)
            max_ema = max(max_ema, float(np.abs(prop[24:30] - ema).max()))
            nxt = r.get("next_observation")
            aa = r.get("action_applied")
            if isinstance(nxt, dict) and aa is not None:
                np_next = np.asarray(nxt["proprio"], dtype=np.float64)
                max_align = max(max_align, float(np.abs(np.asarray(aa, dtype=np.float64)
                                                        - np_next[24:30]).max()))
                if i + 1 < len(rows):
                    ema_next = np.asarray(rows[i + 1]["action_ema"], dtype=np.float64)
                    max_align = max(max_align, float(np.abs(np.asarray(aa, dtype=np.float64)
                                                            - ema_next).max()))
                n_aligned += 1
    res["r02"] = write("r02_action_time_alignment_real", {
        "pass": bool(max_align <= 1e-6 and max_ema <= 1e-6 and n_aligned > 0),
        **real_detail(n_environments=len(envs), n_rows=n_rows, n_aligned_rows=n_aligned,
                      max_abs_action_applied_vs_next_proprio_24_30=max_align,
                      max_abs_proprio_24_30_vs_action_ema=max_ema,
                      rule="action_applied[t] == action_ema[t+1] == proprio[24:30][t+1]")})

    # ---------------------------------------------------------------- r03 causality on real data
    probe_env = envs[0]
    k, t_cut = 1, 40
    full = build_decision_time_batch(store, probe_env, k, t_cut, max_len=64,
                                     data_origin="real_m3_11_0")
    src_episode_id = probe_env.split("_", 1)[-1]          # m3110_ep_000 -> ep_000 (the npz name)
    prune_root = SCRATCH / "_pruned_future"
    if prune_root.exists():
        shutil.rmtree(prune_root)
    pruned = ingest_unified(unified_root, prune_root, max_episodes=None,
                            episode_ids=[src_episode_id], timestep_limit=t_cut + 1)
    pstore = PersistentHistoryStore(prune_root)
    pruned_batch = build_decision_time_batch(pstore, probe_env, k, t_cut, max_len=64,
                                             data_origin="real_m3_11_0")
    # and every history row of the full batch must be strictly older than the decision
    causal = True
    for j in range(int(full["lengths"][0])):
        ep_j, st_j = int(full["per_step_episode_index"][0, j]), int(full["step_index"][0, j])
        if not (ep_j < k or (ep_j == k and st_j < t_cut)):
            causal = False
    res["r03"] = write("r03_causal_ordering_real", {
        "pass": bool(causal and pruned["n_ingested"] == 1
                     and model_input_digest(full) == model_input_digest(pruned_batch)
                     and np.array_equal(full["features"], pruned_batch["features"])),
        **real_detail(environment_id=probe_env, decision={"episode_index": k, "timestep": t_cut},
                      history_length=int(full["lengths"][0]),
                      rows_at_or_after_decision=causal is False,
                      future_deleted="all timesteps >= %d were never ingested into the pruned store"
                                     % (t_cut + 1),
                      digest_full=model_input_digest(full)[:16],
                      digest_future_deleted=model_input_digest(pruned_batch)[:16],
                      identical=bool(np.array_equal(full["features"], pruned_batch["features"])))})

    # ---------------------------------------------------------------- r04 padding / mask, real
    b = build_decision_time_batch(store, probe_env, k, None, max_len=64, data_origin="real_m3_11_0")
    sub = b                                                        # every decision of the episode
    enc = HistoryEncoder(feature_dim=FEATURE_DIM, hidden=32, seed=0)
    z = enc(sub)["z_history"]
    crop_ok = True
    for i, L in enumerate(sub["lengths"].tolist()):
        if L == 0:
            continue
        crop = {"features": sub["features"][i:i + 1, :int(L)], "mask": sub["mask"][i:i + 1, :int(L)]}
        if float(np.abs(enc(crop)["z_history"][0] - z[i]).max()) > 1e-6:
            crop_ok = False
    padded_positions = int((~sub["mask"]).sum())
    res["r04"] = write("r04_variable_length_padding_mask_real", {
        "pass": bool(len(set(sub["lengths"].tolist())) > 1 and padded_positions > 0
                     and float(np.abs(sub["features"][~sub["mask"]]).sum()) == 0.0 and crop_ok
                     and bool(sub["truncated"].any())),
        **real_detail(environment_id=probe_env, n_decisions=sub["n_decisions"],
                      lengths_min=float(sub["lengths"].min()),
                      lengths_max=float(sub["lengths"].max()), max_len=sub["max_len"],
                      padded_positions=padded_positions,
                      padding_is_exactly_zero=float(np.abs(sub["features"][~sub["mask"]]).sum()) == 0.0,
                      encoder_crop_matches_padded=crop_ok,
                      n_truncated=int(sub["truncated"].sum()),
                      n_dropped_oldest_max=int(sub["n_dropped_oldest"].max()),
                      note="each real episode has 149 timesteps, so max_len=64 keeps the newest 64 "
                           "rows and reports what it dropped")})

    # ---------------------------------------------------------------- r05 episode boundaries, real
    env_batches = {e: build_decision_time_batch(store, e, 1, None, data_origin="real_m3_11_0")
                   for e in envs[:5]}
    lastc_total = int(sum(int(bb["episode_last_completed_row"].sum()) for bb in env_batches.values()))
    flags_ok = True
    for e, bb in env_batches.items():
        for i in range(bb["n_decisions"]):
            L = int(bb["lengths"][i])
            for j in range(L):
                exp = (int(bb["step_index"][i, j]) == int(bb["current_timestep"][i]) - 1)
                if bool(bb["episode_boundary"][i, j]) != bool(exp):
                    flags_ok = False
    res["r05"] = write("r05_episode_boundaries_real", {
        "pass": bool(flags_ok and lastc_total == 0),
        **real_detail(environments_checked=5,
                      completed_episode_boundaries_found=lastc_total,
                      boundary_flag_matches_t2_2_1_rule=flags_ok,
                      n_episodes_per_environment=1,
                      note="with one episode per environment no completed-episode boundary can occur on "
                           "this data; the flag is verified against the inherited rule, and the "
                           "cross-episode boundary case is covered by the synthetic tests")})

    # ---------------------------------------------------------------- r06 grouping and split
    split = split_environments(envs, val_fraction=0.34, seed=0)
    batches = {w: [build_decision_time_batch(store, e, 1, 5, data_origin="real_m3_11_0")
                   for e in split[w][:2]] for w in ("train", "val")}
    rep = leakage_report(split, batches)
    epe = {e: len(store.get_history(e)["episodes"]) for e in envs}
    scope = describe_split_scope(len(envs), epe, n_with_label=0)
    res["r06"] = write("r06_environment_grouping_and_split_real", {
        "pass": bool(rep["ok"] and not rep["train_val_overlap"] and rep["folds"]["train"]["checked_batches"] == 2
                     and rep["folds"]["val"]["checked_batches"] == 2
                     and not scope["supports_cross_episode_persistence"]
                     and not scope["supports_belief_training"]),
        **real_detail(n_environments=len(envs), n_episodes_total=int(sum(epe.values())),
                      episodes_per_environment=sorted(set(epe.values())),
                      split={w: len(split[w]) for w in ("train", "val")}, split_unit=split["unit"],
                      leakage_report=rep, scope=scope)})

    # ---------------------------------------------------------------- r07 encoder + head, unmodified
    batch = build_decision_time_batch(store, envs[0], 1, None, data_origin="real_m3_11_0")
    enc = HistoryEncoder(feature_dim=FEATURE_DIM, hidden=32, seed=0)     # t2_2, unmodified
    z = enc(batch)
    head = BeliefHead(input_dim=z["z_history"].shape[1], attributes=("clearance_m",), seed=0)
    pred = head.predict(z["z_history"])                                  # predict only: NO fit
    i = min(10, batch["n_decisions"] - 1)
    belief = belief_from_head(pred, history_length=int(batch["lengths"][i]),
                              timestamp_s=float(batch["current_timestamp_s"][i]),
                              environment_id=envs[0], episode_index=int(batch["current_episode_index"][i]),
                              timestep=int(batch["current_timestep"][i]),
                              nominal_config_value_um=57.0)
    viol = validate_belief_output(belief, contract)
    res["r07"] = write("r07_encoder_and_head_unmodified_real", {
        "pass": bool(z["z_history"].shape == (batch["n_decisions"], 64)
                     and np.isfinite(z["z_history"]).all() and z["vision_free"]
                     and head.fitted is False and viol == []
                     and belief["belief_head_trained"] is False),
        **real_detail(z_shape=list(z["z_history"].shape), vision_free=z["vision_free"],
                      encoder=enc.name, head=head.name, head_fitted=head.fitted,
                      belief=belief, violations=viol,
                      note="the head is UNTRAINED (fitted=False); the belief value demonstrates the "
                           "interface and is not an estimate of clearance")})

    # ---------------------------------------------------------------- r08 privileged separation, real
    pp = store.load_environment_state(envs[0])["physical_params"]
    tilt = float(pp["perturbation"]["tilt_measured_deg"])
    sentinel_hits = [k for k, v in batch.items()
                     if isinstance(v, np.ndarray) and v.size and
                     np.isclose(np.abs(v.astype(np.float64)), abs(tilt), atol=1e-12, rtol=0).any()]
    sup = batch["not_model_input"]["supervision"]
    res["r08"] = write("r08_privileged_separation_real", {
        "pass": bool(sentinel_hits == [] and sup["privileged"] is True and sup["deployable"] is False
                     and sup["labels"]["clearance_m"] is None
                     and sup["measurement_status"] == "UNAVAILABLE"
                     and sup["measured"] is False
                     and sup["nominal_is_not_a_measurement"] is True
                     and not any("physical" in k or "clearance" in k or "tilt" in k
                                 for k in batch)),
        **real_detail(environment_id=envs[0],
                      privileged_value_scanned=tilt,
                      hits_in_model_input=sentinel_hits,
                      supervision={k: v for k, v in sup.items() if k != "labels"},
                      supervision_labels=sup["labels"],
                      note="the manifest's privileged perturbation (tilt/offset/band) never appears in a "
                           "model input; the clearance label is UNAVAILABLE for this acquisition")})

    # ---------------------------------------------------------------- r09 decision vs dynamics, real
    dec = build_decision_time_batch(store, envs[1], 1, None, data_origin="real_m3_11_0")
    dyn = build_dynamics_batch(store, envs[1], 1, None, data_origin="real_m3_11_0")
    shared = [k for k in dec if k != "not_model_input" and k != "decision_kind"]
    same = True
    for kk in shared:
        if isinstance(dec[kk], np.ndarray):
            same = same and np.array_equal(np.asarray(dyn[kk]), np.asarray(dec[kk]))
        else:
            same = same and (dyn[kk] == dec[kk])
    align = dyn["not_model_input"]["targets"]["alignment_max_abs_err"]
    valid_align = float(np.nanmax(align)) if np.isfinite(align).any() else 0.0
    res["r09"] = write("r09_decision_vs_dynamics_real", {
        "pass": bool("action_applied_t" not in dec and "action_applied_t" in dyn and same
                     and valid_align <= 1e-6 and bool(dyn["action_valid"][-1]) is False
                     and int(dyn["action_valid"].sum()) == dyn["n_decisions"] - 1),
        **real_detail(environment_id=envs[1], n_decisions=dyn["n_decisions"],
                      n_action_valid=int(dyn["action_valid"].sum()),
                      decision_batch_has_action=("action_applied_t" in dec),
                      shared_arrays_identical=same,
                      max_alignment_error=valid_align,
                      last_decision_action_valid=bool(dyn["action_valid"][-1]),
                      source_decision_time_digest=
                      dyn["not_model_input"]["provenance"]["source_decision_time_digest"][:16] ==
                      model_input_digest(dec)[:16])})

    # ---------------------------------------------------------------- r10 integrity of the real store
    integ = check_store(store, contract)
    warn_codes = sorted({w["code"] for w in integ["warnings"]})
    res["r10"] = write("r10_integrity_real_store", {
        "pass": bool(integ["ok"] and integ["n_environments"] == len(envs)
                     and integ["n_transitions"] > 0),
        **real_detail(ok=integ["ok"], n_environments=integ["n_environments"],
                      n_episodes=integ["n_episodes"], n_transitions=integ["n_transitions"],
                      n_violations=len(integ["violations"]),
                      violation_examples=integ["violations"][:5],
                      checks={k: v["pass"] for k, v in integ["checks"].items()},
                      warning_codes=warn_codes,
                      n_warnings=len(integ["warnings"]),
                      warning_example=integ["warnings"][0] if integ["warnings"] else None)})

    # ---------------------------------------------------------------- r11 label availability, real
    labels = check_store_label_status(store, contract)
    res["r11"] = write("r11_label_availability_real", {
        "pass": bool(labels["n_usable_belief_labels"] == 0),
        **real_detail(n_environments=labels["n_environments"],
                      n_usable_belief_labels=labels["n_usable_belief_labels"],
                      statuses=sorted({r["measurement_status"] for r in labels["environments"]}),
                      nominal_config_value_um=57.0,
                      note="no environment in this acquisition carries a MEASURED clearance, so there is "
                           "no supervised target for a radial-clearance belief head")})

    # ---------------------------------------------------------------- r12 the pre-existing stores
    found = find_store_roots()
    legacy = [r for r in found["roots"] if "results/t2_3" not in r["root"]]
    checked = []
    for r in legacy:
        try:
            rc = check_store(PersistentHistoryStore(r["root"]), contract)
            checked.append({"root": r["root"], "n_environments": rc["n_environments"],
                            "n_episodes": rc["n_episodes"], "n_transitions": rc["n_transitions"],
                            "ok": rc["ok"], "n_violations": len(rc["violations"]),
                            "violation_codes": sorted({v["code"] for v in rc["violations"]}),
                            "warning_codes": sorted({w["code"] for w in rc["warnings"]})})
        except Exception as e:                                        # noqa: BLE001
            checked.append({"root": r["root"], "error": repr(e)})
    res["r12"] = write("r12_preexisting_stores", {
        "pass": bool(legacy) and all("error" not in r for r in checked),
        **real_detail(n_roots=len(legacy), roots=checked,
                      n_roots_clean=sum(1 for r in checked if r.get("ok")),
                      n_roots_with_violations=sum(1 for r in checked if r.get("ok") is False),
                      interpretation=(
                          "the store IMPLEMENTATION is the real t2_1 one in every case; the CONTENT of "
                          "the T2.2 / T2.2.1 fixtures encodes episode/step indices into every numeric "
                          "field instead of physics, so those two roots violate the measured action "
                          "alignment by construction and the checker says so. That is the checker "
                          "working, not a defect in it: only the T2.1 dry-run store was written to obey "
                          "proprio[24:30] == action_ema and action_applied[t] == proprio[24:30][t+1]."),
                      note="real PersistentHistoryStore instances on disk that this milestone did not "
                           "create")})

    # ---------------------------------------------------------------- r13 T2.1.4 quasi-static store
    q = find_t2_1_4_quasistatic()
    res["r13"] = write("r13_t2_1_4_quasistatic_store_status", {
        "pass": True,                     # a status report, not a pass/fail criterion
        **real_detail(**q)})

    out = summary("PI05-BELIEF-ADAPT-T2.3", "real_data_tests", res,
                  {"synthetic": False, "unified_root": str(unified_root),
                   "store_root": str(store_root), "n_environments": len(envs),
                   "episodes_per_environment": 1,
                   "scope": "single-episode causality only: 120 environments x 1 episode"})
    (OUT / "summary_real.json").write_text(json.dumps(np_to_json(out), indent=1), encoding="utf-8")
    print(json.dumps({"n": out["n"], "n_pass": out["n_pass"], "tests": out["tests"]}, indent=1))
    return 0 if out["n_pass"] == out["n"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
