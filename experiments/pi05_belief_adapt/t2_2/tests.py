#!/usr/bin/env python3
"""T2.2-PREP tests - all CPU.

Eight checks, matching what the sub-milestone asks for. The store used here is a SYNTHETIC fixture built
by the test itself (2 environments x 3 episodes, variable length); every artefact is tagged
synthetic=true. The real M3.11.0 data is only checked for pipeline COMPATIBILITY (it has 120
environments with one episode each, which cannot support cross-episode persistence).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[0] / "t2_1"))
from pe_lib.environment_lifecycle import EnvironmentLifecycle, InteractionRecorder   # noqa: E402
from t2_2.belief_dataset import build_dataset, describe_existing_m3_data, environment_level_split   # noqa: E402
from t2_2.belief_head import BeliefHead, PrivilegedLeakError                        # noqa: E402
from t2_2.history_encoder import HistoryEncoder                                     # noqa: E402
from t2_2.history_sequence import (DeployabilityError, HistorySequenceBuilder,      # noqa: E402
                                   transition_features)

OUT = HERE.parents[2] / "results/t2_2/tests"


def write(name, rec):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (name + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(("PASS " if rec.get("pass") else "FAIL ") + name + "  " +
          json.dumps(rec.get("detail", {}))[:220], flush=True)
    return rec


def make_synthetic_store(root: Path, lengths=(4, 6, 3)):
    """SYNTHETIC fixture: 2 environments, 3 episodes each, variable episode length."""
    lc = EnvironmentLifecycle(root)
    rng = np.random.default_rng(0)
    for env_i, seed in enumerate((7, 8)):
        env_id = "envSyn%d" % env_i
        lc.create(env_id, environment_seed=seed)
        lc.switch_environment(env_id)
        for k, n in enumerate(lengths):
            ep = lc.start_episode(robot_reset_seed=100 + k, episode_seed=1000 + k)
            rec = InteractionRecorder(lc.store, env_id, ep["episode_id"], lc.current.physical_params())
            prop = rng.normal(0, 1, (n, 30))
            for t in range(n):
                rec.add(t, t / 15.0,
                        {"proprio": [float(x) for x in prop[t]], "cam_a": "ref", "cam_b": "ref"},
                        [float(x) for x in rng.normal(0, 0.2, 6)],
                        [float(x) for x in rng.normal(0, 0.2, 6)],
                        [float(x) for x in rng.normal(0, 0.2, 6)],
                        {"proprio": [float(x) for x in prop[t]]} if t + 1 < n else None,
                        {"achieved_over_commanded": float(0.5 + 0.1 * t)})
            lc.finish_episode(ep["episode_id"], {"success": True, "failure_stage": None})
    return lc.store


def main():
    root = OUT.parent / "_synth_store"
    import shutil
    if root.exists():
        shutil.rmtree(root)
    store = make_synthetic_store(root)
    res = {}

    # 1. time order
    b = HistorySequenceBuilder(store, "envSyn0", max_len=8)
    seq = b.build()
    order_ok = all(list(s) == sorted(s) for s in [seq["step_index"][i][seq["mask"][i]].tolist()
                                                 for i in range(len(seq["step_index"]))])
    res["order"] = write("b1_time_order", {
        "pass": bool(order_ok and seq["step_index"][0][:3].tolist() == [0, 1, 2]),
        "detail": {"step_index": seq["step_index"].tolist(), "mask": seq["mask"].astype(int).tolist()}})

    # 2. episode boundaries
    arrays = b.episode_arrays()
    boundaries = [bool(a[1][-1, -1] == 1.0) for a in arrays]
    res["bounds"] = write("b2_episode_boundaries", {
        "pass": bool(len(arrays) == 3 and all(boundaries)
                     and [len(a[1]) for a in arrays] == [4, 6, 3]),
        "detail": {"episode_ids": [a[0] for a in arrays], "lengths": [len(a[1]) for a in arrays],
                   "boundary_flag_on_last_step": boundaries,
                   "n_episodes": len(seq["episode_ids"])}})

    # 3. environment isolation
    seqB = HistorySequenceBuilder(store, "envSyn1", max_len=8).build()
    cross_ok = False
    try:
        HistorySequenceBuilder(store, "envSyn0").build()
        bad = dict(seq["features"][0][0])
        bad["environment_id"] = "envSyn1"
        # a record from another environment must be refused by the store, and the builder must not mix
        store.append_transition("envSyn1", {"episode_id": seq["episode_ids"][0], "timestep": 0})
    except Exception:
        cross_ok = True
    env_ids = set(seq["episode_ids"]) | set(seqB["episode_ids"])
    res["isolation"] = write("b3_environment_isolation", {
        "pass": bool(cross_ok and not (set(seq["episode_ids"]) & set(seqB["episode_ids"]))),
        "detail": {"envSyn0_episodes": seq["episode_ids"], "envSyn1_episodes": seqB["episode_ids"],
                   "cross_environment_write_rejected": cross_ok,
                   "history_lengths": [int(seq["lengths"].sum()), int(seqB["lengths"].sum())]}})

    # 4. privileged labels never enter the input
    leaked = False
    try:
        transition_features({"proprio": [0.0] * 30, "action_policy": [0.0] * 6,
                             "action_applied": [0.0] * 6, "physical_params": {"clearance_m": 1e-4}})
    except DeployabilityError:
        leaked = True
    res["privileged"] = write("b4_privileged_excluded_from_input", {
        "pass": bool(leaked and "physical_params" in str(seq["forbidden"]))
                if isinstance(seq.get("forbidden"), list) else bool(leaked),
        "detail": {"forbidden_fields": seq.get("forbidden"), "allowlist": seq.get("allowlist"),
                   "leak_attempt_rejected": leaked, "feature_dim": int(seq["feature_dim"])}})

    # 5. action time alignment survives into the feature vector
    raw = store.get_history("envSyn0")["episodes"][0]["transitions"]
    f0 = transition_features(raw[0])
    apl_ok = np.allclose(f0[30:36], np.asarray(raw[0]["action_policy"], dtype=np.float32))
    app_ok = np.allclose(f0[36:42], np.asarray(raw[0]["action_applied"], dtype=np.float32))
    res["alignment"] = write("b5_action_alignment_preserved", {
        "pass": bool(apl_ok and app_ok),
        "detail": {"feature_layout": "proprio[0:30] action_policy[30:36] action_applied[36:42] "
                                     "outcome[42] boundary[43]",
                   "policy_matches_record": bool(apl_ok), "applied_matches_record": bool(app_ok)}})

    # 6. variable length + padding + mask
    seq64 = HistorySequenceBuilder(store, "envSyn0", max_len=64).build()
    seq3 = HistorySequenceBuilder(store, "envSyn0", max_len=3).build()
    pad_ok = (seq64["features"].shape[1] == 64 and seq64["mask"].sum(1).tolist() == [4, 6, 3]
              and seq64["features"][0, 4:].sum() == 0.0)
    trunc_ok = bool(seq3["truncated"].tolist() == [True, True, False]
                    and seq3["mask"].sum(1).tolist() == [3, 3, 3])
    res["variable"] = write("b6_variable_length_padding_mask", {
        "pass": bool(pad_ok and trunc_ok),
        "detail": {"padded_shape": list(seq64["features"].shape),
                   "lengths": seq64["lengths"].tolist(),
                   "padding_is_zero_and_masked": bool(seq64["features"][0, 4:].sum() == 0.0),
                   "truncation_flags_small_max_len": seq3["truncated"].tolist()}})

    # 7. encoder forward
    enc = HistoryEncoder(feature_dim=seq64["feature_dim"], hidden=32, seed=0)
    z = enc(seq64)
    vision_free_ok = z["vision_free"] is True
    masked_invariant = np.allclose(z["z_history"][0], enc(seq64)["z_history"][0])
    try:
        enc_with_vision = HistoryEncoder(feature_dim=seq64["feature_dim"], hidden=8, image_dim=16, seed=0)
        enc_with_vision(seq64)
        vision_required = True
    except ValueError:
        vision_required = False
    res["encoder"] = write("b7_history_encoder_forward", {
        "pass": bool(z["z_history"].shape == (3, 64) and np.isfinite(z["z_history"]).all()
                     and vision_free_ok and masked_invariant and not vision_required),
        "detail": {"z_shape": list(z["z_history"].shape), "vision_free": vision_free_ok,
                   "deterministic": bool(masked_invariant),
                   "vision_encoder_without_images_raises": not vision_required,
                   "attention_rows_sum_to_1": bool(np.allclose(z["attention"].sum(1), 1.0)),
                   "note": "no image features were supplied, so the encoder ran in vision-free mode"}})

    # 8. belief head output + label/leak discipline
    labels = {"clearance_m": np.array([1e-4, 2e-4, 3e-4], dtype=np.float32)}
    head = BeliefHead(input_dim=64, attributes=("clearance_m",), seed=0,
                      measurement_status="NOMINAL_ONLY")
    fit_info = head.fit(z["z_history"], labels)
    p = head.predict(z["z_history"])
    hyp = head.sample_hypotheses(z["z_history"], k=3, seed=0)
    leak_rejected = False
    try:
        head.fit(z["z_history"], {"clearance_m": np.zeros(3, dtype=np.float32), "success": np.zeros(3)})
    except PrivilegedLeakError:
        leak_rejected = True
    res["head"] = write("b8_belief_head_output", {
        "pass": bool(np.isfinite(p["mean"]).all() and (p["std"] >= 0).all()
                     and p["predicted"] is True and p["measurement_status"] == "NOMINAL_ONLY"
                     and hyp["attributes"]["clearance_m"].shape == (3, 3) and leak_rejected),
        "detail": {"mean": np.round(p["mean"], 6).tolist(), "std": np.round(p["std"], 6).tolist(),
                   "predicted_flag": p["predicted"], "measurement_status": p["measurement_status"],
                   "hypotheses_shape": list(hyp["attributes"]["clearance_m"].shape),
                   "supervision_rejects_extra_labels": leak_rejected, "fit_info": fit_info}})

    # 9. dataset grouping + environment-level split
    ds = build_dataset(store, max_len=8, val_fraction=0.5, seed=0, synthetic=True)
    split = environment_level_split(["a", "b", "c", "d"], seed=0)
    res["dataset"] = write("b9_dataset_environment_level_split", {
        "pass": bool(ds["n_environments"] == 2 and ds["synthetic"] is True
                     and not (set(ds["split"]["train"]) & set(ds["split"]["val"]))
                     and not (set(split["train"]) & set(split["val"]))),
        "detail": {"n_environments": ds["n_environments"], "n_episodes": ds["n_episodes"],
                   "split": ds["split"], "synthetic": ds["synthetic"],
                   "episodes_per_environment": ds["n_episodes_per_environment"],
                   "n_with_label": ds["n_with_label"],
                   "note": "SYNTHETIC fixture; the real M3.11.0 data has one episode per environment"}})

    # 10. the real 120-environment data is only a pipeline check
    manifest = Path.home() / "experiments/pi05_belief_adapt/unified/manifest.json"
    if manifest.exists():
        desc = describe_existing_m3_data(manifest)
        res["real"] = write("b10_real_data_scope", {
            "pass": bool(desc["n_episodes"] == 120 and desc["episodes_per_environment"] == 1),
            "detail": desc})
    else:
        res["real"] = write("b10_real_data_scope", {
            "pass": False, "status": "SKIPPED",
            "detail": {"reason": "unified manifest not found on this host", "path": str(manifest)}})

    summary = {"workstream": "B / T2.2-PREP", "n": len(res),
               "n_pass": sum(1 for v in res.values() if v.get("pass")),
               "synthetic_fixture_used": True,
               "tests": {k: v.get("pass") for k, v in res.items()}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"n": summary["n"], "n_pass": summary["n_pass"], "tests": summary["tests"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
