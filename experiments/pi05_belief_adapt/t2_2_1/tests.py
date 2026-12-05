#!/usr/bin/env python3
"""T2.2.1 / Task 4 - tests. All CPU. The history store is a SYNTHETIC fixture built here.

Every fixture is tagged synthetic=true; nothing in this file measures a model's ability.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "t2_1"))
from pe_lib.environment_lifecycle import EnvironmentLifecycle, InteractionRecorder   # noqa: E402
from t2_2.belief_head import BeliefHead                                             # noqa: E402
from t2_2.history_encoder import HistoryEncoder                                     # noqa: E402
from t2_2_1.causal_history import BeliefTargets, CausalHistoryBuilder               # noqa: E402
from t2_2_1.vla_conditioning import (ACTION_HORIZON, INJECTION_SPEC, ActionResidualAdapter,   # noqa: E402
                                     BeliefConditionedPolicy)

OUT = HERE.parents[2] / "results/t2_2_1/tests"


def write(name, rec):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (name + ".json")).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(("PASS " if rec.get("pass") else "FAIL ") + name + "  " +
          json.dumps(rec.get("detail", {}))[:210], flush=True)
    return rec


def build_store(root: Path):
    """SYNTHETIC: 2 environments x 3 episodes, lengths 5/4/6, per-step values encode the step index."""
    if root.exists():
        shutil.rmtree(root)
    lc = EnvironmentLifecycle(root)
    for env_id, seed, env_offset in (("envC0", 7, 0.0), ("envC1", 8, 5000.0)):
        lc.create(env_id, environment_seed=seed)
        lc.switch_environment(env_id)
        for k, n in enumerate((5, 4, 6), start=1):
            ep = lc.start_episode(robot_reset_seed=100 + k, episode_seed=200 + k)
            rec = InteractionRecorder(lc.store, env_id, ep["episode_id"], lc.current.physical_params())
            for t in range(n):
                # encodes (environment, episode, step) so that leakage in ANY dimension is detectable
                base = float(env_offset + k * 100 + t)
                rec.add(t, t / 15.0,
                        {"proprio": [base] * 30, "cam_a": "ref", "cam_b": "ref"},
                        [base] * 6, [base + 0.5] * 6, [base + 1.0] * 6,
                        {"proprio": [base + 1.0] * 30} if t + 1 < n else None,
                        {"achieved_over_commanded": base / 1000.0})
            lc.finish_episode(ep["episode_id"], {"success": k != 2, "failure_stage": None})
    return lc.store


def main():
    root = OUT.parent / "_causal_store"
    store = build_store(root)
    res = {}

    # 1. episode 2 sees the complete history of episode 1
    b = CausalHistoryBuilder(store, "envC0", max_len=64)
    seqs = b.episodes()
    ctx2 = b.episode_context(2)
    ep1_rows = len([r for r in ctx2["episode_index"] if r == 1])
    res["e1"] = write("c1_episode2_sees_episode1", {
        "pass": bool(ep1_rows == len(seqs[0]["_rows"]) and ctx2["n_previous_episodes"] == 1
                     and not any(r == 2 for r in ctx2["episode_index"])),
        "detail": {"episode1_rows": len(seqs[0]["_rows"]), "rows_read_for_episode2": ep1_rows,
                   "episode_index_hist": [int(x) for x in ctx2["episode_index"]],
                   "episodes_in_context": sorted({int(x) for x in ctx2["episode_index"]})}})

    # 2. the current episode's future never enters the context
    t = 2
    c = b.step_context(2, t)
    cur = [r for r in store.get_history("envC0")["episodes"][1]["transitions"]]
    cur_steps = [int(x) for x in c["step_index"][0] if True][-len([x for x in c["episode_index"] if x == 2]):]
    no_future = all(s < t for s in cur_steps)
    # the newest feature row of the current episode must be transition t-1 (value encodes ep*100+t-1)
    newest = float(c["features"][0][-1][0])
    res["e2"] = write("c2_no_future_in_step_context", {
        "pass": bool(no_future and abs(newest - (2 * 100 + (t - 1))) < 1e-3),
        "detail": {"timestep": t, "current_episode_steps_included": cur_steps,
                   "newest_proprio_value": newest, "expected": 2 * 100 + t - 1,
                   "excluded": c["excluded"]}})

    # 3. perturbing the future must not change the past belief input
    before = b.step_context(2, t)["features"].copy()
    store.append_transition("envC0", {"episode_id": seqs[1]["episode_id"], "timestep": 99,
                                      "proprio": [9e6] * 30, "action_policy": [9e6] * 6,
                                      "action_applied": [9e6] * 6, "interaction_outcome": 9e6,
                                      "next_observation": None})
    after = b.step_context(2, t)["features"]
    res["e3"] = write("c3_future_perturbation_does_not_change_past", {
        "pass": bool(before.shape == after.shape and np.array_equal(before, after)),
        "detail": {"perturbed_timestep": 99, "context_shape": list(after.shape),
                   "identical": bool(np.array_equal(before, after))}})

    # 4. boundaries
    flags = c["features"][0][:, -1]
    n_boundaries = int(flags.sum())
    res["e4"] = write("c4_episode_boundaries", {
        "pass": bool(n_boundaries == 2),
        "detail": {"boundary_flags": [float(x) for x in flags],
                   "n_boundaries_expect_2_one_per_completed_episode": n_boundaries,
                   "per_step_episode_index": [int(x) for x in c["per_step_episode_index"][0]]}})

    # 5. environment isolation
    bB = CausalHistoryBuilder(store, "envC1", max_len=64)
    cB = bB.episode_context(2)
    env_vals_a = {float(v) for v in c["features"][0][:, 0]}
    env_vals_b = {float(v) for v in cB["features"][0][:, 0]}
    res["e5"] = write("c5_environment_isolation", {
        "pass": bool(not (env_vals_a & env_vals_b) and c["environment_id"] == "envC0"),
        "detail": {"envC0_values": sorted(env_vals_a)[:4], "envC1_values": sorted(env_vals_b)[:4],
                   "overlap": sorted(env_vals_a & env_vals_b)}})

    # 6. privileged labels only on the supervision side
    tg = BeliefTargets(store, "envC0", label_keys=("clearance_m",))
    ctx_has_label = "clearance_m" in c["features"].dtype.names if c["features"].dtype.names else False
    res["e6"] = write("c6_privileged_labels_are_supervision_only", {
        "pass": bool(tg.params and "clearance_m" not in c and not ctx_has_label
                     and "physical_params" in c.get("forbidden", ["physical_params"])),
        "detail": {"label_from_targets": tg.params, "label_present_in_context_keys":
                   [k for k in c if "clearance" in k or "physical" in k],
                   "context_feature_dim": int(c["feature_dim"])}})

    # 7. padding and mask carry no future information
    small = CausalHistoryBuilder(store, "envC0", max_len=3)
    cs = small.step_context(3, 2)
    padded_ok = bool(cs["mask"].sum() == 3 and cs["features"].shape[1] == 3)
    # every masked-out position must be exactly zero, so it cannot encode anything
    zero_pad_ok = bool(np.abs(cs["features"][0][~cs["mask"][0]]).sum() == 0.0)
    res["e7"] = write("c7_padding_mask_no_future_leak", {
        "pass": bool(padded_ok and zero_pad_ok),
        "detail": {"shape": list(cs["features"].shape), "n_valid": int(cs["mask"].sum()),
                   "truncated": bool(cs["truncated"][0]), "n_dropped_oldest": cs["n_dropped_oldest"],
                   "padding_is_exactly_zero": zero_pad_ok}})

    # 8. encoder forward on a causal context (vision free)
    enc = HistoryEncoder(feature_dim=c["feature_dim"], hidden=16, seed=0)
    z = enc(c)
    res["e8"] = write("c8_history_encoder_forward", {
        "pass": bool(z["z_history"].shape == (1, 32) and np.isfinite(z["z_history"]).all()
                     and z["vision_free"]),
        "detail": {"z_shape": list(z["z_history"].shape), "vision_free": z["vision_free"]}})

    # 9. belief head output
    head = BeliefHead(input_dim=z["z_history"].shape[1], attributes=("clearance_m",), seed=0)
    p = head.predict(z["z_history"])
    res["e9"] = write("c9_belief_head_output", {
        "pass": bool(np.isfinite(p["mean"]).all() and (p["std"] >= 0).all() and p["predicted"]),
        "detail": {"mean": np.round(p["mean"], 8).tolist(), "std": np.round(p["std"], 8).tolist(),
                   "predicted": p["predicted"], "measurement_status": p["measurement_status"]}})

    # 10. conditioning adapter: identity at init, bounded and non-zero when enabled
    ad = ActionResidualAdapter(belief_repr_dim=z["z_history"].shape[1] + 2, seed=0)
    rep_c = ad.belief_representation(z["z_history"], p)
    a1 = np.zeros((1, ACTION_HORIZON, 32), dtype=np.float32)
    a1[0, :, :6] = np.linspace(-1, 1, ACTION_HORIZON)[:, None]
    ident = ad(a1, rep_c)
    ad.W2 = np.random.default_rng(1).normal(0, 0.5, ad.W2.shape).astype(np.float32)
    changed = ad(a1, rep_c)
    ad.gate_enabled = False
    off = ad(a1, rep_c)
    res["e10"] = write("c10_vla_conditioning_adapter", {
        "pass": bool(ident["identity"] is True and changed["max_abs_change"] > 0
                     and changed["max_abs_change"] <= ad.max_step + 1e-6
                     and off["identity"] is True
                     and np.allclose(changed["actions"][..., 6:], a1[..., 6:])),
        "detail": {"identity_at_init": ident["identity"], "change_when_enabled": changed["max_abs_change"],
                   "bounded_by_max_step": ad.max_step,
                   "unchanged_when_gate_off": off["identity"],
                   "only_first_6_channels_touched": bool(np.allclose(changed["actions"][..., 6:],
                                                                    a1[..., 6:])),
                   "gate_value": np.round(changed["gate"], 6).tolist(),
                   "injection_routes": {k: v["status"] for k, v in INJECTION_SPEC.items()}}})

    # 11. the policy wrapper wires A / B / C modes explicitly
    pol = BeliefConditionedPolicy(enc, head, ad)
    fake_a1 = lambda seq: np.repeat(a1, seq["features"].shape[0], axis=0)   # noqa: E731
    outA = pol(fake_a1, c, mode="A")
    outB = pol(fake_a1, c, mode="B")
    outC = pol(fake_a1, c, mode="C")
    res["e11"] = write("c11_abc_modes", {
        "pass": bool(outA["identity"] and outB["identity"] and not outC["identity"]
                     and outB["belief_used_in_action_path"] is False
                     and outC["belief_used_in_action_path"] is True),
        "detail": {"A_identity": outA["identity"], "B_identity": outB["identity"],
                   "C_identity": outC["identity"], "C_belief_in_action_path":
                   outC["belief_used_in_action_path"],
                   "B_still_computes_belief": bool(outB["belief"]["mean"] is not None)}})

    # 12. privileged leakage guard inside the head
    from t2_2.belief_head import PrivilegedLeakError
    leak = False
    try:
        head.fit(np.zeros((2, 32), dtype=np.float32), {"clearance_m": np.zeros(2),
                                                       "success": np.zeros(2)})
    except PrivilegedLeakError:
        leak = True
    res["e12"] = write("c12_privileged_leakage_guard", {"pass": leak,
                                                        "detail": {"extra_label_rejected": leak}})

    summary = {"milestone": "T2.2.1", "n": len(res),
               "n_pass": sum(1 for v in res.values() if v.get("pass")),
               "synthetic_fixture_used": True,
               "tests": {k: v.get("pass") for k, v in res.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"n": summary["n"], "n_pass": summary["n_pass"], "tests": summary["tests"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
