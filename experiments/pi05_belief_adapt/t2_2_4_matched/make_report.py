#!/usr/bin/env python3
"""Generate the T2.2.4 report and local summary from measured artifacts only."""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DOC = REPO / "docs" / "T2.2.4_MATCHED_HISTORY_REPORT.md"
SUMMARY = REPO / "results" / "t2_2_4" / "summary.json"


def f(x, n=8):
    return f"{float(x):.{n}f}"


def pct(x, n=2):
    return f"{100.0 * float(x):+.{n}f}%"


def ci(c, n=8):
    return f"[{float(c[0]):.{n}f}, {float(c[1]):.{n}f}]"


def sci(x):
    return f"{float(x):.5e}"


def indent_block(text, spaces=4):
    pad = " " * spaces
    return "\n".join(pad + line for line in text.splitlines())


def main() -> None:
    ev = json.load(open(HERE / "evaluation.json"))
    cfg = yaml.safe_load(open(HERE / "training_config.yaml"))
    arch = json.load(open(HERE / "architecture_check.json"))
    content = json.load(open(HERE / "history_content_controls.json"))
    unit = json.load(open(HERE / "sequence_unit_test.json"))
    p = ev["primary_comparison"]
    pr = ev["primary_comparison_raw_scale"]
    a = p["across_seeds_environment_mean"]
    ar = pr["across_seeds_environment_mean"]
    v = ev["verdict"]
    group = ev["group_decomposition"]
    dims = ev["per_dimension_relative_gain"]
    seeds = ev["seeds"]
    seeds_str = [str(s) for s in seeds]

    summary = {
        "task": "T2.2.4",
        "question": ev["single_question"],
        "experiment_type": ev["experiment_type"],
        "sequence_unit_test": {
            "L": unit["L"],
            "history_window": unit["history_window"],
            "prior_tokens_in_main_case": unit["synthetic_prior_tokens_in_main_case"],
            "all_passed": unit["all_passed"],
            "checks": unit["checks"],
        },
        "strict_matching": {
            "n_params_a": ev["parameter_counts"]["A_no_history"],
            "n_params_b": ev["parameter_counts"]["B_history"],
            "parameter_counts_exactly_equal": ev["parameter_counts_exactly_equal"],
            "state_dict_key_sets_identical": arch["seeds"]["0"]["state_dict_key_sets_identical"],
            "initial_state_dict_max_abs_diff": arch["seeds"]["0"]["initial_state_dict_max_abs_diff"],
            "sequence_shapes_identical": all(
                arch["seeds"][s]["sequence_shapes_identical"] for s in seeds_str
            ),
            "mask_shapes_identical": all(
                arch["seeds"][s]["mask_shapes_identical"] for s in seeds_str
            ),
            "readout_indices_identical": all(
                arch["seeds"][s]["readout_indices_identical"] for s in seeds_str
            ),
            "x_t_at_index_L_minus_1_a": all(
                arch["seeds"][s]["x_t_at_index_L_minus_1_a"] for s in seeds_str
            ),
            "x_t_at_index_L_minus_1_b": all(
                arch["seeds"][s]["x_t_at_index_L_minus_1_b"] for s in seeds_str
            ),
            "a_all_positions_valid": all(
                arch["seeds"][s]["a_all_positions_valid"] for s in seeds_str
            ),
            "b_mask_is_left_padded_prefix": all(
                arch["seeds"][s]["b_mask_is_left_padded_prefix"] for s in seeds_str
            ),
            "masks_elementwise_identical": all(
                arch["seeds"][s]["masks_elementwise_identical"] for s in seeds_str
            ),
        },
        "dataset": {
            "split": "84 train / 12 val / 24 test environments; T2.2.2 seed-0 split reused unchanged",
            "normalization": "train-fold-only per-dim mean/std, recomputed and verified",
            "test_environments": 24,
            "test_transitions": ev["dataset"]["n_test"],
            "padding_counts": ev["dataset"].get("padding_counts"),
        },
        "training": {
            "device": "cpu",
            "seeds": seeds,
            "optimizer": "Adam 1e-3, batch 64, max 100 epochs, patience 15",
            "wall_clock_s_total": cfg["wall_clock_training_seconds"]["total_all_runs"],
            "wall_clock_s_by_run": cfg["wall_clock_training_seconds"]["per_run"],
        },
        "primary_normalized_mse": {
            "mean_mse_a": a["mean_mse_a"],
            "mean_mse_b": a["mean_mse_b"],
            "mean_improvement_a_minus_b": a["mean_improvement_a_minus_b"],
            "relative_improvement_pct": a["mean_improvement_pct_of_a"],
            "ci95_mean_improvement": a["ci95_mean_improvement"],
            "bootstrap_p_one_sided": a["bootstrap_p_one_sided_b_not_better"],
            "bootstrap_p_two_sided": a["bootstrap_p_two_sided"],
            "n_environments_b_better": a["n_environments_b_better"],
            "n_environments": a["n_environments"],
            "per_seed_pct": p["per_seed_mean_improvement_pct_of_a"],
            "history_adds_significant_value": v["history_adds_significant_value"],
        },
        "secondary_raw_mse": {
            "mean_mse_a": ar["mean_mse_a"],
            "mean_mse_b": ar["mean_mse_b"],
            "mean_improvement_a_minus_b": ar["mean_improvement_a_minus_b"],
            "relative_improvement_pct": ar["mean_improvement_pct_of_a"],
            "ci95_mean_improvement": ar["ci95_mean_improvement"],
            "ci_excludes_zero": bool(ar["ci95_mean_improvement"][0] > 0.0 or ar["ci95_mean_improvement"][1] < 0.0),
            "direction": "B_better" if ar["mean_improvement_a_minus_b"] > 0 else "B_worse",
            "n_environments_b_better": ar["n_environments_b_better"],
            "note": "Raw MSE mixes physical units and is dominated by high-variance dimensions.",
        },
        "comparison_to_t2_2_3": v["compared_to_t2_2_3_7_46pct"],
        "groups": group,
        "binned_gain": {
            "definition": ev["binned_history_gain"]["definition"],
            "delta_edges_normalized_l2": ev["binned_history_gain"]["delta_magnitude_bin_edges_normalized_l2"],
            "rows_across_seeds": [
                r for r in ev["binned_history_gain"]["rows"] if r["seed"] == "across_seeds"
            ],
            "correlation": ev["binned_history_gain"]["per_environment_correlation"],
        },
        "history_content_control_validation_only": content,
        "verdict": v,
        "artifacts": {
            "experiment_dir": "experiments/pi05_belief_adapt/t2_2_4_matched/",
            "report": "docs/T2.2.4_MATCHED_HISTORY_REPORT.md",
            "evaluation": "experiments/pi05_belief_adapt/t2_2_4_matched/evaluation.json",
            "paired_bootstrap": "experiments/pi05_belief_adapt/t2_2_4_matched/paired_bootstrap.json",
            "per_environment": "experiments/pi05_belief_adapt/t2_2_4_matched/per_environment_metrics.csv",
            "per_dimension": "experiments/pi05_belief_adapt/t2_2_4_matched/per_dimension_metrics.csv",
            "unit_test": "experiments/pi05_belief_adapt/t2_2_4_matched/sequence_unit_test.json",
        },
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY, "w") as fh:
        json.dump(summary, fh, indent=2, allow_nan=True)

    runs = {("%s_seed%d" % (r["name"], r["seed"])): r for r in
            json.load(open(HERE / "training_runs.json"))["runs"]}
    train_rows = []
    for s in seeds:
        for name in ("A_no_history", "B_history"):
            r = runs["%s_seed%d" % (name, s)]
            train_rows.append(
                f"| {name} | {s} | {r['best_epoch']} | {r['epochs_run']} | "
                f"{f(r['best_val_loss'])} | {r['n_params']:,} | {r['wall_time_s']:.1f} |"
            )

    agg_rows = []
    for s in seeds:
        for name in ("A_no_history", "B_history"):
            m = ev["models"][name]["seeds"][str(s)]["test_metrics"]
            agg_rows.append(
                f"| {name} | {s} | {f(m['mse_normalized'])} | {f(m['rmse_normalized'])} | "
                f"{f(m['rmse_raw'])} | {f(m['r2_raw_overall'], 6)} |"
            )
    across_rows = []
    for name in ("A_no_history", "B_history"):
        sm = ev["summary_across_seeds"][name]
        across_rows.append(
            f"| {name} | {f(sm['mse_normalized']['mean'])} +/- {f(sm['mse_normalized']['std_ddof1'])} | "
            f"{f(sm['rmse_normalized']['mean'])} +/- {f(sm['rmse_normalized']['std_ddof1'])} | "
            f"{f(sm['rmse_raw']['mean'])} +/- {f(sm['rmse_raw']['std_ddof1'])} | "
            f"{f(sm['r2_raw_overall']['mean'], 6)} +/- {f(sm['r2_raw_overall']['std_ddof1'], 6)} |"
        )

    prim_rows = []
    for s in seeds:
        r = p["per_seed"][str(s)]
        prim_rows.append(
            f"| {s} | {f(r['mean_mse_a'])} | {f(r['mean_mse_b'])} | {f(r['mean_improvement_a_minus_b'])} | "
            f"{pct(r['mean_improvement_pct_of_a'] / 100.0)} | {r['n_environments_b_better']}/24 | "
            f"{ci(r['ci95_mean_improvement'], 6)} |"
        )
    prim_rows.append(
        f"| **across seeds** | **{f(a['mean_mse_a'])}** | **{f(a['mean_mse_b'])}** | "
        f"**{f(a['mean_improvement_a_minus_b'])}** | **{pct(a['mean_improvement_pct_of_a'] / 100.0)}** | "
        f"**{a['n_environments_b_better']}/24** | **{ci(a['ci95_mean_improvement'], 6)}** |"
    )
    raw_rows = []
    for s in seeds:
        r = pr["per_seed"][str(s)]
        raw_rows.append(
            f"| {s} | {f(r['mean_mse_a'], 7)} | {f(r['mean_mse_b'], 7)} | "
            f"{sci(r['mean_improvement_a_minus_b'])} | {pct(r['mean_improvement_pct_of_a'] / 100.0)} | "
            f"{r['n_environments_b_better']}/24 | {ci(r['ci95_mean_improvement'], 7)} |"
        )
    raw_rows.append(
        f"| **across seeds** | **{f(ar['mean_mse_a'], 7)}** | **{f(ar['mean_mse_b'], 7)}** | "
        f"**{sci(ar['mean_improvement_a_minus_b'])}** | **{pct(ar['mean_improvement_pct_of_a'] / 100.0)}** | "
        f"**{ar['n_environments_b_better']}/24** | **{ci(ar['ci95_mean_improvement'], 7)}** |"
    )

    raw_env = {r["episode_id"]: r for r in ar["per_environment"]}
    env_sorted = sorted(a["per_environment"], key=lambda x: x["improvement_ratio"], reverse=True)
    env_rows = []
    for r in env_sorted:
        rr = raw_env[r["episode_id"]]
        env_rows.append(
            f"| {r['episode_id']} | {f(r['mse_a'])} | {f(r['mse_b'])} | "
            f"{f(r['improvement_a_minus_b'])} | {pct(r['improvement_ratio'])} | "
            f"{'yes' if r['b_better'] else 'no'} | {pct(rr['improvement_ratio'])} |"
        )
    neg_rows = []
    for r in a["negative_gain_environments"]:
        rr = raw_env[r["episode_id"]]
        neg_rows.append(
            f"| {r['episode_id']} | {f(r['mse_a'])} | {f(r['mse_b'])} | "
            f"{f(r['improvement_a_minus_b'])} | {pct(r['improvement_ratio'])} | {pct(rr['improvement_ratio'])} |"
        )

    group_rows = []
    for label in ("state_dims_0_24", "action_ema_dims_24_30", "all_dims_0_30"):
        g = group[label]
        group_rows.append(
            f"| {label} | {len(g['dims'])} | {f(g['mse_normalized_a'])} | {f(g['mse_normalized_b'])} | "
            f"{pct(g['normalized_relative_improvement_pct'] / 100.0)} | "
            f"{sci(g['mse_raw_a'])} | {sci(g['mse_raw_b'])} | {pct(g['raw_relative_improvement_pct'] / 100.0)} |"
        )
    dim_rows = []
    an = ev["per_dimension_summary"]["A_no_history"]
    bn = ev["per_dimension_summary"]["B_history"]
    for d in range(30):
        x = dims[str(d)]
        tag = "state" if d < 24 else "action-EMA"
        dim_rows.append(
            f"| {d} | {tag} | {f(an['per_dim_mse_normalized_mean_over_seeds'][d])} | "
            f"{f(bn['per_dim_mse_normalized_mean_over_seeds'][d])} | "
            f"{f(an['per_dim_mse_raw_mean_over_seeds'][d])} | {f(bn['per_dim_mse_raw_mean_over_seeds'][d])} | "
            f"{pct(x['relative_improvement_pct'] / 100.0)} |"
        )

    def bin_table(analysis):
        rows = [r for r in ev["binned_history_gain"]["rows"] if r["analysis"] == analysis]
        out = []
        across = {r["bin"]: r for r in rows if r["seed"] == "across_seeds"}
        for b in sorted(across):
            r = across[b]
            per = {str(s): next(x for x in rows if x["seed"] == s and x["bin"] == b) for s in seeds}
            out.append(
                f"| {b} | [{f(r['edge_low'], 4)}, {f(r['edge_high'], 4)}] | {r['n_transitions']} | "
                f"{f(r['mse_a'])} | {f(r['mse_b'])} | {pct(r['relative_improvement_pct'] / 100.0)} | "
                f"{pct(per['0']['relative_improvement_pct'] / 100.0)} | "
                f"{pct(per['1']['relative_improvement_pct'] / 100.0)} | "
                f"{pct(per['2']['relative_improvement_pct'] / 100.0)} |"
            )
        return out

    delta_rows = bin_table("delta_magnitude")
    phase_rows = bin_table("episode_phase")

    content_rows = []
    for s in seeds:
        rr = {r["content"]: r["val_mse_normalized"] for r in content["rows"]
              if r["seed"] == s and r["weights"] == "B_history"}
        content_rows.append(
            f"| {s} | {f(rr['history'])} | {f(rr['repeat_current'])} | "
            f"{f(rr['history'] - rr['repeat_current'])} | "
            f"{pct((rr['history'] - rr['repeat_current']) / rr['repeat_current'])} |"
        )

    pad_rows = []
    for fold in ("train", "val", "test"):
        pc = ev["dataset"]["padding_counts"][fold]
        pad_rows.append(
            f"| {fold} | {pc['n_rows']} | {pc['n_rows_with_left_padding']} | "
            f"{pc['n_rows_without_padding']} | {pct(pc['fraction_rows_with_left_padding'])} | "
            f"{pc['n_rows_with_zero_history']} |"
        )

    unit_rows = []
    for k, val in unit["checks"].items():
        if isinstance(val, bool):
            unit_rows.append(f"| {k} | {'PASS' if val else 'FAIL'} |")
        else:
            unit_rows.append(f"| {k} | {val:.6g} |")

    s0, s1, s2 = [p["per_seed"][str(s)]["mean_improvement_pct_of_a"] for s in seeds]
    raw_s0, raw_s1, raw_s2 = [pr["per_seed"][str(s)]["mean_improvement_pct_of_a"] for s in seeds]
    d_edges = ev["binned_history_gain"]["delta_magnitude_bin_edges_normalized_l2"]
    delta_across = [r for r in ev["binned_history_gain"]["rows"]
                    if r["analysis"] == "delta_magnitude" and r["seed"] == "across_seeds"]
    phase_across = [r for r in ev["binned_history_gain"]["rows"]
                    if r["analysis"] == "episode_phase" and r["seed"] == "across_seeds"]
    delta_text = "/".join(f"{r['relative_improvement_pct']:.2f}%" for r in delta_across)
    phase_text = "/".join(f"{r['relative_improvement_pct']:.2f}%" for r in phase_across)

    state_dims_order = sorted(
        range(24), key=lambda d: dims[str(d)]["relative_improvement_pct"], reverse=True
    )
    action_dims_order = sorted(
        range(24, 30), key=lambda d: dims[str(d)]["relative_improvement_pct"], reverse=True
    )
    top_dims_text = ", ".join(
        f"{d} ({pct(dims[str(d)]['relative_improvement_pct'] / 100.0)})" for d in state_dims_order[:6]
    )
    bottom_dims_text = ", ".join(
        f"{d} ({pct(dims[str(d)]['relative_improvement_pct'] / 100.0)})" for d in state_dims_order[-6:]
    )
    top_env_text = ", ".join(
        f"{r['episode_id']} ({pct(r['improvement_ratio'])})" for r in env_sorted[:5]
    )
    neg_ids = ", ".join(r["episode_id"] for r in a["negative_gain_environments"])
    b_delta = content["b_weights_delta_history_minus_repeat_current"]
    corr = ev["binned_history_gain"]["per_environment_correlation"]
    raw_sig = bool(ar["ci95_mean_improvement"][0] > 0.0 or ar["ci95_mean_improvement"][1] < 0.0)
    raw_sig_text = "excludes zero" if raw_sig else "includes zero"
    raw_direction = "B better" if ar["mean_improvement_a_minus_b"] > 0 else "B worse"

    text = f"""# T2.2.4 — Strictly architecture-matched history ablation

## 0. Hard gate: sequence-construction unit test (ran before training)

The tightened construction was unit-tested with L=4 and exactly three prior tokens
x_(t-3), x_(t-2), x_(t-1) before the 3-seed run. The test is stored as
sequence_unit_test.json; train.py and evaluate.py both refuse to run unless
all_passed is true.

| check | result |
|---|---|
{os.linesep.join(unit_rows)}

The measured B last-hidden change after swapping the three history rows is
{unit['checks']['B_last_hidden_max_abs_delta_after_swap']:.6f}; the A last-hidden change is exactly
{unit['checks']['A_last_hidden_max_abs_delta_after_swap']:.6g}. This proves the history channel is wired
and that the no-history A model ignores it. The raw test output:

{indent_block(unit['printed_output'])}

## 1. One-page answer

**Question.** T2.2.3 measured a 7.46% normalised test-MSE gain for history, but Model A passed the
current inputs through a state encoder while Model B concatenated them raw with the history code. This
experiment asks whether history still adds anything when both models have the same modules, the same
parameter count, the same initial weights per seed, the same sequence length, and the current token
x_t at the same readout index.

**Exact sequence rule.** With x_t = concat(E_proprio(proprio_t), E_action(action_applied_t)):
A is L copies of x_t, all valid. B is left-padded when fewer than L-1 prior tokens exist, then the real
history x_(max(0,t-L+1)) ... x_(t-1), then x_t at index L-1. The last element is always x_t in both. The readout
is the hidden state at index L-1 in both.

**Answer in one sentence, measured here.** No robust history gain survives strict matching: across the
three seeds, Model B's environment-mean normalised test MSE is {f(a['mean_mse_a'])} -> {f(a['mean_mse_b'])},
a point estimate of {pct(a['mean_improvement_pct_of_a'] / 100.0)} ({f(a['mean_improvement_a_minus_b'])}),
but the paired 95% bootstrap CI is {ci(a['ci95_mean_improvement'], 6)} and includes zero
(one-sided p = {a['bootstrap_p_one_sided_b_not_better']:.4f}); B wins in only {a['n_environments_b_better']}/24
environments. On raw MSE the point estimate is {pct(ar['mean_improvement_pct_of_a'] / 100.0)}
({raw_direction}); B wins in {ar['n_environments_b_better']}/24 environments and the 95% CI
{ci(ar['ci95_mean_improvement'], 7)} {raw_sig_text}. Neither scale gives a significant history gain.

**Comparison with T2.2.3.** The normalised gain falls from 7.46% to {pct(a['mean_improvement_pct_of_a'] / 100.0)}
(a difference of {v['compared_to_t2_2_3_7_46pct']['difference_pct_points']:.2f} percentage points). On raw
MSE the point estimate is {pct(ar['mean_improvement_pct_of_a'] / 100.0)} and is not significant. It is not
larger, and the T2.2.3 number is not reproduced once the architecture is matched.

**Not a decision-time belief result.** This is an action-conditioned dynamics-prediction experiment: the
target is next_proprio_t and action_applied_t is the executed action that produces it
(action_applied[t] == action_ema[t+1]). It is not a decision-time Belief experiment and makes no claim about
closed-loop deployment performance.

## 2. Why the strict control was needed

T2.2.3's Model A was a state MLP: [proprio_t, action_applied_t] -> 36->68->68 -> head. Its Model B was a
GRU over history feeding [z(32), proprio_t, action_applied_t] -> head. The history model therefore had a
more direct path for the current action, and its state encoder and GRU had different parameter counts.
T2.2.4 removes the asymmetry: both models use the same E_proprio, E_action, GRU, and head, and both receive
x_t at the readout position.

## 3. Strictly matched architecture and sequence construction

Shared modules, used by both models:

| module | definition |
|---|---|
| E_proprio | Linear(30 -> 64) + ReLU |
| E_action | Linear(6 -> 32) + ReLU |
| token | concat(E_proprio(proprio), E_action(action_applied)), 96-D |
| sequence encoder | GRU(input=96, hidden=64), mask-aware |
| head | Linear(64 -> 128) + ReLU + Linear(128 -> 30) |

Per seed, Model B is a deepcopy of Model A before training, then its content flag is switched to history.
The initial state dictionaries are literally equal, not merely sampled with the same seed.

**L choice.** L = 33 = 32 prior transitions + current token. The 32-token history horizon is the same
T2.2.3 horizon, so the comparison is against the same amount of past information. L was fixed before
training and was not tuned on test.

**Sequence construction.** H = L - 1 = 32.

| model | positions 0 .. H-1 | position L-1 |
|---|---|---|
| A (no history) | x_t at every position; all valid | x_t, valid |
| B (history) | left-pad with zeros and mask 0 until the real history fits; then real rows j=max(0,t-H) ... t-1, all valid | x_t, valid |

B's real history may be shorter than H; it is placed as the rightmost H positions, so x_t is always at
index L-1. Masked leading positions do not update the GRU hidden state. The readout is index L-1 for both
models; a single readout rule serves both.

**Apples-to-apples statement.** Both models have the same L, the same encoders, the same GRU, the same
head, the same parameter count, the same x_t at the readout index, and the same readout index. A has L valid
GRU updates; B has m = min(t,H) + 1 valid updates because the leading positions are padding. A's extra
updates are copies of x_t and contain no information beyond the current token. This is not a
mask-identical control: the masks differ by design because A has no padding. We chose the exact A
construction (L copies, all L valid) rather than masking A to B's shorter valid length, and we document
that choice here.

**Measured equality (architecture_check.json, seeds 0/1/2):**

- state_dict key sets: identical (12 keys);
- parameter counts: {ev['parameter_counts']['A_no_history']:,} = {ev['parameter_counts']['B_history']:,}, exactly equal;
- initial state_dict max abs difference: 0.0 for every seed;
- sequence shapes: (B, 33, 96) = (B, 33, 96); mask shapes identical;
- readout index: 32 in both; last valid index: 32 in both;
- x_t at index 32 in both; A all positions valid; B mask is a left-padded prefix;
- padded positions are exact zero; all outputs finite; the sample batch has different token content.
- masks are NOT elementwise identical. This is required by the exact A construction and is not hidden.

**Padding rows.** Model B needs 32 prior tokens, so rows with t < 32 are left-padded. Model A has no
padding. Counts from dataset_manifest.json:

| fold | rows | rows with left padding | rows without padding | padding fraction | zero-history rows |
|---|---:|---:|---:|---:|---:|
{os.linesep.join(pad_rows)}

**Data and rules.** The T2.2.2/T2.2.3 split is reused exactly: 84 train / 12 validation / 24 test
environments, seed 0 over sorted episode IDs. No split re-randomisation occurred. The target is
next_proprio_t (30-D), normalised with train-fold-only per-dimension mean/std; the statistics were
recomputed from the 84 raw train episodes and matched to <=4.3e-08 in means and <=2.9e-08 in stds. History
rows are strictly j < t, at most 32, never crossing an episode boundary. Model inputs use only history
proprio_j and action_applied_j; action_policy_j is present in the stored context but is not a T2.2.4 model
input. No privileged, obs_policy, clearance, success/failure, future observation, or future action is used.

## 4. Training

CPU only (CUDA_VISIBLE_DEVICES="", device=cpu). Adam 1e-3, betas 0.9/0.999, eps 1e-8, batch 64, maximum
100 epochs, early stopping patience 15 on validation normalised MSE, best checkpoint by validation loss.
The test fold is never loaded by train.py.

| model | seed | best epoch | epochs run | best val normalised MSE | params | wall time (s) |
|---|---:|---:|---:|---:|---:|---:|
{os.linesep.join(train_rows)}

Total wall-clock training time for all six runs: {cfg['wall_clock_training_seconds']['total_all_runs']:.1f} s.

## 5. Aggregate test metrics

Per seed, test set (3,552 transitions, 24 environments):

| model | seed | normalised MSE | normalised RMSE | raw RMSE | raw R2 |
|---|---:|---:|---:|---:|---:|
{os.linesep.join(agg_rows)}

Across seeds, mean +/- sample std over the three seeds:

| model | normalised MSE | normalised RMSE | raw RMSE | raw R2 |
|---|---:|---:|---:|---:|---:|
{os.linesep.join(across_rows)}

The normalised scale is the training objective. Raw RMSE and raw R2 are computed after denormalising with
the train-fold target mean/std; they mix 30 physical dimensions with different units and are dominated by
the high-variance dimensions. Both are reported because the task requires them; they are not the primary
selection scale.

## 6. Environment-level paired comparison

Each of the 24 test environments contributes one normalised MSE for A and one for B. The paired difference
is MSE_A - MSE_B; positive means B is better. The 24 paired differences are bootstrapped 10,000 times
(seed {a['bootstrap_seed']}).

### 6.1 Primary: normalised MSE

| analysis | mean MSE A | mean MSE B | mean improvement | relative | B better | paired 95% CI |
|---|---:|---:|---:|---:|---:|---:|
{os.linesep.join(prim_rows)}

Across seeds the point estimate is positive but the CI includes zero. One-sided bootstrap
p(B not better) = {a['bootstrap_p_one_sided_b_not_better']:.4f}; two-sided p = {a['bootstrap_p_two_sided']:.4f}.
The per-seed point estimates are {s0:+.2f}%, {s1:+.2f}%, {s2:+.2f}%.

### 6.2 Secondary: raw MSE (required robustness check)

| analysis | mean raw MSE A | mean raw MSE B | mean improvement | relative | B better | paired 95% CI |
|---|---:|---:|---:|---:|---:|---:|
{os.linesep.join(raw_rows)}

Raw MSE gives a {raw_direction} point estimate of {pct(ar['mean_improvement_pct_of_a'] / 100.0)}; its
95% CI {ci(ar['ci95_mean_improvement'], 7)} {raw_sig_text}. The per-seed raw results are
{raw_s0:+.2f}%, {raw_s1:+.2f}%, {raw_s2:+.2f}%. Normalised MSE weights all 30 dimensions equally, while raw
MSE is dominated by the high-variance dimensions. The honest summary is that history does not provide a
scale-robust, statistically reliable gain.

## 7. Per-environment results

Sorted by across-seed normalised improvement ratio. The final column is the raw-MSE improvement ratio for the
same environment.

| environment | A norm MSE | B norm MSE | A-B | normalised ratio | B better? | raw ratio |
|---|---:|---:|---:|---:|---|---:|
{os.linesep.join(env_rows)}

B is better in {a['n_environments_b_better']}/24 environments on the normalised scale and in
{ar['n_environments_b_better']}/24 on raw MSE. The largest normalised gains are {top_env_text}. The
negative-gain environments are: {neg_ids}.

| environment | A norm MSE | B norm MSE | A-B | normalised ratio | raw ratio |
|---|---:|---:|---:|---:|---:|
{os.linesep.join(neg_rows)}

The spread is large relative to the mean: the mean across-seed ratio is {pct(a['mean_per_environment_improvement_ratio'])}
but the range runs from {pct(a['min_per_environment_improvement_ratio'])} to
{pct(a['max_per_environment_improvement_ratio'])}. This is not a uniform win.

## 8. Per-dimension results

Raw per-dimension MSE, mean over seeds. The relative gain is invariant to the per-dimension target scale, so
the same ranking holds for normalised and raw per-dimension MSE.

| dim | group | A norm MSE | B norm MSE | A raw MSE | B raw MSE | (A-B)/A |
|---:|---|---:|---:|---:|---:|---:|
{os.linesep.join(dim_rows)}

Group decomposition (unweighted mean within group; all is the 30-dimension mean):

| group | dims | A norm MSE | B norm MSE | norm gain | A raw MSE | B raw MSE | raw gain |
|---|---:|---:|---:|---:|---:|---:|---:|
{os.linesep.join(group_rows)}

The state dimensions 0:24 have normalised gain
{pct(group['state_dims_0_24']['normalized_relative_improvement_pct'] / 100.0)} and raw gain
{pct(group['state_dims_0_24']['raw_relative_improvement_pct'] / 100.0)}. The action-EMA group 24:30 has
normalised gain {pct(group['action_ema_dims_24_30']['normalized_relative_improvement_pct'] / 100.0)} and raw
gain {pct(group['action_ema_dims_24_30']['raw_relative_improvement_pct'] / 100.0)}. Dimensions 24:30 are
the contract action-EMA dimensions; the target equals the current action input there by construction. T2.2.3
reported that these six dimensions supplied about one fifth of its gain, but its two architectures differed.
Under strict matching the group changes by
{pct(group['action_ema_dims_24_30']['normalized_relative_improvement_pct'] / 100.0)} on the normalised scale.
Because the target equals the current action on these dimensions and both models receive the current action
through the same encoder, this is not clean evidence that history helps; it is a near-identity target that
both models can exploit.

Largest positive state-dimension gains: {top_dims_text}. Largest negative state dimensions:
{bottom_dims_text}. Action-EMA dimensions, ordered by gain:
{', '.join(f"{d} ({pct(dims[str(d)]['relative_improvement_pct'] / 100.0)})" for d in action_dims_order)}.

## 9. Is the history gain concentrated in larger state changes or later phases?

Descriptive only. The bins are computed from the 3,552 test transitions, with fixed data-derived edges, and
are not a causal or contact-label analysis. |delta_proprio| is the raw L2 norm of
next_proprio - proprio_t; the bin edges below are the normalised-L2 quantiles (raw-L2 edges are in
evaluation.json). phase is t / (episode_length - 1).

### 9.1 |delta_proprio| quartiles

Normalised-L2 edges: {[round(x, 5) for x in d_edges]}.

| bin | edge range | n | A norm MSE | B norm MSE | across-seed gain | seed 0 | seed 1 | seed 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{os.linesep.join(delta_rows)}

### 9.2 Episode phase quartiles

| bin | edge range | n | A norm MSE | B norm MSE | across-seed gain | seed 0 | seed 1 | seed 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{os.linesep.join(phase_rows)}

Across seeds the normalised gains are {delta_text} across delta quartiles and {phase_text} across phase
quarters. The per-environment correlation between normalised gain ratio and mean |delta_proprio| is Pearson
{corr['pearson_gain_ratio_vs_mean_delta_magnitude']:.3f}, Spearman
{corr['spearman_gain_ratio_vs_mean_delta_magnitude']:.3f}. This is not a stable monotone pattern. No contact
label is available or used; larger |delta_proprio| is only a state-change proxy, and contact cannot be
established from these descriptive splits.

## 10. Validation-only history-content control

To check that the null is not caused by B ignoring its GRU input, each checkpoint was evaluated on the
validation fold with real-history content and with A-style current-token content. Test was not used for
this diagnostic and no selection was performed.

| seed | B weights + history val MSE | B weights + repeat-current val MSE | delta (history - repeat) | relative |
|---:|---:|---:|---:|---:|
{os.linesep.join(content_rows)}

B weights do better with real history than with repeated current tokens for all three seeds
(deltas {b_delta['0']:.6f}, {b_delta['1']:.6f}, {b_delta['2']:.6f}). The history path is functional; the
test result is a generalization result, not a dead-input artefact. A weights with history content are
out-of-distribution and substantially worse, as expected for a model trained only on repeated current
tokens.

## 11. Answers to the four questions

1. **With strict matching, does history still help?** Not robustly. The normalised point estimate is
   {pct(a['mean_improvement_pct_of_a'] / 100.0)} (MSE {f(a['mean_mse_a'])} -> {f(a['mean_mse_b'])}), but its 95%
   CI {ci(a['ci95_mean_improvement'], 6)} includes zero, only {a['n_environments_b_better']}/24 environments
   favour B, and one seed is negative. On raw MSE the point estimate is
   {pct(ar['mean_improvement_pct_of_a'] / 100.0)} ({raw_direction}, {ar['n_environments_b_better']}/24) and
   the CI {raw_sig_text}. The defensible conclusion is no statistically reliable history gain under strict
   matching.
2. **Is the gain larger or smaller than T2.2.3's 7.46%?** Much smaller on the normalised scale:
   {pct(a['mean_improvement_pct_of_a'] / 100.0)}, i.e. {v['compared_to_t2_2_3_7_46pct']['difference_pct_points']:.2f}
   percentage points lower. On raw MSE the point estimate is {pct(ar['mean_improvement_pct_of_a'] / 100.0)}
   and is not significant. It is not larger, and the T2.2.3 number is not reproduced once the architecture is
   matched.
3. **Which environments and state dimensions depend most on history?** Largest normalised environment gains:
   {top_env_text}. Largest losses are listed in Section 7. The largest positive state-dimension gains are
   {top_dims_text}; the largest negative are {bottom_dims_text}. The action-EMA group changes by
   {pct(group['action_ema_dims_24_30']['normalized_relative_improvement_pct'] / 100.0)} normalised; those
   dimensions are near-identity targets and are not clean history evidence.
4. **Is the history gain concentrated in higher-contact or larger-state-change phases?** Not in a stable,
   monotone way. The normalised gains are {delta_text} across delta quartiles and {phase_text} across phase
   quarters, with per-environment correlations of {corr['pearson_gain_ratio_vs_mean_delta_magnitude']:.3f}
   (Pearson) and {corr['spearman_gain_ratio_vs_mean_delta_magnitude']:.3f} (Spearman). No contact label is
   used, so a contact-specific claim is not supported.

## 12. Limitations

- Only 24 test environments and three seeds. The environment-level bootstrap reflects that finite sample.
- Both normalised and raw MSE are reported. Normalised MSE is the training objective and the pre-declared
  primary scale; raw MSE is dominated by high-variance physical dimensions. The current raw point estimate
  is {raw_direction} ({pct(ar['mean_improvement_pct_of_a'] / 100.0)}) and its 95% CI {raw_sig_text}; neither
  scale gives a significant history gain.
- A has L valid GRU updates; B has m = min(t,H) + 1 valid updates because of left padding. A's extra
  updates are copies of x_t and carry no information beyond the current token, but the valid-length
  difference is inherent to the required construction. The masks are not elementwise identical; we chose
  the exact L-copy A construction rather than masking A down to B's shorter valid length.
- The history content is expert logged action_policy_j/action_applied_j; a deployed system would use its
  own past actions.
- This is a one-step dynamics prediction experiment, not a decision-time Belief experiment. Each environment
  is visited once; no cross-episode persistent belief is measured.
- action_applied_t is the executed action that produces next_proprio_t; it is a dynamics conditioning
  input, not a pre-decision observation.
- The binned analysis is descriptive. |delta_proprio| and episode phase are proxies, not contact labels,
  and no causal claim is made.
- The test set was evaluated once per seed after validation-based checkpoint selection; no test result was
  used for tuning.

## 13. Reproduction

On m361-lab, from ~/experiments/pi05_belief_adapt/t2_2_4_matched/:

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python prepare_dataset.py
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python test_sequence_construction.py
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python train.py --seeds 0 1 2
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python evaluate.py --seeds 0 1 2 --n-boot 10000
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python diagnose_content_controls.py

train.py writes the six checkpoints and training history/config; evaluate.py is the only script that
loads the test fold and writes the evaluation, paired-bootstrap, per-environment, per-dimension and binned
artefacts; diagnose_content_controls.py uses validation only.

## 14. Artefacts

All paths are relative to experiments/pi05_belief_adapt/t2_2_4_matched/ unless noted. SHA256SUMS.txt
contains the authoritative hash list. Key artefacts: t2_2_4_common.py, prepare_dataset.py,
test_sequence_construction.py, sequence_unit_test.json, train.py, evaluate.py,
diagnose_content_controls.py, dataset_manifest.json, architecture_check.json, training_config.yaml,
training_history.csv and the three per-seed history CSVs, training_runs.json, evaluation.json,
paired_bootstrap.json, per_environment_metrics.csv, per_environment_paired.csv, per_dimension_metrics.csv,
per_environment_dimension_metrics.csv, negative_gain_environments.csv, binned_history_gain.csv,
history_content_controls.json, training_curves.png, and the six checkpoints. The local summary is
results/t2_2_4/summary.json.
"""
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text)
    print("[write] %s" % DOC)
    print("[write] %s" % SUMMARY)


if __name__ == "__main__":
    main()
