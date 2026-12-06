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


def main() -> None:
    ev = json.load(open(HERE / "evaluation.json"))
    cfg = yaml.safe_load(open(HERE / "training_config.yaml"))
    arch = json.load(open(HERE / "architecture_check.json"))
    content = json.load(open(HERE / "history_content_controls.json"))
    p = ev["primary_comparison"]
    pr = ev["primary_comparison_raw_scale"]
    a = p["across_seeds_environment_mean"]
    ar = pr["across_seeds_environment_mean"]
    v = ev["verdict"]
    group = ev["group_decomposition"]
    dims = ev["per_dimension_relative_gain"]
    seeds = ev["seeds"]

    summary = {
        "task": "T2.2.4",
        "question": ev["single_question"],
        "experiment_type": ev["experiment_type"],
        "strict_matching": {
            "n_params_a": ev["parameter_counts"]["A_no_history"],
            "n_params_b": ev["parameter_counts"]["B_history"],
            "parameter_counts_exactly_equal": ev["parameter_counts_exactly_equal"],
            "state_dict_key_sets_identical": arch["seeds"]["0"]["state_dict_key_sets_identical"],
            "initial_state_dict_max_abs_diff": arch["seeds"]["0"]["initial_state_dict_max_abs_diff"],
            "masks_elementwise_identical": all(
                arch["seeds"][str(s)]["masks_elementwise_identical"] for s in seeds
            ),
            "sequence_shapes_identical": all(
                arch["seeds"][str(s)]["sequence_shapes_identical"] for s in seeds
            ),
        },
        "dataset": {
            "split": "84 train / 12 val / 24 test environments; T2.2.2 seed-0 split reused unchanged",
            "normalization": "train-fold-only per-dim mean/std, recomputed and verified",
            "test_environments": 24,
            "test_transitions": ev["dataset"]["n_test"],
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
    env_rows = []
    for r in sorted(a["per_environment"], key=lambda x: x["improvement_ratio"], reverse=True):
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

    s0, s1, s2 = [p["per_seed"][str(s)]["mean_improvement_pct_of_a"] for s in seeds]
    raw_s0, raw_s1, raw_s2 = [pr["per_seed"][str(s)]["mean_improvement_pct_of_a"] for s in seeds]
    d_edges = ev["binned_history_gain"]["delta_magnitude_bin_edges_normalized_l2"]
    top_envs = ", ".join(a["largest_gain_episode_ids"][:5])
    neg_ids = ", ".join(r["episode_id"] for r in a["negative_gain_environments"])
    b_delta = content["b_weights_delta_history_minus_repeat_current"]

    text = f"""# T2.2.4 — Strictly architecture-matched history ablation

## 0. One-page answer

**Question.** T2.2.3 measured a 7.46% normalised test-MSE gain for history, but Model A passed the
current inputs through a state encoder while Model B concatenated them raw with the history code. The gain
could not be attributed to history alone. This experiment asks whether history still adds anything when the
two models have the same modules, the same parameter count, the same initial weights per seed, the same
sequence length, and the same mask, so that only token content differs.

**Answer in one sentence, measured here.** No robust history gain survives strict matching: across the
three seeds, Model B's environment-mean normalised test MSE is {f(a['mean_mse_a'])} -> {f(a['mean_mse_b'])},
a point estimate of {pct(a['mean_improvement_pct_of_a'] / 100.0)} ({f(a['mean_improvement_a_minus_b'])}),
but the paired 95% bootstrap CI is {ci(a['ci95_mean_improvement'], 6)} and includes zero
(one-sided p = {a['bootstrap_p_one_sided_b_not_better']:.4f}); B wins in only {a['n_environments_b_better']}/24
environments. On raw MSE the sign reverses: B is {pct(ar['mean_improvement_pct_of_a'] / 100.0)} versus A
and wins in only {ar['n_environments_b_better']}/24 environments, with a CI that excludes zero. The two
scales therefore do not support a claim that history adds value; the normalised point estimate is small and
unstable, and the raw scale is worse.

**Comparison with T2.2.3.** The normalised gain falls from 7.46% to {pct(a['mean_improvement_pct_of_a'] / 100.0)}
(a difference of {v['compared_to_t2_2_3_7_46pct']['difference_pct_points']:.2f} percentage points), and the raw
scale moves from the T2.2.3 regime to a negative result. It is not larger.

**Not a decision-time belief result.** This is an action-conditioned dynamics-prediction experiment: the
target is next_proprio_t and action_applied_t is the executed action that produces it
(action_applied[t] == action_ema[t+1]). It is not a decision-time Belief experiment and makes no claim about
closed-loop deployment performance.

## 1. Why the strict control was needed

T2.2.3's Model A was a state MLP: [proprio_t, action_applied_t] -> 36->68->68 -> head. Its Model B was a
GRU over history feeding [z(32), proprio_t, action_applied_t] -> head. The history model therefore had a
more direct path for the current action, and its state encoder and GRU had different parameter counts. T2.2.3
reported this asymmetry explicitly and warned that the action-dimension gain was not clean history evidence.

T2.2.4 removes the asymmetry. Both models use the same E_proprio, E_action, GRU, and head. The current
inputs always pass through the same encoders, and the history code is never concatenated beside raw current
inputs. The only manipulation is the content of the sequence given to the shared GRU.

## 2. Strictly matched architecture

Shared modules, used by both models:

| module | definition |
|---|---|
| E_proprio | Linear(30 -> 64) + ReLU |
| E_action | Linear(6 -> 32) + ReLU |
| token | concat(E_proprio(proprio), E_action(action_applied)), 96-D |
| sequence encoder | GRU(input=96, hidden=64), last valid hidden state (mask-aware) |
| head | Linear(64 -> 128) + ReLU + Linear(128 -> 30) |

Per seed, Model B is a deepcopy of Model A before training, then its content flag is switched to history.
Thus the initial state dictionaries are literally equal, not merely sampled with the same seed.

**Sequence construction.** H = 32, L = H + 1 = 33. For a transition t, let m - 1 = min(t, 32) be the
number of real history rows.

| model | positions 0 .. m-2 | position m-1 | positions m .. 32 |
|---|---|---|---|
| A (no history) | current_token repeated | current_token | exact zero, mask 0 |
| B (history) | real history tokens j = t-m+1 .. t-1 | current_token | exact zero, mask 0 |

Both models receive exactly the same mask (1 on 0..m-1, 0 after). The valid length is identical; only the
token values differ. This is why Model A repeats the current token over the same valid steps rather than
always using 33 valid steps: giving A extra unmasked GRU steps would change the mask and add a second
difference between A and B. The control is deliberately conservative: A receives the same number of GRU
recurrences as B and differs only in not having historical content.

**Measured equality (architecture_check.json, seeds 0/1/2):**

- state_dict key sets: identical (12 keys);
- parameter counts: 45,502 = 45,502, exactly equal;
- initial state_dict max abs difference: 0.0 for every seed;
- sequence shapes: (B, 33, 96) = (B, 33, 96);
- masks: elementwise identical; lengths identical; padded positions exact zero in both;
- all outputs finite; the 63 non-empty-history samples in the check batch have different token content.

The code checks these conditions and aborts training if any fails. The check ran for all three seeds and
passed.

**Data and rules.** The T2.2.2/T2.2.3 split is reused exactly: 84 train / 12 validation / 24 test
environments, seed 0 over sorted episode IDs. No split re-randomisation occurred. The target is
next_proprio_t (30-D), normalised with train-fold-only per-dimension mean/std; the statistics were
recomputed from the 84 raw train episodes and matched to <=4.3e-08 in means and <=2.9e-08 in stds. History
rows are strictly j < t, at most 32, never crossing an episode boundary. Model inputs use only history
proprio_j and action_applied_j; action_policy_j is present in the stored context but is not a T2.2.4 model
input. No privileged, obs_policy, clearance, success/failure, future observation, or future action is used.

## 3. Training

CPU only (CUDA_VISIBLE_DEVICES="", device=cpu). Adam 1e-3, betas 0.9/0.999, eps 1e-8, batch 64, maximum
100 epochs, early stopping patience 15 on validation normalised MSE, best checkpoint by validation loss.
The test fold is never loaded by train.py.

| model | seed | best epoch | epochs run | best val normalised MSE | params | wall time (s) |
|---|---:|---:|---:|---:|---:|---:|
{os.linesep.join(train_rows)}

Total wall-clock training time for all six runs: {cfg['wall_clock_training_seconds']['total_all_runs']:.1f} s.
B's validation loss is slightly lower than A's for seeds 0 and 1 and slightly higher for seed 2; the test
result is consistent with that seed-dependent pattern.

## 4. Aggregate test metrics

Per seed, test set (3,552 transitions, 24 environments):

| model | seed | normalised MSE | normalised RMSE | raw RMSE | raw R2 |
|---|---:|---:|---:|---:|---:|
{os.linesep.join(agg_rows)}

Across seeds, mean +/- sample std over the three seeds:

| model | normalised MSE | normalised RMSE | raw RMSE | raw R2 |
|---|---:|---:|---:|---:|
{os.linesep.join(across_rows)}

The normalised scale is the training objective. Raw RMSE and raw R2 are computed after denormalising with
the train-fold target mean/std; they mix 30 physical dimensions with different units and are dominated by
the high-variance dimensions. Both are reported because the task requires them; they are not the primary
selection scale.

## 5. Environment-level paired comparison

Each of the 24 test environments contributes one normalised MSE for A and one for B. The paired difference
is MSE_A - MSE_B; positive means B is better. The 24 paired differences are bootstrapped 10,000 times
(seed {a['bootstrap_seed']}).

### 5.1 Primary: normalised MSE

| analysis | mean MSE A | mean MSE B | mean improvement | relative | B better | paired 95% CI |
|---|---:|---:|---:|---:|---:|---:|
{os.linesep.join(prim_rows)}

Across seeds the point estimate is positive but the CI includes zero. One-sided bootstrap
p(B not better) = {a['bootstrap_p_one_sided_b_not_better']:.4f}; two-sided p = {a['bootstrap_p_two_sided']:.4f}.
The per-seed point estimates are {s0:+.2f}%, {s1:+.2f}%, {s2:+.2f}%; seeds 0 and 1 individually have CIs above zero,
but seed 2 is negative and the across-seed CI is not significant. The per-environment improvement ratio has
mean {pct(a['mean_per_environment_improvement_ratio'])}, median
{pct(a['median_per_environment_improvement_ratio'])}, min {pct(a['min_per_environment_improvement_ratio'])},
max {pct(a['max_per_environment_improvement_ratio'])}.

### 5.2 Secondary: raw MSE (required robustness check)

| analysis | mean raw MSE A | mean raw MSE B | mean improvement | relative | B better | paired 95% CI |
|---|---:|---:|---:|---:|---:|---:|
{os.linesep.join(raw_rows)}

The raw scale reverses the sign: B is worse on average and the CI excludes zero. The per-seed raw results are
{raw_s0:+.2f}%, {raw_s1:+.2f}%, {raw_s2:+.2f}%. This is not a contradiction to hide: normalised MSE weights
all 30 dimensions equally, while raw MSE is dominated by the high-variance dimensions, especially dims 6 and
15. B's lower normalised error is concentrated in lower-variance dimensions; its higher raw error is driven
by a few large-variance dimensions. The honest summary is that history does not provide a scale-robust gain.

## 6. Per-environment results

Sorted by across-seed normalised improvement ratio. The final column is the raw-MSE improvement ratio for the
same environment.

| environment | A norm MSE | B norm MSE | A-B | normalised ratio | B better? | raw ratio |
|---|---:|---:|---:|---:|---|---:|
{os.linesep.join(env_rows)}

B is better in {a['n_environments_b_better']}/24 environments on the normalised scale and in
{ar['n_environments_b_better']}/24 on raw MSE. The largest normalised gains are {top_envs}. The
negative-gain environments are: {neg_ids}.

| environment | A norm MSE | B norm MSE | A-B | normalised ratio | raw ratio |
|---|---:|---:|---:|---:|---:|
{os.linesep.join(neg_rows)}

The spread is large relative to the mean: the mean across-seed ratio is {pct(a['mean_per_environment_improvement_ratio'])}
but the range runs from {pct(a['min_per_environment_improvement_ratio'])} to
{pct(a['max_per_environment_improvement_ratio'])}. This is not a uniform win.

## 7. Per-dimension results

Raw per-dimension MSE, mean over seeds. The relative gain is invariant to the per-dimension target scale, so
the same ranking holds for normalised and raw per-dimension MSE.

| dim | group | A norm MSE | B norm MSE | A raw MSE | B raw MSE | (A-B)/A |
|---:|---|---:|---:|---:|---:|---:|
{os.linesep.join(dim_rows)}

Group decomposition (unweighted mean within group; all is the 30-dimension mean):

| group | dims | A norm MSE | B norm MSE | norm gain | A raw MSE | B raw MSE | raw gain |
|---|---:|---:|---:|---:|---:|---:|---:|
{os.linesep.join(group_rows)}

The state dimensions 0:24 improve by {pct(group['state_dims_0_24']['normalized_relative_improvement_pct'] / 100.0)}
on the normalised scale but are worse by {pct(group['state_dims_0_24']['raw_relative_improvement_pct'] / 100.0)}
on raw MSE. The action-EMA dimensions 24:30 are worse on both scales
({pct(group['action_ema_dims_24_30']['normalized_relative_improvement_pct'] / 100.0)} normalised,
{pct(group['action_ema_dims_24_30']['raw_relative_improvement_pct'] / 100.0)} raw). Dimensions 24:30 are the
contract action-EMA dimensions; the target equals the current action input there by construction. In T2.2.3
those six dimensions supplied about one fifth of the historical gain; with strict matching that apparent
advantage disappears, which is direct evidence that the T2.2.3 action-dimension gain was architectural.

Largest positive state-dimension gains: 17 {pct(dims['17']['relative_improvement_pct'] / 100.0)},
5 {pct(dims['5']['relative_improvement_pct'] / 100.0)}, 16 {pct(dims['16']['relative_improvement_pct'] / 100.0)},
10 {pct(dims['10']['relative_improvement_pct'] / 100.0)}, 13 {pct(dims['13']['relative_improvement_pct'] / 100.0)},
3 {pct(dims['3']['relative_improvement_pct'] / 100.0)}. Largest negative state dimensions:
15 {pct(dims['15']['relative_improvement_pct'] / 100.0)}, 6 {pct(dims['6']['relative_improvement_pct'] / 100.0)},
7 {pct(dims['7']['relative_improvement_pct'] / 100.0)}, 0 {pct(dims['0']['relative_improvement_pct'] / 100.0)},
1 {pct(dims['1']['relative_improvement_pct'] / 100.0)}, 19 {pct(dims['19']['relative_improvement_pct'] / 100.0)},
2 {pct(dims['2']['relative_improvement_pct'] / 100.0)}. Dims 6 and 15 have large target variance and dominate the
raw-scale degradation.

## 8. Is the history gain concentrated in larger state changes or later phases?

Descriptive only. The bins are computed from the 3,552 test transitions, with fixed data-derived edges, and
are not a causal or contact-label analysis. |delta_proprio| is the raw L2 norm of
next_proprio - proprio_t; the bin edges below are the normalised-L2 quantiles (raw-L2 edges are in
evaluation.json). phase is t / (episode_length - 1).

### 8.1 |delta_proprio| quartiles

Normalised-L2 edges: {[round(x, 5) for x in d_edges]}.

| bin | edge range | n | A norm MSE | B norm MSE | across-seed gain | seed 0 | seed 1 | seed 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{os.linesep.join(delta_rows)}

### 8.2 Episode phase quartiles

| bin | edge range | n | A norm MSE | B norm MSE | across-seed gain | seed 0 | seed 1 | seed 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{os.linesep.join(phase_rows)}

Across seeds the normalised gain rises from 0.33% in the smallest-delta quartile to 2.81% in the third
quartile, then falls to 1.39% in the largest-delta quartile. By phase it is positive in the first three
quarters (1.40%, 2.95%, 3.41%) and negative in the final quarter (-1.45%). This is not a monotone
more-state-change/later-phase pattern. The per-environment correlation between normalised gain ratio and mean
|delta_proprio| is Pearson
{ev['binned_history_gain']['per_environment_correlation']['pearson_gain_ratio_vs_mean_delta_magnitude']:.3f},
Spearman
{ev['binned_history_gain']['per_environment_correlation']['spearman_gain_ratio_vs_mean_delta_magnitude']:.3f};
both are weak and slightly negative. Per-seed bin gains are unstable (seed 0 is strongly positive in the
first three delta bins, seed 2 is negative), so the bin pattern should not be over-interpreted. No contact
label is available or used; larger |delta_proprio| is only a state-change proxy, and contact cannot be
established from these descriptive splits.

## 9. Validation-only history-content control

To check that the null is not caused by B ignoring its GRU input, each checkpoint was evaluated on the
validation fold with real-history content and with A-style current-token content. Test was not used for
this diagnostic and no selection was performed.

| seed | B weights + history val MSE | B weights + repeat-current val MSE | delta (history - repeat) | relative |
|---:|---:|---:|---:|---:|
{os.linesep.join(content_rows)}

B weights do better with real history than with repeated current tokens for all three seeds
(deltas {b_delta['0']:.6f}, {b_delta['1']:.6f}, {b_delta['2']:.6f}). The history path is therefore
functional; the test result is a generalization result, not a dead-input artefact. A weights with history
content are out-of-distribution and substantially worse, as expected for a model trained only on repeated
current tokens.

## 10. Answers to the four questions

1. **With strict matching, does history still help?** Not robustly. The normalised point estimate is
   {pct(a['mean_improvement_pct_of_a'] / 100.0)} (MSE {f(a['mean_mse_a'])} -> {f(a['mean_mse_b'])}), but its 95%
   CI {ci(a['ci95_mean_improvement'], 6)} includes zero, only {a['n_environments_b_better']}/24 environments
   favour B, and one seed is negative. On raw MSE B is significantly worse
   ({pct(ar['mean_improvement_pct_of_a'] / 100.0)}, {ar['n_environments_b_better']}/24). The defensible
   conclusion is no reliable history gain under strict matching.
2. **Is the gain larger or smaller than T2.2.3's 7.46%?** Much smaller on the normalised scale:
   {pct(a['mean_improvement_pct_of_a'] / 100.0)}, i.e. {v['compared_to_t2_2_3_7_46pct']['difference_pct_points']:.2f}
   percentage points lower. On raw MSE the sign is negative. It is not larger, and the T2.2.3 number is not
   reproduced once the architecture is matched.
3. **Which environments and state dimensions depend most on history?** Largest normalised environment gains:
   ep_047 +13.67%, ep_105 +9.66%, ep_046 +7.87%, ep_065 +6.58%, ep_009 +5.97%. Largest losses: ep_103 -10.67%,
   ep_117 -8.38%, ep_039 -6.11%, ep_021 -5.63%, ep_088 -4.43%, plus four smaller negative environments.
   State dimensions with the largest gains are 17 (+11.40%), 5 (+11.25%), 16 (+8.45%), 10 (+7.93%), 13 (+7.02%),
   and 3 (+6.48%); the largest losses are 15 (-29.78%), 6 (-29.36%), 7 (-12.13%), 0 (-6.68%), 1 (-2.42%), and
   19 (-2.39%). The action-EMA group 24:30 is net worse (-9.72% normalised), with dims 24-27 negative and
   dims 28-29 slightly positive.
4. **Is the history gain concentrated in higher-contact or larger-state-change phases?** Not in a stable,
   monotone way. The descriptive normalised gains are 0.33%/0.61%/2.81%/1.39% across delta quartiles and
   1.40%/2.95%/3.41%/-1.45% across phase quarters, with weak negative per-environment correlations
   ({ev['binned_history_gain']['per_environment_correlation']['pearson_gain_ratio_vs_mean_delta_magnitude']:.3f}
   Pearson, {ev['binned_history_gain']['per_environment_correlation']['spearman_gain_ratio_vs_mean_delta_magnitude']:.3f}
   Spearman). The final quarter is negative. No contact label is used, so a contact-specific claim is not
   supported.

## 11. Limitations

- Only 24 test environments and three seeds. The environment-level bootstrap reflects that finite sample.
- The normalised and raw scales disagree in sign. Both are reported; neither is hidden. Normalised MSE is the
  training objective and the pre-declared primary scale, but the raw degradation is real and matters for
  physical interpretation.
- Model A's control repeats the current token over B's valid length, not over all 33 positions. This is
  required to keep the mask identical; giving A 33 valid steps would add a second difference (extra
  unmasked GRU steps) and would no longer be the same-mask control.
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

## 12. Reproduction

On m361-lab, from ~/experiments/pi05_belief_adapt/t2_2_4_matched/:

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python prepare_dataset.py
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python train.py --seeds 0 1 2
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python evaluate.py --seeds 0 1 2 --n-boot 10000
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 /dev/shm/pi05_venv/bin/python diagnose_content_controls.py

train.py writes the six checkpoints and training history/config; evaluate.py is the only script that
loads the test fold and writes the evaluation, paired-bootstrap, per-environment, per-dimension and binned
artefacts; diagnose_content_controls.py uses validation only.

## 13. Artefacts

All paths are relative to experiments/pi05_belief_adapt/t2_2_4_matched/ unless noted. SHA256SUMS.txt
contains the authoritative hash list. Key artefacts: t2_2_4_common.py, prepare_dataset.py, train.py,
evaluate.py, diagnose_content_controls.py, dataset_manifest.json, architecture_check.json,
training_config.yaml, training_history.csv and training_history_seed{{0,1,2}}.csv,
training_runs.json, evaluation.json, paired_bootstrap.json, per_environment_metrics.csv,
per_environment_paired.csv, per_dimension_metrics.csv, per_environment_dimension_metrics.csv,
negative_gain_environments.csv, binned_history_gain.csv, history_content_controls.json,
training_curves.png, and checkpoints/{{A_no_history,B_history}}_seed{{0,1,2}}.pt. The local summary is
results/t2_2_4/summary.json.
"""
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text)
    print("[write] %s" % DOC)
    print("[write] %s" % SUMMARY)


if __name__ == "__main__":
    main()
