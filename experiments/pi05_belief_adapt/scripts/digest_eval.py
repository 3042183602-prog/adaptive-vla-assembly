import json
p = "/home/student4/experiments/pi05_belief_adapt/results/eval_a0_a1.json"
d = json.load(open(p))
print("frames", d["n_frames_evaluated"], "ckpt step", d["checkpoint"]["step"])
for k in ("A0", "A1", "baseline"):
    m = d["metrics"][k]
    print("---", k)
    print("  mae_overall", round(m["mae_overall_physical"], 6), "rmse_overall", round(m["rmse_overall_physical"], 6))
    print("  per_dim_mae", [round(x, 5) for x in m["per_dim_mae_physical"]])
    print("  per_dim_rmse", [round(x, 5) for x in m["per_dim_rmse_physical"]])
    print("  out_of_range", round(m["frac_outside_train_q01_q99"], 4),
          [round(x, 3) for x in m["frac_outside_train_q01_q99_per_dim"]])
    print("  smooth", round(m["smoothness_mean_abs_delta"], 5), "expert_smooth",
          round(m["expert_smoothness_mean_abs_delta"], 5))
    print("  nan/inf", m["has_nan"], m["has_inf"])
    print("  per_dim_mean", [round(x, 4) for x in m["per_dim_mean"]])
    print("  per_dim_std", [round(x, 4) for x in m["per_dim_std"]])
print("rel_improve_overall", d["relative_improvement_A1_vs_A0_overall"])
print("rel_improve_per_dim", [round(x, 4) for x in d["relative_improvement_A1_vs_A0_per_dim"]])
print("rel_vs_baseline", d["relative_improvement_A1_vs_baseline_overall"],
      "A0_vs_baseline", round(d["metrics"]["A0"]["mae_overall_physical"] / d["metrics"]["baseline"]["mae_overall_physical"] - 1, 4))
print("corr_A0_A1", d["model_agreement_correlation_A0_A1"])
print("latency", json.dumps(d["latency"]))
print("memory", json.dumps(d["memory"]))
print("chunk_mae_A0", [round(x, 4) for x in d["metrics"]["A0"]["chunk_mae_physical"]])
print("chunk_mae_A1", [round(x, 4) for x in d["metrics"]["A1"]["chunk_mae_physical"]])
print("chunk_mae_BL", [round(x, 4) for x in d["metrics"]["baseline"]["chunk_mae_physical"]])
