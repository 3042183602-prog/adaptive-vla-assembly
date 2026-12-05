import json
p = "/home/student4/experiments/pi05_belief_adapt/t2_0/results/env_identity.json"
d = json.load(open(p))
print("EXACT:", json.dumps(d["exact_identity"]))
t = d["tolerance_identity"]
print("TOL min/med offset dist mm:", round(t["min_pairwise_offset_distance_mm"], 4), round(t["median_pairwise_offset_distance_mm"], 4),
      "| min/med tilt diff deg:", round(t["min_pairwise_tilt_difference_deg"], 4), round(t["median_pairwise_tilt_difference_deg"], 4))
print("TOL zero-tolerance pairs:", [c for c in t["curve"] if c["tilt_tol_deg"] == 0.0 and c["offset_tol_mm"] == 0.0])
print("TOL small:", [(c["tilt_tol_deg"], c["offset_tol_mm"], c["n_matched_pairs"]) for c in t["curve"] if (c["tilt_tol_deg"], c["offset_tol_mm"]) in ((0.0,0.005),(0.01,0.005),(0.05,0.01),(0.1,0.05),(0.5,0.25))])
print("CONSISTENCY:", json.dumps(d["consistency"]))
print("SEED:", json.dumps(d["seed_vs_parameters"]))
print("RESET: n_unique", d["reset_independence"]["proprio0_n_unique_rows"], "maxdev", round(d["reset_independence"]["proprio0_max_abs_dev_from_mean"], 4))
print("RESET std[0:8]:", [round(x,5) for x in d["reset_independence"]["proprio0_std_over_episodes"][:8]])
print("HISTORY:", json.dumps(d["history_structure"])[:600])
print("SVF:", json.dumps({k: d["success_vs_failure"][k] for k in ("n_success","n_failure","tilt_success","tilt_failure","scene_seed_overlap")}))
print("CLOSEST:", json.dumps(d["success_vs_failure"]["closest_cross_outcome_pairs"], indent=1)[:700])
nn = d["nearest_neighbour"]
nn.sort(key=lambda r: r["offset_distance_mm"])
print("NN smallest 5:", [(r["episode"], r["nearest_episode"], round(r["offset_distance_mm"],4), round(r["tilt_difference_deg"],4)) for r in nn[:5]])
print("NN tilt-close 5:", [(r["episode"], r["nearest_episode"], round(r["offset_distance_mm"],3), round(r["tilt_difference_deg"],4)) for r in sorted(nn, key=lambda r: r["tilt_difference_deg"])[:5]])
