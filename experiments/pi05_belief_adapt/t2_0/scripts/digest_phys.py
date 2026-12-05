import json
d = json.load(open("/home/student4/experiments/pi05_belief_adapt/t2_0/results/physics_outcome.json"))
print("TILT:", json.dumps(d["outcome_vs_tilt"], indent=1)[:1500])
print("SEP:", json.dumps(d["outcome_separation"], indent=1)[:1200])
print("MODEL:", json.dumps(d["outcome_model_physics"], indent=1)[:900])
