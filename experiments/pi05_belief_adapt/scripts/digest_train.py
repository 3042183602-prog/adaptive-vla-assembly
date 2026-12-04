import json
p = "/home/student4/experiments/pi05_belief_adapt/results/train_metrics_lora_a1.jsonl"
rows = [json.loads(l) for l in open(p) if l.strip()]
init = [r for r in rows if r.get("phase") == "init"]
val = [r for r in rows if r.get("phase") == "val"]
tr = [r for r in rows if r.get("phase") == "train"]
print("VAL CURVE:", [(r["step"], round(r["val_loss"], 6)) for r in init + val])
sel = [r for r in tr if r["step"] in (0, 100, 250, 500, 750, 1000, 1500, 2000, 2500, 2999)]
print("TRAIN LOSS:", [(r["step"], round(r["loss"], 5)) for r in sel])
st = sorted(r["step_time_s"] for r in tr[5:])
print("STEP TIME median/min/max:", round(st[len(st)//2], 4), round(st[0], 3), round(st[-1], 3))
print("GPU util median", sorted(r.get("gpu_util_pct", 0) for r in tr)[len(tr)//2],
      "max mem MiB", max(r.get("gpu_mem_mib", 0) for r in tr))
print("n rows", len(rows), "n val", len(val), "n train logs", len(tr))
print("final lr", tr[-1]["lr"], "min train loss", min(r["loss"] for r in tr))
