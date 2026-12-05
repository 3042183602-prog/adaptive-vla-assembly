import json
hv = json.load(open("/home/student4/experiments/pi05_belief_adapt/t2_0/results/history_value.json"))
print("%-24s %7s %7s %7s %7s" % ("cell", "C", "D", "D-C", "C>0.1?"))
rows=[]
for t0 in (0,30,60):
    for tgt in ("realised_tilt_deg","offset_dir_cos","offset_dir_sin","offset_mag_mm"):
        c = hv["results"]["t0=%d|C|%s" % (t0,tgt)]["test_r2"]
        d = hv["results"]["t0=%d|D|%s" % (t0,tgt)]["test_r2"]
        rows.append((t0,tgt,c,d))
        print("%-24s %7.4f %7.4f %7.4f   %s" % ("%s@%d"%(tgt,t0), c, d, d-c, c>0.1))
import numpy as np
dc = np.array([r[3]-r[2] for r in rows]); cc = np.array([r[2] for r in rows])
print("max D-C:", round(dc.max(),5), "min D-C:", round(dc.min(),5))
print("cells with D-C>0:", int((dc>0).sum()), "of", len(dc))
print("cells with D-C>0.01:", int((dc>0.01).sum()))
info = np.array([abs(r[2])>0.1 for r in rows])
print("informative cells (|C|>0.1):", int(info.sum()), "of which D-C>0:", int((dc[info]>0).sum()), "D-C values:", [round(x,4) for x in dc[info]])
