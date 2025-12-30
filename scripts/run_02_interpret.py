# scripts/run_03_interpret.py
import os, sys, pandas as pd, matplotlib.pyplot as plt

# repo path for Spyder
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..", "src")))


from pyess.interpret import USCSParams, interpret_hsu_uscs_one_well

# Input sampled logs (your CSV with columns: well,x_m,y_m,depth_m,decimal,mm,desc,uscs,fac_truth)
SAMPLED = "sampled_logs.csv"
OUTHSU  = "interpreted_hsu.csv"

p = USCSParams(dz_m=1.0, min_thick_m=1.0, mudplug_min_m=2.0, pb_min_m=1.0)

logs = pd.read_csv(SAMPLED)
pieces = []
for w, g in logs.groupby('well'):
    hsus = interpret_hsu_uscs_one_well(g, p)
    if len(hsus): pieces.append(hsus)
out = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
out.to_csv(OUTHSU, index=False)
print(f"Wrote: {OUTHSU}  (rows={len(out)})")
