# scripts/run_02_pickboundaries.py
import os
import pandas as pd
import matplotlib.pyplot as plt

# make sure src is on path if running in Spyder
import sys
sys.path.insert(0, os.path.abspath(os.path.join(__file__, "..", "..", "src")))

from pyess.pick import PickParams, pick_all_boundaries_from_csv
from pyess.plotting import plot_mm_with_picks_df

# If you want to point at the uploaded file:
# SAMPLED = r"/mnt/data/sampled_logs.csv"
# Otherwise, your repo output:
SAMPLED = "sampled_logs.csv"
OUTSEQ  = "sampled_sequences.csv"

# 1) Pick sequences on mm logs (using your columns)
params = PickParams(
    smooth_win_m= 3,       # median smooth window (m)
    min_seg_m = 0.5 ,      # minimum sequence thickness (m)
    merge_gap_m= 1,       # merge boundaries closer than this (m)
    min_prom_log= 0,      # min prominence in log10(mm) (~~ 1.6× linear)
)
seqs = pick_all_boundaries_from_csv(SAMPLED, OUTSEQ, params)
print(f"Picked {len(seqs)} sequences across {seqs['well'].nunique() if len(seqs) else 0} wells")
print(f"Wrote: {OUTSEQ}")

# 2) QA plots for a few wells
logs = pd.read_csv(SAMPLED)
wells = sorted(logs['well'].unique())
fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(10, 7), constrained_layout=True)
axes = axes.ravel()
for ax, w in zip(axes, wells):
    plot_mm_with_picks_df(logs[logs['well'] == w], seqs, ax=ax, title=f"Well {w}")
for ax in axes[len(wells):]:
    ax.axis('off')
plt.show()
