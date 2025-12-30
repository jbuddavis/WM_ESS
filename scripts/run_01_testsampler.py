# 01_test_sampling.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pyess.sampling import sample_wells
from pyess.plotting import plot_uscs_width_logs

NPZ = "../data/volumes/vol_single.npz"   # produced by your run_00_generate.py

# Ten fixed wells (meters) — reproducible testing points.
# Spread across a 200 x 200 m domain (adjust if your domain differs).
WELLS = [
    (10, 100), (30, 100), (50, 100), (70, 100), (90, 100),
    (110, 100), (130, 100), (150, 100), (170, 100), (190, 100),
]

if __name__ == "__main__":
    # --- Sample wells at 1 m vertical resolution, mode aggregation, with realistic noise ---
    df_logs = sample_wells(
        NPZ,
        well_xy_m=WELLS,
        agg_method="mode",      # ‘mode’ works well for categorical facies-like grain codes
        # noise_kind="decimal",   # neighbor-class flips mimic real logging variability
        seed=42,
    )

    # Save a tidy table for inspection
    df_logs.to_csv("sampled_logs.csv", index=False)
    print("Saved sampled logs -> sampled_logs.csv")

    # --- Plot: Graphic grain-size logs (categorical ‘desc’) ---
    wells_to_plot = [f"W{i:02d}" for i in range(1, 11)]
    fig, ax = plot_uscs_width_logs(
        df_logs,
        wells=wells_to_plot,
        depth_max=30,
        figsize=(14, 6),
        title="Graphic Grain-Size Logs (USCS width, colored by desc)",
        base_track_width=1.0,
        spacing=1.8,
        min_frac=0.20,
        label_inside=True,
        fontsize=8,
    )
    fig.savefig("logs_uscs_width.png", dpi=200, bbox_inches="tight")
    plt.show(fig)
    plt.close(fig)

    print("Wrote logs_desc.png and logs_mm.png")
