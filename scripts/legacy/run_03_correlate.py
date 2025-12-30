import glob, pandas as pd, numpy as np
from pyess.io_utils import load_npz, load_config, save_npz, ensure_dir
from pyess.correlate import sample_global_alignment

cfg = load_config("../config.yml")
ensure_dir("../data/results")

# Example: build a single fence (sort wells by x)
for vol_path in glob.glob("../data/volumes/*.npz"):
    vol_id = vol_path.split("\\")[-1].replace(".npz","")
    picks_tables = glob.glob("../data/results/picks_summary.csv")
    if not picks_tables:
        continue
    df = pd.read_csv(picks_tables[0])
    df = df[df["volume"]==vol_path]
    # parse picks per well, sort by x
    # (Attach x,y from borehole CSV if you want a true fence; here we just group by dataset)
    bounds_list = []
    for _, row in df.iterrows():
        if isinstance(row["picks_m"], str) and row["picks_m"]:
            bounds_list.append(np.array([float(z) for z in row["picks_m"].split(";")]))
        else:
            bounds_list.append(np.array([]))
    samples = sample_global_alignment(bounds_list, temp=cfg["correlation"]["temperature"],
                                      n_samples=cfg["correlation"]["n_samples"])
    save_npz(f"../data/results/{vol_id}_corr_samples.npz", n_samples=np.int16(len(samples)))
