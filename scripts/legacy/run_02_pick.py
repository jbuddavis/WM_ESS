import glob, numpy as np, pandas as pd
from pyess.io_utils import load_npz, save_csv, load_config
from pyess.picker import pick_parasequences

cfg = load_config("../config.yml")
tol = cfg["picking"]["boundary_tol_m"]
minseg = cfg["picking"]["min_segment_m"]

out_rows = []
for vol_path in glob.glob("../data/volumes/*.npz"):
    vol = load_npz(vol_path)
    dz = float(vol["dz"]); nz = int(vol["nz"])
    # truth boundaries from facies changes (simple baseline)
    fac = vol["fac"]
    # truth: change of facies with depth → boundary
    truth_bounds_by_xy = {}
    for x in (0,):  # placeholder; if you have true parasequence surfaces, substitute here
        pass
    # read sampled logs for this volume
    dens = glob.glob("../data/boreholes/" + vol_path.split("\\")[-1].replace(".npz","") + "_dens*.csv")
    for csvp in dens:
        df = pd.read_csv(csvp)
        for wid, g in df.groupby("well_id"):
            depth = g["depth_m"].values
            signal = g["EC_mS_m"].values
            idxs = pick_parasequences(depth, signal, min_segment_m=minseg)
            picks_m = np.array([depth[i-1] for i in idxs if i>0])
            # store picks
            out_rows.append(dict(volume=vol_path, dataset=csvp, well_id=wid,
                                 n_picks=len(picks_m), picks_m=";".join(f"{z:.2f}" for z in picks_m)))
out = pd.DataFrame(out_rows)
save_csv(out, "../data/results/picks_summary.csv")
