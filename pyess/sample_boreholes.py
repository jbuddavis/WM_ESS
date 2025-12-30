import numpy as np, pandas as pd
from .io_utils import load_npz, save_csv
from numpy.random import default_rng

def facies_to_proxy(facies, rng, noise_sigma=0.08):
    # simple EC proxy: sand(low), mud(high)
    base = np.where(facies==1, 100.0, 400.0)  # mS/m
    noise = rng.normal(0.0, noise_sigma*base, size=facies.size)
    return base + noise

def sample_for_volume(npz_path, out_csv_dir, densities, noise_sigma=0.08, gap_prob=0.05):
    vol = load_npz(npz_path)
    nx, ny, nz = int(vol["nx"]), int(vol["ny"]), int(vol["nz"])
    mesh, dz = float(vol["mesh"]), float(vol["dz"])
    fac = vol["fac"]

    area_km2 = (nx*mesh)*(ny*mesh)/1e6
    rng = default_rng(2025)

    for wells in densities:
        density = wells/area_km2
        xs = rng.integers(2, nx-2, size=wells)
        ys = rng.integers(2, ny-2, size=wells)
        rows = []
        for wid, (x,y) in enumerate(zip(xs, ys), 1):
            col = fac[x, y, :]
            depth = np.arange(nz)*dz
            ec = facies_to_proxy(col, rng, noise_sigma=noise_sigma)

            # simulate gaps
            if gap_prob>0:
                mask = rng.random(nz) > gap_prob
                depth, col, ec = depth[mask], col[mask], ec[mask]

            df = pd.DataFrame({
                "well_id": f"W{wid:02d}", "x_cell": x, "y_cell": y,
                "x_m": x*mesh, "y_m": y*mesh,
                "depth_m": depth, "facies_true": col, "EC_mS_m": ec
            })
            rows.append(df)
        out = pd.concat(rows, ignore_index=True)
        save_csv(out, f"{out_csv_dir}/{npz_path.split('/')[-1].replace('.npz','')}_dens{int(density)}.csv")
