# sampling.py
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass

# Discrete FluMy grain “decimal” ladder (16 ticks incl. Undefined)
GS_DECIMALS = np.array([
    0.0625, 0.1250, 0.1875, 0.2500,
    0.3125, 0.3750, 0.4375, 0.5000,
    0.5625, 0.6250, 0.6875, 0.7500,
    0.8125, 0.8750, 0.9375, 1.0000
], dtype=float)

# Decimal → label and mid-bin grain size in mm (same table you’ve been using)
GS_LOOKUP = {
    0.0625: ("Undefined",                 np.nan),
    0.1250: ("Clay (11–14)",              0.00049),
    0.1875: ("Clay (9–10)",               0.00138),
    0.2500: ("Clay (8)",                  0.00391),
    0.3125: ("Silt (7)",                  0.00781),
    0.3750: ("Silt (6)",                  0.01563),
    0.4375: ("Silt (5)",                  0.03125),
    0.5000: ("Silt (4)",                  0.06250),
    0.5625: ("Very Fine Sand (3)",        0.12500),
    0.6250: ("Fine Sand (2)",             0.25000),
    0.6875: ("Medium Sand (1)",           0.50000),
    0.7500: ("Coarse Sand (0)",           1.00000),
    0.8125: ("Very Coarse Sand (−1)",     2.00000),
    0.8750: ("Gravel (−2)",               4.00000),
    0.9375: ("Pebble (−3:−5)",           16.00000),
    1.0000: ("Cobble (−6:−8)",           32.00000),
}

def _snap_to_decimal(arr: np.ndarray) -> np.ndarray:
    """Snap values to the nearest of the 16 allowed decimal ticks."""
    vals = arr.reshape(-1, 1)
    idx = np.argmin(np.abs(vals - GS_DECIMALS[None, :]), axis=1)
    return GS_DECIMALS[idx].reshape(arr.shape)

def _decimal_to_mm(arr: np.ndarray) -> np.ndarray:
    arr = _snap_to_decimal(arr)
    f = np.vectorize(lambda d: GS_LOOKUP.get(float(d), ("", np.nan))[1])
    return f(arr).astype(float)

def _decimal_to_desc(arr: np.ndarray) -> np.ndarray:
    arr = _snap_to_decimal(arr)
    f = np.vectorize(lambda d: GS_LOOKUP.get(float(d), ("Undefined", np.nan))[0])
    return f(arr).astype(object)

def _uscs_from_mm(mm: np.ndarray) -> np.ndarray:
    """Simple dominant-texture USCS binning."""
    out = np.full(mm.shape, "", dtype=object)
    out[(mm < 0.0039)] = "CL"                                     # clays
    out[(mm >= 0.0039) & (mm < 0.0625)] = "ML"                    # silts
    out[(mm >= 0.0625) & (mm < 2.0)] = "SP"                       # sands (no gradation inference yet)
    out[(mm >= 2.0)] = "GP"                                       # gravels & coarser
    out[~np.isfinite(mm)] = ""
    return out

def _idx_from_xy(xgrid, ygrid, x_m, y_m):
    ix = int(np.clip(np.argmin(np.abs(xgrid - x_m)), 0, len(xgrid)-1))
    iy = int(np.clip(np.argmin(np.abs(ygrid - y_m)), 0, len(ygrid)-1))
    return ix, iy

def _aggregate_1m(depth_m: np.ndarray, values: np.ndarray, method="mode"):
    """
    Aggregate to 1 m bins from top (0 m) downwards.
    depth_m : increasing downward, e.g., [0, dz, 2dz, ...]
    values  : same length as depth_m
    """
    H = float(depth_m[-1])  # ~ (nz-1)*dz
    edges = np.arange(0.0, np.floor(H) + 1.001, 1.0)
    centers = (edges[:-1] + edges[1:]) / 2.0
    out = np.full(centers.shape, np.nan, dtype=float)

    for i in range(len(centers)):
        lo, hi = edges[i], edges[i+1]
        mask = (depth_m >= lo) & (depth_m < hi)
        if not np.any(mask):
            continue
        vals = values[mask]
        if method == "median":
            out[i] = np.nanmedian(vals)
        else:
            snapped = _snap_to_decimal(vals)
            m = stats.mode(snapped, keepdims=False, nan_policy='omit')
            out[i] = float(m.mode) if np.size(m.mode) else np.nan
    return centers, out

def _aggregate_1m_categorical(depth_m: np.ndarray, values: np.ndarray):
    """
    Aggregate integer categorical values to 1 m bins using mode.
    Returns (centers, out) where out is int array with -1 for empty bins.
    """
    import numpy as np
    from collections import Counter

    H = float(depth_m[-1])  # ~ (nz-1)*dz
    edges = np.arange(0.0, np.floor(H) + 1.001, 1.0)
    centers = (edges[:-1] + edges[1:]) / 2.0
    out = np.full(centers.shape, -1, dtype=int)

    for i in range(len(centers)):
        lo, hi = edges[i], edges[i+1]
        mask = (depth_m >= lo) & (depth_m < hi)
        if not np.any(mask):
            continue
        vals = values[mask]
        # keep only finite ints
        vals = vals[np.isfinite(vals)].astype(int)
        if vals.size == 0:
            continue
        # mode (break ties by keeping the most common, then smallest code)
        counts = Counter(vals)
        mode_code = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        out[i] = int(mode_code)

    return centers, out


def _add_decimal_noise(decimals: np.ndarray, p_flip=0.06, rng=None):
    """Flip to an adjacent decimal class with small probability."""
    rng = np.random.default_rng(None if rng is None else rng)
    v = decimals.copy()
    for i in range(v.size):
        if not np.isfinite(v[i]): 
            continue
        if rng.random() < p_flip:
            idx = int(np.argmin(np.abs(GS_DECIMALS - v[i])))
            step = -1 if rng.random() < 0.5 else 1
            idx2 = int(np.clip(idx + step, 0, len(GS_DECIMALS)-1))
            v[i] = float(GS_DECIMALS[idx2])
    return v

def sample_wells(
    npz_path: str,
    well_xy_m: list[tuple[float, float]],
    agg_method: str = "mode",     # 'mode' or 'median' (applies to grain only)
    seed: int | None = 42,
) -> pd.DataFrame:
    """
    Returns tidy DF with per-1 m rows:
      well, x_m, y_m, depth_m, decimal, mm, desc, uscs, fac_truth
    Uses NPZ keys written by your generator: fac, grain, nx, ny, nz, mesh, dz.
    """
    pack = np.load(npz_path, allow_pickle=True)

    # ---- strict read ----
    fac   = pack["fac"]                      # (nx, ny, nz) integer facies codes
    grain = pack["grain"]                    # (nx, ny, nz) decimals in [0.0625..1.0]
    nx = int(pack["nx"]); ny = int(pack["ny"]); nz = int(pack["nz"])
    mesh = float(pack["mesh"]); dz = float(pack["dz"])

    # grids (meters)
    xgrid = np.arange(nx, dtype=float) * mesh
    ygrid = np.arange(ny, dtype=float) * mesh

    # depth-down vector (0 at TOP, increasing downward)
    z_down = np.arange(nz, dtype=float) * dz

    rng = np.random.default_rng(seed)
    rows = []

    for wi, (wx, wy) in enumerate(well_xy_m, start=1):
        ix, iy = _idx_from_xy(xgrid, ygrid, wx, wy)

        # ---- columns top→bottom to align with depth-down ----
        col_dec = grain[ix, iy, ::-1].astype(float)   # grain (decimal ladder)
        col_fac = fac[ix, iy, ::-1].astype(int)       # facies truth (integer codes)

        # ---- 1 m aggregation ----
        # grain: mode (categorical) or median (continuous), then mild noise + mm/desc/uscs
        depth_centers, dec_1m = _aggregate_1m(z_down, col_dec, method=agg_method)

        # facies truth: always categorical mode within each 1 m bin
        _, fac_1m = _aggregate_1m_categorical(z_down, col_fac.astype(int))

        # add mild neighbor flip noise to grain (keeps facies truth untouched)
        dec_noisy = _add_decimal_noise(dec_1m, p_flip=0.06, rng=rng)

        # derived fields from grain
        mm   = _decimal_to_mm(dec_noisy)
        desc = _decimal_to_desc(dec_noisy)
        uscs = _uscs_from_mm(mm)

        for d, dv, mv, de, uc, fc in zip(depth_centers, dec_noisy, mm, desc, uscs, fac_1m):
            rows.append({
                "well": f"W{wi:02d}",
                "x_m": wx, "y_m": wy,
                "depth_m": float(d),
                "decimal": float(dv) if np.isfinite(dv) else np.nan,
                "mm": float(mv) if np.isfinite(mv) else np.nan,
                "desc": de,
                "uscs": uc,
                "fac_truth": int(fc),  # integer facies code from the volume (truth)
            })

    return pd.DataFrame(rows)

