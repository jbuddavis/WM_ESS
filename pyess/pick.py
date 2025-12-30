from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass

@dataclass
class PickParams:
    smooth_win_m: float = 2.0       # median smooth window (m)
    min_seg_m: float    = 3.0       # minimum sequence thickness (m)
    merge_gap_m: float  = 1.0       # merge boundaries closer than this (m)
    min_prom_log: float = 0.20      # min prominence in log10(mm) (~~ 1.6× linear)

def _rolling_median(arr: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return arr.copy()
    return pd.Series(arr).rolling(k, center=True, min_periods=1).median().values

def _merge_close(bounds: list[float], gap: float) -> list[float]:
    if not bounds:
        return []
    out = [bounds[0]]
    for b in bounds[1:]:
        if b - out[-1] < gap:
            out[-1] = 0.5*(out[-1] + b)  # average the pair
        else:
            out.append(b)
    return out

def _extrema_prominence(z: np.ndarray, y: np.ndarray, win_samp: int, min_prom: float):
    """
    Find local minima and maxima using derivative sign changes and a simple 'prominence'
    test relative to a rolling min/max window (no SciPy).
    Returns arrays of indices for minima and maxima that pass the prominence filter.
    """
    # centered finite differences
    dy = np.gradient(y, z)
    sgn = np.sign(dy)
    sgn[sgn == 0] = 1  # break ties
    # sign change +1->-1 : local max; -1->+1 : local min
    cross = np.sign(sgn[1:] - sgn[:-1])
    max_idx = np.where(cross < 0)[0] + 1
    min_idx = np.where(cross > 0)[0] + 1

    # rolling envelopes for prominence
    k = max(1, int(win_samp))
    roll_max = pd.Series(y).rolling(k, center=True, min_periods=1).max().values
    roll_min = pd.Series(y).rolling(k, center=True, min_periods=1).min().values

    keep_max = []
    for i in max_idx:
        prom = (y[i] - roll_min[i])
        if prom >= min_prom:
            keep_max.append(i)

    keep_min = []
    for i in min_idx:
        prom = (roll_max[i] - y[i])
        if prom >= min_prom:
            keep_min.append(i)

    return np.array(keep_min, dtype=int), np.array(keep_max, dtype=int)

def pick_boundaries_mm_one_well(well_df: pd.DataFrame, params: PickParams) -> pd.DataFrame:
    """
    Uses columns produced by sampling: well, x_m, y_m, depth_m, mm
    Depth increases downward (m). Boundaries placed at extrema of log10(mm).
    """
    cols_needed = ['well','x_m','y_m','depth_m','mm']
    df = well_df[cols_needed].dropna().sort_values('depth_m').reset_index(drop=True)
    if len(df) < 5:
        return pd.DataFrame(columns=[
            'well','x_m','y_m','seq_id','z_top','z_bot','thick_m',
            'trend','mm_top','mm_bot','mm_min','mm_med','mm_max'
        ])

    z  = df['depth_m'].to_numpy(float)         # 0 at top → increases downward
    mm = df['mm'].to_numpy(float)
    # smooth in linear mm, then convert to log10 for picking
    dz = max(1e-6, float(np.median(np.diff(z))))
    ks = max(1, int(round(params.smooth_win_m / dz)))
    mm_s = _rolling_median(mm, ks)
    lg = np.log10(np.clip(mm_s, 1e-6, None))

    # extrema (mins & maxes) with prominence in log space
    win_samp = max(2, int(round(params.smooth_win_m / dz)))
    min_idx, max_idx = _extrema_prominence(z, lg, win_samp, params.min_prom_log)

    # candidate boundary depths = all extrema + top + bottom
    bdepths = np.sort(np.concatenate(([z[0]], z[min_idx], z[max_idx], [z[-1]])))
    bdepths = _merge_close(list(bdepths), params.merge_gap_m)

    # sequences between consecutive boundary depths
    rows = []
    sid = 0
    for i in range(len(bdepths)-1):
        z0, z1 = float(bdepths[i]), float(bdepths[i+1])
        if (z1 - z0) < params.min_seg_m:
            continue
        msk = (z >= z0) & (z <= z1 + 1e-9)
        if msk.sum() < 3:
            continue

        # stats in the segment
        mm_seg = mm[msk]
        mm_top = float(np.interp(z0, z, mm_s))
        mm_bot = float(np.interp(z1, z, mm_s))

        # Trend logic (correct with depth-down orientation):
        # FU if finer upward → mm_top < mm_bot (mm increases with depth)
        # CU if coarser upward → mm_top > mm_bot (mm decreases with depth)
        trend = 'fining_up' if (mm_bot > mm_top) else 'coarsening_up'

        sid += 1
        rows.append(dict(
            well=df['well'].iloc[0],
            x_m=float(df['x_m'].iloc[0]),
            y_m=float(df['y_m'].iloc[0]),
            seq_id=sid,
            z_top=z0, z_bot=z1, thick_m=z1-z0,
            trend=trend,
            mm_top=mm_top, mm_bot=mm_bot,
            mm_min=float(np.min(mm_seg)),
            mm_med=float(np.median(mm_seg)),
            mm_max=float(np.max(mm_seg)),
        ))

    return pd.DataFrame(rows)

def pick_all_boundaries_from_csv(sampled_csv_path: str,
                                 out_csv_path: str,
                                 params: PickParams = PickParams()) -> pd.DataFrame:
    logs = pd.read_csv(sampled_csv_path)
    pieces = []
    for well, g in logs.groupby('well'):
        segs = pick_boundaries_mm_one_well(g, params)
        if not segs.empty:
            pieces.append(segs)
    out = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    if len(out):
        out.to_csv(out_csv_path, index=False)
    return out
