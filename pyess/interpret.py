# src/pyess/interpret.py
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass

@dataclass
class USCSParams:
    dz_m: float = 1.0          # your sampled log vertical step (m)
    min_thick_m: float = 1.0   # minimum thickness to keep any interval
    mudplug_min_m: float = 2.0 # consecutive clay needed for MP
    pb_min_m: float = 1.0      # consecutive S/G needed for PB

def _uscs_group(code: str) -> str:
    """Return canonical group for a USCS code: 'C','M','S','G','UNK' (by first letter)."""
    if not isinstance(code, str) or not code:
        return "UNK"
    c = code.strip().upper()[0]
    if c in ("C","M","S","G"): return c
    return "UNK"

def interpret_hsu_uscs_one_well(well_df: pd.DataFrame, p: USCSParams) -> pd.DataFrame:
    """
    Inputs (from sampling): columns ['well','x_m','y_m','depth_m','uscs']
    Output: intervals per well with MP/FP/PB based solely on USCS runs.
    Priority: MP (long clay) -> PB (sand/gravel) -> FP (remaining silt/clay).
    """
    cols = ['well','x_m','y_m','depth_m','uscs']
    df = (well_df[cols].dropna()
          .sort_values('depth_m')
          .reset_index(drop=True))
    if df.empty:
        return pd.DataFrame(columns=['well','x_m','y_m','seq_id','z_top','z_bot','thick_m','hsu'])

    z   = df['depth_m'].to_numpy(float)     # 0 at top, increases downward
    dz  = float(np.median(np.diff(z))) if len(z) > 1 else p.dz_m
    grp = [_uscs_group(u) for u in df['uscs']]

    n = len(grp)
    used = np.zeros(n, dtype=bool)
    out  = []
    sid  = 0

    def _emit(i0:int, i1:int, label:str):
        nonlocal sid
        z_top = z[i0]
        z_bot = z[i1]
        thick = z_bot - z_top + dz
        if thick >= p.min_thick_m:
            sid += 1
            out.append(dict(
                well=df['well'].iloc[0],
                x_m=float(df['x_m'].iloc[0]),
                y_m=float(df['y_m'].iloc[0]),
                seq_id=sid,
                z_top=float(z_top),
                z_bot=float(z_bot),
                thick_m=float(thick),
                hsu=label
            ))
            used[i0:i1+1] = True

    # Pass 1: Mud plugs (MP) — consecutive C for >= mudplug_min_m
    i = 0
    while i < n:
        if used[i] or grp[i] != "C":
            i += 1; continue
        j = i
        while j+1 < n and (grp[j+1] == "C" and not used[j+1]):
            j += 1
        if (j - i + 1) * dz >= p.mudplug_min_m:
            _emit(i, j, "MP")
        i = j + 1

    # Pass 2: Point bars / LAPs (PB) — consecutive S or G for >= pb_min_m
    i = 0
    while i < n:
        if used[i] or grp[i] not in ("S","G"):
            i += 1; continue
        j = i
        while j+1 < n and (grp[j+1] in ("S","G") and not used[j+1]):
            j += 1
        if (j - i + 1) * dz >= p.pb_min_m:
            _emit(i, j, "PB")
        i = j + 1

    # Pass 3: Floodplains (FP) — anything remaining that is C or M
    i = 0
    while i < n:
        if used[i] or grp[i] not in ("C","M"):
            i += 1; continue
        j = i
        while j+1 < n and (grp[j+1] in ("C","M") and not used[j+1]):
            j += 1
        _emit(i, j, "FP")
        i = j + 1

    # Optional: mark any tiny leftovers as FP to maximize coverage
    i = 0
    while i < n:
        if used[i]:
            i += 1; continue
        j = i
        while j+1 < n and not used[j+1]:
            j += 1
        _emit(i, j, "FP")
        i = j + 1

    if not out:
        return pd.DataFrame(columns=['well','x_m','y_m','seq_id','z_top','z_bot','thick_m','hsu'])

    # merge adjacent same-HSU intervals separated by ≤ 1 bin
    merged = []
    for r in sorted(out, key=lambda d:(d['z_top'], d['z_bot'])):
        if not merged:
            merged.append(r); continue
        prev = merged[-1]
        if r['hsu'] == prev['hsu'] and abs(r['z_top'] - (prev['z_bot'] + dz)) <= 1e-9:
            prev['z_bot']   = r['z_bot']
            prev['thick_m'] = prev['z_bot'] - prev['z_top']
        else:
            merged.append(r)
    return pd.DataFrame(merged)
