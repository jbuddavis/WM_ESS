# src/pyess/wells_2d.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class WellSpec2D:
    """
    Parameters controlling 2D well placement along the horizontal axis (H).
    Wells are vertical columns spanning all z rows.
    """
    well_counts: Tuple[int, ...] = (6, 8, 10, 12)
    mode: str = "linspace"        # currently only linspace is supported
    margin: int = 0               # exclude edges by margin cells (0 keeps edges possible)
    jitter: int = 0               # integer jitter applied to each column (0 disables)
    max_resample: int = 50        # attempts to resolve duplicates after jitter


def make_well_columns(
    H: int,
    n_wells: int,
    rng: np.random.Generator,
    *,
    margin: int = 0,
    jitter: int = 0,
    max_resample: int = 50,
) -> np.ndarray:
    """
    Returns sorted unique integer column indices in [0, H-1].
    Uses linspace-based placement + optional integer jitter.
    """
    if H <= 1:
        raise ValueError(f"H must be > 1, got {H}")
    if n_wells < 1:
        raise ValueError(f"n_wells must be >= 1, got {n_wells}")
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    if 2 * margin >= H:
        raise ValueError(f"margin too large for H={H}: margin={margin}")

    lo = margin
    hi = (H - 1) - margin

    # Base positions (float -> round)
    base = np.linspace(lo, hi, n_wells, dtype=np.float64)
    cols = np.rint(base).astype(np.int32)

    def _apply_jitter(c: np.ndarray) -> np.ndarray:
        if jitter <= 0:
            return c
        j = rng.integers(-jitter, jitter + 1, size=c.shape, dtype=np.int32)
        out = c + j
        out = np.clip(out, lo, hi)
        return out

    cols = _apply_jitter(cols)

    # Resolve duplicates if jitter caused collisions
    attempt = 0
    while attempt < max_resample:
        uniq = np.unique(cols)
        if uniq.size == n_wells:
            return np.sort(uniq)
        # resample jitter until unique
        cols = _apply_jitter(np.rint(base).astype(np.int32))
        attempt += 1

    # Fall back: return as many unique as possible
    return np.sort(np.unique(cols))


def build_well_mask(nz: int, H: int, well_cols: np.ndarray) -> np.ndarray:
    """Return float32 mask [nz, H] with 1 at well columns, else 0."""
    mask = np.zeros((nz, H), dtype=np.float32)
    mask[:, well_cols] = 1.0
    return mask


def build_obs_onehot_from_labels(
    y: np.ndarray,
    well_cols: np.ndarray,
    n_classes: int,
    ignore_index: int = -1,
) -> np.ndarray:
    """
    Build observed facies one-hot channels at well columns only.

    Parameters
    ----------
    y : [nz, H] int labels in {0..n_classes-1} or ignore_index
    well_cols : 1D array of well column indices
    n_classes : number of classes (4 for your project)
    ignore_index : cells to ignore (NA)

    Returns
    -------
    obs : [n_classes, nz, H] float32
        obs[k,z,x]=1 only where x is a well column AND y[z,x]==k.
        Cells with y==ignore_index produce all-zeros.
    """
    if y.ndim != 2:
        raise ValueError(f"y must be [nz,H], got {y.shape}")
    nz, H = y.shape

    obs = np.zeros((n_classes, nz, H), dtype=np.float32)

    # Gather labels only at well columns
    y_w = y[:, well_cols]  # [nz, n_wells]
    valid = (y_w != ignore_index)

    for k in range(n_classes):
        m = (y_w == k) & valid
        if not np.any(m):
            continue
        # Place ones back into obs channel k at those z/col locations
        z_idx, w_idx = np.where(m)
        x_idx = well_cols[w_idx]
        obs[k, z_idx, x_idx] = 1.0

    return obs


def make_well_channels_from_base(
    X_base: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    *,
    n_wells: Optional[int] = None,
    well_counts: Iterable[int] = (6, 8, 10, 12),
    n_classes: int = 4,
    ignore_index: int = -1,
    margin: int = 0,
    jitter: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function used by datasets/plotting:
    - X_base: [2, nz, H] (z_norm, x_norm)
    - y:      [nz, H] labels
    Returns:
    - X:      [2 + 1 + n_classes, nz, H] float32
              (z_norm, x_norm, well_mask, obs_onehot...)
    - well_cols: [n_wells] int32
    """
    if X_base.ndim != 3 or X_base.shape[0] != 2:
        raise ValueError(f"X_base must be [2,nz,H], got {X_base.shape}")
    nz, H = y.shape

    if n_wells is None:
        wc = tuple(well_counts)
        n_wells = int(wc[rng.integers(0, len(wc))])

    well_cols = make_well_columns(H, n_wells, rng, margin=margin, jitter=jitter)
    well_mask = build_well_mask(nz, H, well_cols)  # [nz,H]
    obs = build_obs_onehot_from_labels(y, well_cols, n_classes=n_classes, ignore_index=ignore_index)

    X = np.concatenate(
        [
            X_base.astype(np.float32, copy=False),
            well_mask[None, :, :],  # [1,nz,H]
            obs,                    # [n_classes,nz,H]
        ],
        axis=0,
    ).astype(np.float32, copy=False)

    return X, well_cols
