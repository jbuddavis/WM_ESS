# src/pyess/facies_mapping.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


# -----------------------------
# Canonical codes / conventions
# -----------------------------

RAW_NA_CODE: int = 255          # FluMy NA / no-data
IGNORE_INDEX: int = -1          # training/eval ignore index

# After coarsening, we expect ONLY these non-NA codes:
COARSE_CODES: Tuple[int, ...] = (2, 5, 8, 9)

# Map coarsened facies codes -> contiguous train labels
COARSE_TO_TRAIN: Dict[int, int] = {2: 0, 5: 1, 8: 2, 9: 3}
TRAIN_TO_COARSE: Dict[int, int] = {v: k for k, v in COARSE_TO_TRAIN.items()}

N_CLASSES: int = 4  # fixed for the project (0..3)


@dataclass(frozen=True)
class FaciesMappingInfo:
    """Simple container you can stash in metadata/checkpoints."""
    raw_na_code: int = RAW_NA_CODE
    ignore_index: int = IGNORE_INDEX
    coarse_codes: Tuple[int, ...] = COARSE_CODES
    coarse_to_train: Dict[int, int] = None  # type: ignore
    train_to_coarse: Dict[int, int] = None  # type: ignore
    n_classes: int = N_CLASSES

    def __post_init__(self):
        object.__setattr__(self, "coarse_to_train", dict(COARSE_TO_TRAIN))
        object.__setattr__(self, "train_to_coarse", dict(TRAIN_TO_COARSE))


def coarsen_flumy_facies(
    facies_raw: np.ndarray,
    *,
    unknown_to_na: bool = True,
) -> np.ndarray:
    """
    Coarsen FluMy raw facies codes to the project's 4-facies scheme.

    Rules:
      1-4   -> 2
      5-6   -> 5
      7-8   -> 8
      9-13  -> 9
      255   stays 255 (NA/no-data)

    Parameters
    ----------
    facies_raw : np.ndarray
        Raw facies array (any shape).
    unknown_to_na : bool
        If True, any values not in {2,5,8,9,255} after mapping are set to 255.

    Returns
    -------
    np.ndarray
        Coarsened facies array, dtype uint16.
    """
    if facies_raw is None:
        raise ValueError("facies_raw is None")

    # Work in an unsigned integer space to avoid surprises with 255 and negatives.
    f = np.asarray(facies_raw)
    if not np.issubdtype(f.dtype, np.integer):
        # If raw is float for some reason, cast (but this is unusual).
        f = f.astype(np.int32)

    f_u16 = f.astype(np.uint16, copy=False)
    out = np.array(f_u16, copy=True)

    # Apply coarsening rules
    m = (f_u16 >= 1) & (f_u16 <= 4)
    out[m] = 2

    m = (f_u16 >= 5) & (f_u16 <= 6)
    out[m] = 5

    m = (f_u16 >= 7) & (f_u16 <= 8)
    out[m] = 8

    m = (f_u16 >= 9) & (f_u16 <= 13)
    out[m] = 9

    # Preserve NA
    out[f_u16 == RAW_NA_CODE] = RAW_NA_CODE

    if unknown_to_na:
        valid = (out == RAW_NA_CODE)
        for code in COARSE_CODES:
            valid |= (out == code)
        out[~valid] = RAW_NA_CODE

    return out


def to_train_labels(
    facies_coarse: np.ndarray,
    *,
    unknown_to_ignore: bool = True,
    dtype: np.dtype = np.int16,
) -> np.ndarray:
    """
    Convert coarsened facies codes {2,5,8,9,255} into train labels {0,1,2,3,-1}.

    Parameters
    ----------
    facies_coarse : np.ndarray
        Coarsened facies array (any shape).
    unknown_to_ignore : bool
        If True, any values not in {2,5,8,9,255} become IGNORE_INDEX.
    dtype : np.dtype
        Output dtype (int16 recommended).

    Returns
    -------
    np.ndarray
        Train label array with IGNORE_INDEX used for NA/ignored cells.
    """
    f = np.asarray(facies_coarse)
    if not np.issubdtype(f.dtype, np.integer):
        f = f.astype(np.int32)

    out = np.full(f.shape, IGNORE_INDEX, dtype=dtype)

    # NA -> ignore
    out[f == RAW_NA_CODE] = IGNORE_INDEX

    # Map expected coarse codes to train labels
    for coarse_code, train_id in COARSE_TO_TRAIN.items():
        out[f == coarse_code] = train_id

    if not unknown_to_ignore:
        # If you want to preserve unknown integers (not recommended), you could do it here.
        pass

    return out


def raw_to_train_labels(
    facies_raw: np.ndarray,
    *,
    unknown_to_na: bool = True,
) -> np.ndarray:
    """
    Convenience: raw FluMy -> coarsened -> train labels.
    """
    coarse = coarsen_flumy_facies(facies_raw, unknown_to_na=unknown_to_na)
    return to_train_labels(coarse)


def assert_train_labels_valid(y: np.ndarray) -> None:
    """
    Assert that y contains only {-1,0,1,2,3}. Raises ValueError if not.
    """
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError(f"Train labels must be integer dtype, got {y.dtype}")

    allowed = {IGNORE_INDEX, 0, 1, 2, 3}
    uniq = set(np.unique(y).tolist())
    bad = sorted(list(uniq - allowed))
    if bad:
        raise ValueError(f"Found invalid train labels {bad}. Allowed: {sorted(allowed)}")


# Optional: names/colors for plotting (matplotlib-friendly)
LABEL_NAMES = {
    0: "Facies 2 (1-4)",
    1: "Facies 5 (5-6)",
    2: "Facies 8 (7-8)",
    3: "Facies 9 (9-13)",
}
