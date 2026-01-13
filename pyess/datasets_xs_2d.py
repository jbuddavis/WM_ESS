# src/pyess/datasets_xs_2d.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .wells_2d import WellSpec2D, make_well_channels_from_base


@dataclass(frozen=True)
class XsBaseData:
    """Container for wells-free base dataset arrays."""
    X_base: np.ndarray  # [N,2,nz,H] float32
    y: np.ndarray       # [N,nz,H] int16
    n_classes: int      # 4
    ignore_index: int   # -1


def load_xs_base_npz(path: str) -> XsBaseData:
    d = np.load(path)
    X_base = d["X_base"].astype(np.float32, copy=False)
    y = d["y"].astype(np.int16, copy=False)
    n_classes = int(d["n_classes"])
    ignore_index = int(d["ignore_index"])
    return XsBaseData(X_base=X_base, y=y, n_classes=n_classes, ignore_index=ignore_index)


class XsWellsOnTheFlyDataset(Dataset):
    """
    PyTorch dataset that:
      - takes wells-free base XS (coords only)
      - injects wells + one-hot observed facies at __getitem__
    Returns:
      X: float32 [C,nz,H]
      y: int64   [nz,H]  (for CrossEntropyLoss)
    """
    def __init__(
        self,
        base: XsBaseData,
        well_spec: Optional[WellSpec2D] = None,
        *,
        seed: int = 1234,
        n_wells_override: Optional[int] = None,
    ) -> None:
        self.X_base = base.X_base
        self.y = base.y
        self.n_classes = base.n_classes
        self.ignore_index = base.ignore_index

        self.well_spec = well_spec or WellSpec2D()
        self.seed = int(seed)
        self.n_wells_override = n_wells_override

        # IMPORTANT (Windows): keep DataLoader num_workers=0 for deterministic behavior
        self.rng = np.random.default_rng(self.seed)

    def __len__(self) -> int:
        return int(self.X_base.shape[0])

    @property
    def in_channels(self) -> int:
        # 2 coords + 1 mask + n_classes obs-onehot
        return 2 + 1 + self.n_classes

    def __getitem__(self, idx: int):
        Xb = self.X_base[idx]  # [2,nz,H]
        y = self.y[idx]        # [nz,H]

        X, _well_cols = make_well_channels_from_base(
            Xb,
            y,
            self.rng,
            n_wells=self.n_wells_override,
            well_counts=self.well_spec.well_counts,
            n_classes=self.n_classes,
            ignore_index=self.ignore_index,
            margin=self.well_spec.margin,
            jitter=self.well_spec.jitter,
        )

        # Torch expects y as int64 for CrossEntropyLoss
        X_t = torch.from_numpy(X).float()
        y_t = torch.from_numpy(y.astype(np.int64, copy=False))

        return X_t, y_t
