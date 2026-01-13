#!/usr/bin/env python
"""
Build *base* (wells-free) 2D cross-section datasets from FluMy volumes.

This version reads volumes using the experiment index:
    ./data/volumes_index.csv

and expects volume files to exist at the relpaths listed in that CSV.

Outputs (wells-free):
    ./data_xs/xs_base_train.npz
    ./data_xs/xs_base_test.npz
plus JSON meta.

Arrays saved:
    X_base: [N,2,nz,H] float32   (z_norm, x_norm)
    y     : [N,nz,H]   int16     (train labels 0..3, -1 ignore)
"""

import os
import csv
import json
from typing import Tuple, Dict, Any, List, Optional

import numpy as np
import matplotlib.pyplot as plt

from pyess.facies_mapping import (
    RAW_NA_CODE,
    IGNORE_INDEX,
    N_CLASSES,
    coarsen_flumy_facies,
    to_train_labels,
    assert_train_labels_valid,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))


def _ensure_dir(path: str) -> None:
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def load_volume_index(index_csv_path: str) -> List[Dict[str, str]]:
    if not os.path.exists(index_csv_path):
        raise RuntimeError(f"Volume index not found: {index_csv_path}")

    rows: List[Dict[str, str]] = []
    with open(index_csv_path, "r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)

    if not rows:
        raise RuntimeError(f"Volume index is empty: {index_csv_path}")

    # Basic sanity check for expected columns
    required = {"split", "relpath", "combo_id", "ng_level", "isbx_level", "ng_pct", "isbx", "seed", "volume_file"}
    missing = required - set(rows[0].keys())
    if missing:
        raise RuntimeError(f"Volume index missing columns: {sorted(missing)}")

    return rows


def reorder_to_z_first(arr: np.ndarray, nz: int) -> np.ndarray:
    """
    Reorder a 3D array so axis 0 is vertical (size == nz).
    Returns array of shape (nz, H1, H2).
    """
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {arr.shape}")

    shape = arr.shape
    z_axes = [i for i, s in enumerate(shape) if s == nz]
    if len(z_axes) != 1:
        raise ValueError(f"Could not uniquely locate vertical axis nz={nz} in shape {shape}")

    axis_z = z_axes[0]
    other_axes = [i for i in range(3) if i != axis_z]
    return np.moveaxis(arr, (axis_z, other_axes[0], other_axes[1]), (0, 1, 2))


def build_base_from_section(fac_section: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    From a 2D facies section [nz,H] (raw or coarse codes), produce:
      X_base: [2,nz,H] float32 (z_norm, x_norm)
      y     : [nz,H]   int16   (train labels {0..3}, -1 ignore)
    """
    if fac_section.ndim != 2:
        raise ValueError(f"Section must be 2D [nz,H], got shape {fac_section.shape}")

    nz, H = fac_section.shape

    fac_coarse = coarsen_flumy_facies(fac_section, unknown_to_na=True)
    y = to_train_labels(fac_coarse)

    z_coords = np.linspace(0.0, 1.0, nz, dtype=np.float32)[:, None]
    x_coords = np.linspace(0.0, 1.0, H, dtype=np.float32)[None, :]
    z_field = np.broadcast_to(z_coords, (nz, H))
    x_field = np.broadcast_to(x_coords, (nz, H))

    X_base = np.stack([z_field, x_field], axis=0).astype(np.float32)
    return X_base, y.astype(np.int16)


def build_dataset_for_split(
    index_rows: List[Dict[str, str]],
    split: str,
    out_path: str,
    meta_path: str,
    *,
    n_x_sections_per_vol: int = 10,
    n_y_sections_per_vol: int = 10,
    seed: int = 1234,
) -> None:
    """
    Build wells-free base dataset for a given split ('train' or 'test') using rows from volumes_index.csv.
    """
    rng = np.random.default_rng(seed)

    vol_rows = [r for r in index_rows if r["split"].lower() == split.lower()]
    if not vol_rows:
        raise RuntimeError(f"No rows found for split='{split}' in volume index.")

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    meta_list: List[Dict[str, Any]] = []

    expected_H: Optional[int] = None
    expected_nz: Optional[int] = None

    for v_idx, row in enumerate(vol_rows):
        relpath = row["relpath"]
        vpath = os.path.join(REPO_ROOT, relpath)

        if not os.path.exists(vpath):
            raise RuntimeError(f"Volume file missing: {vpath} (from index relpath={relpath})")

        with np.load(vpath) as data:
            fac_raw = data["fac"]
            nz = int(data["nz"])

            # These should exist from generate_volumes.py, but also recorded in the CSV
            ng = int(data["ng"]) if "ng" in data else int(row["ng_pct"])
            isbx = int(data["isbx"]) if "isbx" in data else int(row["isbx"])
            vol_seed = int(data["seed"]) if "seed" in data else int(row["seed"])

        fac_zyx = reorder_to_z_first(fac_raw, nz)  # [nz, H1, H2]
        nz_, H1, H2 = fac_zyx.shape

        # Enforce consistent stacking shape
        if expected_nz is None:
            expected_nz = nz_
        if nz_ != expected_nz:
            raise ValueError(f"Inconsistent nz across volumes. Expected {expected_nz}, got {nz_} in {vpath}")

        if expected_H is None:
            if H1 != H2:
                raise ValueError(
                    f"Non-square volume grids found (H1={H1}, H2={H2}). "
                    f"To stack x- and y-sections into one dataset, set nx==ny in FluMy config. "
                    f"Volume: {vpath}"
                )
            expected_H = H1
        else:
            if H1 != expected_H or H2 != expected_H:
                raise ValueError(
                    f"Inconsistent horizontal sizes across volumes. Expected {expected_H}, got H1={H1},H2={H2} in {vpath}"
                )

        # Sample constant-x sections: fac[:, :, ix] -> [nz, H]
        nx = H2
        n_x = min(n_x_sections_per_vol, nx)
        x_indices = rng.choice(nx, size=n_x, replace=False)

        for ix in x_indices:
            section = fac_zyx[:, :, ix]  # [nz, H]
            Xb, y = build_base_from_section(section)

            X_list.append(Xb)
            y_list.append(y)

            meta_list.append(
                {
                    "split": split,
                    "volume_index_in_split": int(v_idx),
                    "combo_id": row["combo_id"],
                    "ng_level": row["ng_level"],
                    "isbx_level": row["isbx_level"],
                    "ng_pct": int(row["ng_pct"]),
                    "isbx": int(row["isbx"]),
                    "seed": int(row["seed"]),
                    "volume_file": row["volume_file"],
                    "relpath": row["relpath"],
                    "orientation": "x",
                    "index": int(ix),
                    "nz": int(nz_),
                    "H": int(expected_H),
                    "ng_saved": int(ng),
                    "isbx_saved": int(isbx),
                    "seed_saved": int(vol_seed),
                }
            )

        # Sample constant-y sections: fac[:, iy, :] -> [nz, H]
        ny = H1
        n_y = min(n_y_sections_per_vol, ny)
        y_indices = rng.choice(ny, size=n_y, replace=False)

        for iy in y_indices:
            section = fac_zyx[:, iy, :]  # [nz, H]
            Xb, y = build_base_from_section(section)

            X_list.append(Xb)
            y_list.append(y)

            meta_list.append(
                {
                    "split": split,
                    "volume_index_in_split": int(v_idx),
                    "combo_id": row["combo_id"],
                    "ng_level": row["ng_level"],
                    "isbx_level": row["isbx_level"],
                    "ng_pct": int(row["ng_pct"]),
                    "isbx": int(row["isbx"]),
                    "seed": int(row["seed"]),
                    "volume_file": row["volume_file"],
                    "relpath": row["relpath"],
                    "orientation": "y",
                    "index": int(iy),
                    "nz": int(nz_),
                    "H": int(expected_H),
                    "ng_saved": int(ng),
                    "isbx_saved": int(isbx),
                    "seed_saved": int(vol_seed),
                }
            )

    X_base = np.stack(X_list, axis=0)  # [N,2,nz,H]
    y = np.stack(y_list, axis=0)       # [N,nz,H]

    assert_train_labels_valid(y)

    _ensure_dir(os.path.dirname(out_path))
    np.savez_compressed(
        out_path,
        X_base=X_base.astype(np.float32),
        y=y.astype(np.int16),
        n_classes=np.int32(N_CLASSES),
        ignore_index=np.int16(IGNORE_INDEX),
        raw_na_code=np.uint16(RAW_NA_CODE),
    )

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "split": split,
                "n_samples": int(X_base.shape[0]),
                "in_channels": int(X_base.shape[1]),
                "nz": int(X_base.shape[2]),
                "H": int(X_base.shape[3]),
                "n_classes": int(N_CLASSES),
                "ignore_index": int(IGNORE_INDEX),
                "raw_na_code": int(RAW_NA_CODE),
                "build_seed": int(seed),
                "n_x_sections_per_vol": int(n_x_sections_per_vol),
                "n_y_sections_per_vol": int(n_y_sections_per_vol),
                "sections": meta_list,
            },
            f,
            indent=2,
        )

    print(
        f"Saved {split} base dataset: {out_path} "
        f"(N={X_base.shape[0]}, C={X_base.shape[1]}, nz={X_base.shape[2]}, H={X_base.shape[3]})"
    )
    print(f"Meta: {meta_path}")


def plot_example(npz_path: str, meta_path: str, title: str) -> None:
    d = np.load(npz_path)
    y = d["y"]  # [N,nz,H]

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if y.shape[0] == 0:
        print("No samples to plot.")
        return

    idx = 0
    sec = meta["sections"][idx]
    yi = y[idx].astype(np.float32)
    yi[yi == IGNORE_INDEX] = np.nan

    cmap = plt.get_cmap("tab10")
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(np.ma.masked_invalid(yi), origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=N_CLASSES - 1)
    ax.set_title(
        f"{title} | combo={sec['combo_id']} | {sec['volume_file']} | "
        f"ori={sec['orientation']} idx={sec['index']} | ng={sec['ng_pct']} isbx={sec['isbx']}"
    )
    ax.set_xlabel("section axis index")
    ax.set_ylabel("z index")
    plt.tight_layout()
    plt.show()


def main():
    index_csv = os.path.join(REPO_ROOT, "data", "volumes_index.csv")
    rows = load_volume_index(index_csv)

    out_root = os.path.join(REPO_ROOT, "data_xs")
    _ensure_dir(out_root)

    # You can bump these later; for now keep them modest
    N_X = 10
    N_Y = 10

    train_npz = os.path.join(out_root, "xs_base_train.npz")
    train_meta = os.path.join(out_root, "xs_base_train_meta.json")
    test_npz = os.path.join(out_root, "xs_base_test.npz")
    test_meta = os.path.join(out_root, "xs_base_test_meta.json")

    print("Building TRAIN base dataset from volume index...")
    build_dataset_for_split(
        rows,
        split="train",
        out_path=train_npz,
        meta_path=train_meta,
        n_x_sections_per_vol=N_X,
        n_y_sections_per_vol=N_Y,
        seed=1234,
    )

    print("\nBuilding TEST base dataset from volume index...")
    build_dataset_for_split(
        rows,
        split="test",
        out_path=test_npz,
        meta_path=test_meta,
        n_x_sections_per_vol=N_X,
        n_y_sections_per_vol=N_Y,
        seed=5678,
    )

    print("\nQA/QC plots (first sample from each split)...")
    try:
        plot_example(train_npz, train_meta, "TRAIN")
    except Exception as e:
        print(f"Could not plot TRAIN example: {e}")

    try:
        plot_example(test_npz, test_meta, "TEST")
    except Exception as e:
        print(f"Could not plot TEST example: {e}")


if __name__ == "__main__":
    main()
