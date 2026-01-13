# src/pyess/generate_volumes.py
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
from flumy import Flumy

from .io_utils import ensure_dir, save_npz
from .facies_mapping import coarsen_flumy_facies


def _get_dz_hmax_res(single_volume_cfg: dict) -> float:
    """
    Determine dz using a simple precedence:
      1) if dz provided -> use it
      2) else if res provided -> dz = hmax / res
      3) else default res=6 -> dz = hmax / 6
    """
    hmax = float(single_volume_cfg["hmax_m"])

    if "dz" in single_volume_cfg and single_volume_cfg["dz"] is not None:
        dz = float(single_volume_cfg["dz"])
        if dz <= 0:
            raise ValueError(f"dz must be > 0. Got {dz}.")
        return dz

    res = int(single_volume_cfg.get("res", 6))
    if res <= 0:
        raise ValueError(f"res must be >= 1. Got {res}.")
    return float(hmax / res)


def generate_cnn_dataset(
    cfg: dict,
    out_root: str,
    n_train: int = 40,
    n_test: int = 10,
    tag_prefix: str = "volume",
    base_seed: Optional[int] = None,
) -> Dict[str, List[str]]:
    """
    Generate FluMy volumes using the *single_volume* config, varying only the random seed.

    Output:
      {out_root}/train/volume_001.npz ... volume_{n_train:03d}.npz
      {out_root}/test/ volume_{n_train+1:03d}.npz ... volume_{n_train+n_test:03d}.npz

    Saved arrays/metadata in each npz:
      fac   : coarsened facies codes {2,5,8,9,255}
      grain : float32
      age   : float32
      nx, ny, nz, mesh, dz, hmax, ng, isbx, zul, seed

    Returns:
      {"train": [paths...], "test": [paths...]}
    """
    sv = cfg["single_volume"]

    nx = int(sv["nx"])
    ny = int(sv["ny"])
    mesh = float(sv["mesh_m"])
    hmax = float(sv["hmax_m"])
    ng = int(round(sv["ng_pct"]))     # expected 1..99 (percent)
    isbx = int(round(sv["isbx"]))     # expected 20..160 (per your checks)

    zul = float(sv.get("zul_m", 4.0 * hmax))
    dz = _get_dz_hmax_res(sv)

    export_height_m = float(sv.get("export_height_m", 9.0))
    nz = int(round(export_height_m / dz))

    # Seed selection
    seed0 = int(sv.get("seed", 0)) if base_seed is None else int(base_seed)

    # Sanity checks (keep consistent with your current bounds)
    if not (1 <= ng <= 99):
        raise ValueError(f"ng must be 1..99 (%). Got {ng}.")
    if not (20 <= isbx <= 160):
        raise ValueError(f"isbx must be 20..160. Got {isbx}.")
    if nz <= 0:
        raise ValueError("export_height_m / dz produced nz <= 0.")

    # Output dirs
    train_dir = os.path.join(out_root, "train")
    test_dir = os.path.join(out_root, "test")
    ensure_dir(train_dir)
    ensure_dir(test_dir)

    n_total = n_train + n_test
    written_train: List[str] = []
    written_test: List[str] = []

    for i in range(1, n_total + 1):
        seed = seed0 + (i - 1)

        flsim = Flumy(nx, ny, mesh, True)
        ok = flsim.launch(seed, hmax, isbx, ng, zul)
        if not ok:
            raise RuntimeError(f"FluMy launch failed at i={i} (seed={seed}).")

        fac_raw, grain, age = flsim.getBlock(dz, zb=0, nz=nz)

        # Canonical coarsening (keeps 255 as NA)
        fac = coarsen_flumy_facies(fac_raw, unknown_to_na=True).astype(np.uint16)

        subdir = train_dir if i <= n_train else test_dir
        path = os.path.join(subdir, f"{tag_prefix}_{i:03d}.npz")

        save_npz(
            path,
            fac=fac,
            grain=np.asarray(grain, dtype=np.float32),
            age=np.asarray(age, dtype=np.float32),
            nx=np.int32(nx),
            ny=np.int32(ny),
            nz=np.int32(nz),
            mesh=np.float32(mesh),
            dz=np.float32(dz),
            hmax=np.float32(hmax),
            ng=np.int32(ng),
            isbx=np.int32(isbx),
            zul=np.float32(zul),
            seed=np.int64(seed),
        )

        (written_train if i <= n_train else written_test).append(path)

    return {"train": written_train, "test": written_test}


__all__ = ["generate_cnn_dataset"]
