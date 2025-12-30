import numpy as np
from tqdm import trange
from flumy import Flumy
from .io_utils import ensure_dir, save_npz
import os

def _rand_in(rng, lo, hi):
    return float(rng.uniform(lo, hi))

# --- keep existing imports and generate_ensemble(...) ---

def generate_one(cfg, out_dir, tag="single"):
    """
    Deterministic single volume, mirroring the official demo:
    dz = hmax / res; nz = export_height_m / dz; zul from config.
    """
    from flumy import Flumy
    from .io_utils import ensure_dir, save_npz
    import numpy as np

    sv = cfg["single_volume"]
    nx   = int(sv["nx"])
    ny   = int(sv["ny"])
    mesh = float(sv["mesh_m"])
    hmax = float(sv["hmax_m"])
    ng   = int(round(sv["ng_pct"]))        # int (1..99)
    isbx = int(round(sv["isbx"]))          # int
    seed = int(sv["seed"])
    dz   = float(sv.get("dz", 30))
    res  = int(hmax/dz)
    
    zul  = float(sv.get("zul_m", 4.0 * hmax))
    nz   = int(round(float(sv.get("export_height_m", 9.0)) / dz))

    # sanity
    if not (1 <= ng <= 99):
        raise ValueError(f"ng must be 1..99 (%). Got {ng}.")
    if not (20 <= isbx <= 160):
        raise ValueError(f"isbx must be 20..160. Got {isbx}.")
    if nz <= 0:
        raise ValueError("export_height_m / dz produced nz <= 0.")

    ensure_dir(out_dir)
    flsim = Flumy(nx, ny, mesh, True)
    ok = flsim.launch(seed, hmax, isbx, ng, zul)
    if not ok:
        raise RuntimeError("FluMy launch failed for single volume.")

    fac, grain, age = flsim.getBlock(dz, zb=0 ,nz=nz)

    save_npz(f"{out_dir}/vol_{tag}.npz",
             fac=fac.astype(np.int16),
             grain=grain.astype(np.float32),
             age=age.astype(np.float32),
             nx=np.int32(nx), ny=np.int32(ny), nz=np.int32(nz),
             mesh=np.float32(mesh), dz=np.float32(dz),
             hmax=np.float32(hmax), ng=np.int32(ng),
             isbx=np.int32(isbx), zul=np.float32(zul))
    return f"{out_dir}/vol_{tag}.npz"



def generate_ensemble(cfg, out_dir):
    ensure_dir(out_dir)
    rng = np.random.default_rng(123)
    nx, ny, mesh = cfg["ensemble"]["nx"], cfg["ensemble"]["ny"], cfg["ensemble"]["mesh_m"]

    for i in trange(cfg["ensemble"]["n_volumes"], desc="Generating FluMy volumes"):
        hmax = float(_rand_in(rng, *cfg["ensemble"]["hmax_m_range"]))
        ng   = int(round(_rand_in(rng, *cfg["ensemble"]["ng_pct_range"])))   # int %
        isbx = int(round(_rand_in(rng, *cfg["ensemble"]["isbx_range"])))     # int
        zul  = float(hmax * _rand_in(rng, *cfg["ensemble"]["zul_factor_range"]))

        f = Flumy(nx, ny, mesh, True)
        ok = f.launch(int(rng.integers(0, 1e9)), hmax, isbx, ng, zul)
        if not ok:
            continue

        res = 6
        dz  = hmax / res
        nz  = int(zul / dz)
        fac, grain, age = f.getBlock(dz, zb=0 ,nz=nz)

        save_npz(f"{out_dir}/vol_{i:04d}.npz",
                 fac=fac.astype(np.int16),
                 grain=grain.astype(np.float32),
                 age=age.astype(np.float32),
                 nx=np.int32(nx), ny=np.int32(ny), nz=np.int32(nz),
                 mesh=np.float32(mesh), dz=np.float32(dz),
                 hmax=np.float32(hmax), ng=np.float32(ng),
                 isbx=np.float32(isbx), zul=np.float32(zul))

def generate_cnn_dataset(cfg,
                         out_root: str,
                         n_train: int = 40,
                         n_test: int = 10,
                         tag_prefix: str = "volume",
                         base_seed: int | None = None) -> dict:
    """
    Create N volumes using the *single_volume* config (fixed params),
    varying only the random seed. Writes:
      {out_root}/train/volume_001.npz ... volume_040.npz
      {out_root}/test/  volume_041.npz ... volume_050.npz

    Returns a dict with lists of written paths.
    """
    from flumy import Flumy
    import numpy as np
    from .io_utils import ensure_dir, save_npz

    sv = cfg["single_volume"]
    nx   = int(sv["nx"])
    ny   = int(sv["ny"])
    mesh = float(sv["mesh_m"])
    hmax = float(sv["hmax_m"])
    ng   = int(round(sv["ng_pct"]))      # 1..99
    isbx = int(round(sv["isbx"]))
    dz   = float(sv.get("dz", hmax / max(int(sv.get("res", max(1, int(hmax / 5)))), 1)))
    zul  = float(sv.get("zul_m", 4.0 * hmax))
    nz   = int(round(float(sv.get("export_height_m", 9.0)) / dz))
    seed0 = int(sv.get("seed", 0)) if base_seed is None else int(base_seed)

    if not (1 <= ng <= 99):
        raise ValueError(f"ng must be 1..99 (%). Got {ng}.")
    if not (20 <= isbx <= 160):
        raise ValueError(f"isbx must be 20..160. Got {isbx}.")
    if nz <= 0:
        raise ValueError("export_height_m / dz produced nz <= 0.")

    # Output dirs
    train_dir = os.path.join(out_root, "train")
    test_dir  = os.path.join(out_root, "test")
    ensure_dir(train_dir); ensure_dir(test_dir)

    n_total = n_train + n_test
    written_train, written_test = [], []

    for i in range(1, n_total + 1):
        # seeds: seed0, seed0+1, ...
        seed = seed0 + (i - 1)

        # simulate
        flsim = Flumy(nx, ny, mesh, True)
        ok = flsim.launch(seed, hmax, isbx, ng, zul)
        if not ok:
            raise RuntimeError(f"FluMy launch failed at i={i} (seed={seed}).")

        fac, grain, age = flsim.getBlock(dz, zb=0, nz=nz)
        
        
        # --------- NEW: remap facies to 4 classes ---------
        # Work on an int16 copy
        fac = fac.astype(np.int16, copy=True)
        
        # 1–4 -> 2
        mask_1_4 = (fac >= 1) & (fac <= 4)
        fac[mask_1_4] = 2
        
        # 5–6 -> 5
        mask_5_6 = (fac == 5) | (fac == 6)
        fac[mask_5_6] = 5
        
        # 7–8 -> 8
        mask_7_8 = (fac == 7) | (fac == 8)
        fac[mask_7_8] = 8
        
        # 9–13 -> 9
        mask_9_13 = (fac >= 9) & (fac <= 13)
        fac[mask_9_13] = 9
        
        # NOTE: any other facies (e.g. 255 as NA) are untouched

        # decide split and filename
        subdir = train_dir if i <= n_train else test_dir
        path   = os.path.join(subdir, f"{tag_prefix}_{i:03d}.npz")

        save_npz(path,
                 fac=fac.astype(np.int16),
                 grain=grain.astype(np.float32),
                 age=age.astype(np.float32),
                 nx=np.int32(nx), ny=np.int32(ny), nz=np.int32(nz),
                 mesh=np.float32(mesh), dz=np.float32(dz),
                 hmax=np.float32(hmax), ng=np.int32(ng),
                 isbx=np.int32(isbx), zul=np.float32(zul),
                 seed=np.int64(seed))
        (written_train if i <= n_train else written_test).append(path)

    return {"train": written_train, "test": written_test}

