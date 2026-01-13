# scripts/run_03_makeCNNvolumes.py
import os
import csv
import copy
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))

from pyess.io_utils import load_config, ensure_dir
from pyess.generate_volumes import generate_cnn_dataset


def _abs_from_repo(rel_path: str) -> str:
    """Resolve a repo-relative path (like 'data/volumes') to an absolute path."""
    repo_root = os.path.abspath(os.path.join(HERE, ".."))
    return os.path.abspath(os.path.join(repo_root, rel_path))


def _ordered_levels(d: dict):
    """
    Return keys in a sensible low/med/high order if present, otherwise insertion order.
    """
    preferred = ["low", "med", "medium", "high"]
    keys = list(d.keys())
    out = [k for k in preferred if k in keys]
    out += [k for k in keys if k not in out]
    return out


def main():
    # Load config
    cfg_path = os.path.join(HERE, "..", "config.yml")
    cfg = load_config(cfg_path)

    if "experiment" not in cfg:
        raise RuntimeError(
            "config.yml is missing top-level 'experiment:' block. "
            "Add it (base_seed, n_train_per_combo, n_test_per_combo, ng_levels, isbx_levels, out_root)."
        )

    exp = cfg["experiment"]

    base_seed = int(exp.get("base_seed", 10000))
    n_train = int(exp.get("n_train_per_combo", 20))
    n_test = int(exp.get("n_test_per_combo", 5))

    ng_levels = exp.get("ng_levels", {})
    isbx_levels = exp.get("isbx_levels", {})

    if not ng_levels or not isbx_levels:
        raise RuntimeError("experiment.ng_levels and experiment.isbx_levels must be defined in config.yml")

    out_root_rel = exp.get("out_root", "data/volumes")
    out_root = _abs_from_repo(out_root_rel)
    ensure_dir(out_root)

    combo_fmt = exp.get("combo_name_fmt", "ng_{ng_level}__isbx_{isbx_level}")

    # Index output location (store next to your data folder by default)
    # If out_root is data/volumes, this becomes data/volumes_index.csv
    index_path = os.path.join(os.path.dirname(out_root), "volumes_index.csv")

    print("Config:", cfg_path)
    print("Output root:", out_root)
    print("Index file:", index_path)
    print(f"Per-combo: n_train={n_train}, n_test={n_test}, base_seed={base_seed}")
    print("ng levels:", ng_levels)
    print("isbx levels:", isbx_levels)

    # Build deterministic combo order
    ng_order = _ordered_levels(ng_levels)
    isbx_order = _ordered_levels(isbx_levels)

    rows = []
    combo_idx = 0

    for ng_level in ng_order:
        for isbx_level in isbx_order:
            ng_val = int(ng_levels[ng_level])
            isbx_val = int(isbx_levels[isbx_level])

            combo_id = combo_fmt.format(ng_level=ng_level, isbx_level=isbx_level)
            combo_dir = os.path.join(out_root, combo_id)
            ensure_dir(combo_dir)

            # Copy cfg and override just the parameters we vary
            cfg_combo = copy.deepcopy(cfg)
            cfg_combo["single_volume"]["ng_pct"] = ng_val
            cfg_combo["single_volume"]["isbx"] = isbx_val

            # Deterministic seed block per combo
            combo_seed0 = base_seed + combo_idx * 1000

            print(f"\n=== Generating combo {combo_idx+1:02d}/09: {combo_id} ===")
            print(f"ng_pct={ng_val}, isbx={isbx_val}, seed0={combo_seed0}")
            print("Writing to:", combo_dir)

            result = generate_cnn_dataset(
                cfg_combo,
                out_root=combo_dir,
                n_train=n_train,
                n_test=n_test,
                tag_prefix="volume",
                base_seed=combo_seed0,
            )

            # Record rows for train files
            for i0, path in enumerate(result["train"]):
                vol_num = i0 + 1  # 1-based within combo
                seed = combo_seed0 + i0
                rows.append(
                    {
                        "combo_id": combo_id,
                        "ng_level": ng_level,
                        "isbx_level": isbx_level,
                        "ng_pct": ng_val,
                        "isbx": isbx_val,
                        "split": "train",
                        "volume_num": vol_num,
                        "volume_file": os.path.basename(path),
                        "relpath": os.path.relpath(path, os.path.abspath(os.path.join(HERE, ".."))),
                        "seed": seed,
                    }
                )

            # Record rows for test files
            for j0, path in enumerate(result["test"]):
                vol_num = n_train + j0 + 1
                seed = combo_seed0 + (n_train + j0)
                rows.append(
                    {
                        "combo_id": combo_id,
                        "ng_level": ng_level,
                        "isbx_level": isbx_level,
                        "ng_pct": ng_val,
                        "isbx": isbx_val,
                        "split": "test",
                        "volume_num": vol_num,
                        "volume_file": os.path.basename(path),
                        "relpath": os.path.relpath(path, os.path.abspath(os.path.join(HERE, ".."))),
                        "seed": seed,
                    }
                )

            combo_idx += 1

    # Write index CSV
    fieldnames = [
        "combo_id",
        "ng_level",
        "isbx_level",
        "ng_pct",
        "isbx",
        "split",
        "volume_num",
        "volume_file",
        "relpath",
        "seed",
    ]

    ensure_dir(os.path.dirname(index_path))
    with open(index_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print("\nDone.")
    print(f"Wrote {len(rows)} volume rows to: {index_path}")
    print(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")


if __name__ == "__main__":
    main()
