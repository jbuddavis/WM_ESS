import os, json, yaml, numpy as np, pandas as pd

def load_config(path="config.yml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

def save_npz(path, **arrays):
    ensure_dir(os.path.dirname(path))
    np.savez_compressed(path, **arrays)

def load_npz(path):
    with np.load(path) as data:
        return {k: data[k] for k in data}

def save_csv(df, path):
    ensure_dir(os.path.dirname(path))
    df.to_csv(path, index=False)
