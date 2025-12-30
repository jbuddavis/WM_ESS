# scripts/run_04_make_cnn_dataset.py
import os
HERE = os.path.dirname(os.path.abspath(__file__))

from pyess.io_utils import load_config, ensure_dir
from pyess.generate_volumes import generate_cnn_dataset

# 1) load config (same one you use elsewhere)
cfg = load_config(os.path.join(HERE, '..', 'config.yml'))  # same pattern as the demo runner
# 2) output root = ../data (will create ../data/train and ../data/test)
out_root = os.path.join(HERE, '..', 'data')
ensure_dir(out_root)

# 3) generate 40 train + 10 test, continuous numbering; vary seeds
result = generate_cnn_dataset(cfg, out_root=out_root, n_train=40, n_test=10,
                              tag_prefix="volume", base_seed=None)

print("Train files:", len(result["train"]))
print("Test  files:", len(result["test"]))
print("Example:", (result["train"][:1] or result["test"][:1]))
