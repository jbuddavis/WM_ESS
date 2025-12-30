from pyess.io_utils import load_config, ensure_dir
from pyess.generate_volumes import generate_ensemble, generate_one

cfg = load_config("../config.yml")
ensure_dir("../data/volumes")

# --- CHOOSE ONE MODE ---
RUN_SINGLE = True   # set False to run full ensemble later

if RUN_SINGLE:
    path = generate_one(cfg, "../data/volumes", tag="single")
    print("Saved:", path)
else:
    generate_ensemble(cfg, "../data/volumes")
    print("Ensemble saved to ../data/volumes")