import glob
from pyess.io_utils import load_config, ensure_dir
from pyess.sample_boreholes import sample_for_volume

cfg = load_config("../config.yml")
ensure_dir("../data/boreholes")
paths = glob.glob("../data/volumes/*.npz")
for p in paths:
    sample_for_volume(p, "../data/boreholes", cfg["sampling"]["densities_wells"],
                      noise_sigma=cfg["sampling"]["log_noise_sigma"],
                      gap_prob=cfg["sampling"]["gap_prob"])
