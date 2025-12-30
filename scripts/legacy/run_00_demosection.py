import sys, os
HERE = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(HERE, '..')))
sys.path.append(os.path.abspath(os.path.join(HERE, '..', 'src')))

from flumy import Flumy, showSection, getProps
from pyess.io_utils import load_config, ensure_dir, load_npz
from pyess.generate_volumes import generate_one
from pyess.plotting import three_panel_facies
from pyess.plotting import plot_facies_section_depth

# 1) generate the demo volume (or reuse if already exists)
cfg = load_config("../config.yml")
ensure_dir("../data/volumes")
npz_path = generate_one(cfg, "../data/volumes", tag="demo")

# 2) load arrays
vol = load_npz(npz_path)
fac = vol["fac"]          # shape (nx, ny, nz)
dz  = float(vol["dz"])
mesh = float(vol["mesh"])

# 3) pick the SAME sections as in the demo:
ix_demo = 50   # cross-flow example in demo
iy_demo = 20   # along-flow example in demo
ve = 6

# --- Built-in demo plots (for reference) ---
# cross-flow: fixed X -> fac[50, :, :]
showSection(fac = fac[ix_demo, :, :], size = 10, legend = 1, title="FluMy showSection: fac[50,:,:] (cross-flow)")

# Cross-flow (fixed X)
plot_facies_section_depth(fac[50,:,:], dz, mesh, axis="x", index_val=50,
                          ve=ve, fig_width_in=12.0, )


three_panel_facies(fac, mesh, dz, title="Facies (FluMy)", map_depth_m=5, depth_down=True, ve=6.0)

# plot_section_depth_exactVE(fac[50,:,:], dz, mesh, ve=1,   fig_width_in=12, axis="x", index_val=50)
# plot_section_depth_exactVE(fac[50,:,:], dz, mesh, ve=10,  fig_width_in=12, axis="x", index_val=50)
# plot_section_depth_exactVE(fac[50,:,:], dz, mesh, ve=100, fig_width_in=12, axis="x", index_val=50)
