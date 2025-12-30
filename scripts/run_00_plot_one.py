# scripts/run_00_plot_one.py
import numpy as np
from flumy import showSection 
from pyess.io_utils import load_npz
from pyess.plotting import plot_facies_section_depth, three_panel_facies, three_panel_grainsize
vol = load_npz("../data/test/volume_041.npz")
# vol = load_npz("../data/volumes/vol_single.npz")

fac  = vol["fac"]
gs = vol['grain']                 # shape (nx, ny, nz)
mesh = float(vol["mesh"])
dz   = float(vol["dz"])
ve = 6
ix = 159


showSection(fac = fac[:,ix,:], size = 10, legend = 1, aspect=1)

# Cross-flow (fixed X)
plot_facies_section_depth(fac[:,ix,:], dz, mesh, axis="y", index_val=ix,
                          ve=ve, fig_width_in=12.0, )


# three_panel_facies(fac, mesh, dz, title="Facies (FluMy)", map_depth_m=0)

# Classes (discrete legend, FluMy palette & names)
# three_panel_grainsize(gs, mesh, dz,
#                       title="Grain size",
#                       map_depth_m=0.0,
#                       label_mode="desc")

# # Numeric mm (log colorbar)
# three_panel_grainsize(gs, mesh, dz,
#                       title="Grain size",
#                       map_depth_m=0.0,
#                       label_mode="mm")