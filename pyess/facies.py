# src/pyess/facies.py
# Flumy-style facies IDs, names, and colors; plus a grain-size palette.
import matplotlib as mpl
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

# IDs & names aligned to the Flumy user guide facies list.
# Colors chosen to be geology-friendly (channel sand ~ yellow, levee ~ tan/green, muds ~ blue/gray).
FACIES = {
    0:  {"abbr": "UDF", "name": "Undefined",             "color": "#9999E6"},
    1:  {"abbr": "CL",  "name": "Channel Lag",           "color": "#FF8000"},
    2:  {"abbr": "PB",  "name": "Point Bar / LAPs",      "color": "#FFD700"},  # channel/point-bar = yellow
    3:  {"abbr": "SP",  "name": "Sand Plug",             "color": "#C0C08C"},
    4:  {"abbr": "CS1", "name": "Crevasse Splay I",      "color": "#CC7F33"},
    5:  {"abbr": "CCH", "name": "Splay II Channels",     "color": "#CCFF33"},
    6:  {"abbr": "CS2", "name": "Crevasse Splay II",     "color": "#CCCC33"},
    7:  {"abbr": "LV",  "name": "Levee",                 "color": "#66CC33"},
    8:  {"abbr": "OB",  "name": "Overbank",              "color": "#00FF00"},
    9:  {"abbr": "MP",  "name": "Mud Plug",              "color": "#00CC80"},
    10: {"abbr": "HP",  "name": "Hemipelagic Plug",      "color": "#808080"},
    11: {"abbr": "WL",  "name": "Wetland",               "color": "#D973D9"},
    12: {"abbr": "DR",  "name": "Draping",               "color": "#99CCE6"},
    13: {"abbr": "PL",  "name": "Pelagic",               "color": "#FFCCFF"},
}

def get_facies_palette(codes=None):
    """
    Return (codes_sorted, names, colors, cmap, norm) for the provided facies codes.
    If codes is None, include all known FACIES IDs (0..13).
    """
    if codes is None:
        codes_sorted = sorted(FACIES.keys())
    else:
        codes_sorted = sorted(int(c) for c in np.unique(codes) if int(c) in FACIES)

    names  = [f'{FACIES[c]["abbr"]} – {FACIES[c]["name"]}' for c in codes_sorted]
    colors = [FACIES[c]["color"] for c in codes_sorted]

    cmap = ListedColormap(colors, name="flumy_facies")
    # We plot remapped indices 0..K-1, so use simple -0.5..K-0.5 bins
    K = len(codes_sorted)
    boundaries = np.arange(-0.5, K + 0.5, 1.0)
    norm = BoundaryNorm(boundaries, K)
    return codes_sorted, names, colors, cmap, norm

# ---------- Optional grain-size palette (0..15 classes) ----------
# Inspired by the guide’s "Default Grain Sizes" band (approximate colors).
# FluMy grain-size class names (0..15)
GRAIN_CLASS_DESC = [
    "Undefined",
    "Clay (11–14)", "Clay (9–10)", "Clay (8)",
    "Silt (7)", "Silt (6)", "Silt (5)", "Silt (4)",
    "Very Fine Sand (3)", "Fine Sand (2)", "Medium Sand (1)", "Coarse Sand (0)",
    "Very Coarse Sand (−1)", "Gravel (−2)", "Pebble (−3:−5)", "Cobble (−6:−8)",
]

def get_grainsize_palette(classes_present, custom_colors=None):
    """
    Return (classes_sorted, names, colors, cmap, norm) for grain-size classes.

    Parameters
    ----------
    classes_present : array-like of ints in [0..15]
    custom_colors   : Optional[Dict[int, str]] mapping class->hex (e.g., {1:"#7bbf6a", ...})

    Notes
    -----
    - The default palette is arranged to visually match FluMy's "Default Grain Sizes":
      Undefined (blue-purple) → Clays (green) → Silts (yellow-green) → Sands (yellow→orange)
      → Gravel/Pebble/Cobble (orange→red).
    - You can paste exact hex codes later via `custom_colors` to perfectly match your guide.
    """

    # --- DEFAULT PALETTE (approximate FluMy default) ---
    # 0..15: 0 Undefined, 1..3 Clay, 4..7 Silt, 8..11 Sands, 12..15 Coarser
    default_hex = {
        0:  "#9999E5",  # Undefined (periwinkle/blue-purple)
        1:  "#78B533",  # Clay (11–14)
        2:  "#96BF38",  # Clay (9–10)
        3:  "#B0CC42",  # Clay (8)
        4:  "#C7D64C",  # Silt (7)
        5:  "#D9DB54",  # Silt (6)
        6:  "#E8E357",  # Silt (5)
        7:  "#EDE03D",  # Silt (4)
        8:  "#F0E03D",  # Very Fine Sand (3)
        9:  "#F7DE1F",  # Fine Sand (2)
        10: "#FFD60D",  # Medium Sand (1)
        11: "#F7B00D",  # Coarse Sand (0)
        12: "#F08A0A",  # Very Coarse Sand (−1)
        13: "#ED700D",  # Gravel (−2)
        14: "#E85214",  # Pebble (−3:−5)
        15: "#E63817",  # Cobble (−6:−8)
    }

    # Apply user overrides if provided
    if custom_colors:
        default_hex = {**default_hex, **custom_colors}

    classes_present = np.sort(np.unique(np.asarray(classes_present, dtype=int)))
    names  = [GRAIN_CLASS_DESC[c] for c in classes_present]
    colors = [mpl.colors.to_rgba(default_hex[int(c)]) for c in classes_present]

    # Discrete colormap for imshow
    cmap = mpl.colors.ListedColormap(colors)
    bounds = np.arange(-0.5, len(classes_present) + 0.5, 1.0)
    norm = mpl.colors.BoundaryNorm(bounds, cmap.N)

    return classes_present, names, colors, cmap, norm
