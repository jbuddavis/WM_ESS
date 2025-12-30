import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LogNorm
import matplotlib.patches as mpatches
from .facies import get_facies_palette, get_grainsize_palette
import matplotlib.patheffects as pe
import pandas as pd

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def _remap_to_indices(values, codes_sorted):
    """Map actual class/facies codes in `values` to contiguous 0..K-1 indices for plotting."""
    lut = {int(c): i for i, c in enumerate(codes_sorted)}
    vec = np.vectorize(lambda v: lut.get(int(v), -1), otypes=[np.int16])
    return vec(values)

def _xy_from_mesh(nx, ny, mesh):
    """
    Accept either a scalar mesh (cell size, m) or a dict {"x":..., "y":...}.
    Returns (x, y, x_max, y_max).
    """
    if isinstance(mesh, dict):
        x = np.asarray(mesh["x"])
        y = np.asarray(mesh["y"])
        x_max = float(x[-1]) if x.size else float(nx)
        y_max = float(y[-1]) if y.size else float(ny)
    else:
        m = float(mesh)
        x = np.arange(nx) * m
        y = np.arange(ny) * m
        x_max = nx * m
        y_max = ny * m
    return x, y, x_max, y_max

def _k_from_map_depth_top_is_high(nz, dz, map_depth_m):
    """
    FluMy convention we use here: TOP is k = nz-1, BOTTOM is k = 0.
    Given a desired depth (m) below the top, return the Z index k.
        depth = 0   -> k = nz-1
        depth = dz  -> k = nz-2
    """
    if map_depth_m is None:
        return nz - 1
    steps = int(round(float(map_depth_m) / max(dz, 1e-12)))
    return int(np.clip((nz - 1) - steps, 0, nz - 1))

def _figure_size_from_data(x_len_m, z_len_m, ve=1.0, target_width_in=12.0, min_height_in=3.0, max_height_in=8.0):
    """
    Choose a figure size so sections don't look squashed.
    Height is scaled by (z_len_m * ve / x_len_m) relative to width.
    """
    width_in = float(target_width_in)
    height_in = max(min_height_in, min(max_height_in, width_in * (z_len_m * ve) / max(x_len_m, 1e-9)))
    return width_in, height_in

# ----- FluMy grain classes -----
# 0..15: Undefined, Clay(11–14), Clay(9–10), Clay(8), Silt(7), Silt(6), Silt(5), Silt(4),
#        Very Fine Sand(3), Fine Sand(2), Medium Sand(1), Coarse Sand(0),
#        Very Coarse Sand(-1), Gravel(-2), Pebble(-3:-5), Cobble(-6:-8)
GRAIN_CLASS_DESC = [
    "Undefined",
    "Clay (11–14)", "Clay (9–10)", "Clay (8)",
    "Silt (7)", "Silt (6)", "Silt (5)", "Silt (4)",
    "Very Fine Sand (3)", "Fine Sand (2)", "Medium Sand (1)", "Coarse Sand (0)",
    "Very Coarse Sand (−1)", "Gravel (−2)", "Pebble (−3:−5)", "Cobble (−6:−8)",
]
# Wentworth φ approx (user table)
GRAIN_CLASS_PHI = [np.nan, 11, 9.5, 8, 7, 6, 5, 4, 3, 2, 1, 0, -1, -2, -4, -5]
# Grain size (mm) (user table)
GRAIN_CLASS_MM  = [np.nan, 0.00049, 0.00138, 0.00391, 0.00781, 0.01563, 0.03125,
                   0.06250, 0.12500, 0.25000, 0.50000, 1.00000, 2.00000,
                   4.00000, 16.00000, 32.00000]

def _grain_to_class(gs_float):
    """
    Map FluMy grain values (discrete ticks at k/16, k=1..16) to classes 0..15:
      0.0625 -> 0 (Undefined)
      0.125  -> 1 (Clay 11–14)
      ...
      1.000  -> 15 (Cobble)
    Robust to tiny FP noise by rounding to nearest 1/16.
    """
    import numpy as np
    gs = np.asarray(gs_float, dtype=float)

    # Snap to nearest 1/16, then shift to 0-based class index
    cls = np.rint(gs * 16.0).astype(np.int16) - 1

    # Clip to [0, 15]
    cls = np.clip(cls, 0, 15, out=cls)

    return cls

def _grain_class_to_mm(cls: np.ndarray) -> np.ndarray:
    """Map class indices (0..15) to grain size (mm); class 0 -> NaN."""
    mm = np.array(GRAIN_CLASS_MM, dtype=float)
    out = mm[np.clip(cls, 0, 15)]
    out[cls == 0] = np.nan
    return out


# ------------------------------------------------------------
# Facies plotting (3-panel)
# ------------------------------------------------------------
def three_panel_facies(
    fac, mesh, dz,
    title="Facies (FluMy)",
    map_depth_m=None,
    depth_down=True,
    fig_width_in=16.0,
    legend_row_in=0.9,
    legend_cols=8,
    dpi=120,
):
    """
    Three-panel facies plot (no VE knob).
    - Map: plan-view true scale (equal aspect), near-top slice at map_depth_m.
    - Sections: depth (m) increasing downward (if depth_down=True), aspect='auto'.
    - Legend in a reserved footer (no overlap with axes labels).
    """
    from .facies import get_facies_palette

    nx, ny, nz = fac.shape

    # mesh handling
    if isinstance(mesh, dict):
        x = np.asarray(mesh["x"]); y = np.asarray(mesh["y"])
        x_max = float(x[-1]) if x.size else float(nx)
        y_max = float(y[-1]) if y.size else float(ny)
    else:
        m = float(mesh)
        x = np.arange(nx) * m; y = np.arange(ny) * m
        x_max = nx * m; y_max = ny * m

    # palette for present codes
    codes_present = np.unique(fac)
    classes_sorted, names, colors, cmap, _ = get_facies_palette(codes_present)

    # remap to contiguous indices for imshow
    lut = {int(c): i for i, c in enumerate(classes_sorted)}
    vec = np.vectorize(lambda v: lut.get(int(v), -1), otypes=[np.int16])
    fac_idx = vec(fac)

    # slice index from depth below top (top is k=nz-1)
    def k_from_depth(depth_m):
        if depth_m is None:
            return nz - 1
        steps = int(round(float(depth_m) / max(dz, 1e-12)))
        return int(np.clip((nz - 1) - steps, 0, nz - 1))

    k_map = k_from_depth(map_depth_m)
    ix, iy = nx // 2, ny // 2
    z_len_m = float(nz) * float(dz)

    # simple figure sizing (no VE): give sections reasonable vertical space
    # Height heuristic: proportional to (z_len / max(x_max, y_max)), but clamped.
    height_guess = fig_width_in * (z_len_m / max(max(x_max, y_max), 1e-9)) * 2.0
    plot_h_in = max(4.5, min(8.0, height_guess))
    footer_h_in = float(legend_row_in)
    fig_h_in = plot_h_in + footer_h_in

    # layout: [plots ; legend]
    fig = plt.figure(figsize=(fig_width_in, fig_h_in), dpi=dpi)
    gs  = GridSpec(2, 3,
                   height_ratios=[plot_h_in, footer_h_in],
                   width_ratios=[1.15, 1.0, 1.0],
                   hspace=0.18, wspace=0.18)

    ax_map = fig.add_subplot(gs[0, 0])
    ax_x   = fig.add_subplot(gs[0, 1])
    ax_y   = fig.add_subplot(gs[0, 2])
    ax_leg = fig.add_subplot(gs[1, :]); ax_leg.set_axis_off()

    # --- Map (plan view, true scale) ---
    ax_map.imshow(
        fac_idx[:, :, k_map].T, origin="lower",
        extent=(0, x_max, 0, y_max),
        cmap=cmap, vmin=-0.5, vmax=len(classes_sorted)-0.5,
        interpolation="nearest"
    )
    ax_map.set_aspect('equal', adjustable='box')
    ax_map.set_xlabel("X (m)"); ax_map.set_ylabel("Y (m)")
    depth_txt = 0.0 if map_depth_m is None else float(map_depth_m)
    ax_map.set_title(f"Map (depth ≈ {depth_txt:.1f} m below top)")
    # crosshair showing section lines
    ax_map.axvline(x[ix] if x.size else ix * (x_max/max(nx,1)), ls="--", c="k", lw=1)
    ax_map.axhline(y[iy] if y.size else iy * (y_max/max(ny,1)), ls=":",  c="k", lw=1)

    # --- X-section @ Y=mid (depth down, meters) ---
    sec_x = fac_idx[:, iy, :]
    if depth_down:
        sec_x = np.flip(sec_x, axis=1)
    ax_x.imshow(
        sec_x.T, origin="upper" if depth_down else "lower",
        extent=(0, x_max, 0, z_len_m),
        cmap=cmap, vmin=-0.5, vmax=len(classes_sorted)-0.5,
        interpolation="nearest", aspect="auto"
    )
    ax_x.set_ylim(0, z_len_m)
    ax_x.set_xlabel("X (m)")
    ax_x.set_ylabel("Depth (m)" if depth_down else "Z (m)")
    ax_x.set_title(f"X-section @ Y ≈ {(y[iy] if y.size else iy*(y_max/max(ny,1))):.0f} m")

    # --- Y-section @ X=mid (depth down, meters) ---
    sec_y = fac_idx[ix, :, :]
    if depth_down:
        sec_y = np.flip(sec_y, axis=1)
    ax_y.imshow(
        sec_y.T, origin="upper" if depth_down else "lower",
        extent=(0, y_max, 0, z_len_m),
        cmap=cmap, vmin=-0.5, vmax=len(classes_sorted)-0.5,
        interpolation="nearest", aspect="auto"
    )
    ax_y.set_ylim(0, z_len_m)
    ax_y.set_xlabel("Y (m)")
    ax_y.set_ylabel("Depth (m)" if depth_down else "Z (m)")
    ax_y.set_title(f"Y-section @ X ≈ {(x[ix] if x.size else ix*(x_max/max(nx,1))):.0f} m")

    # --- Legend in footer (no overlap) ---
    handles = [Patch(facecolor=colors[i], edgecolor="k", label=names[i])
               for i in range(len(classes_sorted))]
    ax_leg.legend(handles=handles, loc="center",
                  ncol=min(legend_cols, len(handles)), frameon=True)

    fig.suptitle(title, y=0.98)
    plt.show()


# ------------------------------------------------------------
# Grain-size plotting (3-panel; same Z convention)
# ------------------------------------------------------------
def three_panel_grainsize(
    gs, mesh, dz,
    title="Grain size",
    map_depth_m=None,
    depth_down=True,
    fig_width_in=16.0,
    footer_row_in=0.9,      # legend or colorbar band
    legend_cols=8,
    label_mode="desc",      # 'desc' for classes (legend), 'mm' for numeric (colorbar)
    dpi=120,
):
    """
    Three-panel grain-size plot (no VE knob).
      - Map: plan-view true scale (equal aspect), near-top slice at map_depth_m.
      - Sections: depth (m) increasing downward (if depth_down=True), aspect='auto'.
      - Footer: legend (desc) or colorbar (mm) in a reserved band to avoid overlap.
    """
    from .facies import get_grainsize_palette
    # Helpers assumed present in your module:
    #   _grain_to_class(gs) -> classes 0..15
    #   _grain_class_to_mm(cls) -> grain size (mm) with NaN for class 0

    # --------------- Grid & axes extents ---------------
    nx, ny, nz = gs.shape
    if isinstance(mesh, dict):
        x = np.asarray(mesh["x"]); y = np.asarray(mesh["y"])
        x_max = float(x[-1]) if x.size else float(nx)
        y_max = float(y[-1]) if y.size else float(ny)
    else:
        m = float(mesh)
        x = np.arange(nx) * m; y = np.arange(ny) * m
        x_max = nx * m; y_max = ny * m

    def k_from_depth(depth_m):
        if depth_m is None:
            return nz - 1
        steps = int(round(float(depth_m) / max(dz, 1e-12)))
        return int(np.clip((nz - 1) - steps, 0, nz - 1))

    k_map = k_from_depth(map_depth_m)
    ix, iy = nx // 2, ny // 2
    z_len_m = float(nz) * float(dz)

    # --------------- Figure sizing (simple, no VE) ---------------
    # Heuristic similar to facies version: give sections reasonable vertical space.
    height_guess = fig_width_in * (z_len_m / max(max(x_max, y_max), 1e-9)) * 2.0
    plot_h_in = max(4.5, min(8.0, height_guess))
    footer_h_in = float(footer_row_in)
    fig_h_in = plot_h_in + footer_h_in

    fig = plt.figure(figsize=(fig_width_in, fig_h_in), dpi=dpi)
    gs_spec = GridSpec(
        2, 3,
        height_ratios=[plot_h_in, footer_h_in],
        width_ratios=[1.15, 1.0, 1.0],
        hspace=0.18, wspace=0.18
    )

    ax_map = fig.add_subplot(gs_spec[0, 0])
    ax_x   = fig.add_subplot(gs_spec[0, 1])
    ax_y   = fig.add_subplot(gs_spec[0, 2])
    ax_foot = fig.add_subplot(gs_spec[1, :]); ax_foot.set_axis_off()

    # --------------- Data prep ---------------
    gs_cls = _grain_to_class(gs)

    if label_mode == "mm":
        # numeric mm (class centers), log color scale
        mm = _grain_class_to_mm(gs_cls)
        vmin = np.nanmin(mm[mm > 0]); vmax = np.nanmax(mm)
        norm = LogNorm(vmin=max(vmin, 5e-4), vmax=max(vmax, 1e-3))

        # ---- Map (true plan scale) ----
        ax_map.imshow(mm[:, :, k_map].T, origin="lower",
                      extent=(0, x_max, 0, y_max),
                      norm=norm, cmap="viridis", interpolation="nearest")
        ax_map.set_aspect('equal', adjustable='box')
        ax_map.set_xlabel("X (m)"); ax_map.set_ylabel("Y (m)")
        depth_txt = 0.0 if map_depth_m is None else float(map_depth_m)
        ax_map.set_title(f"Map (depth ≈ {depth_txt:.1f} m below top)")

        # ---- Sections (depth down, aspect='auto') ----
        sec_x = mm[:, iy, :]; sec_y = mm[ix, :, :]
        if depth_down:
            sec_x = np.flip(sec_x, axis=1); sec_y = np.flip(sec_y, axis=1)

        im1 = ax_x.imshow(sec_x.T, origin="upper" if depth_down else "lower",
                          extent=(0, x_max, 0, z_len_m),
                          norm=norm, cmap="viridis", interpolation="nearest",
                          aspect="auto")
        im2 = ax_y.imshow(sec_y.T, origin="upper" if depth_down else "lower",
                          extent=(0, y_max, 0, z_len_m),
                          norm=norm, cmap="viridis", interpolation="nearest",
                          aspect="auto")
        ax_x.set_ylim(0, z_len_m); ax_y.set_ylim(0, z_len_m)
        ax_x.set_xlabel("X (m)");  ax_y.set_xlabel("Y (m)")
        lab = "Depth (m)" if depth_down else "Z (m)"
        ax_x.set_ylabel(lab);      ax_y.set_ylabel(lab)
        ax_x.set_title(f"X-section @ Y ≈ {(y[iy] if y.size else iy*(y_max/max(ny,1))):.0f} m")
        ax_y.set_title(f"Y-section @ X ≈ {(x[ix] if x.size else ix*(x_max/max(nx,1))):.0f} m")

        # ---- Footer colorbar ----
        cax = fig.add_axes([0.20, 0.02, 0.60, 0.03])  # centered horizontal bar
        ticks = [0.0005, 0.001, 0.004, 0.016, 0.032, 0.125, 0.25, 0.5, 1, 2, 4, 16, 32]
        ticks = [t for t in ticks if vmin <= t <= vmax]
        cb = fig.colorbar(im1, cax=cax, orientation="horizontal", ticks=ticks)
        cb.set_label("Grain size (mm)")

    else:
        # ---- Class/desc mode (discrete legend) ----
        classes_present = np.unique(gs_cls)
        classes_sorted, names, colors, cmap, _ = get_grainsize_palette(classes_present)

        # map to contiguous indices for imshow
        lut = {int(c): i for i, c in enumerate(classes_sorted)}
        idx = np.vectorize(lambda v: lut.get(int(v), -1), otypes=[np.int16])
        gs_idx = idx(gs_cls)

        # Map (true plan scale)
        ax_map.imshow(gs_idx[:, :, k_map].T, origin="lower",
                      extent=(0, x_max, 0, y_max),
                      cmap=cmap, vmin=-0.5, vmax=len(classes_sorted)-0.5,
                      interpolation="nearest")
        ax_map.set_aspect('equal', adjustable='box')
        ax_map.set_xlabel("X (m)"); ax_map.set_ylabel("Y (m)")
        depth_txt = 0.0 if map_depth_m is None else float(map_depth_m)
        ax_map.set_title(f"Map (depth ≈ {depth_txt:.1f} m below top)")

        # Sections (depth down)
        sec_x = gs_idx[:, iy, :]; sec_y = gs_idx[ix, :, :]
        if depth_down:
            sec_x = np.flip(sec_x, axis=1); sec_y = np.flip(sec_y, axis=1)

        ax_x.imshow(sec_x.T, origin="upper" if depth_down else "lower",
                    extent=(0, x_max, 0, z_len_m),
                    cmap=cmap, vmin=-0.5, vmax=len(classes_sorted)-0.5,
                    interpolation="nearest", aspect="auto")
        ax_y.imshow(sec_y.T, origin="upper" if depth_down else "lower",
                    extent=(0, y_max, 0, z_len_m),
                    cmap=cmap, vmin=-0.5, vmax=len(classes_sorted)-0.5,
                    interpolation="nearest", aspect="auto")
        ax_x.set_ylim(0, z_len_m); ax_y.set_ylim(0, z_len_m)
        ax_x.set_xlabel("X (m)");  ax_y.set_xlabel("Y (m)")
        lab = "Depth (m)" if depth_down else "Z (m)"
        ax_x.set_ylabel(lab);      ax_y.set_ylabel(lab)
        ax_x.set_title(f"X-section @ Y ≈ {(y[iy] if y.size else iy*(y_max/max(ny,1))):.0f} m")
        ax_y.set_title(f"Y-section @ X ≈ {(x[ix] if x.size else ix*(x_max/max(nx,1))):.0f} m")

        # Footer legend (no overlap)
        handles = [Patch(facecolor=colors[i], edgecolor="k", label=names[i])
                   for i in range(len(classes_sorted))]
        ax_foot.legend(handles=handles, loc="center",
                       ncol=min(legend_cols, len(handles)), frameon=True)

    fig.suptitle(title + ("" if label_mode == "desc" else " — mm"), y=0.98)
    plt.show()

def plot_facies_section_depth(
    fac_section_2d,
    dz,
    mesh,
    axis="x",
    index_val=None,
    ve=1.0,
    title=None,
    fig_width_in=12.0,
    legend_cols=4,          # items per legend row
    legend_row_in=0.85,     # height (in) of EACH legend row
    gap_in=0.35,            # fixed blank space (in) between plot and legend
    dpi=120,
):
    """
    Depth (m) positive downward, exact vertical exaggeration (VE) with a hard
    spacer band between plot and legend so labels never collide.

    Exact VE: plot_h_in = fig_width_in * (Lz * VE) / Lx
    """
    import math
    import numpy as np, matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Patch
    from .facies import get_facies_palette

    # ----- data prep (top at 0 depth) -----
    arr = np.asarray(fac_section_2d)
    arr = np.flip(arr, axis=1)  # [:,0] is top
    n_along, n_z = arr.shape
    Lx = float(n_along) * float(mesh)   # meters
    Lz = float(n_z)       * float(dz)   # meters

    # ----- palette (official FluMy colors; concise labels) -----
    codes_present = np.unique(arr).astype(int)
    codes_sorted, names, colors, cmap, _ = get_facies_palette(codes_present)
    lut = {int(c): i for i, c in enumerate(codes_sorted)}
    arr_idx = np.vectorize(lambda v: lut.get(int(v), -1), otypes=[int])(arr)

    # ----- exact VE sizing -----
    plot_h_in = fig_width_in * (Lz * float(ve)) / max(Lx, 1e-12)

    # legend rows/height in inches
    n_items = len(codes_sorted)
    n_rows  = 0 if n_items == 0 else math.ceil(n_items / max(1, legend_cols))
    legend_total_in = n_rows * legend_row_in

    # total figure height (in)
    fig_h_in = plot_h_in + (gap_in if n_rows else 0.0) + legend_total_in

    # ----- figure & gridspec: [plot | gap | legend rows] -----
    fig = plt.figure(figsize=(fig_width_in, fig_h_in), dpi=dpi)
    if n_rows:
        ratios = [plot_h_in, gap_in] + [legend_row_in] * n_rows
        gs = GridSpec(len(ratios), 1, height_ratios=ratios)
        ax = fig.add_subplot(gs[0, 0])
        # one invisible Axes to create a fixed gap:
        ax_gap = fig.add_subplot(gs[1, 0]); ax_gap.set_axis_off()
        ax_legs = [fig.add_subplot(gs[i, 0]) for i in range(2, 2 + n_rows)]
        for a in ax_legs: a.set_axis_off()
    else:
        gs = GridSpec(1, 1, height_ratios=[plot_h_in])
        ax = fig.add_subplot(gs[0, 0]); ax_legs = []

    # ----- draw section in meters -----
    ax.imshow(
        arr_idx.T, origin="upper",
        extent=(0, Lx, 0, Lz),
        cmap=cmap, vmin=-0.5, vmax=len(codes_sorted)-0.5,
        interpolation="nearest", aspect="auto"
    )
    ax.set_ylim(0, Lz)
    ax.set_ylabel("Depth (m)")
    ax.set_xlabel("Y (m)" if axis == "x" else "X (m)")
    ax.xaxis.labelpad = 6  # small buffer; gap band prevents collisions

    if title is None:
        idx_txt = "" if index_val is None else f"; fixed {('X' if axis=='x' else 'Y')} index = {index_val}"
        title = f"Depth view (VE={ve:g}){idx_txt}"
    ax.set_title(title)

    # ----- legend rows (never overlap; centered) -----
    if n_rows:
        handles = [Patch(facecolor=colors[i], edgecolor="k", label=names[i])
                   for i in range(n_items)]
        start = 0
        for row_ax in ax_legs:
            row_ax.set_axis_off()
            row_handles = handles[start:start+legend_cols]
            row_ax.legend(row_handles, [h.get_label() for h in row_handles],
                          loc="center", ncol=len(row_handles), frameon=True)
            start += legend_cols

    # IMPORTANT: do NOT call tight_layout/constrained_layout
    plt.show()

DESC_COLORS = {
    "Undefined":            "#b8b8ff",
    "Clay (11–14)":         "#cdd6ff",
    "Clay (9–10)":          "#c0d1ff",
    "Clay (8)":             "#a8c6ff",
    "Silt (7)":             "#c7e4a6",
    "Silt (6)":             "#b9de8f",
    "Silt (5)":             "#a6d875",
    "Silt (4)":             "#8bce58",
    "Very Fine Sand (3)":   "#f7e77a",
    "Fine Sand (2)":        "#f4d54d",
    "Medium Sand (1)":      "#f2c233",
    "Coarse Sand (0)":      "#e8ae2a",
    "Very Coarse Sand (-1)":"#d99a20",
    "Gravel (−2)":          "#e58a5b",
    "Pebble (-3:-5)":       "#e06b3e",
    "Cobble (-6:-8)":       "#c24b32",
}
# Reuse DESC_COLORS already defined in your file (colors by fluMy grain-size class)
USCS_WIDTH_WEIGHT = {"C": 1, "M": 2, "S": 4, "G": 5}

def plot_uscs_width_logs(
    df_logs,
    wells=None,
    depth_max=None,
    figsize=(12, 6),
    title="Graphic Grain-Size Logs (USCS width-scaled)",
    base_track_width=1.0,     # nominal full width in "track units"
    spacing=1.7,              # center-to-center spacing between wells
    min_frac=0.20,            # minimum width fraction of base (avoids vanishing bars)
    label_inside=True,        # write USCS code inside each bar
    fontsize=8,
):
    """
    One-style graphic logs:
      - bar width ∝ USCS first letter weight: C=1, M=2, S=4, G=5 (normalized to max=5)
      - bar color from the grain-size 'desc' palette (DESC_COLORS)
      - each bar labeled with its USCS (CL/ML/SP/GP)
      - x/y coordinates shown beneath well name
    Expects df_logs from sample_wells() with columns:
      well, x_m, y_m, depth_m, desc, uscs, mm/decimal (unused here for width)
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if wells is None:
        wells = sorted(df_logs["well"].unique())

    # figure / axes
    fig, ax = plt.subplots(figsize=figsize)

    # depth range (meters, positive downward)
    dmax = depth_max if depth_max is not None else float(np.nanmax(df_logs["depth_m"]))
    ax.set_ylim(dmax, 0.0)

    # x positions for tracks
    x_positions = {w: i * spacing for i, w in enumerate(wells)}
    track_w = float(base_track_width)

    # draw
    for w in wells:
        sub = df_logs[df_logs["well"] == w].copy().sort_values("depth_m")
        x0 = x_positions[w]

        # well bottom label will include coordinates
        if not sub.empty:
            wx = float(sub["x_m"].iloc[0])
            wy = float(sub["y_m"].iloc[0])

        for _, row in sub.iterrows():
            zc = float(row["depth_m"])                 # 1 m bin center
            top, bot = zc - 0.5, zc + 0.5
            desc = row.get("desc", "Undefined")
            uscs = (row.get("uscs") or "").strip()

            # width scaling from USCS first letter
            first = uscs[:1] if uscs else ""
            wgt = USCS_WIDTH_WEIGHT.get(first, 1)      # default to 1
            frac = max(min_frac, wgt / 5.0)            # normalize by max=5
            width = frac * track_w

            # color from desc palette
            color = DESC_COLORS.get(desc, "#dddddd")

            # rectangle
            rect = mpatches.Rectangle(
                (x0 - width / 2.0, top),
                width, (bot - top),
                facecolor=color, edgecolor="k", linewidth=0.3
            )
            ax.add_patch(rect)

            # label inside bar
            if label_inside and uscs:
                ax.text(
                    x0, zc, uscs,
                    ha="center", va="center", fontsize=fontsize,
                    color="k",
                    path_effects=[pe.withStroke(linewidth=2, foreground="white", alpha=0.8)]
                )

        # well label + coordinates (two lines) slightly below 0 m
        if not sub.empty:
            ax.text(
                x0, 31, f"{w}\n({wx:.1f}, {wy:.1f}) m",
                ha="center", va="top", fontsize=fontsize
            )

    # axes cosmetics
    last_x = x_positions[wells[-1]]
    ax.set_xlim(-spacing, last_x + spacing)
    ax.set_ylabel("Depth (m)")
    ax.set_xticks([])
    ax.set_title(title)

    # legend for desc palette (compact, beneath plot)
    handles = [mpatches.Patch(color=c, label=lab) for lab, c in DESC_COLORS.items()]
    leg = ax.legend(
        handles=handles, ncol=4, fontsize=8, loc="upper center",
        bbox_to_anchor=(0.5, -0.18), frameon=True
    )

    fig.tight_layout()
    return fig, ax


def plot_mm_with_picks_df(well_df, picks_df=None, ax=None, title=None):
    """
    Expects columns from sampler: well, x_m, y_m, depth_m, mm
    picks_df is the output from pick_boundaries_mm_one_well or the concatenated table.
    """
    d = well_df[['well','x_m','y_m','depth_m','mm']].dropna().sort_values('depth_m')
    if ax is None:
        fig, ax = plt.subplots(figsize=(3.0, 6.0))
    ax.plot(d['mm'], d['depth_m'], lw=1.5)
    ax.invert_yaxis()
    ax.set_xlabel('Grain size (mm)')
    ax.set_ylabel('Depth (m)')
    if title is None:
        title = f"{d['well'].iloc[0]}  ({d['x_m'].iloc[0]:.1f}, {d['y_m'].iloc[0]:.1f}) m"
    ax.set_title(title, fontsize=10)

    if picks_df is not None and len(picks_df):
        p = picks_df[picks_df['well'] == d['well'].iloc[0]]
        for _, r in p.iterrows():
            ax.axhline(r['z_top'], ls='--', lw=1, color='k', alpha=0.6)
            ax.axhline(r['z_bot'], ls='--', lw=1, color='k', alpha=0.6)
            zc = 0.5*(r['z_top'] + r['z_bot'])
            ax.text(ax.get_xlim()[0], zc, ' '+('FU' if r['trend']=='fining_up' else 'CU'),
                    va='center', ha='left', fontsize=8, alpha=0.85)
    return ax

