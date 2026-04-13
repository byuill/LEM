"""
Preprocess_RioCocaLEM.py
========================
Preprocessing script for LEMV3_RioCoca.py.

Generates spatially variable parameter maps (Landlab NetCDF files) for:

  terrain.nc               – topographic__elevation  (resampled DEM)
  soil_depth.nc            – soil__depth
  bedrock_erodibility.nc   – bedrock__erodibility
  sediment_erodibility.nc  – sediment__erodibility
  precipitation.nc         – water__unit_flux_in
  uplift_rate.nc           – uplift_rate

Each non-terrain parameter can be generated three ways:

  [1] Uniform        – a single constant value across the whole domain.
  [2] Mapped         – interactive polygon editor: draw zones over a DEM
                       hillshade and assign a numeric value to each zone.
                       Multiple polygons per session; optional random noise
                       and Gaussian smoothing.
  [3] RC_Complex     – (soil depth only) slope- and stream-order-based
                       sediment thickness algorithm tailored to the Rio
                       Coca watershed morphology.

Polygon Editor Controls
-----------------------
  Left-click          – add a vertex to the current polygon
  Click 1st vertex    – close the polygon (fires console prompt for value)
  Enter               – also closes and fills the current polygon
  d                   – discard the in-progress polygon and start fresh
  q  /  close window  – finish editing and save the result

MPLBACKEND is normalised before any matplotlib import to prevent rcParams
validation crashes (see repo memory note).
"""

# ── MPLBACKEND normalisation — MUST precede all matplotlib imports ────────
import os as _os
_mpl_env = _os.environ.get("MPLBACKEND")
if _mpl_env is not None:
    _b = _mpl_env.strip().lower()
    if not _b:
        _os.environ.pop("MPLBACKEND", None)
    else:
        if   _b.startswith("tk"):                   _b = "tkagg"
        elif _b.startswith("qt6"):                  _b = "qt5agg"
        elif _b.startswith("qt5") or _b.startswith("qt"): _b = "qt5agg"
        elif _b.startswith("wx"):                   _b = "wxagg"
        elif "agg" in _b:                           _b = "agg"
        _os.environ["MPLBACKEND"] = _b
# ─────────────────────────────────────────────────────────────────────────

import sys
print("Starting Preprocess_RioCocaLEM.py... (loading modules)", flush=True)

print("  -> Importing os...", flush=True)
import os

print("  -> Importing numpy...", flush=True)
import numpy as np

print("  -> Importing scipy...", flush=True)
from scipy.ndimage import gaussian_filter, distance_transform_edt

print("  -> Importing matplotlib base...", flush=True)
import matplotlib
print("  -> Initialising Matplotlib...", flush=True)
import matplotlib.pyplot as plt
from matplotlib.widgets import PolygonSelector
from matplotlib.path import Path
from matplotlib.colors import LightSource

print("  -> Initialising Rasterio & Landlab...", flush=True)
import rasterio
from rasterio.enums import Resampling

try:
    import shapefile as _shapefile
    HAS_SHAPEFILE = True
except ImportError:
    _shapefile = None
    HAS_SHAPEFILE = False
    print("[WARNING] 'pyshp' not installed – stream-buffer step of RC_Complex "
          "will be skipped.")

from landlab import RasterModelGrid
from landlab.io.netcdf import write_netcdf


# ============================================================================
# USER DASHBOARD – Default Uniform Values
# ============================================================================
DEFAULT_K_BR       = 0.005   # Bedrock erodibility  (m^(1-2m) yr^-1)
DEFAULT_K_SED      = 0.05    # Sediment erodibility (1/yr)
DEFAULT_SOIL_DEPTH = 2.0     # Sediment / soil depth (m)
DEFAULT_UPLIFT     = 0.001   # Rock uplift rate (m/yr)
DEFAULT_PRECIP     = 2.0     # Precipitation rate (m/yr)

# Relative paths
FILES_DIR  = './Files4LEM'
OUTPUT_DIR = './Inputs_RioCocaModel'


# ============================================================================
# UTILITIES
# ============================================================================

def prompt_float(msg, default=None):
    """Prompt the user for a float with an optional default."""
    while True:
        try:
            s = input(msg).strip()
            if not s and default is not None:
                return float(default)
            return float(s)
        except ValueError:
            print("  Invalid number – try again.")


def prompt_yn(msg):
    """Prompt for yes / no and return a bool."""
    while True:
        s = input(msg).strip().lower()
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        print("  Please enter y or n.")


def add_random_component(data, label):
    """
    Optionally add a spatially-correlated Gaussian random component to *data*.

    The noise distribution has mean *mean* and is clipped to ±max_amp.
    When length_scale > 0 the white noise is convolved with a Gaussian kernel
    of that radius (in cells) to introduce spatial correlation.
    """
    if not prompt_yn(f"  Add a random component to {label}? (y/n): "):
        return data
    mean      = prompt_float("    Mean of random component: ", default=0.0)
    max_amp   = abs(prompt_float("    Max amplitude: ",
                                  default=round(0.1 * abs(float(np.nanmean(data))), 6)))
    length_sc = prompt_float("    Length scale (cells, 0 = white noise): ", default=0.0)

    noise = np.random.randn(*data.shape)
    if length_sc > 0:
        noise = gaussian_filter(noise, sigma=float(length_sc))
    noise_std = np.std(noise)
    if noise_std > 0:
        noise = (noise - np.mean(noise)) / noise_std
    noise  = noise * (max_amp / 3.0)          # 3-σ ≈ max_amp
    noise  = np.clip(noise, -max_amp, max_amp)
    noise += mean
    print(f"    Random noise added to {label}.")
    return data + noise


def parse_ridge_location(rows, cols):
    """
    Ask for a ridge-line (high-value) location.

    Accepts:
      - 'top', 'bottom', 'left', 'right'  → grid boundary edge
      - two integers 'row col'            → interior point

    Returns the string key or a (row, col) tuple.
    """
    print("\n  Specify the high-value ridge location.")
    print("  Enter 'top', 'bottom', 'left', or 'right' for a boundary edge,")
    print("  or two numbers: row column  (e.g. '50 25') for an interior point.")
    while True:
        s = input("  Ridge location: ").strip().lower()
        if s in ("top", "bottom", "left", "right"):
            return s
        parts = s.replace(",", " ").split()
        if len(parts) == 2:
            try:
                r, c = int(parts[0]), int(parts[1])
                if 0 <= r < rows and 0 <= c < cols:
                    return (r, c)
                print(f"  Out of range. Rows: 0\u2013{rows-1}, Cols: 0\u2013{cols-1}.")
                continue
            except ValueError:
                pass
        print("  Invalid input. Try 'top', 'bottom', 'left', 'right', or 'row col'.")


def _compute_hillshade(elev_2d, nodata=-9999.0, vert_exag=2.0):
    """
    Return a greyscale hillshade array from *elev_2d*.

    NoData cells are filled with the domain mean so they do not produce
    edge artefacts in the shading calculation.
    """
    elev = np.where(np.isfinite(elev_2d) & (elev_2d > nodata), elev_2d, np.nan)
    domain_mean = float(np.nanmean(elev[np.isfinite(elev)])) if np.any(np.isfinite(elev)) else 0.0
    fill = np.where(np.isnan(elev), domain_mean, elev)
    ls = LightSource(azdeg=315, altdeg=45)
    return ls.hillshade(fill, vert_exag=vert_exag, dx=1.0, dy=1.0)


def _save_nc(data_2d, dx, filepath, field_name):
    """Save a 2-D NumPy array as a Landlab-compatible NetCDF file."""
    rows, cols = data_2d.shape
    grid = RasterModelGrid((rows, cols), xy_spacing=dx)
    grid.add_field(field_name, data_2d.flatten().astype(np.float64), at='node')
    write_netcdf(filepath, grid, names=[field_name], format='NETCDF4')
    size_kb = os.path.getsize(filepath) / 1024
    print(f"  Saved → {os.path.abspath(filepath)}  ({size_kb:.0f} KB)")


# ============================================================================
# INTERACTIVE POLYGON EDITOR
# ============================================================================

class PolygonEditor:
    """
    Overlay an editable parameter map on a DEM hillshade and let the user
    draw polygons to assign values to enclosed zones.

    Each time the user completes a polygon (by clicking the first vertex again
    or pressing Enter), a console prompt asks for the numeric fill value to
    rasterise into that zone.  Multiple polygons can be drawn in sequence
    before the window is closed.

    Controls
    --------
    Left-click            – add a vertex to the current polygon
    Click first vertex    – close the polygon and trigger fill prompt
    Enter                 – also closes / triggers fill
    d                     – discard in-progress polygon and start fresh
    q  /  close window    – finish all editing and return the modified array
    """

    def __init__(self, data_2d, title="Parameter Editor",
                 cmap="viridis", vmin=None, vmax=None,
                 hillshade_2d=None):
        self.data         = data_2d.copy().astype(float)
        self.title        = title
        self.cmap         = cmap
        self.vmin         = vmin if vmin is not None else float(np.nanmin(data_2d))
        self.vmax         = vmax if vmax is not None else float(np.nanmax(data_2d))
        self.hillshade_2d = hillshade_2d   # optional 2-D greyscale background
        self._pending_verts = None          # vertices of the last completed polygon

    # ── Public interface ──────────────────────────────────────────────────

    def run(self):
        """Open the interactive window and return the edited data array."""
        self.fig, self.ax = plt.subplots(figsize=(13, 9))

        # Background: DEM hillshade (if provided)
        overlay_alpha = 1.0
        if self.hillshade_2d is not None:
            self.ax.imshow(
                self.hillshade_2d, cmap='gray',
                origin='upper', aspect='equal', interpolation='nearest'
            )
            overlay_alpha = 0.60

        # Parameter data overlay
        self._img = self.ax.imshow(
            self.data,
            origin='upper', cmap=self.cmap,
            vmin=self.vmin, vmax=self.vmax,
            alpha=overlay_alpha, aspect='equal', interpolation='nearest'
        )
        self.fig.colorbar(self._img, ax=self.ax, shrink=0.75, pad=0.02)

        instructions = (
            "Left-click = add vertex  |  Click 1st vertex or Enter = close & fill  |  "
            "d = discard polygon  |  q = done"
        )
        self.ax.set_title(f"{self.title}\n{instructions}", fontsize=10)
        self.ax.set_xlabel("Column (pixel X)")
        self.ax.set_ylabel("Row (pixel Y, 0 = top)")

        self._attach_selector()
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

        print(f"\n  [{self.title}]")
        print("    Left-click to add polygon vertices.")
        print("    Click the FIRST vertex (or press Enter) to close the polygon")
        print("      and assign a fill value via the console.")
        print("    Press 'd' to discard the current in-progress polygon.")
        print("    Press 'q' or close the window when all edits are done.\n")

        plt.show(block=True)
        return self.data

    # ── Internal helpers ──────────────────────────────────────────────────

    def _attach_selector(self):
        """Create (or re-create) the PolygonSelector widget."""
        # Support both the new (3.7+) 'props' API and the older 'lineprops' API.
        try:
            self._sel = PolygonSelector(
                self.ax,
                self._on_polygon_complete,
                useblit=True,
                props=dict(color='cyan', linestyle='-', linewidth=2, alpha=0.85),
                handle_props=dict(marker='o', markersize=7,
                                  color='white', alpha=0.95),
            )
        except TypeError:
            self._sel = PolygonSelector(
                self.ax,
                self._on_polygon_complete,
                useblit=True,
                lineprops=dict(color='cyan', linestyle='-', linewidth=2, alpha=0.85),
                markerprops=dict(marker='o', markersize=7,
                                 color='white', alpha=0.95),
            )

    def _on_polygon_complete(self, verts):
        """
        Callback fired by PolygonSelector when the user closes a polygon.

        *verts* is a list of (col, row) tuples in pixel (imshow) coordinates.
        """
        if len(verts) < 3:
            print("  Polygon has fewer than 3 vertices – discarded.")
            return
        self._pending_verts = np.array(verts, dtype=float)
        self._fill_polygon()

    def _fill_polygon(self):
        """
        Rasterise self._pending_verts onto self.data using matplotlib Path.

        Polygon vertices are in pixel (col, row) space, consistent with
        imshow(origin='upper') without extent:
          column j  →  display-x = j
          row    i  →  display-y = i  (row 0 at the top)

        The meshgrid of cell centres is therefore xs = [0, 1, …, cols-1] and
        ys = [0, 1, …, rows-1], which matches the selector's coordinate system.
        """
        verts = self._pending_verts
        if verts is None or len(verts) < 3:
            return

        print(f"\n  Polygon closed ({len(verts)} vertices).")
        while True:
            try:
                val_str = input("  Enter a numeric fill value (or press Enter to skip): ").strip()
                if not val_str or val_str.lower() in ('skip', 'cancel'):
                    self._pending_verts = None
                    print("  Polygon skipped.")
                    return
                fill_val = float(val_str)
                break
            except ValueError:
                print("  Invalid number. Please try again.")

        # Build meshgrid of cell-centre coordinates in pixel space
        rows, cols = self.data.shape
        xs = np.arange(cols, dtype=float)     # col index = display-x
        ys = np.arange(rows, dtype=float)     # row index = display-y
        xx, yy = np.meshgrid(xs, ys)
        points = np.column_stack([xx.ravel(), yy.ravel()])

        poly_path = Path(verts)
        inside    = poly_path.contains_points(points).reshape(rows, cols)
        n_inside  = int(np.sum(inside))

        self.data[inside] = fill_val
        self._pending_verts = None
        print(f"  Filled {n_inside:,} cells with value {fill_val}.")
        self._refresh()

    def _refresh(self):
        """Redraw the parameter overlay after an edit."""
        self._img.set_data(self.data)
        self._img.set_clim(
            vmin=np.nanmin(self.data),
            vmax=np.nanmax(self.data)
        )
        self.fig.canvas.draw_idle()

    def _on_key(self, event):
        if event.key in ('q', 'escape'):
            plt.close(self.fig)
        elif event.key == 'd':
            # Discard the in-progress polygon and attach a fresh selector.
            self._pending_verts = None
            self._sel.disconnect_events()
            self._attach_selector()
            self.fig.canvas.draw_idle()
            print("  In-progress polygon discarded – draw a fresh polygon.")


# ============================================================================
# PARAMETER-MAP BUILDER  (Mapped mode)
# ============================================================================

def build_mapped_parameter(rows, cols, label, hillshade_2d,
                           cmap="viridis", vmin_hint=None, vmax_hint=None):
    """
    Interactively build a spatially variable parameter map.

    Step 1 - Background
    -------------------
      [1] Uniform value  - a single constant fills the whole domain.
      [2] Gradient       - a linear value decay from a user-defined ridge
                          line; max value at the ridge, min at the far edge.

    Step 2 - Zone overrides (optional)
    -----------------------------------
      The background is displayed in the PolygonEditor over the DEM hillshade.
      Draw polygons to assign custom values to enclosed zones.  Close the
      window (q) when done.

    Step 3 - Random noise before smoothing (optional)
    Step 4 - Gaussian smoothing             (optional)
    Step 5 - Random noise after smoothing   (optional)
    """
    print(f"\n{'='*70}")
    print(f"  {label.upper()} - Mapped")
    print(f"{'='*70}")
    print("  Background type:")
    print("    [1] Uniform value")
    print("    [2] Gradient (linear decay from a ridge line)")
    bg_choice = input("  Select background (1/2) [default=1]: ").strip()

    if bg_choice == '2':
        max_val   = prompt_float(f"  Max {label} (at ridge / high end): ")
        min_val   = prompt_float(f"  Min {label} (at far edge / low end): ")
        ridge_loc = parse_ridge_location(rows, cols)

        if isinstance(ridge_loc, str):
            print(f"  Ridge: {ridge_loc} edge")
        else:
            print(f"  Ridge: row={ridge_loc[0]}, col={ridge_loc[1]}")
        print(f"  Value range: {min_val} to {max_val}")

        rr, cc = np.mgrid[0:rows, 0:cols]
        if ridge_loc == "top":
            dist = rr.astype(float)
        elif ridge_loc == "bottom":
            dist = (rows - 1 - rr).astype(float)
        elif ridge_loc == "left":
            dist = cc.astype(float)
        elif ridge_loc == "right":
            dist = (cols - 1 - cc).astype(float)
        else:
            ridge_row, ridge_col = ridge_loc
            dist = np.sqrt((rr - ridge_row) ** 2.0 + (cc - ridge_col) ** 2.0)

        max_dist = dist.max()
        if max_dist == 0:
            data_2d = np.full((rows, cols), float(max_val))
        else:
            data_2d = max_val - (max_val - min_val) / max_dist * dist

        editor_vmin  = vmin_hint if vmin_hint is not None else min(min_val, max_val)
        editor_vmax  = vmax_hint if vmax_hint is not None else max(min_val, max_val)
        editor_title = f"{label}  (Gradient background)"
    else:
        base_val = prompt_float(f"  Uniform background value for {label}: ")
        data_2d  = np.full((rows, cols), float(base_val))
        editor_vmin  = vmin_hint
        editor_vmax  = vmax_hint
        editor_title = f"{label}  (Uniform background)"

    # Polygon zone overrides
    print("  Opening polygon editor...  (close window to keep background as-is)")
    data_2d = PolygonEditor(
        data_2d,
        title=editor_title,
        cmap=cmap,
        vmin=editor_vmin,
        vmax=editor_vmax,
        hillshade_2d=hillshade_2d,
    ).run()

    # Post-processing
    data_2d = add_random_component(data_2d, f"{label} (before smoothing)")

    if prompt_yn(f"  Smooth the {label} map? (y/n): "):
        sigma   = prompt_float("  Gaussian sigma (cells): ", default=2.0)
        data_2d = gaussian_filter(data_2d, sigma=float(sigma))
        print(f"  Smoothed with sigma = {sigma:.1f} cells.")

    data_2d = add_random_component(data_2d, f"{label} (after smoothing)")

    return data_2d


# ============================================================================
# RC_COMPLEX SEDIMENT DEPTH ALGORITHM
# ============================================================================

def build_rc_complex_sediment(elev_2d, target_dx, new_height, new_width,
                              new_transform, dem_crs, nodata_val):
    """
    Compute the Rio-Coca-specific slope- and stream-order-based sediment depth.

    Slope-to-depth mapping
    ----------------------
      0 – 3°   : 5 → 1 m   (flat valley floors / floodplains)
      3 – 30°  : 1 → 0.5 m (moderate hillslopes)
      30 – 45° : 0.5 → 0.1 m (steep terrain)
      ≥ 45°    : 0.1 → 0 m  (near-vertical bedrock cliffs)

    Stream buffers (applied on top of the slope map)
    ------------------------------------------------
    Reads 'Drainage_Network_Orders.shp' from FILES_DIR.  Cells within a
    buffer radius of each stream order receive a sediment-depth override:

      Str_Order 0 : buffer 300 m → sediment 1.0 m
      Str_Order 1 : buffer 300 m → sediment 5.0 m
      Str_Order 2 : buffer 600 m → sediment 25 m
      Str_Order 3 : buffer 600 m → sediment 100 m

    Parameters
    ----------
    elev_2d       : 2-D ndarray  Resampled DEM elevations.
    target_dx     : float        Cell size in metres.
    new_height    : int          Grid rows.
    new_width     : int          Grid columns.
    new_transform : Affine       Rasterio affine transform of resampled DEM.
    dem_crs       : CRS          CRS of the DEM (for optional shapefile reprojection).
    nodata_val    : float        NoData sentinel in *elev_2d*.

    Returns
    -------
    sed_depth_2d   : 2-D ndarray  Sediment depth map (rows × cols).
    all_channel_pts: list of arrays  Polyline coordinates for summary plot.
    """
    print("\n  Running RC_Complex Sediment Thickness Algorithm…")

    # ── 1. Slope-based depth ──────────────────────────────────────────────
    elev_filled = np.where(
        np.isfinite(elev_2d) & (elev_2d > nodata_val), elev_2d, np.nan
    )
    dz_dy, dz_dx = np.gradient(elev_filled, target_dx, target_dx)
    slope_deg    = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))

    sed_depth_2d = np.zeros_like(slope_deg)

    m4 = (slope_deg >= 0)  & (slope_deg <  3)
    m3 = (slope_deg >= 3)  & (slope_deg < 30)
    m2 = (slope_deg >= 30) & (slope_deg < 45)
    m1 = (slope_deg >= 45)

    sed_depth_2d[m4] = np.interp(slope_deg[m4], [0,   3],  [5.0, 1.0])
    sed_depth_2d[m3] = np.interp(slope_deg[m3], [3,  30],  [1.0, 0.5])
    sed_depth_2d[m2] = np.interp(slope_deg[m2], [30, 45],  [0.5, 0.1])
    sed_depth_2d[m1] = np.interp(slope_deg[m1], [45, 90],  [0.1, 0.0])
    sed_depth_2d[np.isnan(slope_deg)] = 0.0

    # ── 2. Stream buffers ─────────────────────────────────────────────────
    all_channel_pts = []
    shp_path = os.path.join(FILES_DIR, 'Drainage_Network_Orders.shp')

    if not HAS_SHAPEFILE:
        print("  [WARNING] 'pyshp' not installed – stream buffers skipped.")
        return sed_depth_2d, all_channel_pts

    if not os.path.exists(shp_path):
        print(f"  [WARNING] {shp_path} not found – stream buffers skipped.")
        return sed_depth_2d, all_channel_pts

    print("  Applying stream buffers…")
    sf     = _shapefile.Reader(shp_path)
    fields = [fld[0].lower() for fld in sf.fields[1:]]

    # Buffer distance (m) and sediment depth (m) keyed by stream order integer
    buffers = {0: (300, 1.0), 1: (300, 5.0), 2: (600, 25.0), 3: (600, 100.0)}

    # Optional CRS reprojection from shapefile CRS to DEM CRS
    transformer = None
    prj_path = os.path.splitext(shp_path)[0] + '.prj'
    if os.path.exists(prj_path) and dem_crs is not None:
        try:
            from pyproj import CRS as PyprojCRS, Transformer
            with open(prj_path, 'r') as pf:
                shp_crs = PyprojCRS.from_wkt(pf.read().strip())
            transformer = Transformer.from_crs(shp_crs, dem_crs, always_xy=True)
            print(f"  Reprojecting shapefile: {shp_crs.name} → {dem_crs}")
        except ImportError:
            print("  [WARNING] 'pyproj' not installed – reprojection skipped.")
        except Exception as exc:
            print(f"  [WARNING] CRS reprojection failed ({exc}) – assuming same CRS.")

    c_tf, a_tf = new_transform.c, new_transform.a
    f_tf, e_tf = new_transform.f, new_transform.e

    for order in sorted(buffers):
        buf_dist, sed_val = buffers[order]
        geoms = []

        for sr in sf.shapeRecords():
            rd = dict(zip(fields, sr.record))
            raw = rd.get('str_ord', rd.get('str_order', -1))
            try:
                ord_val = int(float(raw))
            except (ValueError, TypeError):
                ord_val = -1
            if ord_val != order or sr.shape.shapeType not in (3, 13, 23):
                continue

            parts = list(sr.shape.parts) + [len(sr.shape.points)]
            for k in range(len(parts) - 1):
                pts = sr.shape.points[parts[k]: parts[k + 1]]
                if transformer is not None and pts:
                    xs_r, ys_r = transformer.transform(
                        [p[0] for p in pts], [p[1] for p in pts]
                    )
                    pts = list(zip(xs_r, ys_r))
                geoms.append(pts)
                all_channel_pts.append(pts)

        if not geoms:
            print(f"    Str_Order {order}: no segments found.")
            continue

        print(f"    Str_Order {order}: {len(geoms)} segment(s), "
              f"buffer {buf_dist} m, sediment = {sed_val} m")

        burned = np.zeros((new_height, new_width), dtype=bool)
        for pts in geoms:
            pts_arr = np.array(pts)
            for k in range(len(pts_arr) - 1):
                x0_s, y0_s = pts_arr[k, 0],   pts_arr[k, 1]
                x1_s, y1_s = pts_arr[k+1, 0], pts_arr[k+1, 1]
                seg_len = np.hypot(x1_s - x0_s, y1_s - y0_s)
                n_samp  = max(2, int(np.ceil(seg_len / (target_dx / 2.0))))
                xs_s = np.linspace(x0_s, x1_s, n_samp)
                ys_s = np.linspace(y0_s, y1_s, n_samp)
                cols_s = np.round((xs_s - c_tf) / a_tf).astype(int)
                rows_s = np.round((ys_s - f_tf) / e_tf).astype(int)
                valid  = ((rows_s >= 0) & (rows_s < new_height) &
                          (cols_s >= 0) & (cols_s < new_width))
                burned[rows_s[valid], cols_s[valid]] = True

        if burned.any():
            dist_m = distance_transform_edt(~burned) * target_dx
            sed_depth_2d[dist_m <= buf_dist] = sed_val
        else:
            print(f"    [WARNING] Stream segments for Str_Order {order} "
                  "fell entirely outside the DEM extent.")

    return sed_depth_2d, all_channel_pts


# ============================================================================
# SUMMARY VISUALISATION
# ============================================================================

def _show_summary_plot(elev_2d, sed_2d, hillshade_2d,
                       all_channel_pts, transform, nodata_val):
    """
    Two-panel summary: DEM hillshade (left) and sediment depth overlay (right).
    Optionally overlays the channel network from RC_Complex.
    """
    new_height, new_width = elev_2d.shape

    # Geographic extent for geo-referenced labelling
    x0_g = transform.c
    y1_g = transform.f
    x1_g = x0_g + new_width  * transform.a
    y0_g = y1_g + new_height * transform.e   # e < 0  → y0_g < y1_g
    extent_geo = [x0_g, x1_g, y0_g, y1_g]   # [left, right, bottom, top]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left panel: hillshade
    axes[0].imshow(hillshade_2d, cmap='gray', origin='upper',
                   extent=extent_geo, aspect='equal')
    axes[0].set_title('DEM Hillshade', fontsize=12)
    axes[0].set_xlabel('Easting (m)')
    axes[0].set_ylabel('Northing (m)')

    # Right panel: sediment depth overlaid on hillshade
    axes[1].imshow(hillshade_2d, cmap='gray', origin='upper',
                   extent=extent_geo, aspect='equal')
    sed_masked = np.ma.masked_where(
        elev_2d.reshape(new_height, new_width) <= nodata_val, sed_2d
    )
    im = axes[1].imshow(
        sed_masked, cmap='YlOrBr', origin='upper',
        extent=extent_geo, aspect='equal', alpha=0.65
    )
    plt.colorbar(im, ax=axes[1], shrink=0.75, pad=0.02,
                 label='Sediment Thickness (m)')

    if all_channel_pts:
        for pts in all_channel_pts:
            arr = np.array(pts)
            axes[1].plot(arr[:, 0], arr[:, 1], color='deepskyblue',
                         linewidth=1.2, alpha=0.85)

    axes[1].set_title('Sediment Thickness', fontsize=12)
    axes[1].set_xlabel('Easting (m)')
    axes[1].set_ylabel('Northing (m)')

    fig.suptitle('Preprocessing Summary – Rio Coca LEM', fontsize=14)
    fig.tight_layout()
    print("  Close the summary window to exit.")
    plt.show()


# ============================================================================
# MAIN
# ============================================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 1. Select DEM ────────────────────────────────────────────────────
    if not os.path.exists(FILES_DIR):
        print(f"Error: Directory '{FILES_DIR}' not found.")
        sys.exit(1)

    dem_files = [f for f in os.listdir(FILES_DIR)
                 if f.lower().endswith(('.tif', '.tiff'))]
    if not dem_files:
        print(f"No GeoTIFF files found in '{FILES_DIR}'.")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("  Rio Coca LEM – Preprocessing")
    print("=" * 70)
    print("\nAvailable DEM files:")
    for i, f in enumerate(dem_files):
        print(f"  [{i+1}] {f}")

    choice = input("\nSelect a DEM (number): ").strip()
    try:
        dem_filename = dem_files[int(choice) - 1]
    except (ValueError, IndexError):
        print("Invalid choice. Exiting.")
        sys.exit(1)

    dem_path = os.path.join(FILES_DIR, dem_filename)

    with rasterio.open(dem_path) as src:
        orig_dx     = abs(src.transform.a)
        orig_width  = src.width
        orig_height = src.height
        nodata_val  = src.nodata if src.nodata is not None else -9999.0
        dem_crs     = src.crs
        orig_transform = src.transform

    print(f"\nSelected DEM  : {dem_filename}")
    print(f"Native size   : {orig_height} rows × {orig_width} cols  "
          f"({orig_dx:.2f} m/cell)")

    # ── 2. Target resolution ─────────────────────────────────────────────
    res_str = input(
        f"\nTarget cell size in metres (Enter to keep {orig_dx:.2f} m): "
    ).strip()
    target_dx = float(res_str) if res_str else orig_dx

    scale      = orig_dx / target_dx
    new_width  = int(round(orig_width  * scale))
    new_height = int(round(orig_height * scale))
    print(f"Output grid   : {new_height} rows × {new_width} cols  "
          f"({target_dx:.2f} m/cell)")

    # ── 3. Load & resample DEM ───────────────────────────────────────────
    print(f"\nResampling DEM…")
    with rasterio.open(dem_path) as src:
        if abs(orig_dx - target_dx) > 1e-3:
            elev_2d = src.read(
                1, out_shape=(new_height, new_width),
                resampling=Resampling.bilinear
            )
            new_transform = orig_transform * orig_transform.scale(
                orig_width / new_width, orig_height / new_height
            )
        else:
            elev_2d       = src.read(1)
            new_transform = orig_transform

    elev_flat = elev_2d.flatten().astype(float)
    elev_flat[elev_flat == nodata_val] = -9999.0
    elev_flat[np.isnan(elev_flat)]     = -9999.0

    # Save terrain NetCDF
    terrain_grid = RasterModelGrid((new_height, new_width), xy_spacing=target_dx)
    terrain_grid.add_field('topographic__elevation', elev_flat, at='node')
    terrain_path = os.path.join(OUTPUT_DIR, 'terrain.nc')
    write_netcdf(terrain_path, terrain_grid,
                 names=['topographic__elevation'], format='NETCDF4')
    print(f"  Saved → {os.path.abspath(terrain_path)}")

    # Pre-compute hillshade for use as polygon-editor background
    hillshade_2d = _compute_hillshade(elev_2d, nodata=nodata_val)

    # Nodata mask (True where cell is invalid) for zeroing parameter maps
    nodata_mask = (elev_2d <= -9000.0)

    # ── 4. Sediment (soil) depth ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  SEDIMENT DEPTH")
    print("=" * 70)
    print("  [1] Uniform          - single constant value")
    print("  [2] Mapped           - gradient or uniform background + polygon zone overrides")
    print("  [3] RC_Complex       - slope + stream-order based algorithm")
    sed_choice = input("  Select option (1/2/3) [default=1]: ").strip()

    all_channel_pts = []   # collected by RC_Complex for summary plot

    if sed_choice == '3':
        sed_2d, all_channel_pts = build_rc_complex_sediment(
            elev_2d, target_dx, new_height, new_width,
            new_transform, dem_crs, nodata_val
        )
        print(f"  RC_Complex complete: mean = {sed_2d.mean():.2f} m, "
              f"max = {sed_2d.max():.2f} m")

    elif sed_choice == '2':
        sed_2d = build_mapped_parameter(
            rows=new_height, cols=new_width,
            label="Sediment Depth (m)",
            hillshade_2d=hillshade_2d,
            cmap="YlOrBr",
            vmin_hint=0.0,
        )

    else:   # uniform
        sd_val = prompt_float(
            f"  Uniform sediment depth (m) [default={DEFAULT_SOIL_DEPTH}]: ",
            default=DEFAULT_SOIL_DEPTH
        )
        sed_2d = np.full((new_height, new_width), float(sd_val))
        print(f"  Uniform sediment depth = {sd_val} m")

    sed_2d = np.maximum(sed_2d, 0.0)
    sed_2d[nodata_mask] = 0.0
    _save_nc(sed_2d, target_dx,
             os.path.join(OUTPUT_DIR, 'soil_depth.nc'), 'soil__depth')

    # ── 5. Bedrock erodibility (K_BR) ────────────────────────────────────
    print("\n" + "=" * 70)
    print("  BEDROCK ERODIBILITY  (K_BR)")
    print("=" * 70)
    print("  [1] Uniform")
    print("  [2] Mapped  (gradient or uniform background + polygon zone overrides)")
    kbr_choice = input("  Select option (1/2) [default=1]: ").strip()

    if kbr_choice == '2':
        kbr_2d = build_mapped_parameter(
            rows=new_height, cols=new_width,
            label="Bedrock Erodibility  K_BR",
            hillshade_2d=hillshade_2d,
            cmap="magma",
            vmin_hint=0.0,
        )
    else:
        kbr_val = prompt_float(
            f"  Uniform K_BR [default={DEFAULT_K_BR}]: ", default=DEFAULT_K_BR
        )
        kbr_2d = np.full((new_height, new_width), float(kbr_val))
        print(f"  Uniform K_BR = {kbr_val}")

    kbr_2d = np.maximum(kbr_2d, 0.0)
    kbr_2d[nodata_mask] = 0.0
    _save_nc(kbr_2d, target_dx,
             os.path.join(OUTPUT_DIR, 'bedrock_erodibility.nc'),
             'bedrock__erodibility')

    # ── 6. Sediment erodibility (K_SED) ─────────────────────────────────
    print("\n" + "=" * 70)
    print("  SEDIMENT ERODIBILITY  (K_SED)")
    print("=" * 70)
    print("  [1] Uniform")
    print("  [2] Mapped  (gradient or uniform background + polygon zone overrides)")
    ksed_choice = input("  Select option (1/2) [default=1]: ").strip()

    if ksed_choice == '2':
        ksed_2d = build_mapped_parameter(
            rows=new_height, cols=new_width,
            label="Sediment Erodibility  K_SED",
            hillshade_2d=hillshade_2d,
            cmap="inferno",
            vmin_hint=0.0,
        )
    else:
        ksed_val = prompt_float(
            f"  Uniform K_SED [default={DEFAULT_K_SED}]: ", default=DEFAULT_K_SED
        )
        ksed_2d = np.full((new_height, new_width), float(ksed_val))
        print(f"  Uniform K_SED = {ksed_val}")

    ksed_2d = np.maximum(ksed_2d, 0.0)
    ksed_2d[nodata_mask] = 0.0
    _save_nc(ksed_2d, target_dx,
             os.path.join(OUTPUT_DIR, 'sediment_erodibility.nc'),
             'sediment__erodibility')

    # ── 7. Precipitation (m/yr) ───────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PRECIPITATION RATE  (m/yr)")
    print("=" * 70)
    print("  [1] Uniform")
    print("  [2] Mapped  (gradient or uniform background + polygon zone overrides)")
    precip_choice = input("  Select option (1/2) [default=1]: ").strip()

    if precip_choice == '2':
        precip_2d = build_mapped_parameter(
            rows=new_height, cols=new_width,
            label="Precipitation Rate (m/yr)",
            hillshade_2d=hillshade_2d,
            cmap="Blues",
            vmin_hint=0.0,
        )
    else:
        p_val = prompt_float(
            f"  Uniform precipitation (m/yr) [default={DEFAULT_PRECIP}]: ",
            default=DEFAULT_PRECIP
        )
        precip_2d = np.full((new_height, new_width), float(p_val))
        print(f"  Uniform precipitation = {p_val} m/yr")

    precip_2d = np.maximum(precip_2d, 0.0)
    precip_2d[nodata_mask] = 0.0
    _save_nc(precip_2d, target_dx,
             os.path.join(OUTPUT_DIR, 'precipitation.nc'), 'water__unit_flux_in')

    # ── 8. Uplift rate (m/yr) ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  ROCK UPLIFT RATE  (m/yr)")
    print("=" * 70)
    print("  [1] Uniform")
    print("  [2] Mapped  (gradient or uniform background + polygon zone overrides)")
    uplift_choice = input("  Select option (1/2) [default=1]: ").strip()

    if uplift_choice == '2':
        uplift_2d = build_mapped_parameter(
            rows=new_height, cols=new_width,
            label="Rock Uplift Rate (m/yr)",
            hillshade_2d=hillshade_2d,
            cmap="Reds",
            vmin_hint=0.0,
        )
    else:
        u_val = prompt_float(
            f"  Uniform uplift rate (m/yr) [default={DEFAULT_UPLIFT}]: ",
            default=DEFAULT_UPLIFT
        )
        uplift_2d = np.full((new_height, new_width), float(u_val))
        print(f"  Uniform uplift = {u_val} m/yr")

    uplift_2d = np.maximum(uplift_2d, 0.0)
    uplift_2d[nodata_mask] = 0.0
    _save_nc(uplift_2d, target_dx,
             os.path.join(OUTPUT_DIR, 'uplift_rate.nc'), 'uplift_rate')

    # ── 9. Summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  ALL FILES GENERATED SUCCESSFULLY")
    print("=" * 70)
    for fname in ('terrain.nc', 'soil_depth.nc', 'bedrock_erodibility.nc',
                  'sediment_erodibility.nc', 'precipitation.nc', 'uplift_rate.nc'):
        fp = os.path.join(OUTPUT_DIR, fname)
        size_kb = os.path.getsize(fp) / 1024 if os.path.exists(fp) else 0
        print(f"  {fname:<28} ({size_kb:.0f} KB)")
    print("=" * 70)
    print("\nSet INPUTS_DIR = './Inputs_RioCocaModel' in LEMV3_RioCoca.py "
          "to use these files.")

    # ── 10. Summary visualisation ─────────────────────────────────────────
    print("\nGenerating summary map…")
    _show_summary_plot(
        elev_2d, sed_2d, hillshade_2d,
        all_channel_pts, new_transform, nodata_val
    )


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        import traceback
        print("\n[FATAL ERROR]", flush=True)
        traceback.print_exc()
        input("\nPress Enter to exit...")