#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Modify_Existing_SpatialFile.py
==============================
Interactive editor for Landlab NetCDF spatial parameter files.

WORKFLOW
--------
1.  Select a .nc file from the configured input folder (see USER DASHBOARD).
2.  The field is displayed in an interactive map window.
3.  Use the on-figure toolbar buttons to apply modifications:

    Uniform    - set / add / multiply by a constant value, either across
                 the entire domain or inside a user-drawn polygon.
    Gradient   - apply a linear ramp using a nautical bearing
                 (0 deg = North / up).  Works on entire domain or polygon.
    Smooth     - Gaussian smoothing, entire domain or polygon.
    Random     - add spatially-correlated Gaussian noise, entire domain
                 or polygon.
    Transform  - click any cell on the map to read its value; then choose
                 to replace ALL nodes carrying that value, or only the
                 connected (contiguous) patch, with a new value.
    Benchmark  - record georeferenced check-points and save them to
                 benchmarks.csv, or load an existing CSV and display the
                 points on the map.

4.  Undo the last operation, or Reset to the originally loaded values.
5.  Save - overwrite the source file or write to a new path.

Polygon Controls (when a polygon-based tool is active)
------------------------------------------------------
  Left-click         - add a vertex
  Click 1st vertex   - close the polygon and trigger the fill dialog
  Enter              - also closes the polygon
  d                  - discard the in-progress polygon and start fresh
  Escape             - cancel the active tool entirely

MPLBACKEND is normalised before any matplotlib import to prevent rcParams
validation crashes.
"""

# ---------------------------------------------------------------------------
# MPLBACKEND normalisation - MUST precede all matplotlib imports
# ---------------------------------------------------------------------------
import os as _os
_mpl_env = _os.environ.get("MPLBACKEND")
if _mpl_env is not None:
    _b = _mpl_env.strip().lower()
    if not _b:
        _os.environ.pop("MPLBACKEND", None)
    else:
        if   _b.startswith("tk"):                           _b = "tkagg"
        elif _b.startswith("qt6"):                          _b = "qt5agg"
        elif _b.startswith("qt5") or _b.startswith("qt"):  _b = "qt5agg"
        elif _b.startswith("wx"):                           _b = "wxagg"
        elif "agg" in _b:                                   _b = "agg"
        _os.environ["MPLBACKEND"] = _b
# ---------------------------------------------------------------------------

import csv
import os
import sys
import numpy as np
from scipy.ndimage import gaussian_filter, label as scipy_label

import tkinter
import tkinter.simpledialog
import tkinter.messagebox
import tkinter.filedialog

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, PolygonSelector
from matplotlib.path import Path

try:
    from landlab import RasterModelGrid
    from landlab.io.netcdf import read_netcdf, write_netcdf
    _LANDLAB_OK = True
except ImportError:
    _LANDLAB_OK = False


# ===========================================================================
# USER DASHBOARD
# ===========================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR  = os.path.join(SCRIPT_DIR, 'Inputs_RioCocaModel')   # adjust here


# ===========================================================================
# FIELD METADATA
# ===========================================================================

FIELD_META = {
    'topographic__elevation': {'label': 'Topographic Elevation (m)',  'cmap': 'terrain'},
    'soil__depth':            {'label': 'Soil / Sediment Depth (m)',  'cmap': 'YlOrBr'},
    'bedrock__erodibility':   {'label': 'Bedrock Erodibility',        'cmap': 'magma'},
    'sediment__erodibility':  {'label': 'Sediment Erodibility',       'cmap': 'inferno'},
    'water__unit_flux_in':    {'label': 'Precipitation Rate (m/yr)',  'cmap': 'Blues'},
    'uplift_rate':            {'label': 'Rock Uplift Rate (m/yr)',    'cmap': 'Reds'},
}
DEFAULT_CMAP = 'viridis'


# ===========================================================================
# UTILITIES
# ===========================================================================

def prompt_float(msg, default=None):
    """Prompt for a float with an optional default."""
    while True:
        try:
            s = input(msg).strip()
            if not s and default is not None:
                return float(default)
            return float(s)
        except ValueError:
            print("  Invalid number, try again.")


def prompt_int(msg, default=None):
    """Prompt for an integer with an optional default."""
    while True:
        try:
            s = input(msg).strip()
            if not s and default is not None:
                return int(default)
            return int(s)
        except ValueError:
            print("  Invalid integer, try again.")


def prompt_yn(msg):
    """Prompt for yes / no and return bool."""
    while True:
        s = input(msg).strip().lower()
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        print("  Please enter y or n.")


# ===========================================================================
# FILE LOADING
# ===========================================================================

def _load_nc_via_netcdf4(filepath):
    """Fallback loader using netCDF4 directly."""
    try:
        import netCDF4 as nc4
    except ImportError:
        raise ImportError(
            "netCDF4 is not installed and landlab.io.read_netcdf also failed.\n"
            "Install it with:  pip install netCDF4"
        )

    with nc4.Dataset(filepath, 'r') as ds:
        rows = cols = None
        if 'grid_shape' in ds.variables:
            sh = ds.variables['grid_shape'][:]
            rows, cols = int(sh[0]), int(sh[1])
        elif hasattr(ds, 'grid_shape'):
            rows, cols = int(ds.grid_shape[0]), int(ds.grid_shape[1])

        if rows is None:
            raise ValueError("Cannot determine grid shape from the NetCDF file.")

        dx = 1.0
        if 'grid_spacing' in ds.variables:
            dx = float(ds.variables['grid_spacing'][0])
        elif hasattr(ds, 'grid_spacing'):
            dx = float(ds.grid_spacing)

        n_nodes = rows * cols
        _skip = {'node', 'x_of_node', 'y_of_node', 'status_at_node', 'grid_shape',
                 'grid_spacing', 'x', 'y'}
        candidates = [
            v for v, var in ds.variables.items()
            if v not in _skip and var.ndim == 1 and var.shape[0] == n_nodes
        ]

        if not candidates:
            raise ValueError("No node-sized data fields found in the file.")

        if len(candidates) == 1:
            field_name = candidates[0]
        else:
            print(f"\nMultiple fields found in {os.path.basename(filepath)}:")
            for i, f in enumerate(candidates):
                print(f"  [{i+1}] {f}")
            choice = prompt_int("  Select field (number): ") - 1
            field_name = candidates[max(0, min(choice, len(candidates) - 1))]

        data_2d = np.array(ds.variables[field_name][:], dtype=float).reshape(rows, cols)

    print(f"  Field    : {field_name}")
    print(f"  Grid     : {rows} rows x {cols} cols,  dx = {dx} m")
    print(f"  Range    : {data_2d.min():.6g}  to  {data_2d.max():.6g}")
    return data_2d, field_name, dx, rows, cols


def load_nc_file(filepath):
    """
    Load a Landlab NetCDF file.

    Returns
    -------
    data_2d    : 2-D ndarray (rows x cols)
    field_name : str
    dx         : float  cell spacing in metres
    rows, cols : int
    """
    if _LANDLAB_OK:
        try:
            grid = read_netcdf(filepath)
        except Exception as exc:
            print(f"  [WARNING] landlab read_netcdf: {exc}")
            print("  Trying direct netCDF4 fallback ...")
            return _load_nc_via_netcdf4(filepath)

        _skip = frozenset(['node', 'x_of_node', 'y_of_node', 'status_at_node',
                           'x', 'y', 'dx', 'dy'])
        field_names = [f for f in grid.at_node.keys() if f not in _skip]

        if not field_names:
            print("  landlab found no node fields; trying direct fallback ...")
            return _load_nc_via_netcdf4(filepath)

        if len(field_names) == 1:
            field_name = field_names[0]
        else:
            print(f"\nMultiple fields found in {os.path.basename(filepath)}:")
            for i, f in enumerate(field_names):
                print(f"  [{i+1}] {f}")
            choice = prompt_int("  Select field (number): ") - 1
            field_name = field_names[max(0, min(choice, len(field_names) - 1))]

        dx   = float(grid.dx)
        rows = grid.number_of_node_rows
        cols = grid.number_of_node_columns
        data_2d = grid.at_node[field_name].reshape((rows, cols)).copy().astype(float)

        print(f"  Field    : {field_name}")
        print(f"  Grid     : {rows} rows x {cols} cols,  dx = {dx} m")
        print(f"  Range    : {data_2d.min():.6g}  to  {data_2d.max():.6g}")
        return data_2d, field_name, dx, rows, cols
    else:
        print("  landlab not available; using direct netCDF4 fallback ...")
        return _load_nc_via_netcdf4(filepath)


def select_nc_file(input_dir):
    """List .nc files and ask the user to select one."""
    if not os.path.isdir(input_dir):
        print(f"  [WARNING] Input directory not found: {input_dir}")
        print("  Opening file browser ...")
        root = tkinter.Tk()
        root.withdraw()
        path = tkinter.filedialog.askopenfilename(
            title="Select a Landlab NetCDF file",
            filetypes=[("NetCDF files", "*.nc"), ("All files", "*.*")],
        )
        root.destroy()
        if not path:
            print("No file selected.  Exiting.")
            sys.exit(0)
        return path

    nc_files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith('.nc'))
    if not nc_files:
        print(f"  No .nc files found in {input_dir}")
        sys.exit(1)

    print(f"\nFiles in  {input_dir}  :")
    for i, f in enumerate(nc_files):
        size_kb = os.path.getsize(os.path.join(input_dir, f)) / 1024
        print(f"  [{i + 1}]  {f}  ({size_kb:.0f} KB)")

    while True:
        s = input(f"\n  Select file (1-{len(nc_files)}): ").strip()
        try:
            idx = int(s) - 1
            if 0 <= idx < len(nc_files):
                return os.path.join(input_dir, nc_files[idx])
        except ValueError:
            pass
        print(f"  Invalid choice.  Enter 1-{len(nc_files)}.")


# ===========================================================================
# INTERACTIVE MAP EDITOR
# ===========================================================================

class MapEditor:
    """
    Interactive matplotlib editor for a 2-D Landlab parameter field.

    Toolbar buttons
    ---------------
    Uniform    - fill / adjust the entire domain or a drawn polygon.
    Gradient   - apply a linear ramp using a nautical bearing (0=North).
    Smooth     - Gaussian blur (entire domain or polygon).
    Random     - add spatially-correlated Gaussian noise.
    Transform  - click a cell to read its value, then replace all or
                 connected nodes with a new value.
    Benchmark  - record georeferenced points and save to benchmarks.csv,
                 or load an existing CSV and display on the map.
    Undo       - revert to the state before the last operation.
    Reset      - revert to the originally loaded data.
    Save       - overwrite the source file or write to a new path.
    """

    _POLY_MSG = (
        "Left-click = add vertex  |  Click 1st vertex / Enter = close polygon  |  "
        "d = discard  |  Esc = cancel"
    )

    # -----------------------------------------------------------------------
    # Construction
    # -----------------------------------------------------------------------

    def __init__(self, data_2d, field_name, dx, filepath):
        self.data         = data_2d.copy().astype(float)
        self._original    = data_2d.copy().astype(float)
        self._undo_state  = None
        self.field_name   = field_name
        self.dx           = dx
        self.filepath     = filepath

        self._rows, self._cols = data_2d.shape

        meta              = FIELD_META.get(field_name, {})
        self._cmap        = meta.get('cmap', DEFAULT_CMAP)
        self._field_label = meta.get('label', field_name)

        self._mode         = None
        self._poly_sel     = None
        self._click_cid    = None
        self._pending_tool = None

        # Benchmark state
        self._benchmark_points  = []
        self._bm_click_cid      = None
        self._bm_motion_cid     = None
        self._status_annot      = None
        self._bm_artists        = []
        self._loaded_bm_artists = []

    # -----------------------------------------------------------------------
    # Public interface
    # -----------------------------------------------------------------------

    def run(self):
        """Open the editor window (blocking) and return the final data array."""
        self._build_figure()
        plt.show(block=True)
        return self.data

    # -----------------------------------------------------------------------
    # Figure setup
    # -----------------------------------------------------------------------

    def _build_figure(self):
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.patch.set_facecolor('#efefef')

        self.ax       = self.fig.add_axes([0.05, 0.14, 0.80, 0.80])
        self._cbar_ax = self.fig.add_axes([0.87, 0.14, 0.02, 0.80])

        self._setup_display()
        self._add_buttons()

        self.fig.canvas.mpl_connect('close_event',     self._on_close)
        self.fig.canvas.mpl_connect('key_press_event', self._on_key_global)

    def _setup_display(self):
        vmin = float(np.nanmin(self.data))
        vmax = float(np.nanmax(self.data))
        if vmin == vmax:
            vmax = vmin + 1.0

        self._img = self.ax.imshow(
            self.data, origin='upper', cmap=self._cmap,
            vmin=vmin, vmax=vmax, aspect='equal', interpolation='nearest',
        )
        self._cbar = self.fig.colorbar(self._img, cax=self._cbar_ax)
        self._cbar.set_label(self._field_label, fontsize=9)

        self.ax.set_xlabel("Column (X)")
        self.ax.set_ylabel("Row  (Y,  0 = top)")
        self._update_title()

    def _add_buttons(self):
        y, h = 0.025, 0.065

        defs = [
            ('uniform',   [0.03,  y, 0.075, h], '#4a90d9', 'Uniform'),
            ('gradient',  [0.11,  y, 0.075, h], '#8e44ad', 'Gradient'),
            ('smooth',    [0.19,  y, 0.075, h], '#27ae60', 'Smooth'),
            ('random',    [0.27,  y, 0.075, h], '#e67e22', 'Random'),
            ('transform', [0.36,  y, 0.09,  h], '#c0392b', 'Transform'),
            ('benchmark', [0.46,  y, 0.115, h], '#2471a3', 'Benchmark'),
            ('undo',      [0.59,  y, 0.07,  h], '#7f8c8d', 'Undo'),
            ('reset',     [0.67,  y, 0.07,  h], '#7f8c8d', 'Reset'),
            ('save',      [0.78,  y, 0.09,  h], '#16a085', 'Save'),
        ]

        self._btns = {}
        for key, pos, color, label in defs:
            ax_b = self.fig.add_axes(pos)
            btn  = Button(ax_b, label, color=color, hovercolor='#f0d060')
            btn.label.set_fontsize(9)
            btn.label.set_color('white')
            self._btns[key] = btn

        self._btns['uniform'].on_clicked(self._activate_uniform)
        self._btns['gradient'].on_clicked(self._activate_gradient)
        self._btns['smooth'].on_clicked(self._activate_smooth)
        self._btns['random'].on_clicked(self._activate_random)
        self._btns['transform'].on_clicked(self._activate_transform)
        self._btns['benchmark'].on_clicked(self._activate_benchmark)
        self._btns['undo'].on_clicked(self._do_undo)
        self._btns['reset'].on_clicked(self._do_reset)
        self._btns['save'].on_clicked(self._do_save)

    # -----------------------------------------------------------------------
    # Display helpers
    # -----------------------------------------------------------------------

    def _update_title(self, extra=""):
        fname    = os.path.basename(self.filepath)
        subtitle = extra if extra else "Select a tool from the buttons below."
        self.ax.set_title(
            f"{fname}   |   {self._field_label}\n{subtitle}", fontsize=10
        )
        self.fig.canvas.draw_idle()

    def _refresh(self):
        vmin = float(np.nanmin(self.data))
        vmax = float(np.nanmax(self.data))
        if vmin == vmax:
            vmax = vmin + 1.0
        self._img.set_data(self.data)
        self._img.set_clim(vmin, vmax)
        self.fig.canvas.draw_idle()

    def _save_undo(self):
        self._undo_state = self.data.copy()

    # -----------------------------------------------------------------------
    # Polygon-selector machinery
    # -----------------------------------------------------------------------

    def _attach_polygon_selector(self):
        self._detach_polygon_selector()
        try:
            self._poly_sel = PolygonSelector(
                self.ax,
                self._on_polygon_complete,
                useblit=True,
                props=dict(color='cyan', linestyle='-', linewidth=2, alpha=0.85),
                handle_props=dict(marker='o', markersize=6,
                                  color='white', alpha=0.90),
            )
        except TypeError:
            # Older matplotlib (<3.7) uses lineprops / markerprops
            self._poly_sel = PolygonSelector(
                self.ax,
                self._on_polygon_complete,
                useblit=True,
                lineprops=dict(color='cyan', linestyle='-', linewidth=2, alpha=0.85),
                markerprops=dict(marker='o', markersize=6,
                                 color='white', alpha=0.90),
            )

    def _detach_polygon_selector(self):
        if self._poly_sel is not None:
            try:
                self._poly_sel.disconnect_events()
                self._poly_sel.set_visible(False)
            except Exception:
                pass
            self._poly_sel = None

    def _poly_mask(self, verts):
        """Return a boolean 2-D mask for cells inside the polygon vertices."""
        path     = Path(verts)
        cols_idx = np.arange(self._cols)
        rows_idx = np.arange(self._rows)
        cc, rr   = np.meshgrid(cols_idx, rows_idx)
        pts      = np.column_stack([cc.ravel(), rr.ravel()])
        return path.contains_points(pts).reshape(self._rows, self._cols)

    def _on_polygon_complete(self, verts):
        if len(verts) < 3:
            return
        mask = self._poly_mask(verts)
        self._detach_polygon_selector()
        if mask.sum() == 0:
            self._update_title("Polygon had no cells inside it.  Try again.")
            return
        tool = self._pending_tool
        self._pending_tool = None
        self._mode = None
        if tool == 'uniform':
            self._apply_uniform_to_mask(mask)
        elif tool == 'gradient':
            self._apply_gradient_to_mask(mask, parent="poly")
        elif tool == 'smooth':
            self._apply_smooth_to_mask(mask)
        elif tool == 'random':
            self._apply_random_to_mask(mask)

    # -----------------------------------------------------------------------
    # Tool activators
    # -----------------------------------------------------------------------

    def _cancel_active_tool(self):
        self._detach_polygon_selector()
        if self._click_cid is not None:
            try:
                self.fig.canvas.mpl_disconnect(self._click_cid)
            except Exception:
                pass
            self._click_cid = None
        if self._bm_click_cid is not None:
            try:
                self.fig.canvas.mpl_disconnect(self._bm_click_cid)
            except Exception:
                pass
            self._bm_click_cid = None
        if self._bm_motion_cid is not None:
            try:
                self.fig.canvas.mpl_disconnect(self._bm_motion_cid)
            except Exception:
                pass
            self._bm_motion_cid = None
        if self._status_annot is not None:
            try:
                self._status_annot.remove()
            except Exception:
                pass
            self._status_annot = None
        self._pending_tool = None
        self._mode = None

    def _activate_uniform(self, _event):
        self._cancel_active_tool()
        scope = tkinter.simpledialog.askstring(
            "Uniform", "Apply to:\n  1 = entire domain\n  2 = draw polygon",
            initialvalue="1",
        )
        if scope is None:
            return
        if scope.strip() == "2":
            self._pending_tool = 'uniform'
            self._mode = 'poly'
            self._attach_polygon_selector()
            self._update_title("Uniform (polygon): " + self._POLY_MSG)
        else:
            self._apply_uniform_to_mask(None)

    def _activate_gradient(self, _event):
        self._cancel_active_tool()
        scope = tkinter.simpledialog.askstring(
            "Gradient", "Apply to:\n  1 = entire domain\n  2 = draw polygon",
            initialvalue="1",
        )
        if scope is None:
            return
        if scope.strip() == "2":
            self._pending_tool = 'gradient'
            self._mode = 'poly'
            self._attach_polygon_selector()
            self._update_title("Gradient (polygon): " + self._POLY_MSG)
        else:
            self._apply_gradient_to_mask(None, parent="domain")

    def _activate_smooth(self, _event):
        self._cancel_active_tool()
        scope = tkinter.simpledialog.askstring(
            "Smooth", "Apply to:\n  1 = entire domain\n  2 = draw polygon",
            initialvalue="1",
        )
        if scope is None:
            return
        if scope.strip() == "2":
            self._pending_tool = 'smooth'
            self._mode = 'poly'
            self._attach_polygon_selector()
            self._update_title("Smooth (polygon): " + self._POLY_MSG)
        else:
            self._apply_smooth_to_mask(None)

    def _activate_random(self, _event):
        self._cancel_active_tool()
        scope = tkinter.simpledialog.askstring(
            "Random", "Apply to:\n  1 = entire domain\n  2 = draw polygon",
            initialvalue="1",
        )
        if scope is None:
            return
        if scope.strip() == "2":
            self._pending_tool = 'random'
            self._mode = 'poly'
            self._attach_polygon_selector()
            self._update_title("Random (polygon): " + self._POLY_MSG)
        else:
            self._apply_random_to_mask(None)

    def _activate_transform(self, _event):
        self._cancel_active_tool()
        self._mode = 'transform'
        self._click_cid = self.fig.canvas.mpl_connect(
            'button_press_event', self._on_transform_click
        )
        self._update_title("Transform: click any cell to read its value")

    def _activate_benchmark(self, _event):
        self._cancel_active_tool()
        choice = tkinter.simpledialog.askstring(
            "Benchmark",
            "Choose action:\n  1 = Record new benchmark points\n  2 = Load benchmark CSV and display",
            initialvalue="1",
        )
        if choice is None:
            return
        if choice.strip() == "2":
            self._load_benchmarks()
        else:
            self._start_benchmark_recording()

    # -----------------------------------------------------------------------
    # Uniform tool
    # -----------------------------------------------------------------------

    def _apply_uniform_to_mask(self, mask):
        mode = tkinter.simpledialog.askstring(
            "Uniform",
            "Operation:\n  set = replace values\n  add = add to values\n  mul = multiply values",
            initialvalue="set",
        )
        if mode is None:
            return
        mode = mode.strip().lower()
        val_s = tkinter.simpledialog.askstring("Uniform", "Enter value:")
        if val_s is None:
            return
        try:
            val = float(val_s)
        except ValueError:
            tkinter.messagebox.showerror("Uniform", "Invalid number.")
            return

        self._save_undo()
        if mask is None:
            mask = np.ones((self._rows, self._cols), dtype=bool)

        if mode == 'add':
            self.data[mask] += val
        elif mode == 'mul':
            self.data[mask] *= val
        else:
            self.data[mask] = val

        self._refresh()
        self._update_title(f"Uniform ({mode} {val}) applied.")

    # -----------------------------------------------------------------------
    # Gradient tool
    # -----------------------------------------------------------------------

    def _apply_gradient_to_mask(self, mask, parent="domain"):
        """Apply a linear gradient using a nautical bearing.

        Bearing convention
        ------------------
        0   deg = North (up  in image  = decreasing row index)
        90  deg = East  (right in image = increasing col index)
        180 deg = South
        270 deg = West

        Values INCREASE in the bearing direction.
        Normalization is computed over the masked region only so that the
        full min->max range is always realized inside the edited area.
        """
        minv_s = tkinter.simpledialog.askstring(
            "Gradient", "Minimum value (at source / opposite side):"
        )
        if minv_s is None:
            return
        maxv_s = tkinter.simpledialog.askstring(
            "Gradient", "Maximum value (in the bearing direction):"
        )
        if maxv_s is None:
            return
        bear_s = tkinter.simpledialog.askstring(
            "Gradient",
            "Bearing in nautical degrees\n"
            "  0 = North (up),  90 = East,  180 = South,  270 = West\n"
            "  Values increase toward this direction.",
            initialvalue="0",
        )
        if bear_s is None:
            return

        try:
            minv    = float(minv_s)
            maxv    = float(maxv_s)
            bearing = float(bear_s) % 360.0
        except ValueError:
            tkinter.messagebox.showerror("Gradient", "Invalid number.")
            return

        # Build projection grid
        # Row index increases downward (origin='upper').
        # North = -row direction.  Projection onto bearing direction:
        #   p = col * sin(bearing_rad) - row * cos(bearing_rad)
        th  = np.radians(bearing)
        rr, cc = np.mgrid[0:self._rows, 0:self._cols]
        proj = cc * np.sin(th) - rr * np.cos(th)

        if mask is None:
            mask = np.ones((self._rows, self._cols), dtype=bool)

        # Normalize using ONLY the masked region so that the full min->max
        # range is always realized inside the edited area.
        p_vals = proj[mask]
        pmin, pmax = p_vals.min(), p_vals.max()
        if pmax == pmin:
            grad_vals = np.full(p_vals.shape, maxv)
        else:
            norm      = (p_vals - pmin) / (pmax - pmin)
            grad_vals = minv + (maxv - minv) * norm

        self._save_undo()
        self.data[mask] = grad_vals
        self._refresh()
        self._update_title(
            f"Gradient applied: {minv} -> {maxv}  bearing {bearing:.0f} deg  "
            f"({'polygon' if parent == 'poly' else 'full domain'})"
        )

    # -----------------------------------------------------------------------
    # Smooth tool
    # -----------------------------------------------------------------------

    def _apply_smooth_to_mask(self, mask):
        sig_s = tkinter.simpledialog.askstring(
            "Smooth", "Gaussian sigma (in cells):", initialvalue="2"
        )
        if sig_s is None:
            return
        try:
            sigma = float(sig_s)
        except ValueError:
            tkinter.messagebox.showerror("Smooth", "Invalid number.")
            return

        self._save_undo()

        if mask is None:
            self.data = gaussian_filter(self.data, sigma=sigma)
        else:
            smoothed = gaussian_filter(self.data, sigma=sigma)
            self.data[mask] = smoothed[mask]

        self._refresh()
        self._update_title(f"Smooth (sigma={sigma}) applied.")

    # -----------------------------------------------------------------------
    # Random tool
    # -----------------------------------------------------------------------

    def _apply_random_to_mask(self, mask):
        amp_s = tkinter.simpledialog.askstring(
            "Random", "Max amplitude of noise:", initialvalue="0.1"
        )
        if amp_s is None:
            return
        corr_s = tkinter.simpledialog.askstring(
            "Random",
            "Spatial correlation length (cells, 0 = uncorrelated):",
            initialvalue="3",
        )
        if corr_s is None:
            return
        try:
            amp  = float(amp_s)
            corr = float(corr_s)
        except ValueError:
            tkinter.messagebox.showerror("Random", "Invalid number.")
            return

        noise = np.random.standard_normal((self._rows, self._cols))
        if corr > 0:
            noise = gaussian_filter(noise, sigma=corr)
        # normalise to [-1, 1] then scale
        n_range = noise.max() - noise.min()
        if n_range > 0:
            noise = (noise - noise.min()) / n_range * 2.0 - 1.0
        noise *= amp

        self._save_undo()
        if mask is None:
            self.data += noise
        else:
            self.data[mask] += noise[mask]

        self._refresh()
        self._update_title(f"Random noise (amp={amp}, corr={corr}) applied.")

    # -----------------------------------------------------------------------
    # Transform tool
    # -----------------------------------------------------------------------

    def _on_transform_click(self, event):
        if event.inaxes is not self.ax:
            return

        col = int(round(event.xdata))
        row = int(round(event.ydata))
        col = int(np.clip(col, 0, self._cols - 1))
        row = int(np.clip(row, 0, self._rows - 1))
        val = float(self.data[row, col])

        proceed = tkinter.messagebox.askyesno(
            "Transform",
            f"Clicked cell ({col}, {row}).\nValue = {val:.6g}\n\nProceed with Transform?",
        )
        if not proceed:
            return

        scope_s = tkinter.simpledialog.askstring(
            "Transform",
            "Scope:\n  1 = All nodes with this value\n  2 = Connected (contiguous) nodes only",
            initialvalue="1",
        )
        if scope_s is None:
            return

        tol_s = tkinter.simpledialog.askstring(
            "Transform", "Tolerance (0 for exact match):", initialvalue="0"
        )
        if tol_s is None:
            return

        newval_s = tkinter.simpledialog.askstring(
            "Transform", "Replace matched nodes with:", initialvalue=str(val)
        )
        if newval_s is None:
            return

        try:
            tol    = float(tol_s)
            newval = float(newval_s)
        except ValueError:
            tkinter.messagebox.showerror("Transform", "Invalid number.")
            return

        if tol > 0:
            match_mask = np.abs(self.data - val) <= tol
        else:
            eps        = max(abs(val) * 1e-9, 1e-12)
            match_mask = np.abs(self.data - val) <= eps

        if scope_s.strip() == "2":
            labeled, _ = scipy_label(match_mask)
            comp_id    = labeled[row, col]
            if comp_id == 0:
                tkinter.messagebox.showwarning(
                    "Transform",
                    "The clicked cell did not match.\nTry a larger tolerance."
                )
                return
            match_mask = (labeled == comp_id)

        n_affected = int(match_mask.sum())
        confirm = tkinter.messagebox.askyesno(
            "Transform",
            f"{n_affected} nodes will be changed from {val:.6g} to {newval:.6g}.\nConfirm?"
        )
        if not confirm:
            return

        self._save_undo()
        self.data[match_mask] = newval
        self._cancel_active_tool()
        self._refresh()
        self._update_title(f"Transform: {n_affected} nodes set to {newval:.6g}.")

    # -----------------------------------------------------------------------
    # Benchmark tool
    # -----------------------------------------------------------------------

    def _start_benchmark_recording(self):
        self._benchmark_points = []
        self._bm_artists       = []
        self._mode = 'benchmark'

        self._status_annot = self.ax.annotate(
            "Move cursor over map  |  Left-click = record point  |  Right-click = finish & save",
            xy=(0.01, 0.01), xycoords='axes fraction',
            fontsize=8, color='white',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#1a1a2e', alpha=0.80),
        )
        self.fig.canvas.draw_idle()

        self._bm_motion_cid = self.fig.canvas.mpl_connect(
            'motion_notify_event', self._on_bm_motion
        )
        self._bm_click_cid = self.fig.canvas.mpl_connect(
            'button_press_event', self._on_bm_click
        )
        self._update_title("Benchmark: recording  |  right-click = finish")

    def _on_bm_motion(self, event):
        if event.inaxes is not self.ax:
            return
        col = int(np.clip(round(event.xdata), 0, self._cols - 1))
        row = int(np.clip(round(event.ydata), 0, self._rows - 1))
        x_m = col * self.dx
        y_m = (self._rows - 1 - row) * self.dx
        val = float(self.data[row, col])
        n   = len(self._benchmark_points)
        if self._status_annot is not None:
            self._status_annot.set_text(
                f"X = {x_m:.1f} m   Y = {y_m:.1f} m   value = {val:.5g}"
                f"   |   recorded = {n}  |  right-click = finish"
            )
        self.fig.canvas.draw_idle()

    def _on_bm_click(self, event):
        if event.inaxes is not self.ax:
            return

        if event.button == 3:   # right-click -> finish
            self._finish_benchmark_recording()
            return

        if event.button != 1:
            return

        col = int(np.clip(round(event.xdata), 0, self._cols - 1))
        row = int(np.clip(round(event.ydata), 0, self._rows - 1))
        x_m = col * self.dx
        y_m = (self._rows - 1 - row) * self.dx
        val = float(self.data[row, col])

        self._benchmark_points.append({
            'row':         row,
            'col':         col,
            'x_m':         x_m,
            'y_m':         y_m,
            'value':       val,
            'source_file': os.path.basename(self.filepath),
        })
        marker, = self.ax.plot(col, row, marker='*', markersize=10,
                               color='yellow', markeredgecolor='black',
                               markeredgewidth=0.5, zorder=10)
        self._bm_artists.append(marker)
        self.fig.canvas.draw_idle()

    def _finish_benchmark_recording(self):
        if not self._benchmark_points:
            tkinter.messagebox.showinfo("Benchmark", "No points recorded.")
            self._cancel_active_tool()
            return

        csv_path   = os.path.join(SCRIPT_DIR, 'benchmarks.csv')
        file_exists = os.path.isfile(csv_path)
        fieldnames  = ['row', 'col', 'x_m', 'y_m', 'value', 'source_file']
        with open(csv_path, 'a', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerows(self._benchmark_points)

        n = len(self._benchmark_points)
        tkinter.messagebox.showinfo(
            "Benchmark",
            f"{n} point(s) saved to:\n{csv_path}"
        )
        self._cancel_active_tool()
        self._update_title(f"Benchmark: {n} point(s) saved to benchmarks.csv")

    def _load_benchmarks(self):
        root = tkinter.Tk()
        root.withdraw()
        csv_path = tkinter.filedialog.askopenfilename(
            title="Open benchmark CSV",
            initialdir=SCRIPT_DIR,
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        root.destroy()
        if not csv_path:
            return

        for art in self._loaded_bm_artists:
            try:
                art.remove()
            except Exception:
                pass
        self._loaded_bm_artists = []

        loaded = 0
        try:
            with open(csv_path, 'r', newline='') as fh:
                reader = csv.DictReader(fh)
                for row_dict in reader:
                    try:
                        r = int(float(row_dict['row']))
                        c = int(float(row_dict['col']))
                        v = float(row_dict.get('value', 0))
                        marker, = self.ax.plot(
                            c, r, marker='D', markersize=8,
                            color='lime', markeredgecolor='black',
                            markeredgewidth=0.8, zorder=10,
                        )
                        self.ax.annotate(
                            f"{v:.4g}", xy=(c, r),
                            xytext=(5, -10), textcoords='offset points',
                            fontsize=7, color='lime',
                        )
                        self._loaded_bm_artists.append(marker)
                        loaded += 1
                    except Exception:
                        continue
        except Exception as exc:
            tkinter.messagebox.showerror("Benchmark", f"Error reading CSV:\n{exc}")
            return

        self.fig.canvas.draw_idle()
        self._update_title(f"Benchmark: {loaded} point(s) loaded from CSV.")

    # -----------------------------------------------------------------------
    # Undo / Reset / Save
    # -----------------------------------------------------------------------

    def _do_undo(self, _event):
        if self._undo_state is None:
            tkinter.messagebox.showinfo("Undo", "Nothing to undo.")
            return
        self.data        = self._undo_state.copy()
        self._undo_state = None
        self._refresh()
        self._update_title("Undo applied.")

    def _do_reset(self, _event):
        confirm = tkinter.messagebox.askyesno(
            "Reset", "Discard all changes and restore the original data?"
        )
        if not confirm:
            return
        self._save_undo()
        self.data = self._original.copy()
        self._refresh()
        self._update_title("Reset to original.")

    def _do_save(self, _event):
        self._cancel_active_tool()

        save_as = tkinter.messagebox.askyesno(
            "Save",
            f"Overwrite source file?\n({os.path.basename(self.filepath)})\n\n"
            "Choose 'No' to save to a new file.",
        )

        if save_as:
            outpath = self.filepath
        else:
            root = tkinter.Tk()
            root.withdraw()
            outpath = tkinter.filedialog.asksaveasfilename(
                title="Save as ...",
                initialdir=os.path.dirname(self.filepath),
                initialfile=os.path.basename(self.filepath),
                defaultextension='.nc',
                filetypes=[("NetCDF files", "*.nc"), ("All files", "*.*")],
            )
            root.destroy()
            if not outpath:
                return

        if not _LANDLAB_OK:
            tkinter.messagebox.showerror(
                "Save",
                "landlab is not installed.  Cannot write NetCDF.\n"
                "Install with:  pip install landlab"
            )
            return

        try:
            grid = RasterModelGrid((self._rows, self._cols), xy_spacing=self.dx)
            grid.add_field(
                self.field_name,
                self.data.flatten().astype(np.float64),
                at='node',
            )
            write_netcdf(outpath, grid, names=[self.field_name], format='NETCDF4')
            tkinter.messagebox.showinfo("Save", f"Saved to:\n{outpath}")
            self.filepath = outpath
            self._update_title(f"Saved: {os.path.basename(outpath)}")
        except Exception as exc:
            tkinter.messagebox.showerror("Save", f"Error saving file:\n{exc}")

    # -----------------------------------------------------------------------
    # Keyboard / close handlers
    # -----------------------------------------------------------------------

    def _on_key_global(self, event):
        if event.key == 'escape':
            self._cancel_active_tool()
            self._update_title("Tool cancelled.  Select a tool from the buttons below.")

    def _on_close(self, _event):
        self._cancel_active_tool()


# ===========================================================================
# ENTRY POINT
# ===========================================================================

def main():
    print("\n=== Modify Existing Spatial File ===")
    filepath = select_nc_file(INPUT_DIR)
    print(f"\nLoading: {filepath}")
    data_2d, field_name, dx, rows, cols = load_nc_file(filepath)

    editor = MapEditor(data_2d, field_name, dx, filepath)
    print("\nOpening interactive editor ...")
    editor.run()
    print("\nEditor closed.")


if __name__ == '__main__':
    main()
