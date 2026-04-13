#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Make_Synthetic_SpatialVaringFiles.py
====================================
Interactive generator for spatially-varying parameter NetCDF files
consumed by LEM_V3.py in 'synthetic' landscape mode.

WORKFLOW
--------
1.  Grid definition      — user specifies rows, columns, cell size (m).
2.  Terrain              — ridge-based elevation with interactive rectangle edits,
                           optional Gaussian smoothing; saved as terrain_###.nc.
3.  Bedrock erodibility  — base value + interactive rectangle edits + smoothing;
                           saved as bedrock_erodibility_map_###.nc.
4.  Sediment depth       — same interactive workflow; saved as sediment_depth_map_###.nc.
5.  Sediment erodibility — same interactive workflow; saved as sediment_erodibility_map_###.nc.
6.  Precipitation        — gradient-based with ridge + interactive edits + smoothing;
                           saved as precipitation_map_###.nc.
7.  Uplift               — gradient-based with ridge + interactive edits + smoothing;
                           saved as uplift_map_###.nc.

OUTPUT DIRECTORY
----------------
All files are written to  Inputs/Spatial files/  (relative to this script).

MATPLOTLIB BACKEND
------------------
MPLBACKEND must be normalised before any Landlab import to avoid rcParams
crashes (see repo memory note).
"""

# ── matplotlib backend normalisation (MUST precede Landlab) ──────────────
import os as _os
_mpl_env = _os.environ.get("MPLBACKEND")
if _mpl_env is not None:
    _b = _mpl_env.strip().lower()
    if not _b:
        _os.environ.pop("MPLBACKEND", None)
    else:
        if _b.startswith("tk"):
            _b = "tkagg"
        elif _b.startswith("qt6"):
            _b = "qt5agg"
        elif _b.startswith("qt5") or _b.startswith("qt"):
            _b = "qt5agg"
        elif _b.startswith("wx"):
            _b = "wxagg"
        elif "agg" in _b:
            _b = "agg"
        _os.environ["MPLBACKEND"] = _b
# ─────────────────────────────────────────────────────────────────────────

import sys
print("Starting Make_Synthetic_SpatialVaringFiles.py... (loading modules)", flush=True)

import os
import glob
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import label as scipy_label

import tkinter
import tkinter.simpledialog
import tkinter.messagebox

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, PolygonSelector
from matplotlib.path import Path

# ── paths ────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(SCRIPT_DIR, "Inputs", "Spatial files")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================================
#  UTILITIES
# =========================================================================

def next_file_index(prefix):
    """Return the next zero-padded 3-digit index for *prefix* in OUTPUT_DIR."""
    pattern = os.path.join(OUTPUT_DIR, f"{prefix}_*.nc")
    existing = glob.glob(pattern)
    indices = []
    for p in existing:
        base = os.path.splitext(os.path.basename(p))[0]
        parts = base.rsplit("_", 1)
        if len(parts) == 2 and parts[-1].isdigit():
            indices.append(int(parts[-1]))
    return max(indices, default=-1) + 1


def save_nc(data_2d, dx, filename, field_name):
    """Save a 2-D numpy array as a Landlab-compatible NetCDF file."""
    from landlab import RasterModelGrid
    from landlab.io.netcdf import write_netcdf

    rows, cols = data_2d.shape
    grid = RasterModelGrid((rows, cols), xy_spacing=dx)
    grid.add_field(field_name, data_2d.flatten().astype(np.float64), at="node")
    filepath = os.path.join(OUTPUT_DIR, filename)
    write_netcdf(filepath, grid, names=[field_name], format="NETCDF4")
    print(f"  Saved: {filepath}")
    return filepath


def prompt_float(msg, default=None):
    """Prompt the user for a float, with optional default."""
    while True:
        try:
            s = input(msg).strip()
            if not s and default is not None:
                return float(default)
            return float(s)
        except ValueError:
            print("  Invalid number. Try again.")


def prompt_int(msg, default=None):
    """Prompt the user for an integer, with optional default."""
    while True:
        try:
            s = input(msg).strip()
            if not s and default is not None:
                return int(default)
            return int(s)
        except ValueError:
            print("  Invalid integer. Try again.")


def prompt_yn(msg):
    """Prompt yes/no and return bool."""
    while True:
        s = input(msg).strip().lower()
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        print("  Please enter y or n.")


def parse_ridge_location(rows, cols):
    """
    Ask the user for a ridge-line location.

    Accepts:
      - 'top', 'bottom', 'left', 'right'   → grid boundary
      - two integers (row, col)             → interior point

    Returns (ridge_row, ridge_col).
    """
    print("\n  Specify the ridge-line location.")
    print("  Enter 'top', 'bottom', 'left', 'right' for a boundary,")
    print("  or two numbers: row column  (e.g. '50 25').")
    while True:
        s = input("  Ridge location: ").strip().lower()
        if s in ("top", "bottom", "left", "right"):
            return s
        else:
            parts = s.replace(",", " ").split()
            if len(parts) == 2:
                try:
                    r, c = int(parts[0]), int(parts[1])
                    if 0 <= r < rows and 0 <= c < cols:
                        return (r, c)
                    else:
                        print(f"  Out of range. Rows: 0–{rows-1}, Cols: 0–{cols-1}.")
                        continue
                except ValueError:
                    pass
            print("  Invalid input. Try again.")


def add_random_component(data, label):
    """Prompt and apply a spatially-correlated Gaussian random component to the data."""
    if prompt_yn(f"  Add a random component to {label}? (y/n): "):
        mean = prompt_float("    Mean of random component: ", default=0.0)
        max_amp = prompt_float("    Max amplitude (limits): ", default=1.0)
        length_scale = prompt_float("    Length scale (cells, 0 for white noise): ", default=0.0)

        max_amp = abs(max_amp)
        noise = np.random.randn(*data.shape)
        if length_scale > 0:
            noise = gaussian_filter(noise, sigma=length_scale)

        noise_std = np.std(noise)
        if noise_std > 0:
            noise = (noise - np.mean(noise)) / noise_std
        else:
            noise = np.zeros_like(noise)

        # Scale so that 3 standard deviations = max_amp
        # This ensures the distribution remains highly Gaussian while fitting inside the limits
        noise = noise * (max_amp / 3.0)
        noise = np.clip(noise, -max_amp, max_amp)
        noise += mean

        data = data + noise
        print(f"    Added random noise to {label}.")
    return data


# =========================================================================
#  INTERACTIVE MAP EDITOR
# =========================================================================

class MapEditor:
    """
    Interactive matplotlib editor for a 2-D parameter map.

    Toolbar buttons
    ---------------
    Uniform    - fill / set / add / multiply, entire domain or drawn polygon.
    Gradient   - linear ramp using a nautical bearing (0=North/up), entire
                 domain or polygon.
    Smooth     - Gaussian blur, entire domain or polygon.
    Random     - add spatially-correlated Gaussian noise, entire domain or
                 polygon.
    Transform  - click any cell to read its value, then replace all or only
                 the connected (contiguous) patch with a new value.
    Undo       - revert the last operation.
    Reset      - restore the data to what was passed in.
    Done       - close the window and return the edited array.

    Polygon Controls
    ----------------
      Left-click         - add a vertex
      Click 1st vertex   - close the polygon and trigger the fill dialog
      Enter              - also closes the polygon
      d                  - discard the in-progress polygon and start fresh
      Escape             - cancel the active tool entirely
    """

    _POLY_MSG = (
        "Left-click = add vertex  |  Click 1st vertex / Enter = close  |  "
        "d = discard  |  Esc = cancel"
    )

    def __init__(self, data_2d, title="Map Editor", cmap="terrain", vmin=None, vmax=None):
        self.data          = data_2d.copy().astype(float)
        self._original     = data_2d.copy().astype(float)
        self._undo_state   = None
        self._rows, self._cols = data_2d.shape
        self._title        = title
        self._cmap         = cmap
        self._vmin0        = vmin
        self._vmax0        = vmax
        self._mode         = None
        self._poly_sel     = None
        self._click_cid    = None
        self._pending_tool = None

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self):
        """Open the editor window (blocking) and return the edited data."""
        self._build_figure()
        plt.show(block=True)
        return self.data

    # ------------------------------------------------------------------
    # Figure setup
    # ------------------------------------------------------------------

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
        vmin = self._vmin0 if self._vmin0 is not None else float(np.nanmin(self.data))
        vmax = self._vmax0 if self._vmax0 is not None else float(np.nanmax(self.data))
        if vmin == vmax:
            vmax = vmin + 1.0
        self._img = self.ax.imshow(
            self.data, origin='upper', cmap=self._cmap,
            vmin=vmin, vmax=vmax, aspect='equal', interpolation='nearest',
        )
        self._cbar = self.fig.colorbar(self._img, cax=self._cbar_ax)
        self._cbar.set_label(self._title, fontsize=9)
        self.ax.set_xlabel("Column (X)")
        self.ax.set_ylabel("Row  (Y,  0 = top)")
        self._update_title()

    def _add_buttons(self):
        y, h = 0.025, 0.065
        defs = [
            ('uniform',   [0.03,  y, 0.085, h], '#4a90d9', 'Uniform'),
            ('gradient',  [0.12,  y, 0.085, h], '#8e44ad', 'Gradient'),
            ('smooth',    [0.21,  y, 0.085, h], '#27ae60', 'Smooth'),
            ('random',    [0.30,  y, 0.085, h], '#e67e22', 'Random'),
            ('transform', [0.40,  y, 0.095, h], '#c0392b', 'Transform'),
            ('undo',      [0.51,  y, 0.075, h], '#7f8c8d', 'Undo'),
            ('reset',     [0.60,  y, 0.075, h], '#7f8c8d', 'Reset'),
            ('done',      [0.72,  y, 0.095, h], '#16a085', 'Done'),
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
        self._btns['undo'].on_clicked(self._do_undo)
        self._btns['reset'].on_clicked(self._do_reset)
        self._btns['done'].on_clicked(lambda _e: plt.close(self.fig))

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------

    def _update_title(self, extra=""):
        subtitle = extra if extra else "Select a tool below, or press Done when finished."
        self.ax.set_title(f"{self._title}\n{subtitle}", fontsize=10)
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

    # ------------------------------------------------------------------
    # Polygon selector machinery
    # ------------------------------------------------------------------

    def _attach_polygon_selector(self):
        self._detach_polygon_selector()
        try:
            self._poly_sel = PolygonSelector(
                self.ax, self._on_polygon_complete,
                useblit=True,
                props=dict(color='cyan', linestyle='-', linewidth=2, alpha=0.85),
                handle_props=dict(marker='o', markersize=6, color='white', alpha=0.90),
            )
        except TypeError:
            # Older matplotlib (<3.7) uses lineprops / markerprops
            self._poly_sel = PolygonSelector(
                self.ax, self._on_polygon_complete,
                useblit=True,
                lineprops=dict(color='cyan', linestyle='-', linewidth=2, alpha=0.85),
                markerprops=dict(marker='o', markersize=6, color='white', alpha=0.90),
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
            self._apply_gradient_to_mask(mask, parent='poly')
        elif tool == 'smooth':
            self._apply_smooth_to_mask(mask)
        elif tool == 'random':
            self._apply_random_to_mask(mask)

    # ------------------------------------------------------------------
    # Cancel active tool
    # ------------------------------------------------------------------

    def _cancel_active_tool(self):
        self._detach_polygon_selector()
        if self._click_cid is not None:
            try:
                self.fig.canvas.mpl_disconnect(self._click_cid)
            except Exception:
                pass
            self._click_cid = None
        self._pending_tool = None
        self._mode = None

    # ------------------------------------------------------------------
    # Tool activators
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Uniform tool
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Gradient tool
    # ------------------------------------------------------------------

    def _apply_gradient_to_mask(self, mask, parent="domain"):
        """Apply a linear gradient using a nautical bearing.

        Bearing convention
        ------------------
        0   deg = North (up  = decreasing row index)
        90  deg = East  (right = increasing col index)
        180 deg = South
        270 deg = West

        Values increase in the bearing direction.
        Normalisation is computed over the masked region only so the full
        min->max range is always realised inside the edited area.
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
        th  = np.radians(bearing)
        rr, cc = np.mgrid[0:self._rows, 0:self._cols]
        proj = cc * np.sin(th) - rr * np.cos(th)
        if mask is None:
            mask = np.ones((self._rows, self._cols), dtype=bool)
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
            f"Gradient: {minv} -> {maxv}  bearing {bearing:.0f} deg  "
            f"({'polygon' if parent == 'poly' else 'full domain'})"
        )

    # ------------------------------------------------------------------
    # Smooth tool
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Random tool
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Transform tool
    # ------------------------------------------------------------------

    def _on_transform_click(self, event):
        if event.inaxes is not self.ax:
            return
        col = int(np.clip(round(event.xdata), 0, self._cols - 1))
        row = int(np.clip(round(event.ydata), 0, self._rows - 1))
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
                    "The clicked cell did not match.  Try a larger tolerance."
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

    # ------------------------------------------------------------------
    # Undo / Reset
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Keyboard / close handlers
    # ------------------------------------------------------------------

    def _on_key_global(self, event):
        if event.key == 'escape':
            self._cancel_active_tool()
            self._update_title("Tool cancelled.  Select a tool or press Done when finished.")

    def _on_close(self, _event):
        self._cancel_active_tool()


# =========================================================================
#  MAP BUILDERS
# =========================================================================

def build_terrain(rows, cols, dx):
    """
    Build a terrain elevation grid based on a ridge line.

    The ridge line defines maximum elevation. The cell farthest from the
    ridge receives minimum elevation. A uniform slope connects them, and
    every other cell is interpolated by its distance from the ridge.
    """
    print("\n" + "=" * 70)
    print("  TERRAIN DEFINITION")
    print("=" * 70)

    max_elev = prompt_float("  Max elevation (m): ")
    min_elev = prompt_float("  Min elevation (m): ")
    ridge_loc = parse_ridge_location(rows, cols)

    if isinstance(ridge_loc, str):
        print(f"  Ridge at {ridge_loc} edge")
    else:
        print(f"  Ridge at row={ridge_loc[0]}, col={ridge_loc[1]}")
    print(f"  Elevation range: {min_elev:.1f} – {max_elev:.1f} m")

    # Distance from every cell to the ridge (in cell units → metres)
    rr, cc = np.mgrid[0:rows, 0:cols]
    if ridge_loc == "top":
        dist = rr * dx
    elif ridge_loc == "bottom":
        dist = (rows - 1 - rr) * dx
    elif ridge_loc == "left":
        dist = cc * dx
    elif ridge_loc == "right":
        dist = (cols - 1 - cc) * dx
    else:
        ridge_row, ridge_col = ridge_loc
        dist = np.sqrt(((rr - ridge_row) * dx) ** 2 + ((cc - ridge_col) * dx) ** 2)

    max_dist = dist.max()
    if max_dist == 0:
        terrain = np.full((rows, cols), max_elev)
    else:
        slope = (max_elev - min_elev) / max_dist
        terrain = max_elev - slope * dist

    print(f"  Implied slope: {slope:.6f} m/m" if max_dist > 0 else "  Flat terrain.")

    # Interactive editing
    terrain = MapEditor(
        terrain, title="Terrain Elevation (m)", cmap="terrain",
        vmin=min_elev, vmax=max_elev
    ).run()

    terrain = add_random_component(terrain, "terrain (before smoothing)")

    # Smoothing
    if prompt_yn("  Smooth the terrain? (y/n): "):
        sigma = prompt_float("  Gaussian sigma (cells): ", default=2)
        terrain = gaussian_filter(terrain, sigma=sigma)
        print(f"  Smoothed with sigma={sigma:.1f} cells.")

    terrain = add_random_component(terrain, "terrain (after smoothing)")

    if prompt_yn("  Fill hydrological sinks (SinkFillerBarnes)? (y/n): "):
        print("    Applying SinkFillerBarnes...")
        from landlab import RasterModelGrid
        from landlab.components import SinkFillerBarnes
        grid = RasterModelGrid((rows, cols), xy_spacing=dx)
        grid.add_field("topographic__elevation", terrain.flatten().astype(np.float64), at="node")
        sf = SinkFillerBarnes(grid, method="D8", fill_flat=False, ignore_overfill=True)
        sf.run_one_step()
        terrain = grid.at_node["topographic__elevation"].reshape((rows, cols))
        print("    Sinks filled successfully.")

    return terrain


def build_uniform_map(rows, cols, label, cmap="viridis"):
    """
    Build a spatially-varying map starting from a uniform base value,
    with interactive rectangle overrides and optional smoothing.
    """
    print(f"\n{'=' * 70}")
    print(f"  {label.upper()} MAP")
    print("=" * 70)

    base = prompt_float(f"  Base {label} value: ")
    data = np.full((rows, cols), base)

    data = MapEditor(
        data, title=f"{label}", cmap=cmap
    ).run()

    data = add_random_component(data, f"{label} (before smoothing)")

    if prompt_yn(f"  Smooth the {label} map? (y/n): "):
        sigma = prompt_float("  Gaussian sigma (cells): ", default=2)
        data = gaussian_filter(data, sigma=sigma)
        print(f"  Smoothed with sigma={sigma:.1f} cells.")

    return data


def build_gradient_map(rows, cols, dx, label, cmap="viridis"):
    """
    Build a gradient-based map (like terrain) using ridge line for max/min,
    with interactive rectangle overrides and optional smoothing.
    Used for precipitation and uplift maps.
    """
    print(f"\n{'=' * 70}")
    print(f"  {label.upper()} MAP (gradient-based)")
    print("=" * 70)

    max_val = prompt_float(f"  Max {label} value: ")
    min_val = prompt_float(f"  Min {label} value: ")
    ridge_loc = parse_ridge_location(rows, cols)

    if isinstance(ridge_loc, str):
        print(f"  Ridge at {ridge_loc} edge")
    else:
        print(f"  Ridge at row={ridge_loc[0]}, col={ridge_loc[1]}")
    print(f"  Range: {min_val} – {max_val}")

    rr, cc = np.mgrid[0:rows, 0:cols]
    if ridge_loc == "top":
        dist = rr * dx
    elif ridge_loc == "bottom":
        dist = (rows - 1 - rr) * dx
    elif ridge_loc == "left":
        dist = cc * dx
    elif ridge_loc == "right":
        dist = (cols - 1 - cc) * dx
    else:
        ridge_row, ridge_col = ridge_loc
        dist = np.sqrt(((rr - ridge_row) * dx) ** 2 + ((cc - ridge_col) * dx) ** 2)

    max_dist = dist.max()
    if max_dist == 0:
        data = np.full((rows, cols), max_val)
    else:
        slope = (max_val - min_val) / max_dist
        data = max_val - slope * dist

    data = MapEditor(
        data, title=f"{label}", cmap=cmap
    ).run()

    data = add_random_component(data, f"{label} (before smoothing)")

    if prompt_yn(f"  Smooth the {label} map? (y/n): "):
        sigma = prompt_float("  Gaussian sigma (cells): ", default=2)
        data = gaussian_filter(data, sigma=sigma)
        print(f"  Smoothed with sigma={sigma:.1f} cells.")

    return data


# =========================================================================
#  MAIN
# =========================================================================

def main():
    print("\n" + "=" * 70)
    print("  Synthetic Spatially-Varying Parameter File Generator")
    print("  Output directory: " + OUTPUT_DIR)
    print("=" * 70)

    # ── grid definition ──────────────────────────────────────────────────
    rows = prompt_int("  Number of grid rows (Y): ")
    cols = prompt_int("  Number of grid columns (X): ")
    dx   = prompt_float("  Cell dimension (m): ")
    print(f"  Grid: {rows} rows × {cols} cols, dx = {dx} m")
    print(f"  Domain: {rows * dx:.0f} m (Y) × {cols * dx:.0f} m (X)")

    # ── 1. Terrain ───────────────────────────────────────────────────────
    terrain = build_terrain(rows, cols, dx)
    idx_t = next_file_index("terrain")
    fname_terrain = f"terrain_{idx_t:03d}.nc"
    save_nc(terrain, dx, fname_terrain, "topographic__elevation")

    # ── 2. Bedrock erodibility ───────────────────────────────────────────
    k_br = build_uniform_map(rows, cols, "Bedrock Erodibility", cmap="magma")
    idx_k = next_file_index("bedrock_erodibility_map")
    fname_kbr = f"bedrock_erodibility_map_{idx_k:03d}.nc"
    save_nc(k_br, dx, fname_kbr, "bedrock__erodibility")

    # ── 3. Sediment depth ────────────────────────────────────────────────
    sd = build_uniform_map(rows, cols, "Sediment Depth", cmap="YlOrBr")
    idx_sd = next_file_index("sediment_depth_map")
    fname_sd = f"sediment_depth_map_{idx_sd:03d}.nc"
    save_nc(sd, dx, fname_sd, "soil__depth")

    # ── 4. Sediment erodibility ──────────────────────────────────────────
    k_sed = build_uniform_map(rows, cols, "Sediment Erodibility", cmap="inferno")
    idx_ks = next_file_index("sediment_erodibility_map")
    fname_ksed = f"sediment_erodibility_map_{idx_ks:03d}.nc"
    save_nc(k_sed, dx, fname_ksed, "sediment__erodibility")

    # ── 5. Precipitation (gradient-based) ────────────────────────────────
    precip = build_gradient_map(rows, cols, dx, "Precipitation (m/yr)", cmap="Blues")
    idx_p = next_file_index("precipitation_map")
    fname_precip = f"precipitation_map_{idx_p:03d}.nc"
    save_nc(precip, dx, fname_precip, "water__unit_flux_in")

    # ── 6. Uplift (gradient-based) ───────────────────────────────────────
    uplift = build_gradient_map(rows, cols, dx, "Uplift Rate (m/yr)", cmap="Reds")
    idx_u = next_file_index("uplift_map")
    fname_uplift = f"uplift_map_{idx_u:03d}.nc"
    save_nc(uplift, dx, fname_uplift, "uplift_rate")

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  ALL FILES GENERATED SUCCESSFULLY")
    print("=" * 70)
    print(f"  Terrain:               {fname_terrain}")
    print(f"  Bedrock erodibility:   {fname_kbr}")
    print(f"  Sediment depth:        {fname_sd}")
    print(f"  Sediment erodibility:  {fname_ksed}")
    print(f"  Precipitation:         {fname_precip}")
    print(f"  Uplift:                {fname_uplift}")
    print("=" * 70)
    print("\n  To use these in LEM_V3.py, set in your Config or MDF:")
    print(f"    LANDSCAPE_MODE           = synthetic")
    print(f"    USE_SYNTHETIC_FILES      = True")
    print(f"    SYNTHETIC_TERRAIN_FILE   = {fname_terrain}")
    print(f"    SYNTHETIC_KBR_FILE       = {fname_kbr}")
    print(f"    SYNTHETIC_SD_FILE        = {fname_sd}")
    print(f"    SYNTHETIC_KSED_FILE      = {fname_ksed}")
    print(f"    SYNTHETIC_PRECIP_FILE    = {fname_precip}")
    print(f"    SYNTHETIC_UPLIFT_FILE    = {fname_uplift}")
    print()


if __name__ == "__main__":
    # Detect VS Code interactive / Jupyter / IPython environments where
    # plt.show(block=True) and input() do not work correctly.
    _in_ipy = False
    try:
        _ipy = get_ipython()
        if _ipy is not None:
            _in_ipy = True
    except NameError:
        pass

    if _in_ipy:
        print(
            "\n" + "!" * 64 + "\n"
            + "  [WARNING] This script requires a REGULAR terminal.\n"
            "  It may not run correctly inside VS Code's interactive Python window\n"
            "  or a Jupyter notebook because those environments do not\n"
            "  always support blocking matplotlib figures or keyboard input().\n"
            + "!" * 64,
            flush=True
        )
        
    try:
        main()
    except Exception as e:
        import traceback
        print("\n[FATAL ERROR]", flush=True)
        traceback.print_exc()
        input("\nPress Enter to exit...")
