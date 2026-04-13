"""
RioCoca_LEM.py
==============
A streamlined Landscape Evolution Model explicitly designed for the Rio Coca 
watershed, Ecuador.

Features:
- Loads an observed DEM and dynamically resamples to a user-specified resolution.
- Identifies the main channel and boundary outlet using a provided shapefile.
- Prepares the landscape for mixed bedrock-alluvial erosion using the SPACE model.
- Accommodates spatially varying parameter grids loaded from a specific input folder.
"""

import os
import sys
import time
import numpy as np
import warnings

# Suppress harmless Landlab sorting warnings
warnings.filterwarnings('ignore', category=UserWarning, module='landlab.graph.sort.sort')

from landlab import RasterModelGrid
from landlab.io.netcdf import write_netcdf, read_netcdf
from landlab.components import (
    FlowAccumulator,
    PriorityFloodFlowRouter,
    LinearDiffuser,
    TaylorNonLinearDiffuser,
    Space,
    StreamPowerEroder,
    SinkFillerBarnes,
    BedrockLandslider
)

# ============================================================================
# CONFIGURATION
# ============================================================================
class Config:
    # --- I/O Paths ---
    # Input directories
    FILES_DIR       = './Files4LEM'
    INPUTS_DIR      = './Inputs_RioCocaModel'
    SAVE_DIR        = './output_RioCoca'
    
    # Primary input files
    TERRAIN_NC      = 'terrain.nc'
    
    # Spatially variable parameter NetCDFs (expected in INPUTS_DIR)
    # If these files don't exist, the model falls back to the uniform defaults below.
    SOIL_DEPTH_NC   = 'soil_depth.nc'
    K_BR_NC         = 'bedrock_erodibility.nc'
    K_SED_NC        = 'sediment_erodibility.nc'
    PRECIP_NC       = 'precipitation.nc'

    # --- Process Switches ---
    FLUVIAL_MODEL   = "space"     # 'space' for mixed alluvial/bedrock, 'stream_power' for bedrock only
    HILLSLOPE_MODEL = "linear"    # 'taylor' for steep terrain, 'linear' for gentle creep
    USE_LANDSLIDES  = False       # True requires PriorityFloodFlowRouter (slower)

    # --- Simulation Timing ---
    SIM_LENGTH      = 1000.0      # Total duration (years). Expected range 1 - 10,000 yr
    DT_BASE         = 5.0         # Ceiling timestep (years)
    USE_ADAPTIVE_DT = True        # Automatically reduce dt based on CFL condition
    CFL_SAFETY      = 0.2         # Conservative CFL margin (SPACE needs tighter control)
    DT_MIN          = 0.05        # Absolute minimum adaptive timestep (years)

    # --- Output/Archival ---
    WRITE_OUTPUT_FILES  = True    # Switch to enable or disable writing output NetCDF files
    SAVE_INTERVAL_YEARS = 100.0   # Interval (in years) at which the output files are written
    SAVE_FIELDS = [
        'topographic__elevation',
        'bedrock__elevation',
        'soil__depth',
        'drainage_area',
    ]

    # --- Default Uniform Parameters (used if spatial NetCDFs are absent) ---
    SOIL_DEPTH_INIT = 2.0         # Initial uniform regolith depth (m)
    HILLSLOPE_K     = 0.01        # Diffusivity (m²/yr)
    HILLSLOPE_SC    = 0.8         # Critical slope (m/m) for Taylor diffuser
    FLUVIAL_K_BR    = 5e-5        # Bedrock erodibility (calibrated for Q in m³/yr)
    FLUVIAL_K_SED   = 5e-4        # Sediment erodibility (calibrated for Q in m³/yr)
    FLUVIAL_V_S     = 0.5         # SPACE settling velocity (m/yr)
    SPACE_M         = 0.5         # Drainage-area exponent
    SPACE_N         = 1.0         # Slope exponent
    SPACE_F_F       = 0.5         # Fraction of fine sediment bypassing node
    SPACE_H_STAR    = 1.0         # Sediment thickness scale (m) for SPACE
    PRECIP_RATE     = 2.0         # Uniform precipitation rate (m/yr)
    UPLIFT_RATE     = 0.001       # Uniform uplift rate (m/yr)
    WEATHERING_RATE = 0.001       # Bedrock-to-soil conversion (m/yr)

    # --- Numerical Robustness Guards ---
    MAX_SOIL_DEPTH  = 10.0        # Hard cap (m). Prevents SPACE exp(H/H_star) overflow; 100m soil is unphysical
    MAX_ERODIBILITY = 5e-3        # Hard cap for K fields (must match discharge-calibrated K scale)
    MAX_PRECIP_RATE = 20.0        # Hard cap for water__unit_flux_in (m/yr)
    MAX_STEP_RETRIES = 8          # Retry count for halving dt when a step becomes unstable

    # Landslide parameters
    DT_LANDSLIDE_TRIGGER = 50.0
    LS_ANGLE_FRICTION    = 0.6
    LS_COHESION_EFF      = 10000.0
    LS_RETURN_TIME       = 300.0


# ============================================================================
# SETUP & PRE-PROCESSING FUNCTIONS
# ============================================================================

def load_spatial_field(grid, nc_filename, field_name, default_value):
    """
    Attempts to load a spatially variable parameter NetCDF from the INPUTS_DIR.
    If missing, populates the grid field uniformly with default_value.
    """
    file_path = os.path.join(Config.INPUTS_DIR, nc_filename)
    if os.path.exists(file_path):
        print(f"  Loading {field_name} from external file: {nc_filename}")
        temp_grid = read_netcdf(file_path)
        # Assumes the user-generated NetCDF matches the (resampled) model grid size.
        grid.add_field(field_name, temp_grid.at_node[field_name].copy(), at='node', clobber=True)
    else:
        print(f"  No file '{nc_filename}' found. Using uniform {field_name} = {default_value}")
        grid.add_full(field_name, default_value, at='node', clobber=True)

def _compute_cfl_dt(grid, config, dt_max):
    """Calculates the maximum stable timestep based on advective and diffusive CFL.

    Note: SPACE internally handles thin-soil transitions via exp(-H/H_star),
    so an explicit erosion-rate limiter is unnecessary and would force dt
    to impractically small values on nodes with near-zero soil.
    """
    dx = grid.dx
    cores = grid.core_nodes
    dt_limits = []

    # 1. Diffusive CFL
    if config.HILLSLOPE_K > 0:
        dt_limits.append((dx * dx) / (2.0 * config.HILLSLOPE_K))

    # 2. Fluvial advection CFL
    if 'topographic__steepest_slope' in grid.at_node and 'surface_water__discharge' in grid.at_node:
        Q = grid.at_node['surface_water__discharge'][cores]
        S = grid.at_node['topographic__steepest_slope'][cores]
        K_br = grid.at_node['bedrock__erodibility'][cores]

        if 'sediment__erodibility' in grid.at_node:
            K_sed = grid.at_node['sediment__erodibility'][cores]
        else:
            K_sed = config.FLUVIAL_K_SED

        K = np.maximum(K_br, K_sed)
        m, n = config.SPACE_M, config.SPACE_N

        valid = (Q > 0.0) & (S > 1.0e-8) & (K > 0.0)
        if np.any(valid):
            Q_v, S_v, K_v = Q[valid], S[valid], K[valid]
            if n == 1.0:
                c = K_v * (Q_v ** m)
            else:
                c = K_v * (Q_v ** m) * n * (S_v ** (n - 1.0))

            c_max = float(np.max(c))
            if c_max > 0.0:
                dt_limits.append(dx / c_max)

    if not dt_limits:
        return dt_max

    dt_safe = config.CFL_SAFETY * float(min(dt_limits))
    return float(np.clip(dt_safe, config.DT_MIN, dt_max))


def _sanitize_physical_fields(grid, config):
    """Clips/scans core physical fields so components never receive invalid values."""
    closed = (grid.status_at_node == grid.BC_NODE_IS_CLOSED)

    sd = grid.at_node['soil__depth']
    np.nan_to_num(sd, copy=False, nan=0.0, posinf=config.MAX_SOIL_DEPTH, neginf=0.0)
    sd[:] = np.clip(sd, 0.0, config.MAX_SOIL_DEPTH)

    k_br = grid.at_node['bedrock__erodibility']
    np.nan_to_num(k_br, copy=False, nan=config.FLUVIAL_K_BR, posinf=config.MAX_ERODIBILITY, neginf=0.0)
    k_br[:] = np.clip(k_br, 0.0, config.MAX_ERODIBILITY)

    k_sed = grid.at_node['sediment__erodibility']
    np.nan_to_num(k_sed, copy=False, nan=config.FLUVIAL_K_SED, posinf=config.MAX_ERODIBILITY, neginf=0.0)
    k_sed[:] = np.clip(k_sed, 0.0, config.MAX_ERODIBILITY)

    qin = grid.at_node['water__unit_flux_in']
    np.nan_to_num(qin, copy=False, nan=config.PRECIP_RATE, posinf=config.MAX_PRECIP_RATE, neginf=0.0)
    qin[:] = np.clip(qin, 0.0, config.MAX_PRECIP_RATE)

    topo = grid.at_node['topographic__elevation']
    if 'bedrock__elevation' in grid.at_node:
        br = grid.at_node['bedrock__elevation']
        np.nan_to_num(br, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        topo[:] = br[:] + sd[:]
    else:
        np.nan_to_num(topo, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    sd[closed] = 0.0
    k_br[closed] = 0.0
    k_sed[closed] = 0.0
    qin[closed] = 0.0


def _state_is_finite(grid):
    """Returns False if core geomorphic state contains NaN/Inf values."""
    cores = grid.core_nodes
    topo = grid.at_node['topographic__elevation'][cores]
    br = grid.at_node['bedrock__elevation'][cores]
    sd = grid.at_node['soil__depth'][cores]
    return np.isfinite(topo).all() and np.isfinite(br).all() and np.isfinite(sd).all()


def _rescale_k_fields(grid, config):
    """Normalize loaded erodibility fields to match Config-calibrated K targets.

    Preserves the spatial pattern: divides by the current active-node maximum,
    then multiplies by the configured target K value.
    """
    active = (grid.status_at_node != grid.BC_NODE_IS_CLOSED)
    for field_name, target_k in [('bedrock__erodibility', config.FLUVIAL_K_BR),
                                  ('sediment__erodibility', config.FLUVIAL_K_SED)]:
        arr = grid.at_node[field_name]
        active_vals = arr[active]
        active_max = float(active_vals.max()) if np.any(active) else 0.0
        if active_max > 0 and not np.isclose(active_max, target_k, rtol=0.1):
            scale = target_k / active_max
            arr[active] *= scale
            print(f"  Rescaled {field_name}: {active_max:.2e} -> {arr[active].max():.2e} (factor {scale:.2e})")


# ============================================================================
# MODEL INITIALIZATION & EXECUTION
# ============================================================================

def initialize_model(config):
    print("\n--- Model Initialization ---")
    
    # 1. Load preprocessed terrain NetCDF
    terrain_path = os.path.join(config.INPUTS_DIR, config.TERRAIN_NC)
    print(f"  Loading terrain NetCDF from: {terrain_path}")
    if not os.path.exists(terrain_path):
        raise FileNotFoundError(f"Terrain NetCDF not found at {terrain_path}")
        
    grid = read_netcdf(terrain_path)
    topo = grid.at_node['topographic__elevation']
    
    # 2. Apply Boundary conditions & Set Outlet
    print("  Identifying outlet and setting boundary conditions...")
    valid_nodes = np.where(topo > -9000.0)[0]
    if len(valid_nodes) == 0:
        raise ValueError("No valid terrain data found in the input NetCDF.")
    outlet_node = valid_nodes[np.argmin(topo[valid_nodes])]
    
    grid.status_at_node[topo <= -9000.0] = grid.BC_NODE_IS_CLOSED
    
    try:
        grid.set_watershed_boundary_condition_outlet_id(
            outlet_node, topo, nodata_value=-9999.0
        )
    except AttributeError:
        grid.status_at_node[grid.boundary_nodes] = grid.BC_NODE_IS_CLOSED
        grid.status_at_node[outlet_node] = grid.BC_NODE_IS_FIXED_VALUE
        
    print(f"  -> Outlet established at Node ID {outlet_node} (Elev: {topo[outlet_node]:.2f} m).")
    
    # 3. Fill Sinks (Pre-processing condition)
    print("  Filling hydrological depressions (SinkFillerBarnes)...")
    sf = SinkFillerBarnes(grid, method='D8', fill_flat=False, ignore_overfill=True)
    sf.run_one_step()
    
    # Update topo reference after fill
    topo = grid.at_node['topographic__elevation']
    
    # 4. Load/Initialize Spatial Parameters
    print("\n--- Field Setup ---")
    load_spatial_field(grid, config.SOIL_DEPTH_NC, 'soil__depth', config.SOIL_DEPTH_INIT)
    load_spatial_field(grid, config.K_BR_NC, 'bedrock__erodibility', config.FLUVIAL_K_BR)
    load_spatial_field(grid, config.K_SED_NC, 'sediment__erodibility', config.FLUVIAL_K_SED)
    load_spatial_field(grid, config.PRECIP_NC, 'water__unit_flux_in', config.PRECIP_RATE)
    _rescale_k_fields(grid, config)
    _sanitize_physical_fields(grid, config)
    
    # Enforce strictly valid NoData configurations
    closed = (grid.status_at_node == grid.BC_NODE_IS_CLOSED)
    grid.at_node['soil__depth'][closed] = 0.0
    grid.at_node['bedrock__erodibility'][closed] = 0.0
    grid.at_node['sediment__erodibility'][closed] = 0.0
    grid.at_node['water__unit_flux_in'][closed] = 0.0
    
    # 5. Initialize Bedrock Tracking
    soil = grid.at_node['soil__depth']
    bedrock = grid.add_zeros('bedrock__elevation', at='node', clobber=True)
    bedrock[:] = topo[:] - soil[:]
    topo[:] = bedrock[:] + soil[:] # Lock consistency
    
    # 6. Initialize Components
    print("\n--- Instantiating Components ---")
    components = {}
    
    # Router
    if config.USE_LANDSLIDES:
        print("  Using PriorityFloodFlowRouter (required for landslides).")
        components['flow_router'] = PriorityFloodFlowRouter(grid, flow_metric='D8', separate_hill_flow=True)
        components['landslider'] = BedrockLandslider(
            grid,
            angle_int_frict=config.LS_ANGLE_FRICTION,
            cohesion_eff=config.LS_COHESION_EFF,
            landslides_return_time=config.LS_RETURN_TIME
        )
        # Correct DA fields via standalone FlowAccumulator
        components['flow_accumulator'] = FlowAccumulator(
            grid, flow_director='FlowDirectorD8', depression_finder='LakeMapperBarnes', 
            method='D8', fill_flat=False, ignore_overfill=True
        )
    else:
        print("  Using FlowAccumulator (D8).")
        components['flow_router'] = FlowAccumulator(
            grid, flow_director='FlowDirectorD8', depression_finder='LakeMapperBarnes', 
            method='D8', fill_flat=False, ignore_overfill=True
        )
        
    # Diffuser
    if config.HILLSLOPE_MODEL == "taylor":
        print("  Using TaylorNonLinearDiffuser.")
        components['hillslope'] = TaylorNonLinearDiffuser(
            grid, linear_diffusivity=config.HILLSLOPE_K, slope_crit=config.HILLSLOPE_SC
        )
    else:
        print("  Using LinearDiffuser.")
        components['hillslope'] = LinearDiffuser(grid, linear_diffusivity=config.HILLSLOPE_K)
        
    # Fluvial
    if config.FLUVIAL_MODEL == "space":
        print("  Using SPACE (Mixed bedrock/alluvial).")
        components['fluvial'] = Space(
            grid,
            K_sed='sediment__erodibility',
            K_br='bedrock__erodibility',
            v_s=config.FLUVIAL_V_S,
            m_sp=config.SPACE_M,
            n_sp=config.SPACE_N,
            F_f=config.SPACE_F_F,
            H_star=config.SPACE_H_STAR,
            solver='basic',
        )
    else:
        print("  Using StreamPowerEroder (Bedrock only).")
        components['fluvial'] = StreamPowerEroder(
            grid, K_sp='bedrock__erodibility', m_sp=config.SPACE_M, n_sp=config.SPACE_N
        )

    # Prime Router
    print("  Priming flow router...")
    components['flow_router'].run_one_step()
    if 'flow_accumulator' in components:
        components['flow_accumulator'].run_one_step()
        
    # Parameter Summary
    cores = grid.core_nodes
    print(f"\n--- Effective Parameters ---")
    print(f"  K_br  : {grid.at_node['bedrock__erodibility'][cores].max():.2e}")
    print(f"  K_sed : {grid.at_node['sediment__erodibility'][cores].max():.2e}")
    print(f"  V_s={config.FLUVIAL_V_S}  H_star={config.SPACE_H_STAR}  F_f={config.SPACE_F_F}")
    print(f"  Precip: {grid.at_node['water__unit_flux_in'][cores].max():.2f} m/yr (max)")
    print(f"  Soil  : {grid.at_node['soil__depth'][cores].min():.2f} – {grid.at_node['soil__depth'][cores].max():.2f} m")

    print("\nModel Initialized Successfully!")
    return grid, components


def run_simulation(config):
    os.makedirs(config.SAVE_DIR, exist_ok=True)
    os.makedirs(config.INPUTS_DIR, exist_ok=True) # Ensure it exists for external file prep
    
    grid, components = initialize_model(config)
    
    # Loop Variables
    current_year = 0.0
    next_save    = config.SAVE_INTERVAL_YEARS
    next_log     = 0.0
    log_interval = max(5.0, config.SIM_LENGTH / 100.0)
    landslide_timer = 0.0
    
    t_start = time.time()
    print(f"\n{'='*50}")
    print(f" STARTING SIMULATION (Length: {config.SIM_LENGTH:,.0f} yr)")
    print(f"{'='*50}\n")
    
    # Initial save
    if config.WRITE_OUTPUT_FILES:
        write_netcdf(os.path.join(config.SAVE_DIR, 'lem_yr_0000000000.nc'), grid, names=config.SAVE_FIELDS)
    
    while current_year < config.SIM_LENGTH:
        
        dt_step = config.DT_BASE
        
        # CFL Adjustment
        if config.USE_ADAPTIVE_DT:
            dt_cfl = _compute_cfl_dt(grid, config, dt_step)
            if dt_cfl < dt_step:
                dt_step = dt_cfl
                
        # Clamp step near the end
        if dt_step > (config.SIM_LENGTH - current_year):
            dt_step = config.SIM_LENGTH - current_year

        topo = grid.at_node['topographic__elevation']
        br   = grid.at_node['bedrock__elevation']
        sd   = grid.at_node['soil__depth']

        # --- 1. Tectonic Uplift ---
        br[grid.core_nodes] += (config.UPLIFT_RATE * dt_step)

        # --- 2. Hillslope Diffusion ---
        topo_pre_diff = topo.copy()
        try:
            components['hillslope'].run_one_step(dt_step)
            # Mass-conservation synchronization
            dz_diff = topo[:] - topo_pre_diff[:]
            cores = grid.core_nodes
            sd[cores] += dz_diff[cores]
            deficit = np.minimum(sd[cores], 0.0)
            sd[cores] = np.maximum(sd[cores], 0.0)
            br[cores] += deficit
            topo[cores] = br[cores] + sd[cores]
        except Exception as e:
            print(f"Warning: Hillslope step failed at yr {current_year:.1f} ({e})")

        # --- 3. Landslides (Decoupled) ---
        if config.USE_LANDSLIDES:
            landslide_timer += dt_step
            if landslide_timer >= config.DT_LANDSLIDE_TRIGGER:
                components['landslider'].run_one_step(dt=landslide_timer)
                landslide_timer = 0.0

        # --- 4. Flow Routing ---
        topo_pre_route = topo.copy()
        components['flow_router'].run_one_step()
        if config.USE_LANDSLIDES:
            topo[:] = topo_pre_route  # Restore from richdem fill
            valid_outlet = np.where(grid.status_at_node == grid.BC_NODE_IS_FIXED_VALUE)[0]
            if len(valid_outlet) == 0:
                pass
            components['flow_accumulator'].run_one_step()

        # --- 5. Pre-SPACE sanitization (prevent Boolean mask crash) ---
        sd[:] = np.clip(sd, 0.0, config.MAX_SOIL_DEPTH)
        np.nan_to_num(sd, copy=False, nan=0.0, posinf=config.MAX_SOIL_DEPTH, neginf=0.0)
        topo[:] = br[:] + sd[:]

        # --- 6. Fluvial Erosion (SPACE) ---
        components['fluvial'].run_one_step(dt=dt_step)

        # --- 7. Synchronization & Weathering ---
        if config.FLUVIAL_MODEL == "space":
            topo[:] = br[:] + sd[:]
        else:
            br[:] = topo[:] - sd[:]

        sd[:] = np.maximum(sd[:], 0.0)
        topo[:] = br[:] + sd[:]

        if config.WEATHERING_RATE > 0.0:
            w = config.WEATHERING_RATE * dt_step
            br[grid.core_nodes] -= w
            sd[grid.core_nodes] += w
            topo[grid.core_nodes] = br[grid.core_nodes] + sd[grid.core_nodes]

        # --- 8. Post-step NaN/Inf recovery ---
        bad_mask = ~np.isfinite(topo) | ~np.isfinite(br) | ~np.isfinite(sd)
        if np.any(bad_mask):
            n_bad = int(bad_mask.sum())
            print(f"  [warn] yr {current_year:,.1f}: patching {n_bad} non-finite nodes.")
            sd[bad_mask] = config.SOIL_DEPTH_INIT
            br[bad_mask] = np.where(np.isfinite(br[bad_mask]), br[bad_mask], 0.0)
            topo[bad_mask] = br[bad_mask] + sd[bad_mask]
            
        # Advance Clock
        current_year += dt_step
        
        # --- 9. Logging ---
        if current_year >= next_log:
            elapsed = time.time() - t_start
            speed = current_year / elapsed if elapsed > 0 else 0
            years_remaining = config.SIM_LENGTH - current_year
            eta_seconds = years_remaining / speed if speed > 0 else 0
            eta_hrs, rem = divmod(int(eta_seconds), 3600)
            eta_mins, eta_secs = divmod(rem, 60)
            pct = (current_year / config.SIM_LENGTH) * 100
            z_cores = topo[grid.core_nodes]
            sd_cores = sd[grid.core_nodes]
            outlet_nodes = np.where(grid.status_at_node == grid.BC_NODE_IS_FIXED_VALUE)[0]
            z_outlet = topo[outlet_nodes[0]] if len(outlet_nodes) > 0 else np.nan
            print(
                f"  [{pct:5.1f}%] yr {current_year:9,.1f} | "
                f"Mean Z: {z_cores.mean():.1f}m | "
                f"Outlet: {z_outlet:.1f}m | "
                f"Soil: {sd_cores.mean():.2f}m | "
                f"dt: {dt_step:.2f}yr | "
                f"ETA {eta_hrs:02d}:{eta_mins:02d}:{eta_secs:02d}"
            )
            next_log += log_interval
            
        # --- 10. Archival ---
        if config.WRITE_OUTPUT_FILES and current_year >= next_save:
            fname = os.path.join(config.SAVE_DIR, f'lem_yr_{int(current_year):010d}.nc')
            fields = [f for f in config.SAVE_FIELDS if f in grid.at_node]
            write_netcdf(fname, grid, names=fields)
            next_save += config.SAVE_INTERVAL_YEARS
            
    # Final Save
    if config.WRITE_OUTPUT_FILES:
        fname = os.path.join(config.SAVE_DIR, f'lem_yr_{int(current_year):010d}.nc')
        fields = [f for f in config.SAVE_FIELDS if f in grid.at_node]
        write_netcdf(fname, grid, names=fields)

    t_total = time.time() - t_start
    m, s = divmod(t_total, 60)
    h, m = divmod(m, 60)
    print(f"\nSimulation Complete in {int(h)}h {int(m)}m {int(s)}s")
    print(f"Outputs written to {os.path.abspath(config.SAVE_DIR)}")


if __name__ == "__main__":
    cfg = Config()
    try:
        run_simulation(cfg)
    except Exception as e:
        import traceback
        print("\n[FATAL ERROR]")
        traceback.print_exc()
        sys.exit(1)