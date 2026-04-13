"""
Simulation_Check.py
===================
QA/QC tool for Rio Coca LEM parameter maps. 
Reads pre-processed NetCDF files, checks for common Landlab simulation errors,
plots the terrain with the watershed outlet, and estimates runtimes.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from landlab.io.netcdf import read_netcdf
from landlab.plot import imshow_grid

INPUT_DIR = './Inputs_RioCocaModel'

def format_time(seconds):
    if seconds < 60:
        return f"{seconds:.1f} secs"
    elif seconds < 3600:
        return f"{seconds/60:.1f} mins"
    else:
        return f"{seconds/3600:.1f} hrs"

def estimate_runtimes(n_nodes):
    """
    Estimates runtimes for Stream Power and SPACE models.
    Based on typical CPU performance per node per step.
    """
    print("\n" + "="*70)
    print("  SIMULATION RUNTIME ESTIMATES")
    print("="*70)
    print("Assumptions: DT_BASE = 10.0 years. Single-core standard CPU.")
    print("Includes FlowAccumulator (D8) and Diffuser costs.")
    
    # Microseconds per node per step estimates (Adjusted for realistic Python/Landlab overhead)
    cost_sp_us = 15.0
    cost_space_us = 45.0
    
    dt = 10.0
    sim_lengths = [500, 1000, 5000, 10000]
    
    print(f"\n{'Sim Length (yr)':<18} | {'Stream Power Model':<20} | {'SPACE Model':<20}")
    print("-" * 65)
    for sim_len in sim_lengths:
        steps = sim_len / dt
        
        sp_sec = (cost_sp_us * 1e-6) * n_nodes * steps
        space_sec = (cost_space_us * 1e-6) * n_nodes * steps
        
        print(f"{sim_len:<18} | {format_time(sp_sec):<20} | {format_time(space_sec):<20}")
    print("*" * 70)

def main():
    print("="*70)
    print("  LANDLAB INPUT QA/QC REVIEW")
    print("="*70)
    
    if not os.path.exists(INPUT_DIR):
        print(f"[FATAL] Input directory not found: {INPUT_DIR}")
        sys.exit(1)
        
    # 1. Check Terrain
    terrain_path = os.path.join(INPUT_DIR, 'terrain.nc')
    if not os.path.exists(terrain_path):
        print(f"[FATAL] Primary terrain file missing: {terrain_path}")
        sys.exit(1)
        
    print(f"Loading terrain reference: {terrain_path}")
    try:
        grid = read_netcdf(terrain_path)
    except Exception as e:
        print(f"[FATAL] Failed to read terrain.nc: {e}")
        sys.exit(1)
        
    n_nodes = grid.number_of_nodes
    shape = grid.shape
    topo = grid.at_node['topographic__elevation']
    
    print(f"  -> Grid Shape: {shape[0]} rows x {shape[1]} cols ({n_nodes} total nodes)")
    print(f"  -> Cell Size:  dx={grid.dx:.1f}m, dy={grid.dy:.1f}m")
    
    # Outlet and valid node detection
    valid_nodes = np.where(topo > -9000.0)[0]
    if len(valid_nodes) == 0:
        print("[ERROR] All terrain nodes are NoData (<= -9000). The model cannot route flow.")
    else:
        outlet_node = valid_nodes[np.argmin(topo[valid_nodes])]
        print(f"  -> Detected Outlet: Node {outlet_node} (Elev: {topo[outlet_node]:.2f}m)")
        
    # 2. Check other spatial maps against the reference
    expected_files = {
        'bedrock_erodibility.nc': ('bedrock__erodibility', 0.0, 0.1),
        'sediment_erodibility.nc': ('sediment__erodibility', 0.0, 0.1),
        'soil_depth.nc': ('soil__depth', 0.0, 100.0),
        'precipitation.nc': ('water__unit_flux_in', 0.1, 10.0),
        'uplift_rate.nc': ('uplift_rate', 0.0, 0.02)
    }
    
    print("\n--- Map Validations ---")
    warnings = 0
    for filename, (fieldname, min_val, max_val) in expected_files.items():
        path = os.path.join(INPUT_DIR, filename)
        if not os.path.exists(path):
            print(f"[-] Missing: {filename} (Model will use default uniform values)")
            continue
            
        try:
            temp_grid = read_netcdf(path)
            if temp_grid.shape != shape:
                print(f"[ERROR] Dimension mismatch in {filename}! Expected {shape}, got {temp_grid.shape}. Landlab will crash.")
                warnings += 1
                continue
                
            if fieldname not in temp_grid.at_node:
                print(f"[ERROR] Expected field '{fieldname}' not found inside {filename}.")
                warnings += 1
                continue
                
            data = temp_grid.at_node[fieldname]
            d_min, d_max = data.min(), data.max()
            
            print(f"[+] Verified: {filename} (Range: {d_min:.4f} to {d_max:.4f})")
            
            # Heuristic Checks
            if np.any(np.isnan(data)):
                print(f"    [WARNING] NaNs detected in {filename}. Landlab equations usually fail with NaNs.")
                warnings += 1
            if d_min < min_val:
                print(f"    [WARNING] Values below expected minimum ({min_val}) in {filename}. May cause unphysical behavior.")
                warnings += 1
            if d_max > max_val:
                print(f"    [WARNING] Values exceed typical maximum ({max_val}) in {filename}. High risk of CFL violation/instability.")
                warnings += 1
                
            # Specific check for extremely high erodibility
            if "erodibility" in fieldname and d_max > 0.5:
                print(f"    [CRITICAL] Erodibility ({d_max}) is extremely high. Adaptive timestep will drop to near zero, freezing the simulation.")
                warnings += 1
                
        except Exception as e:
            print(f"[ERROR] Failed checking {filename}: {e}")
            warnings += 1
            
    if warnings == 0:
        print("\nAll loaded parameter grids passed QA/QC checks successfully!")
    else:
        print(f"\nCompleted with {warnings} warnings. Please review the concerns listed above.")
        
    # 3. Generate Visual Map
    print("\nGenerating grid overlay map...")
    plot_terrain(grid, topo, outlet_node)
    
    # 4. Runtime Estimates
    estimate_runtimes(n_nodes)
    
def plot_terrain(grid, topo, outlet_node):
    """
    Plots the terrain with gridlines to indicate scale, 
    and highlights the detected outlet node.
    """
    # Mask out NoData closed boundaries for plotting clarity
    z_plot = topo.copy()
    z_plot[z_plot <= -9000.0] = np.nan
    grid.at_node['plot_elevation'] = z_plot
    
    plt.figure(figsize=(10, 8))
    
    # Compute valid min/max to fix colorbar issues with NaNs
    valid_z = topo[topo > -9000.0]
    vmin = np.nanmin(valid_z) if len(valid_z) > 0 else 0
    vmax = np.nanmax(valid_z) if len(valid_z) > 0 else 1
    
    # Use imshow_grid for native Landlab coordinate handling
    imshow_grid(grid, 'plot_elevation', cmap='terrain', colorbar_label='Elevation (m)', limits=(vmin, vmax))
    
    # Overlay the outlet marker
    outlet_x = grid.node_x[outlet_node]
    outlet_y = grid.node_y[outlet_node]
    plt.plot(outlet_x, outlet_y, marker='*', markersize=15, color='red', markeredgecolor='black', label='Main Outlet')
    
    # Invert the Y-axis to display the map correctly
    plt.gca().invert_yaxis()
    
    # Visual styling
    plt.grid(True, linestyle='--', color='grey', alpha=0.5)
    plt.title('Rio Coca LEM Domain\nValid Topography & Distance Grid')
    plt.xlabel('Easting (m)')
    plt.ylabel('Northing (m)')
    plt.legend(loc='upper right')
    plt.tight_layout()
    
    print("Showing plot. Close the image window to finish the script.")
    plt.show()

if __name__ == '__main__':
    main()