import numpy as np
import MDAnalysis as mda
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from MDAnalysis.lib.distances import distance_array
import tqdm
import os
from pathlib import Path


# System directory, residue, XTC segments in sampling order, output stem.
PROFILE_SYSTEMS = {
    'AAD_cyto': ('cyto+_AAD_5_percent', 'AAD', ('alignedXY.xtc',), 'cyto+_AAD_coords'),
    'STA_cyto': ('cyto+_STA_5_percent_rebuilt_with_asym', 'STA', ('alignedXY.xtc',), 'cyto+_STA_coords'),
    'AAD_simpmem': ('POPC_AAD_5_percent_sim5OYB', 'AAD', ('alignedXY_1.xtc', 'alignedXY.xtc'), 'POPC_5_percent_AAD_coords'),
    'STA_simpmem': ('POPC_STA_5_percent_sim5OYB', 'STA', ('alignedXY.xtc',), 'POPC_5_percent_STA_coords'),
}
LIPID_SELECTION = {name: f'resname {name} and name COO' for name in ('AAD', 'STA')}


def profile_paths(home, system):
    """Return one topology and an ordered segment list per replica for frame counting and collection."""
    folder, _, segments, _ = PROFILE_SYSTEMS[system]
    replicas = [Path(home) / folder / f'REP{i}' for i in (1, 2, 3)]
    topologies = [str(rep / 'alignedXY.pdb') for rep in replicas]
    trajectories = [[str(rep / name) for name in segments] for rep in replicas]
    return topologies, trajectories


def profile_coordinates(home, save_dir, *, collect=False):
    """Load the four notebook arrays, or regenerate them from aligned trajectories.

    Coordinates are in Å, ordered by replica, segment, frame and COO bead.
    Both POPC-AA segments are included in full, even if their timestamps overlap.
    The default reads existing arrays only, without opening any trajectories.
    """
    save_dir = Path(save_dir)
    if collect:
        save_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for system, (_, lipid, _, stem) in PROFILE_SYSTEMS.items():
        path = save_dir / f'{stem}.npy'
        if collect:
            universes = load_trajs(*profile_paths(home, system))
            try:
                collect_lipid_coordinates(universes, LIPID_SELECTION[lipid], stem, save_dir=save_dir)
            finally:
                for universe in universes:
                    universe.trajectory.close()
        coords = np.load(path, mmap_mode='r')
        if coords.ndim != 2 or coords.shape[1] != 3 or not len(coords):
            raise ValueError(f'{path}: expected a nonempty (n_samples, 3) coordinate array')
        arrays[f'{system}_coords'] = coords
    return arrays


def load_trajs(GRO, XTC):
    """
    Loads molecular dynamics trajectories into MDAnalysis Universe objects.
    Parameters:
    - GRO: protein aligned coordinate file(s).
    - XTC: protein aligned trajectory file(s).
    Return: a list of universes. 
    """
    if isinstance(GRO, list) and isinstance(XTC, list):
        assert len(GRO) == len(XTC) and len(GRO) > 0, (
            "GRO and XTC must be non-empty lists of the same length."
        )
        universes = [mda.Universe(gro, xtc) for gro, xtc in zip(GRO, XTC)]
    else:
        universes = [mda.Universe(GRO, XTC)]
    return universes

def collect_lipid_coordinates(universes, lipid_selection, save_name, frame_interval=1,  save_dir="."):
    """
    Collects the coordinates of specified lipids from a molecular dynamics trajectory.

    Parameters:
    - universes: List of MDAnalysis Universe objects.
    - lipid_selection: Selection string for the lipids of interest.
    - frame_interval: Interval at which frames are sampled from the trajectory.

    Returns:
    - A numpy array with shape (n_samples, 3) containing all selected lipid
      coordinates from each sampled frame and trajectory.
    """    
    
    lipids_by_universe = [universe.select_atoms(lipid_selection) for universe in universes]
    assert all(len(lipids) > 0 for lipids in lipids_by_universe), (
        "No lipids found with the given selection in one or more trajectories."
    )
    
    # Initialize a list to hold coordinates
    sample_count = sum(
        len(universe.trajectory[::frame_interval]) * len(lipids)
        for universe, lipids in zip(universes, lipids_by_universe)
    )
    lipid_coordinates = np.empty((sample_count, 3))
    
    # Iterate over frames in the trajectory
    sample_index = 0
    for universe, lipids in zip(universes, lipids_by_universe):
        for _ in universe.trajectory[::frame_interval]:
            # Get the coordinates of the selected lipids
            coords = lipids.positions.copy()
            next_sample_index = sample_index + len(lipids)
            lipid_coordinates[sample_index:next_sample_index] = coords
            sample_index = next_sample_index
        
    assert lipid_coordinates.shape == (sample_count, 3), "Lipid coordinates array has unexpected shape."
    np.save(f"{save_dir}/{save_name}.npy", lipid_coordinates)
    
    return lipid_coordinates
    
def calculate_density_map(lipid_coordinates, box_x, box_y, box_z, grid_size):
    """
    Generates a 3D density map of lipid coordinates.

    Parameters:
    - lipid_coordinates: List of numpy arrays containing lipid coordinates for each frame.
    - box_x, box_y, box_z: Dimensions of the simulation box.
    - grid_size: Size of the grid for the density map.

    Returns:
    - A 3D numpy array representing the density map.
    """
    # Create a 3D histogram
    hist, edges = np.histogramdd(np.vstack(lipid_coordinates), bins=grid_size, range=((0, box_x), (0, box_y), (0, box_z)))
    
    # Normalize the histogram to get density
    density_map = hist / np.sum(hist)
    assert density_map.shape == (grid_size, grid_size, grid_size), "Density map shape mismatch."
    assert np.isclose(density_map.sum(), 1.0), "Density map does not sum to 1."
    
    return density_map


def calculate_xy_density_map(lipid_coordinates, x_bounds, y_bounds, grid_size,
                            return_counts=False):
    """Calculate a normalized xy density map and optionally return raw bin counts."""
    coordinates = np.asarray(lipid_coordinates)
    assert coordinates.ndim == 2 and coordinates.shape[1] == 3, (
        "Lipid coordinates must have shape (n_samples, 3)."
    )

    x_min, x_max = x_bounds
    y_min, y_max = y_bounds
    assert x_min < x_max and y_min < y_max, "Spatial bounds must have positive width."

    in_window = (
        (coordinates[:, 0] >= x_min)
        & (coordinates[:, 0] < x_max)
        & (coordinates[:, 1] >= y_min)
        & (coordinates[:, 1] < y_max)
    )
    trimmed_coordinates = coordinates[in_window]
    assert len(trimmed_coordinates) > 0, "No lipid coordinates remain in the shared window."

    histogram, _, _ = np.histogram2d(
        trimmed_coordinates[:, 0],
        trimmed_coordinates[:, 1],
        bins=grid_size,
        range=(x_bounds, y_bounds),
    )
    density_map = histogram / histogram.sum()
    if return_counts:
        return density_map, histogram
    return density_map


def calculate_log2_density_ratio(numerator_density, denominator_density, pseudocount=1e-8):
    """Return a finite log2 density-ratio map using a positive pseudocount."""
    assert numerator_density.shape == denominator_density.shape, (
        "Density maps must have identical shapes."
    )
    assert pseudocount > 0, "The pseudocount must be positive."
    return np.log2((numerator_density + pseudocount) / (denominator_density + pseudocount))

def plot_density_map(density_map, box_x, box_y, box_z, grid_size, save_dir, save_name, density_threshold=None, mask=False, vmin=None, vmax=None):
    """
    Plots a 3D density map of lipid coordinates projection on z

    Parameters:
    - density_map: 3D numpy array representing the density map.
    - box_x, box_y, box_z: Dimensions of the simulation box.
        - density_threshold: Optional fraction of the maximum xy occupancy. Bins at
            or below this fraction are displayed in gray.
    - vmin, vmax: Optional lower and upper limits for the color scale.
    """
    if density_map.ndim == 3:
        xy_density = density_map.sum(axis=2).T
    else:
        xy_density = density_map.T  # If already 2D, just transpose for correct orientation

    if mask and density_threshold is not None:
        assert 0.0 <= density_threshold <= 1.0, (
            "Density threshold must be a fraction between 0 and 1."
        )
        occupancy_cutoff = density_threshold * xy_density.max()
        mask = xy_density <= occupancy_cutoff
        xy_density = np.ma.masked_where(mask, xy_density)

    fig, ax = plt.subplots(figsize=(7, 6))
    
    if vmin is None:
        vmin = xy_density.min()
    if vmax is None:
        vmax = xy_density.max()
        
    colormap = plt.cm.get_cmap('Reds').copy()
    colormap.set_bad('gray')

    cax = ax.imshow(
        xy_density,
        origin='lower',
        extent=[0, box_x, 0, box_y],
        cmap=colormap,
        aspect='auto',
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_xlabel('X (Angstrom)')
    ax.set_ylabel('Y (Angstrom)')
    plt.colorbar(cax, label='Normalized occupancy')
    plt.savefig(os.path.join(save_dir, f"{save_name}.png"), dpi=300)
    plt.savefig(os.path.join(save_dir, f"{save_name}.pdf"), dpi=300)
    plt.show()
    return mask


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Collect aligned AA/SA COO coordinates for density profiles.')
    parser.add_argument('home', type=Path, help='Parent of the four original simulation directories')
    parser.add_argument('save_dir', type=Path, help='Directory for the four coordinate arrays')
    parser.add_argument('--overwrite', action='store_true', help='Replace existing coordinate arrays')
    args = parser.parse_args()
    for _, _, _, stem in PROFILE_SYSTEMS.values():
        path = args.save_dir / f'{stem}.npy'
        if path.exists() and not args.overwrite:
            parser.error(f'{path} exists; use --overwrite or choose a new directory')
    for key, coords in profile_coordinates(args.home, args.save_dir, collect=True).items():
        print(f'{key}: {coords.shape}')
