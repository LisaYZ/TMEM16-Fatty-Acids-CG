from pathlib import Path
import numpy as np
import csv
import pickle
from shapely.geometry import Point, Polygon
import lipid_collection_function as lc

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'Raw_Data'

DATA_DIR = RAW
PROFILE_DIR = DATA_DIR / 'density_profile'
# Cache only: no simulation directory is needed. Coordinates are in angstroms.
coords = lc.profile_coordinates(home=None, save_dir=DATA_DIR, collect=False)
with (PROFILE_DIR / 'replicas.csv').open() as f:
    replicas = {(row['system'], int(row['replica'])): row for row in csv.DictReader(f)}

# Density profiles


N = 8 # number of rings
POLYGON_GRID_SPACING = {"AAD": 2.2, "STA":4.0} # Angstrom per source density-grid bin for each lipid type
ring_width = 4.0  # Angstrom
edge_trim = 10.0

# Preserve the common XY window of the original profile calculation.
def first_box(system):
    row = replicas[system, 1]
    return np.array([row['pdb_x_A'], row['pdb_y_A']], dtype=np.float32)

box = np.minimum(first_box('AAD_simpmem'), first_box('STA_simpmem'))
shared_xy_bounds = [(edge_trim, length - edge_trim) for length in box]


def calculate_profile(system, polygon_radius=100, frame_occupancy_threshold=0.001,
                      comparison_grid_size=100):
    """Compute each replica separately using its own frame and lipid counts."""
    profile = {}
    coordinates = coords[f'{system}_coords']
    rows = [replicas[system, i] for i in (1, 2, 3)]
    lipid_num_list = [int(row['lipids']) for row in rows]
    frame_list = [int(row['frames']) for row in rows]
    expected = sum(n * f for n, f in zip(lipid_num_list, frame_list))
    if len(coordinates) != expected:
        raise ValueError(f'{system}: expected {expected} coordinates, got {len(coordinates)}')
    polygon_grid_spacing = POLYGON_GRID_SPACING[lc.PROFILE_SYSTEMS[system][1]]
    polygon = np.load(PROFILE_DIR / f'{system}_polygon_lower.npy')
    bin_area = (
            np.diff(shared_xy_bounds[0])[0] / comparison_grid_size
            * np.diff(shared_xy_bounds[1])[0] / comparison_grid_size
        )

    start = 0
    for p, (lip_num, frame_num) in enumerate(zip(lipid_num_list, frame_list)):
        end = start + lip_num * frame_num
        rep_coord = coordinates[start:end]
        start = end

        heatmap_density, xy_counts = lc.calculate_xy_density_map(
            rep_coord,
            shared_xy_bounds[0],
            shared_xy_bounds[1],
            comparison_grid_size,
            return_counts=True,
        )
        # 2D areal density across the all grids
        absolute_density = xy_counts / (frame_num * bin_area)

        # Valid grid as fraction of time the grid is occupied by a lipid is above the threshold
        valid_grid = ((xy_counts > frame_occupancy_threshold * frame_num))
        map_center = np.array([np.mean(shared_xy_bounds[0]),np.mean(shared_xy_bounds[1])])
        polygon_coordinates = polygon * polygon_grid_spacing - polygon_radius + map_center
        protein_polygon = Polygon(polygon_coordinates)

        rings = [protein_polygon]
        previous_ring = protein_polygon
        for ring_index in range(1, N + 1):
            outer_ring = protein_polygon.buffer(ring_index * ring_width)
            rings.append(outer_ring.difference(previous_ring))
            previous_ring = outer_ring

        x_edges = np.linspace(*shared_xy_bounds[0], comparison_grid_size + 1)
        y_edges = np.linspace(*shared_xy_bounds[1], comparison_grid_size + 1)
        x_grid, y_grid = np.meshgrid(
            (x_edges[:-1] + x_edges[1:]) / 2,
            (y_edges[:-1] + y_edges[1:]) / 2,
            indexing="ij",
        )
        grid_points = [
            Point(x_coordinate, y_coordinate)
            for x_coordinate, y_coordinate in zip(x_grid.ravel(), y_grid.ravel())
        ]

        # Assign each 2D areal density grid to a ring and compute the mean density per ring.
        mean_density = []
        density_sem = []
        valid_counts = []
        ring_value = []
        protein_grid = None
        for ring_index, ring in enumerate(rings):
            ring_grid = np.fromiter(
                (ring.covers(grid_point) for grid_point in grid_points),
                dtype=bool,
                count=len(grid_points),
            ).reshape(absolute_density.shape)
            if ring_index == 0:
                protein_grid = ring_grid
            matched_ring_grid = ring_grid & valid_grid
            ring_grid_values = absolute_density[matched_ring_grid]

            #### Collect data for the current ring#####
            # number of valid grid points in the current ring
            valid_counts.append(ring_grid_values.size)
            # grid values in the current ring
            ring_value.append(ring_grid_values)
            # average of the grid values in the current ring
            mean_density.append(np.mean(ring_grid_values) if ring_grid_values.size else np.nan)
            # standard error of the mean for the grid values in the current ring
            density_sem.append(np.std(ring_grid_values, ddof=1) / np.sqrt(ring_grid_values.size)
                if ring_grid_values.size > 1
                else np.nan)
        distance = np.concatenate(([0.0], (np.arange(1, len(rings)) - 0.5) * ring_width))
        profile[f"REP{p+1}"] = {
            "distance": distance,
            "mean density": np.asarray(mean_density),
            "density SEM": np.asarray(density_sem),
            "ring value": ring_value,
            "valid grid count": np.asarray(valid_counts),
            "absolute density": absolute_density,
            "heatmap density": heatmap_density,
            "protein grid": protein_grid,
        }
    return profile

simple_profile = {'AA': calculate_profile('AAD_simpmem'), 'SA': calculate_profile('STA_simpmem')}
cyto_profile = {'AA': calculate_profile('AAD_cyto'), 'SA': calculate_profile('STA_cyto')}

for name, profile in [('simple', simple_profile), ('cyto', cyto_profile)]:
    with (PROFILE_DIR / f'{name}_density_profile.pkl').open('wb') as f:
        pickle.dump(profile, f)

    summary = {}
    for lipid, data in profile.items():
        distance = next(iter(data.values()))["distance"]
        all_means = np.stack([p["mean density"] for p in data.values()])
        mean = np.nanmean(all_means, axis=0)
        bulk_mean = np.mean(mean[-4:])
        sd = np.nanstd(all_means, axis=0, ddof=1)

        summary[f'{lipid}_distance'] = distance
        summary[f'{lipid}_all_means'] = all_means
        summary[f'{lipid}_mean'] = mean
        summary[f'{lipid}_bulk_mean'] = bulk_mean
        summary[f'{lipid}_sd'] = sd
    np.savez_compressed(PROFILE_DIR / f'{name}_density_profile_plot.npz', **summary)
