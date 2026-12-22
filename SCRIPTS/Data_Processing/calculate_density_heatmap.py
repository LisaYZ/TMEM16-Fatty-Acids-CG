from pathlib import Path
import numpy as np
import csv
from matplotlib.path import Path as PolygonPath
import lipid_collection_function as lc

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'Raw_Data'

PROFILE = RAW / 'density_profile'
HEAT = RAW / 'density_heatmap'
with (PROFILE / 'replicas.csv').open() as f:
    replicas = list(csv.DictReader(f))
boxes = {r['system']: np.array([r['pdb_x_A'], r['pdb_y_A']], dtype=np.float32)
         for r in replicas if r['replica'] == '1'}
frames = {key: sum(int(r['frames']) for r in replicas if r['system'] == key) for key in boxes}
with (HEAT / 'metadata.csv').open() as f:
    metadata = {r['membrane']: r for r in csv.DictReader(f)}

coords = lc.profile_coordinates(home=None, save_dir=RAW, collect=False)

def calculate_density_ratio(membrane, edge_trim=10.0, comparison_grid_size=100,
                       frame_occupancy_threshold=0.001):
    aad_coords = coords[f'AAD_{membrane}_coords']
    sta_coords = coords[f'STA_{membrane}_coords']
    aad_box, sta_box = boxes[f'AAD_{membrane}'], boxes[f'STA_{membrane}']
    polygon_lower_path = PROFILE / f'AAD_{membrane}_polygon_lower.npy'
    aad_frame_count = frames[f'AAD_{membrane}']
    sta_frame_count = frames[f'STA_{membrane}']
    shared_xy_bounds = (
        (edge_trim, min(aad_box[0], sta_box[0]) - edge_trim),
        (edge_trim, min(aad_box[1], sta_box[1]) - edge_trim),
    )

    aad_xy_density, aad_xy_counts = lc.calculate_xy_density_map(
        aad_coords, shared_xy_bounds[0], shared_xy_bounds[1], comparison_grid_size, return_counts=True
    )
    sta_xy_density, sta_xy_counts = lc.calculate_xy_density_map(
        sta_coords, shared_xy_bounds[0], shared_xy_bounds[1], comparison_grid_size, return_counts=True
    )
    log2_aad_over_sta = lc.calculate_log2_density_ratio(
        aad_xy_density, sta_xy_density
    )

    aad_low_occupancy_mask = aad_xy_counts <= frame_occupancy_threshold * aad_frame_count
    sta_low_occupancy_mask = sta_xy_counts <= frame_occupancy_threshold * sta_frame_count
    ratio_mask = aad_low_occupancy_mask | sta_low_occupancy_mask
    masked_log2_aad_over_sta = np.ma.masked_where(
        ratio_mask, log2_aad_over_sta
    )

    polygon_lower = np.load(polygon_lower_path)
    polygon_grid_spacing = 0.22 * 10  # Angstrom per source density-grid bin
    polygon_radius = 100.0  # Angstrom radius used to generate polygon_lower.npy
    map_center = np.array(
        [
            np.mean(shared_xy_bounds[0]),
            np.mean(shared_xy_bounds[1]),
        ]
    )
    polygon_lower_xy = polygon_lower * polygon_grid_spacing - polygon_radius + map_center
    polygon_lower_xy = np.vstack((polygon_lower_xy, polygon_lower_xy[0]))

    print(f"AAD frames: {aad_frame_count}; STA frames: {sta_frame_count}")
    print(f"AAD low-occupancy bins: {aad_low_occupancy_mask.mean():.1%}")
    print(f"STA low-occupancy bins: {sta_low_occupancy_mask.mean():.1%}")
    print(f"Masked ratio bins: {ratio_mask.mean():.1%}")
    np.savez_compressed(HEAT / f'{membrane}_ratio_plot.npz',
        shared_xy_bounds=shared_xy_bounds, map_center=map_center, polygon_lower_xy=polygon_lower_xy,
        comparison_grid_size=comparison_grid_size, masked_log2_aad_over_sta=masked_log2_aad_over_sta.filled(np.nan))

calculate_density_ratio('cyto', frame_occupancy_threshold=0.001)
calculate_density_ratio('simpmem', frame_occupancy_threshold=0.003)

def load_leaflet_counts_and_frames(sim_dir, leaflet, lipid='AAD'):
    counts = [np.loadtxt(sim_dir / f'densmap_{lipid}_{leaflet}_leaflet_{i}.dat')[1:, 1:]
              for i in range(3)]
    return np.sum(counts, axis=0), int(metadata[sim_dir.name]['aad_frames'])


def calculate_leaflet_density_with_polygon(
    raw_counts, total_frames, polygon_xy, leaflet, sim_name, minimum_occupancy=0.005
    ):
    bin_width_x = box_x / raw_counts.shape[0]
    bin_width_y = box_y / raw_counts.shape[1]
    bin_area = bin_width_x * bin_width_y
    xy_density = raw_counts.T / (raw_counts.sum() * bin_area)
    occupancy_per_frame = raw_counts.T / total_frames
    valid_occupancy = occupancy_per_frame >= minimum_occupancy
    masked_density = np.ma.masked_where(~valid_occupancy, xy_density)

    membrane_radius = min(box_x, box_y) / 2 - 4
    density_bin_width = max(bin_width_x, bin_width_y)
    gray_background_radius = membrane_radius - density_bin_width
    density_vmax = 0.002 / bin_area

    print(
        f"{sim_name} {leaflet}: masked {(~valid_occupancy).mean():.1%} of bins "
        f"below {minimum_occupancy:g} AAD observations/bin/frame"
    )
    np.savez_compressed(HEAT / f'{sim_name}_{leaflet}_plot.npz',
        masked_density=masked_density.filled(np.nan), polygon_xy=polygon_xy,
        box_x=box_x, box_y=box_y, map_center=map_center, membrane_radius=membrane_radius,
        gray_background_radius=gray_background_radius, density_vmax=density_vmax)

minimum_occupancy_per_frame = 0.001
# ======================================================================================
lipid = "AAD"
SIM_DIR = HEAT / 'cyto'
polygon_up = np.load(SIM_DIR / 'polygon_upper.npy')
polygon_down = np.load(PROFILE / 'AAD_cyto_polygon_lower.npy')
box_x, box_y, box_z = np.array([metadata['cyto'][k] for k in ('eq_x_A', 'eq_y_A', 'eq_z_A')], dtype=np.float32)

polygon_grid_spacing = 0.22 * 10  # Angstrom per source polygon grid point
map_center = np.array([box_x, box_y]) / 2
polygon_up_xy = polygon_up * polygon_grid_spacing - 100.0 + map_center
polygon_down_xy = polygon_down * polygon_grid_spacing - 100.0 + map_center
upper_counts, upper_frames = load_leaflet_counts_and_frames(SIM_DIR, "upper", lipid)
lower_counts, lower_frames = load_leaflet_counts_and_frames(SIM_DIR, "lower", lipid)
calculate_leaflet_density_with_polygon(
    upper_counts,
    upper_frames,
    polygon_up_xy,
    "upper",
    "cyto+",
    minimum_occupancy_per_frame,
    )
calculate_leaflet_density_with_polygon(
    lower_counts,
    lower_frames,
    polygon_down_xy,
    "lower",
    "cyto+",
    minimum_occupancy_per_frame,
    )

# ======================================================================================
lipid = "AAD"
SIM_DIR = HEAT / 'simpmem'
polygon_up = np.load(SIM_DIR / 'polygon_upper.npy')
polygon_down = np.load(PROFILE / 'AAD_simpmem_polygon_lower.npy')
box_x, box_y, box_z = np.array([metadata['simpmem'][k] for k in ('eq_x_A', 'eq_y_A', 'eq_z_A')], dtype=np.float32)

map_center = np.array([box_x, box_y]) / 2
polygon_up_xy = polygon_up * polygon_grid_spacing - 100.0 + map_center
polygon_down_xy = polygon_down * polygon_grid_spacing - 100.0 + map_center
upper_counts, upper_frames = load_leaflet_counts_and_frames(SIM_DIR, "upper", lipid)
lower_counts, lower_frames = load_leaflet_counts_and_frames(SIM_DIR, "lower", lipid)
calculate_leaflet_density_with_polygon(
    upper_counts,
    upper_frames,
    polygon_up_xy,
    "upper",
    "POPC",
    minimum_occupancy=0.003,
    )
calculate_leaflet_density_with_polygon(
    lower_counts,
    lower_frames,
    polygon_down_xy,
    "lower",
    "POPC",
    minimum_occupancy=0.003,
    )
probability_vmax = 0.002
bin_width_x = box_x / lower_counts.shape[0]
bin_width_y = box_y / lower_counts.shape[1]
bin_area = bin_width_x * bin_width_y
density_vmax = probability_vmax / bin_area
density = lower_counts.T / (lower_counts.sum() * bin_area)
low_occupancy_grid = lower_counts.T < 0.003 * lower_frames
membrane_radius = min(box_x, box_y) / 2 - 4
x_edges = np.linspace(0, box_x, density.shape[1] + 1)
y_edges = np.linspace(0, box_y, density.shape[0] + 1)
x_centers = (x_edges[:-1] + x_edges[1:]) / 2
y_centers = (y_edges[:-1] + y_edges[1:]) / 2
x_grid, y_grid = np.meshgrid(x_centers, y_centers)
grid_points = np.column_stack((x_grid.ravel(), y_grid.ravel()))
in_membrane = (
    (x_grid - map_center[0]) ** 2 + (y_grid - map_center[1]) ** 2
    <= membrane_radius**2
)
closed_polygon = np.vstack((polygon_down_xy, polygon_down_xy[0]))
in_protein_footprint = PolygonPath(closed_polygon).contains_points(grid_points).reshape(
    density.shape
)
bulk_membrane_grid = in_membrane & ~low_occupancy_grid & ~in_protein_footprint
bulk_median_density = np.median(density[bulk_membrane_grid])

supported_membrane_grid = in_membrane & ~low_occupancy_grid
membrane_density = density[supported_membrane_grid]
bulk_density = density[bulk_membrane_grid]
log_membrane_density = np.log10(membrane_density[membrane_density > 0])
log_bulk_density = np.log10(bulk_density[bulk_density > 0])
bin_edges = np.histogram_bin_edges(log_membrane_density, bins=50)

bulk_median_log_density = np.median(log_bulk_density)
np.savez_compressed(HEAT / 'POPC_bulk_plot.npz', density_vmax=density_vmax,
    bulk_median_density=bulk_median_density, bulk_median_log_density=bulk_median_log_density,
    log_membrane_density=log_membrane_density, log_bulk_density=log_bulk_density, bin_edges=bin_edges)
