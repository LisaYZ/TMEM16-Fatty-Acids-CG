# TMEM16-Fatty-Acids-CG

Coarse-grained molecular dynamics simulations of TMEM16A with arachidonic acid (AA) or stearic acid (SA) in POPC and cytoplasmic-like (CYTO) membranes. The repository covers eight membrane conditions with three replicas each. The AA systems include nominal PIP₂ concentrations of 0%, 1%, and 5%.

## Reproduce the figures

Open [SCRIPTS/Plotting](SCRIPTS/Plotting/) in Jupyter and run each notebook from top to bottom. The notebooks use NumPy and Matplotlib to read the precomputed `*_plot.npz` files in [Raw_Data](Raw_Data/) and save figures to `figures/`. No simulation trajectories are needed for plotting.

| Figure | Notebook | Calculation script |
| --- | --- | --- |
| AA and SA contacts over time | `AA_SA_contact_overtime.ipynb` | `calculate_contact_overtime.py` |
| AA binding versus PIP₂ concentration | `AA_PIP2_competition.ipynb` | `calculate_pip2_competition.py` |
| Density versus distance from the protein | `distance_vs_density_profile_plot.ipynb` | `calculate_density_profile.py` |
| Lipid density maps | `lipid_density_comparison_heatmap.ipynb` | `calculate_density_heatmap.py` |

The calculation scripts are in [SCRIPTS/Data_Processing](SCRIPTS/Data_Processing/). Recalculating density maps and profiles requires additional coordinate arrays that are not included in Git. See [Raw_Data/README.md](Raw_Data/README.md) for input details and sampling notes.

**Current coverage:** The CYTO 5% PIP₂ titration results include only REP1. REP2 and REP3 are missing, not zero.

## Simulation inputs

- [Simulation_Data](Simulation_Data/): initial and archived structures, topology, protein parameters, index, and production TPR for each replica. A TPR specifies the planned run, not the sampling completed.
- [Simulation_Parameters/MDP](Simulation_Parameters/MDP/): GROMACS run parameters.
- [System_Build](System_Build/): starting protein structure, system preparation scripts, and Martini force-field files.

## Build a system

From `System_Build/`, run the command for the desired condition in [build_system.txt](System_Build/build_system.txt). The commands target REP1 by default. Use a new output directory (`-o`) for each build.

The builder uses GROMACS, PDB2PQR, MemEmbed, and martinize2. It stops after neutralization and index generation; it does not run minimization, equilibration, or production dynamics.
