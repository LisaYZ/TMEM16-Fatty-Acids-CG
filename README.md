# TMEM16-Fatty-Acids-CG

Coarse-grained molecular dynamics simulations of TMEM16A with arachidonic acid (AA) or stearic acid (SA) in POPC and minimal cytoplasmic (CYTO^{+}, Doktorova et al. 2024) membranes. The repository covers starting/ending structure and simulation parameters for eight membrane conditions with three replicas each. 

## Simulation inputs

- [Simulation_Data](Simulation_Data/): initial and archived structures, topology, protein parameters, index, and production TPR for each replica. A TPR specifies the planned run, not the sampling completed.
- [Simulation_Parameters/MDP](Simulation_Parameters/MDP/): GROMACS run parameters.
- [System_Build](System_Build/): starting protein structure, system preparation scripts, and Martini force-field files.

## Build a system

From `System_Build/`, run the command for the desired condition in [build_system.txt](System_Build/build_system.txt). 

## Reproduce the figures

The notebooks in [SCRIPTS/Plotting](SCRIPTS/Plotting/) read the data in [Raw_Data](Raw_Data/) and save figures to `figures/`. Raw_Data can be generated using the python scripts in [SCRIPTS/Data_Processing/](SCRIPTS/Data_Processing/). Recalculating density maps and profiles requires trajectories files that are not included.

| Figure | Notebook | Calculation script |
| --- | --- | --- |
| AA and SA contacts over time | `AA_SA_contact_overtime.ipynb` | `calculate_contact_overtime.py` |
| AA binding versus PIP₂ concentration | `AA_PIP2_competition.ipynb` | `calculate_pip2_competition.py` |
| Density versus distance from the protein | `distance_vs_density_profile_plot.ipynb` | `calculate_density_profile.py` |
| Lipid density maps | `lipid_density_comparison_heatmap.ipynb` | `calculate_density_heatmap.py` |
