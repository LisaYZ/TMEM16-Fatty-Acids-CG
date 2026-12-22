# TMEM16-Fatty-Acids-CG
Simulation data and analysis for manuscript: Arachidonic acid links inflammatory lipid signaling to inhibition of Ca2+-activated chloride channel activity 
DOI: [...]

Coarse-grained molecular dynamics simulations of fatty acids in simple/POPC and minimal cytoplasmic (CYTO+, Doktorova et al. 2024) membranes.

## Simulation inputs

- [Simulation_Data](Simulation_Data/): initial and final coordinates, system topology, martinized protein parameters, and binary system topology and simulation input file (tpr).
- [Simulation_Parameters/MDP](Simulation_Parameters/MDP/): miniminization, equilibration, and production input.
- [System_Build](System_Build/): scripts for martinizing the all-atom structure, and martini force field parameters used in the simulations.

## Build a system

From `System_Build/`, run the command for the specific condition in [build_system.txt](System_Build/build_system.txt). 

## Reproduce the figures

The notebooks in [SCRIPTS/Plotting](SCRIPTS/Plotting/) read the data in [Raw_Data](Raw_Data/) and save figures to `figures/`. Raw_Data can be generated using the python scripts in [SCRIPTS/Data_Processing/](SCRIPTS/Data_Processing/). Recalculating density maps and profiles requires trajectories that are not included.
