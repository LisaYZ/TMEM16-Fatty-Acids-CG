# TMEM16A fatty acids: coarse-grained simulations

Work in progress. Only the preliminary [simulation inventory](simulation_data/simulation_inventory.csv) and project layout are included. No production data or validated analysis scripts are bundled yet.

## First reproducibility check

Start with POPC AA, no PIP2, REP1 (`POPC_AAD_5_percent_sim5OYB/REP1`). Gather the initial structure, index, topology, included ITPs and MDPs. Check parameters against the production logs and TPR, then test GROMACS preprocessing from a clean directory. Record any missing dependencies before copying other replicas.

## Planned layout

- `simulation_data/`: inventory and snapshots. PIP2 labels are nominal. XTC times are endpoint headers, not a continuity check. `matrix_pair` indicates file presence only.
- `simulation_parameters/`: force field, protein topology and run parameters.
- `system_building/`: preparation scripts and membrane recipes.
- `analysis/`: shared preprocessing, density overlay, density profiles and PIP2 titration.
- `source_data/`, `figures/`, `tests/`: figure inputs, reference outputs and reproducibility checks.
