# Inputs for the plotting notebooks

- `contact_overtime/`: POPC AAD and STA contact counts by replica, sampled every 5 ns.
- `pip2_titration/PIP2_titration_results.csv`: 54 measurements (2 membranes × 3 PIP₂ conditions × 3 replicas × 3 sites). Run `SCRIPTS/Data_Processing/calculate_pip2_competition.py` to rebuild the two plotting NPZ files, then `SCRIPTS/Plotting/AA_PIP2_competition.ipynb` for the figures.
- `mean_AA` counts distinct AAD COO beads <8 Å from any protein site bead, averaged over two copies and 19,000 frames per replica. 
- `density_profile/`: data point for density vs. distance profile.
- `*_coord.npy`: PUFA headgroup (COO) xy coordinates in Å for building density vs. distance profile.
- `density_heatmap/`: raw 2d histogram of PUFA headgroup from each replica to create 2D heatmap of AA density or AA/SA comparison.
