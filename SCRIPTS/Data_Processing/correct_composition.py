#%%
import numpy as np
import MDAnalysis as mda
import os
import matplotlib.pyplot as plt
# use the first frame of the trajectory to calculate mol%, instead of
# using the mol% from the topology file.

def correct_composition(D, GRO, XTC, start, l, leaflet):
    """
    l: lipid type
    """
    GRO = os.path.join(D, GRO)
    if len(XTC) > 1:
        xtc_paths = [os.path.join(D, xtc) for xtc in XTC]
        XTC = xtc_paths
    else:
        XTC = XTC[0]
        XTC = os.path.join(D, XTC)
    u = mda.Universe(GRO, XTC)
    u.trajectory[start]
    box = u.dimensions
    mid_z = box[2] / 2
    if leaflet == "upper":
        lipid_atoms = u.select_atoms(f"resname {l} and prop z > {mid_z}")
    else:
        lipid_atoms = u.select_atoms(f"resname {l} and prop z < {mid_z}")
    N = len(lipid_atoms.residues)
    print(f"Correcting for composition...")
    print(f"Number of {l} in {leaflet} leaflet: {N}")
        
    return N
