import subprocess
import os
import sys
import MDAnalysis as mda
import numpy as np

import argparse

flags = argparse.ArgumentParser()
flags.add_argument("-f", "--xtc", help="Input XTC file", type=str, required=True)
flags.add_argument("-n", "--ndx", help="Input NDX file", type=str, required=True)
flags.add_argument("-p", "--top", help="Input TOP file", type=str, required=True)
flags.add_argument("-pr", "--protein", help="Protein name. Default=khelashvili_symm_open", type=str, default="khelashvili_symm_open")
flags.add_argument("-g", "--gro", help="Input GRO file", type=str, required=True)
flags.add_argument("-skip", "--skip", help="Skip every nth frame", type=int, default=1)
flags.add_argument("-e", "--end", help="End time in ns (default: final trajectory frame)", type=float, default=None)

args = flags.parse_args()


groove_residues = { "4WIS":                 {424:"TYR", 1128:"TYR"},
                    "4WIS_70PC_30PS":       {424:"TYR", 1128:"TYR"},
                    "6QM4":                 {439:"TYR", 1141:"TYR"},
                    "6QM6":                 {439:"TYR", 1158:"TYR"},
                    "6QM6_70PC_30PS":       {439:"TYR", 1158:"TYR"},
                    "6QMA":                 {439:"TYR", 1157:"TYR"},
                    "6QMB":                 {439:"TYR", 1157:"TYR"},
                    
                    "7RXB_TM6":             {413:"TYR", 1041:"TYR"},
                    "7RXG_term":            {432:"TYR", 1104:"TYR"},
                    
                    "5OC9":                 {439:"THR", 1078:"THR"},
                    "6R7X":                 {439:"THR", 1080:"THR"},
                
                    "6P47":                 {527:"ILE", 1302:"ILE"},
                    "6P48":                 {451:"ILE", 1078:"ILE"},
                    "6QPB":                 {501:"ILE", 1268:"ILE"},
                    "6QP6":                 {515:"ILE", 1294:"ILE"},
                    "6QPC":                 {383:"ILE",  988:"ILE"},
                    "8TAG":                 {444:"ILE", 1234:"ILE"},
                    "8B8G":                 {501:"ILE", 1268:"ILE"},
                    "8B8J":                 {485:"ILE", 1234:"ILE"},
                    "8B8Q":                 {424:"ILE", 1146:"ILE"},
                    "8B8K":                 {515:"ILE", 1294:"ILE"},
                    "8BC0":                 {428:"ILE", 1226:"ILE"},
                    "khelashvili_frame0":   {591:"ILE", 1482:"ILE"},
                    "khelashvili_symm_open":   {591:"ILE", 1482:"ILE"},

                    "5OYG":                 {697:"ILE", 1413:"ILE"},
                    "5OYB":                 {469:"ILE", 1208:"ILE"},
                    # TMEM16A AA/PIP2: nominal PIP2 labels in AA_PIP2_competition.ipynb (REP1-3).
                    # Use the matched structure, NOT the location of a copied trajectory.
                    # CYTO 0%  cyto+_AAD_5_percent                        -pr 5OYB_Jia_et_al_2021_+
                    # CYTO 1%  cyto+_AAD_PIP2_1_percent                   -pr 5OYB_Jia_et_al_2021_+
                    # CYTO 5%  cyto+_AAD_PIP2_5_percent                   -pr 5OYB_Jia_et_al_2021_+
                    # SIMP 0%  POPC_AAD_5_percent_sim5OYB                 -pr 5OYB_Jia_et_al_2021
                    # SIMP 1%  POPC_AAD_and_PIP2_5_percent_sim5OYB        -pr 5OYB_Jia_et_al_2021
                    # SIMP 5%  POPC_AAD_5_percent_PIP2_5_percent_sim5OYB  -pr 5OYB_Jia_et_al_2021_+
                    # 1-based CG BB resids: check for ILE at both anchors in the input GRO.
                    # _+ : protomer 2 starts with LEU761; first 14 residues occur at the end.
                    # No suffix: protomer 2 starts with MET761; same sequence order as protomer 1.
                    "5OYB_Jia_et_al_2021_+":  {490:"ILE", 1236:"ILE"},
                    "5OYB_Jia_et_al_2021":  {490:"ILE", 1250:"ILE"},
                    "7ZK3_cluster6":        {490:"ILE", 1250:"ILE"},
                    "7ZK3_cluster8":        {490:"ILE", 1250:"ILE"},
                    "7ZK3_cluster10":       {490:"ILE", 1250:"ILE"}}

def initialize(XTC):
    outdir = os.path.dirname(XTC)
    MDP = os.path.join(outdir, "files", "mdp_prot", "md.mdp")
    return outdir, MDP

def trajectory_end_ns(GRO, XTC):
    trajectory = mda.Universe(GRO, XTC).trajectory
    if len(trajectory) == 0:
        raise ValueError(f"Trajectory contains no frames: {XTC}")
    return float(trajectory[-1].time) / 1000

def center(folder, MDP, GRO, TOP, NDX, XTC, e):
    REF_GRO = os.path.join(folder, "REF.gro")
    if e is None:
        e = trajectory_end_ns(GRO, XTC)
        print(f"Using final trajectory frame at {e:.3f} ns as the reference frame.")
    proc = subprocess.run([ "gmx", "trjconv", "-nobackup",
                    "-f", XTC,
                    "-s", GRO,
                    "-n", NDX,
                    "-b", str(e*1000),
                    "-e", str(e*1000),
                    "-o", REF_GRO],
                    input=bytes("System\nSystem\n", "utf-8"), stdout=subprocess.PIPE)

    TPR1 = os.path.join(folder, "system_c1.tpr")
    proc = subprocess.run([ "gmx", "grompp", "-nobackup",
                    "-f", MDP,
                    "-c", REF_GRO,
                    "-r", REF_GRO,
                    "-p", TOP,
                    "-n", NDX,
                    "-o", TPR1],
                    stdout=subprocess.PIPE)

    TMP_GRO = os.path.join(folder, "temp_center.gro")
    proc = subprocess.run([ "gmx", "trjconv", "-nobackup",
                    "-f", REF_GRO,
                    "-s", TPR1,
                    "-n", NDX,
                    "-pbc", "mol",
                    "-ur", "rect",
                    "-center",
                    "-o", TMP_GRO],
                    input=bytes("Protein\nSystem\n", "utf-8"), stdout=subprocess.PIPE)

    # calculate angle
    u = mda.Universe(TMP_GRO)
    atoms = []
    for resid in groove_residues[args.protein].keys():
        resname = groove_residues[args.protein][resid]
        atom = u.select_atoms("resid "+str(resid)+" and resname "+resname+" and name BB")
        atoms.append(atom)
    x_axis = np.array([1,0,0])
    vec = atoms[1].positions - atoms[0].positions
    if atoms[0].positions[0][1] >= atoms[1].positions[0][1]: # determine orientation in y to define CW or CCW rotation
        d = 1 # CCW
    else:
        d = -1 # CW
    print(atoms[1].positions, atoms[0].positions)
    vec_norm = vec/ np.linalg.norm(vec) 
    cos_theta = np.dot(vec_norm, x_axis)
    angle_rad = np.arccos(cos_theta)
    angle_deg = np.degrees(angle_rad)[0]
    print("angle",  angle_deg, d)

    TMP2_GRO = os.path.join(folder, "temp_center_rot.gro")
    proc = subprocess.run([ "gmx", "editconf", "-nobackup",
                    "-f", TMP_GRO,
                    "-rotate", "0", "0", str(d*angle_deg),
                    "-c",
                    "-o", TMP2_GRO],
                    stdout=subprocess.PIPE)


    TPR2 = os.path.join(folder, "system_c2.tpr")
    proc = subprocess.run([ "gmx", "grompp", "-nobackup",
                    "-f", MDP,
                    "-c", TMP2_GRO,
                    "-r", TMP2_GRO,
                    "-p", TOP,
                    "-n", NDX,
                    "-o", TPR2],
                    stdout=subprocess.PIPE)

    TMP_XTC = os.path.join(folder, "frame0.xtc")
    proc = subprocess.run([ "gmx", "trjconv", "-nobackup",
                    "-f", TMP2_GRO,
                    "-s", TPR2,
                    "-n", NDX,
                    "-pbc", "mol",
                    "-ur", "rect",
                    "-center",
                    "-o", TMP_XTC],
                    input=bytes("Protein\nSystem\n", "utf-8"), stdout=subprocess.PIPE)

    STEP1_XTC = os.path.join(folder, "step1.xtc")
    proc = subprocess.run([ "gmx", "trjcat", "-nobackup",
                    "-f", TMP_XTC, XTC,
                    "-settime",
                    "-o", STEP1_XTC],
                    input=bytes("0\nc\n", "utf-8"), stdout=subprocess.PIPE)
    
    STEP2_XTC = os.path.join(folder, "step2.xtc")
    proc = subprocess.run([ "gmx", "trjconv", "-nobackup",
                    "-f", STEP1_XTC,
                    "-s", TPR2,
                    "-n", NDX,
                    "-pbc", "mol",
                    "-ur", "rect",
                    "-center",
                    "-o", STEP2_XTC],
                    input=bytes("Protein\nSystem\n", "utf-8"), stdout=subprocess.PIPE)

    ### clean up temporary files
    # os.remove(TPR1)
    # os.remove(TMP_GRO)
    # os.remove(TMP2_GRO)
    os.remove(TMP_XTC)
    os.remove(STEP1_XTC)

    return TPR2, STEP2_XTC


def align(folder, XTC, TPR, NDX, skip):
    ALIGN_XTC = os.path.join(folder, "alignedXY.xtc")
    proc = subprocess.run([ "gmx", "trjconv", "-nobackup",
                    "-f", XTC,
                    "-s", TPR,
                    "-n", NDX,
                    "-fit", "rotxy+transxy",
                    "-skip", str(skip),
                    "-o", ALIGN_XTC],
                    input=bytes("Protein\nSystem\n", "utf-8"), stdout=subprocess.PIPE)

    ALIGN_PDB = os.path.join(folder, "alignedXY.pdb")
    proc = subprocess.run([ "gmx", "editconf", "-nobackup",
                    "-f", TPR,
                    "-o", ALIGN_PDB],
                    input=bytes("Protein\nSystem\n", "utf-8"), stdout=subprocess.PIPE)


    # CENTER_XTC = os.path.join(folder, "alignedXY_center.xtc")
    # proc = subprocess.run([ "gmx", "trjconv", "-nobackup",
    #                 "-f", ALIGN_XTC,
    #                 "-s", TPR,
    #                 "-n", NDX,
    #                 "-center","-boxcenter", "zero",
    #                 "-o", CENTER_XTC],
    #                 input=bytes("Protein\nSystem\n", "utf-8"), stdout=subprocess.PIPE)

    ### clean up temporary files
    os.remove(XTC)
    # os.remove(TPR)

    return ALIGN_XTC

outdir, MDP = initialize(args.xtc)
TPR, XTC = center(outdir, MDP, args.gro, args.top, args.ndx, args.xtc, args.end)
ALIGN_XTC = align(outdir, XTC, TPR, args.ndx, args.skip)


