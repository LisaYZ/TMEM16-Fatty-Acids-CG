#############################################################################
###
### Adapted from Niek van Hilten @UCSF
### 
### 20 June 2024
###
### Creates a density xy-density map for (subsets of) lipid molecules in Martini protein-membrane simulations
### Trajectory needs to be centered and aligned on the protein (e.g. auto_clean_trajs.sh)
###
###
### INPUT:
### =o
### -f          XTC trajectory name (should be identical across all input directories)
### -s          TPR file name (should be identical across all input directories)
### -n          NDX file name (should be identical across all input directories)
### -p          TOP file name (should be identical across all input directories)
### -b          begin time (in ns)
### -e          end time (in ns)
### -g          if specified, the script will group lipids on head group and tail saturation
### -ce         if specified, the script will plot the concentration enrichment (on a log scale), instead of the normalized number density
### -rfull      Full radius
### -rzoom      Zoomed radius
### -Emax       Enrichment factor
###
#############################################################################

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import numpy as np
import subprocess, os, glob, argparse, sys
import math
import shlex
import builtins
from hulls import ConcaveHull
import shutil
from shapely.geometry import Polygon, Point
from shapely.prepared import prep 
from shapely import difference, affinity
from collections import defaultdict
import matplotlib.cm as cm
from matplotlib.colors import TwoSlopeNorm
import MDAnalysis as mda
from matplotlib.colors import BoundaryNorm
from datetime import datetime
from correct_composition import correct_composition

matplotlib.rcParams["pdf.fonttype"] = 42
plt.rcParams['axes.axisbelow'] = True

################################ Logging ###################################
RUN_LOG_HANDLE = None
def write_log(text):
    if RUN_LOG_HANDLE is None:
        return
    RUN_LOG_HANDLE.write(text)
    RUN_LOG_HANDLE.flush()
def print(*args, sep=" ", end="\n", file=None, flush=False):
    target = sys.stdout if file is None else file
    builtins.print(*args, sep=sep, end=end, file=target, flush=flush)

    if RUN_LOG_HANDLE is None:
        return

    if target not in (sys.stdout, sys.stderr):
        return

    text = sep.join(str(arg) for arg in args) + end
    write_log(text)
def format_command(command):
    return shlex.join(str(part) for part in command)
def enable_run_logging(outdir, argv=None, log_name="density_multi.log"):
    global RUN_LOG_HANDLE

    if RUN_LOG_HANDLE is not None:
        return RUN_LOG_HANDLE

    log_path = os.path.join(outdir, log_name)
    RUN_LOG_HANDLE = open(log_path, "a", encoding="utf-8")
    timestamp = datetime.now().isoformat(timespec="seconds")
    python_command = [sys.executable] + list(sys.argv if argv is None else argv)

    RUN_LOG_HANDLE.write(f"\n[{timestamp}] Starting run\n")
    RUN_LOG_HANDLE.write(f"[python] {format_command(python_command)}\n")
    RUN_LOG_HANDLE.flush()

    print(f"Logging run output to {log_path}")

    return RUN_LOG_HANDLE
def run_logged_subprocess(command, input_text=None, **kwargs):
    if RUN_LOG_HANDLE is None:
        raise RuntimeError("Run logging must be enabled before calling external commands")

    print(f"[command] {format_command(command)}")

    proc = subprocess.run(
        command,
        input=input_text,
        text=True,
        capture_output=True,
        **kwargs,
    )

    if proc.stdout:
        write_log(proc.stdout)
        sys.stdout.write(proc.stdout)
        if not proc.stdout.endswith("\n"):
            write_log("\n")
            sys.stdout.write("\n")
    if proc.stderr:
        write_log(proc.stderr)
        sys.stderr.write(proc.stderr)
        if not proc.stderr.endswith("\n"):
            write_log("\n")
            sys.stderr.write("\n")
    if proc.returncode != 0 and kwargs.get("check", False):
        raise subprocess.CalledProcessError(
            proc.returncode,
            proc.args,
            output=proc.stdout,
            stderr=proc.stderr,
        )

    return proc

##############################################################

flags = argparse.ArgumentParser()
flags.add_argument("-i", "--input_directories", help="Input directories", type=str, required=True, nargs="+")
flags.add_argument("-ip","--ip", help="Input directories for protein shape drawing", type=str, \
                   default="../POPC_AAD_and_PIP2_5_percent_sim5OYB/REP1")
flags.add_argument("-f", "--xtc", help="Input XTC file(s), in chronological order", type=str, required=True, nargs="+")
flags.add_argument("-s", "--tpr", help="Input TPR file", type=str, required=True)
flags.add_argument("-g", "--gro", help="Input GRO file", type=str, required=True)
flags.add_argument("-n", "--ndx", help="Input NDX file", type=str, required=True)
flags.add_argument("-p", "--top", help="Input TOP file", type=str)
flags.add_argument("-b", "--begin", help="Begin time in ns", type=int, default=0)
flags.add_argument("-e", "--end", help="End time in ns", type=int, default=None)
flags.add_argument("-dt", "--dt", help="Time step of the trajectories in ns", type=int, default=1)
flags.add_argument("-df", "--df", help="Select df number of evenly spaced frames to get protein coordinates from", type=int, default=50)
flags.add_argument("-gp", "--group", help="Group lipids based on head group and tail saturation", action="store_true")
flags.add_argument("-sp", "--split", help="Split analysis for upper and lower leaflet", action="store_true")
flags.add_argument("-ce", "--enrichment", help="Plot concentration enrichment (normalized by bulk concentration)", action="store_true")
flags.add_argument("-rfull", "--radius_full", help="Full radius center on protein. Default=100 A", type=int, default=100)
flags.add_argument("-rzoom", "--radius_zoom", help="Zoomed radius. Default=90 A", type=int, default=90)
flags.add_argument("-Emax", "--max_enrichment", help="Maximal enrichment. Default=4.0", type=float, default=4.0)
flags.add_argument("-diff", "--diff", help="Turn on difference map calculation", action="store_true")
flags.add_argument("-diffl", "--diffl", help="What lipid to calculate the difference map", type=str)
flags.add_argument("-diff1", "--diff1", help="First combined densmap data to calculate differnce map")
flags.add_argument("-diff2", "--diff2", help="Second combined densmap data to calculate difference map")
flags.add_argument("-xr", "--x_offset", help="Offset [A] in X to help align density grids", type=float, default=0)
flags.add_argument("-yr", "--y_offset", help="Offset [A] in Y to help align density grids", type=float, default=0)
flags.add_argument("-o", "--output_directory", help="Directory for analysis outputs", type=str)
flags.add_argument("--histograms-only", help="Write density histograms without protein-shape or plotting steps", action="store_true")
flags.add_argument("--correct_composition", help="Correct for lipid composition in the density maps", action="store_true")

vdw_radii = {   "ALA": {"BB": 0.230, "SC1": 0.191}, # in nm
                "CYS": {"BB": 0.264, "SC1": 0.191},
                "ASP": {"BB": 0.264, "SC1": 0.230},
                "GLU": {"BB": 0.264, "SC1": 0.264},
                "PHE": {"BB": 0.264, "SC1": 0.230, "SC2": 0.191, "SC3": 0.191},
                "GLY": {"BB": 0.230},
                "HIS": {"BB": 0.264, "SC1": 0.191, "SC2": 0.191, "SC3": 0.191},
                "HSD": {"BB": 0.264, "SC1": 0.191, "SC2": 0.191, "SC3": 0.191},
                "HSP": {"BB": 0.264, "SC1": 0.191, "SC2": 0.191, "SC3": 0.191},
                "ILE": {"BB": 0.264, "SC1": 0.230},
                "LYS": {"BB": 0.264, "SC1": 0.230, "SC2": 0.230},
                "LEU": {"BB": 0.264, "SC1": 0.230},
                "MET": {"BB": 0.264, "SC1": 0.264},
                "ASN": {"BB": 0.264, "SC1": 0.230},
                "PRO": {"BB": 0.230, "SC1": 0.230},
                "GLN": {"BB": 0.264, "SC1": 0.264},
                "ARG": {"BB": 0.264, "SC1": 0.230, "SC2": 0.230},
                "SER": {"BB": 0.264, "SC1": 0.191},
                "THR": {"BB": 0.264, "SC1": 0.230},
                "VAL": {"BB": 0.230, "SC1": 0.230},
                "TRP": {"BB": 0.264, "SC1": 0.191, "SC2": 0.191, "SC3": 0.191, "SC4": 0.191, "SC5":0.191},
                "TYR": {"BB": 0.264, "SC1": 0.191, "SC2": 0.191, "SC3": 0.191, "SC4": 0.191},
                "CYL": {"P4": 0.264, "C3": 0.264}}

l_dict = {  "POPC":     ["PO4", "C4A", "C4B", ["PC", 1]], # {name: [head_bead, tail_bead_1, tail_bead_2, [head, tail]]}
            "DOPS":     ["PO4", "C4A", "C4B", ["PS", 2]],
            "DOPC":     ["PO4", "C4A", "C4B", ["PC", 2]],
            "DIPC":     ["PO4", "C4A", "C4B", ["PC", 4]],
            "SIPC":     ["PO4", "C4A", "C4B", ["PC", 4]], # DOPC with C1->C4h
            "UIPC":     ["PO4", "C4A", "C4B", ["PC", 4]], # DIPC with C4h->C1
            "DGPC":     ["PO4", "C5A", "C5B", ["PC", 2]],
            "DNPC":     ["PO4", "C6A", "C6B", ["PC", 2]],
            "DYPC":     ["PO4", "C3A", "C3B", ["PC", 2]],
            "N4PC":     ["PO4", "C4B"       , ["PC", -1]],
            "DPPC":     ["PO4", "C4A", "C4B", ["PC", 0]],
            "DBPC":     ["PO4", "C5A", "C5B", ["PC", 0]],
            "DDPC":     ["PO4", "C5A", "C5B", ["PC", 8]],
            "DEPC":     ["PO4", "C5A", "C5B", ["PC", 0]],       
            "DPPE":     ["PO4", "C4A", "C4B", ["PE-PEp", 0]],
            "DIPE":     ["PO4", "C4A", "C4B", ["PE-PEp", 4]],
            "DIPS":     ["PO4", "C4A", "C4B", ["PS", 4]],
            "DGPE":     ["PO4", "C5A", "C5B", ["PE-PEp", 2]],
            "DNPE":     ["PO4", "C6A", "C6B", ["PE-PEp", 2]],
            "DPPS":     ["PO4", "C4A", "C4B", ["PS", 0]],
            "DPPA":     ["PO4", "C4A", "C4B", ["PA", 0]],
            "DPPG":     ["PO4", "C4A", "C4B", ["PG", 0]],
            "POPE":     ["PO4", "C4A", "C4B", ["PE-PEp", 1]],
            "POPS":     ["PO4", "C4A", "C4B", ["PS", 1]],
            "POPA":     ["PO4", "C4A", "C4B", ["PA", 1]],
            "POPG":     ["PO4", "C4A", "C4B", ["PG", 1]],
            "DOPE":     ["PO4", "C4A", "C4B", ["PE-PEp", 2]],
            "DOPA":     ["PO4", "C4A", "C4B", ["PA", 2]],
            "DOPG":     ["PO4", "C4A", "C4B", ["PG", 2]],
            "PIPC":     ["PO4", "C4A", "C4B", ["PC", 2]],
            "OIPC":     ["PO4", "C4A", "C4B", ["PC", 3]],
            "PIPE":     ["PO4", "C4A", "C4B", ["PE-PEp", 2]],
            "PIPS":     ["PO4", "C4A", "C4B", ["PS", 2]],
            "PIPA":     ["PO4", "C4A", "C4B", ["PA", 2]],
            "PIPG":     ["PO4", "C4A", "C4B", ["PG", 2]],
            "PAPC":     ["PO4", "C5A", "C4B", ["PC", 4]],
            "PSPC":     ["PO4", "C5A", "C4B", ["PC", 4]], # PAPC with C4h and single bonds
            "PDPC":     ["PO4", "C5A", "C4B", ["PC", 4]], # PAPC with C1 and double bonds
            "DFPC":     ["PO4", "D4A", "D4B", ["PC", 6]],
            "SAPC":     ["PO4", "C4A", "C4B", ["PC", 6]], # DOPC with C1->C4h on last two tail beads
            "UNPC":     ["PO4", "D4A", "D4B", ["PC", 6]], # DFPC with C4h->C1 on last two tail beads
            "PAPE":     ["PO4", "C5A", "C4B", ["PE-PEp", 4]],
            "PRPE":     ["PO4", "D6A", "C4B", ["PE-PEp", 6]],
            "OAPE":     ["PO4", "C5A", "C4B", ["PE-PEp", 5]],
            "PAPS":     ["PO4", "C5A", "C4B", ["PS", 4]],
            "PAPA":     ["PO4", "C5A", "C4B", ["PA", 4]],
            "PAPG":     ["PO4", "C5A", "C4B", ["PG", 4]],
            "DAPC":     ["PO4", "C5A", "C5B", ["PC", 8]],
            "DAPE":     ["PO4", "C5A", "C5B", ["PE-PEp", 8]],
            "DAPS":     ["PO4", "C5A", "C5B", ["PS", 8]],
            "DAPA":     ["PO4", "C5A", "C5B", ["PA", 8]],
            "DAPG":     ["PO4", "C5A", "C5B", ["PG", 8]],
            "DLPC":     ["PO4", "C3A", "C3B", ["PC", 4]],
            "DLPG":     ["PO4", "C3A", "C3B", ["PG", 4]],
            "DPSM":     ["PO4", "C3A", "C4B", ["SM(PC)", 0]],
            "DOSM":     ["PO4", "C3A", "C4B", ["SM(PC)", 2]],
            "DISM":     ["PO4", "D3A", "C4B", ["SM(PC)", 4]],
            "DASM":     ["PO4", "D4A", "C5B", ["SM(PC)", 7]],
            "POSM":     ["PO4", "C3A", "C4B", ["SM(PC)", 1]],
            "PISM":     ["PO4", "C3A", "C4B", ["SM(PC)", 2]],
            "PASM":     ["PO4", "C3A", "C5B", ["SM(PC)", 4]],
            "DBSM":     ["PO4", "C4A", "C5B", ["SM(PC)", 0]], 
            "BNSM":     ["PO4", "C4A", "C6B", ["SM(PC)", 1]],
            "PNSM":     ["PO4", "C3A", "C6B", ["SM(PC)", 1]],
            "PXSM":     ["PO4", "C3A", "C6B", ["SM(PC)", 0]],           
            "OAME":     ["PO4", "C5A", "C4B", ["PE-PEp", 5]],
            "IAME":     ["PO4", "C5A", "C4B", ["PE-PEp", 6]],   
            "SAPI":     ["PO4", "C5A", "C4B", ["PI", 4]],
            "SAP2":     ["PO4", "C5A", "C4B", ["PI", 4]],
            "CHOL":     ["ROH", "C2"        , ["CHOL", -1]],              
            "AAD" :     ["COO", "C5A"       , ["PA", 4]],
            "STA" :     ["COO", "C4B"       , ["PA", 0]],
            "AADC":     ["COO", "C5A"       , ["PA" ,4]],
            "DIC8":     ["PO4", "C2A", "C2B", ["PI", 0]]
                }

tail_categories = {0:"0", 1:"1", 2:"2-3", 3:"2-3", 4:"4", 5:"5+"}

lipids = list(l_dict.keys())
solvent = ["W", "CL", "NA", "ION", "CA"]

def _traj_end_ns(tpr_path, xtc_paths, dt=1):
    """Return the end time of the trajectory in ns."""
    u = mda.Universe(tpr_path, *xtc_paths)
    n_frames = len(u.trajectory)
    if n_frames == 0:
        return 0
    last_frame_time_ps = u.trajectory[-1].time
    if last_frame_time_ps > 0:
        return last_frame_time_ps / 1000.0
    return max(0, (n_frames - 1) * dt)

def trajectory_paths(directory, xtc_files):
    return [os.path.join(directory, xtc_file) for xtc_file in xtc_files]

def initiate(dirs, TOP, GRO, XTC, start_frame, correction=False):
    indir = os.path.commonpath(dirs)
    lipid_names = []
    bulk_concentrations = {"upper": {}, "lower": {}, "total": {}}
    N_total = {"upper": 0.0, "lower": 0.0, "total": 0.0}
    protein = False
    start = False
    for D in dirs:
        switch = False
        read_header = False
        for line in open(os.path.join(D, TOP), "r"):
            # read in header to find which lipid is present in each leaflet
            if "INSANE!" in line:
                read_header = True
                header = line
                upper_lipids = [l for l in header.split(">")[1].split("=")[0].split(":") if l in lipids]
                lower_lipids = [l for l in header.split(">")[2].split("=")[0].split(":") if l in lipids]
                n_upper = len(upper_lipids)
                print("Upper leaflet lipids:", upper_lipids, "Number of upper leaflet lipids:", n_upper)
                print("Lower leaflet lipids:", lower_lipids, "Number of lower leaflet lipids:", len(lower_lipids))
            if "[ molecules ]" in line:
                switch = True
                continue
            if switch and read_header and not line.startswith(";"):
                if "Protein" in line:
                    protein = True
                    cnt = 0
                    continue
                if line.strip() == "":
                    continue
                print("Splitting lines:", line.split())
                L = line.split()[0]
                N = float(line.split()[1])
                if L in l_dict.keys():
                    leaflet = "upper" if cnt < n_upper else "lower"
                    if L not in lipid_names:
                        lipid_names.append(L)
                    if not correction:
                        bulk_concentrations["total"][L] = bulk_concentrations["total"].get(L, 0) + N
                        bulk_concentrations[leaflet][L] = bulk_concentrations[leaflet].get(L, 0) + N
                        N_total[leaflet] += N
                        N_total["total"] += N
                    else:
                        N = correct_composition(D, GRO, XTC, start_frame, L, leaflet)
                        bulk_concentrations["total"][L] = bulk_concentrations["total"].get(L,0) + N
                        bulk_concentrations[leaflet][L] = bulk_concentrations[leaflet].get(L,0) + N
                        N_total[leaflet] += N
                        N_total["total"] += N
                    cnt += 1
                        
                        
    # split the leaflets to take into account the asymmetric composition 
    for L in bulk_concentrations:
        bulk_concentrations[L] = {k: v/N_total[L] for k, v in bulk_concentrations[L].items()}
    
    assert np.isclose(sum(bulk_concentrations['total'].values()), 1.0), "Total bulk concentrations do not sum to 1.0"
    assert np.isclose(sum(bulk_concentrations['upper'].values()), 1.0), "Upper leaflet bulk concentrations do not sum to 1.0"
    assert np.isclose(sum(bulk_concentrations['lower'].values()), 1.0), "Lower leaflet bulk concentrations do not sum to 1.0"
    print("Total bulk concentrations:", bulk_concentrations["total"])
    print("Upper leaflet bulk concentrations:", bulk_concentrations["upper"])
    print("Lower leaflet bulk concentrations:", bulk_concentrations["lower"])
    return indir, lipid_names, bulk_concentrations, N_total, protein

def make_outdir(indir):
    outdir = os.path.join(indir, "densmap")
    if not os.path.exists(outdir):
        os.makedirs(outdir, exist_ok=True)
    return outdir

def select_frames(dirs, XTC, TPR, NDX, b, e, df, dt, outdir): 

    if b == 0:
        b+=10 # throw out first frame

    frames_dir = os.path.join(outdir, "frames")
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir)

    for i, D in enumerate(dirs):
        tpr_path = os.path.join(D, TPR)
        xtc_paths = trajectory_paths(D, XTC)
        e_eff = e if e is not None else _traj_end_ns(tpr_path, xtc_paths, dt)

        duration_ns = max(0, e_eff - b)    
        skipX = max(1, int((duration_ns/df))) if df>0 else 1 # select <n_prot_frames> evenly spaced frames to get protein coordinates from

        for trajectory_index, xtc_path in enumerate(xtc_paths):
            proc = run_logged_subprocess([ "gmx", "-quiet", "-nobackup", "trjconv",
                        "-f", xtc_path,
                        "-s", os.path.join(D, TPR),
                        "-n", os.path.join(D, NDX),
                        "-b", str(b*1000),
                        "-e", str(e_eff*1000),
                        "-skip", str(skipX),
                        "-sep",
                        "-o", os.path.join(frames_dir, f"frame_{i}_{trajectory_index}_.gro")],
                        input_text="System\n")

    return frames_dir

def make_densmap(dirs, GRO, TPR, XTC, b, e, lipid, l_dict, binsize, outdir, leaflet, frame_rate=1, split_leaflet=False):
    """
    frame_rate: saving rate in [ns]
    """
    datfile_list = []
    total_frames = 0 
    for i, D in enumerate(dirs):
        if split_leaflet:
            datfile = os.path.join(outdir, f"densmap_{lipid}_{leaflet}_leaflet_{str(i)}.dat")
        else:
            datfile = os.path.join(outdir, "densmap_"+lipid+"_"+str(i)+".dat")
    
        xtc_paths = trajectory_paths(D, XTC)
        # load traj and select atoms
        if split_leaflet:
            # make tpr for first frame
            first_frame_xtc = "first_frame.xtc"
            if not os.path.exists(os.path.join(D, first_frame_xtc)):
                proc = run_logged_subprocess(["gmx", "-quiet", "-nobackup", "trjconv",
                                    "-f", os.path.join(D, GRO),
                                    "-s", os.path.join(D, TPR),
                                    "-o", os.path.join(D, first_frame_xtc)], 
                                    input_text="System\n")
            traj = mda.Universe(os.path.join(D, TPR), os.path.join(D, first_frame_xtc), *xtc_paths) # concatenate the unequilibrated first frame
                                                                                                              # to the trajectory
            # average position of the midplane
            mid_z = []
            for ts in traj.trajectory[::10]:
                midplane = traj.select_atoms("resname POPC and (name C4A or name C4B)").positions[:,2] 
                mid_z.append(midplane)
            mid_z = np.mean(mid_z)
            #mid_z_std = np.std(midplane)
            
            if leaflet=="upper":
                HG_select = f"resname {lipid} and name {l_dict[lipid][0]} and prop z > {mid_z}"
            elif leaflet == "lower":
                HG_select = f"resname {lipid} and name {l_dict[lipid][0]} and prop z <= {mid_z}"
        else:
            traj = mda.Universe(os.path.join(D, TPR), *xtc_paths)
            HG_select = f"resname {lipid} and name {l_dict[lipid][0]}" # both leaflet    
        print(f"Lipid selection language is {HG_select}")
        selection = traj.select_atoms(HG_select, updating=False) ### DO NOT update selection!

        # find max box size and save x,y coordinates of selections
        x_size = []
        y_size = []
        positions =[]
        frame_start = int(math.floor(b/frame_rate))
        if e is None:
            frame_end = len(traj.trajectory)
        else:
            frame_end = int(math.floor(e/frame_rate))
        replica_frames = 0
        for ts in traj.trajectory[frame_start:frame_end]:
            replica_frames += 1
            x_size.append(ts.dimensions[0])
            y_size.append(ts.dimensions[1])
            coords = selection.positions[:, :2] # take x,y coordinates
            positions.append(coords)
        max_x = max(x_size)
        max_y = max(y_size)
        all_positions = np.vstack(positions)
        total_frames += replica_frames

        # prepare bins
        print(max_x, max_y)
        print(binsize)
        n_bins_x = int(max_x/(binsize*10))
        n_bins_y = int(max_y/(binsize*10))
        n_bins = (n_bins_x, n_bins_y)
        print(n_bins)
        xy_range = [[0, max_x], [0, max_y]]

        # create 2D histogram
        H, xedges, yedges = np.histogram2d( all_positions[:, 0],
                                            all_positions[:, 1],
                                            bins = n_bins,
                                            range = xy_range)
        probability_density, xedges, yedges = np.histogram2d( all_positions[:, 0],
                                                    all_positions[:, 1],
                                                    bins = n_bins,
                                                    range = xy_range, density=True)
        # add headers
        header_x = np.array([np.arange(H.shape[1])*binsize])
        H_tmp = np.vstack([header_x, H])

        header_y = np.array([np.append(0.0, np.arange(H.shape[0])*binsize)])
        H_final = np.hstack([header_y.T, H_tmp])
        
        total_data_point = len(H) ** 2
        # save file
        np.savetxt(datfile, H_final, delimiter="\t")

        datfile_list.append(datfile) # raw lipid count
    return datfile_list, total_data_point, total_frames, probability_density


LEAFLET_MIDPLANE_CACHE = {}


def get_leaflet_midplane(directory, GRO, TPR, XTC):
    cache_key = (directory, GRO, TPR, tuple(XTC))
    if cache_key in LEAFLET_MIDPLANE_CACHE:
        return LEAFLET_MIDPLANE_CACHE[cache_key]

    first_frame_xtc = "first_frame.xtc"
    first_frame_path = os.path.join(directory, first_frame_xtc)
    if not os.path.exists(first_frame_path):
        run_logged_subprocess(
            [
                "gmx", "-quiet", "-nobackup", "trjconv",
                "-f", os.path.join(directory, GRO),
                "-s", os.path.join(directory, TPR),
                "-o", first_frame_path,
            ],
            input_text="System\n",
        )

    traj = mda.Universe(
        os.path.join(directory, TPR),
        first_frame_path,
        *trajectory_paths(directory, XTC),
    )
    midplane_atoms = traj.select_atoms("resname POPC and (name C4A or name C4B)")
    total_z = 0.0
    atom_count = 0
    for ts in traj.trajectory[1:]:
        z_positions = midplane_atoms.positions[:, 2]
        total_z += z_positions.sum()
        atom_count += z_positions.size

    if atom_count == 0:
        raise ValueError(f"No POPC tail beads found for leaflet split in {directory}")

    midplane = total_z / atom_count
    LEAFLET_MIDPLANE_CACHE[cache_key] = midplane
    print(f"Cached leaflet midplane for {directory}: {midplane}")
    return midplane


def make_densmaps_one_pass(dirs, GRO, TPR, XTC, b, e, lipids_to_process,
                           l_dict, binsize, outdir, leaflet, frame_rate=1,
                           split_leaflet=False):
    """Build lipid maps and dynamic leaflet bulk composition in one trajectory pass."""
    datfiles_by_lipid = {lipid: [] for lipid in lipids_to_process}
    leaflet_counts = {lipid: 0 for lipid in lipids_to_process}
    total_frames = 0
    total_data_point = 0

    for replica_index, directory in enumerate(dirs):
        xtc_paths = trajectory_paths(directory, XTC)
        if split_leaflet:
            traj = mda.Universe(
                os.path.join(directory, TPR),
                os.path.join(directory, "first_frame.xtc"),
                *xtc_paths,
            )
            midplane_atoms = traj.select_atoms("resname POPC and (name C4A or name C4B)")
            if len(midplane_atoms) == 0:
                raise ValueError(f"No POPC tail beads found for leaflet split in {directory}")
            selections = {}
            for lipid in lipids_to_process:
                selection_language = f"resname {lipid} and name {l_dict[lipid][0]}"
                print(f"Lipid selection language is {selection_language}")
                selections[lipid] = traj.select_atoms(selection_language, updating=False)
        else:
            traj = mda.Universe(os.path.join(directory, TPR), *xtc_paths)
            selections = {}
            for lipid in lipids_to_process:
                selection_language = f"resname {lipid} and name {l_dict[lipid][0]}"
                print(f"Lipid selection language is {selection_language}")
                selections[lipid] = traj.select_atoms(selection_language, updating=False)

        frame_start = int(math.floor(b / frame_rate))
        frame_end = len(traj.trajectory) if e is None else int(math.floor(e / frame_rate))
        positions_by_lipid = {lipid: [] for lipid in lipids_to_process}
        x_sizes = []
        y_sizes = []
        replica_frames = 0

        for ts in traj.trajectory[frame_start:frame_end]:
            replica_frames += 1
            x_sizes.append(ts.dimensions[0])
            y_sizes.append(ts.dimensions[1])
            for lipid, selection in selections.items():
                positions = selection.positions
                if split_leaflet:
                    midplane = midplane_atoms.positions[:, 2].mean()
                    if leaflet == "upper":
                        positions = positions[positions[:, 2] > midplane]
                    else:
                        positions = positions[positions[:, 2] <= midplane]
                    leaflet_counts[lipid] += len(positions)
                positions_by_lipid[lipid].append(positions[:, :2])

        if replica_frames == 0:
            raise ValueError(f"No frames selected for {directory}; check --begin and --end")

        total_frames += replica_frames
        max_x = max(x_sizes)
        max_y = max(y_sizes)
        n_bins = (int(max_x / (binsize * 10)), int(max_y / (binsize * 10)))
        xy_range = [[0, max_x], [0, max_y]]
        print(f"Replica {replica_index}: {replica_frames} frames, bins {n_bins}")

        for lipid, positions in positions_by_lipid.items():
            nonempty_positions = [coordinates for coordinates in positions if len(coordinates) > 0]
            all_positions = (
                np.vstack(nonempty_positions)
                if nonempty_positions
                else np.empty((0, 2))
            )
            histogram, _, _ = np.histogram2d(
                all_positions[:, 0], all_positions[:, 1], bins=n_bins, range=xy_range
            )
            header_x = np.array([np.arange(histogram.shape[1]) * binsize])
            histogram_with_x = np.vstack([header_x, histogram])
            header_y = np.array([np.append(0.0, np.arange(histogram.shape[0]) * binsize)])
            output_data = np.hstack([header_y.T, histogram_with_x])
            if split_leaflet:
                datfile = os.path.join(
                    outdir, f"densmap_{lipid}_{leaflet}_leaflet_{replica_index}.dat"
                )
            else:
                datfile = os.path.join(outdir, f"densmap_{lipid}_{replica_index}.dat")
            np.savetxt(datfile, output_data, delimiter="\t")
            datfiles_by_lipid[lipid].append(datfile)
            total_data_point = len(histogram) ** 2

    densmap_results = {
        lipid: (datfiles_by_lipid[lipid], total_data_point, total_frames)
        for lipid in lipids_to_process
    }
    if not split_leaflet:
        return densmap_results, None, None

    total_leaflet_hits = sum(leaflet_counts.values())
    if total_leaflet_hits == 0:
        raise ValueError(f"No lipid headgroups assigned to the {leaflet} leaflet")
    dynamic_bulk_concentrations = {
        lipid: count / total_leaflet_hits for lipid, count in leaflet_counts.items()
    }
    dynamic_leaflet_total = total_leaflet_hits / total_frames
    print(f"Dynamic {leaflet} leaflet bulk concentrations: {dynamic_bulk_concentrations}")
    print(f"Dynamic {leaflet} leaflet mean lipid count per frame: {dynamic_leaflet_total}")
    return densmap_results, dynamic_bulk_concentrations, dynamic_leaflet_total

def protein_shape(FRAMES_DIR, vdw_radii, protein, outdir, binsize, r_full):

    if protein:
        z_lip = []
        for subdir, dirs, files in os.walk(FRAMES_DIR):
            for file in files:
                if file.endswith(".gro"):
                    for i, line in enumerate(open(os.path.join(FRAMES_DIR, file), "r")):
                        if line and i > 1 and len(line.split())>3:
                            if line[5:9].strip() in lipids:
                                z_lip.append(float(line.split()[-1])*10)
        z_av = np.mean(z_lip)

    prot_shape = {}

    for leaflet in ["upper", "lower"]:
        if protein:
            x_prot = []
            y_prot = []
            res_names = []
            atom_names = []
            for subdir, dirs, files in os.walk(FRAMES_DIR):
                for file in files:
                    if file.endswith(".gro"):
                        for i, line in enumerate(open(os.path.join(FRAMES_DIR, file), "r")):
                            if line and i > 1 and len(line.split())>3:
                                res = line[5:9].strip()
                                if res not in lipids+solvent:
                            
                                    x = float(line.split()[-3])*10
                                    y = float(line.split()[-2])*10
                                    z = float(line.split()[-1])*10
                                    if leaflet == "upper": # skip atoms outside of upper leaflet
                                        if z <= z_av:
                                            continue
                                        elif z >= (z_av+10):
                                            continue 
                                    elif leaflet == "lower": # skip atoms outside of lower leaflet 
                                        if z >= z_av:
                                            continue
                                        elif z <= (z_av-10):
                                            continue  
                                    atom = line[12:15].strip()
                                    x_prot.append(x)
                                    y_prot.append(y)
                                    res_names.append(res)
                                    atom_names.append(atom)       

            X_center = np.mean(x_prot)
            Y_center = np.mean(y_prot)
            print("center", X_center, Y_center)
            R_center = np.sqrt(X_center**2 + Y_center**2)

            coordinates = []
            for i in range(len(x_prot)):
                X = x_prot[i]
                Y = y_prot[i]
                R = res_names[i]
                A = atom_names[i]
                VDW = vdw_radii[R][A]*10 # angstrom
                for alpha in np.linspace(0, 2*np.pi,6): # draw points in a circle around the atom center (r=vdw)
                    X_vdw = X + VDW*np.cos(alpha)
                    Y_vdw = Y + VDW*np.sin(alpha)
                    coordinates.append([X_vdw,Y_vdw])
            print(len(coordinates))

            # reduce number of points by binning
            prot_binsize = 1 # angstrom
            Xmax = 2*(R_center/np.sqrt(2))
            prot_n_bins = int(np.ceil(Xmax/prot_binsize))
            prot_data = np.zeros((prot_n_bins, prot_n_bins))
            coordinates_binned = []
            for p in coordinates:
                X = p[0]
                Y = p[1]
                if 0 <= X <= Xmax and 0 <= Y <= Xmax: # if it fits in the box
                    for X_i, x_low in enumerate(np.arange(0, (prot_n_bins+1)*prot_binsize, prot_binsize)):
                        if x_low <= X < x_low+prot_binsize:
                            Xbin = X_i
                            Xbin_center = x_low + prot_binsize/2
                            break
                    for Y_i, y_low in enumerate(np.arange(0, (prot_n_bins+1)*prot_binsize, prot_binsize)):
                        if y_low <= Y < y_low+prot_binsize:
                            Ybin = Y_i
                            Ybin_center = y_low + prot_binsize/2
                            break
                    if prot_data[Xbin, Ybin] == 0: # previously empty bin
                        prot_data[Xbin, Ybin] = 1
                        coordinates_binned.append([Xbin_center-X_center, Ybin_center-Y_center])
            print(len(coordinates_binned))

            plt.scatter([c[0] for c in coordinates_binned], [c[1] for c in coordinates_binned])
            plt.savefig(os.path.join(outdir, "prot_shape_"+leaflet+".png"),dpi=300)
            plt.clf()

            # convert to bins
            coordinates_binned = (np.array(coordinates_binned)+[r_full, r_full])/(binsize*10)
            print("coordinate shape for hull:", coordinates_binned.shape)

            # protein outline
            #coordinates = np.array(coordinates_binned)
            hull = ConcaveHull(coordinates_binned, 3).calculate()
            prot_shape.update({leaflet: hull})

        else:
            prot_shape.update({leaflet: None})

    return prot_shape

def read_data(outdir, datfile_list, binsize, r_full, lipid, leaflet=None):
    
    """ 
    Parse output from 2D histogram:
    First row and first column corresponds to x, y coordinates
    The rest of entries are lipid count at (x,y)
    """

    data_list = []
    for datfile in datfile_list:
        data = []
        for i, line in enumerate(open(datfile, "r")):
            if i > 0:
                line = line.strip("\n")
                row = line.split("\t")[:-1]
                if row and row[-1] == '':
                    row = row[:-1]

                row_clean = []
                for c in row:
                    try:
                        row_clean.append(float(c))
                    except ValueError:
                        row_clean.append(float(0.0))
                data.append(row_clean[1:]) # skip first row
        
        data = np.array(data)
        data_list.append(data)

    # prepare final canvas shape
    centers = [(m.shape[0]//2, m.shape[1]//2) for m in data_list]
    up = max(center[0] for center in centers)
    down = max(m.shape[0] - center[0] for m, center in zip(data_list, centers))
    left = max(center[1] for center in centers)
    right = max(m.shape[1] - center[1] for m, center in zip(data_list, centers))
    total_rows = up + down
    total_cols = left + right
    canvas_shape = (total_rows, total_cols)
    result = np.zeros(canvas_shape)

    for data in data_list:
        rows, cols = data.shape
        orig_rows, orig_cols = canvas_shape

        # Center of current matrix
        center_r, center_c = rows // 2, cols // 2

        # Target center (origin of the canvas)
        target_r, target_c = orig_rows // 2, orig_cols // 2

        # Calculate padding
        pad_top = target_r - center_r
        pad_left = target_c - center_c
        pad_bottom = orig_rows - (pad_top + rows)
        pad_right = orig_cols - (pad_left + cols)

        # Ensure non-negative padding
        pad = ((max(0, pad_top), max(0, pad_bottom)),
            (max(0, pad_left), max(0, pad_right)))

        padded_matrix = np.pad(data, pad, mode='constant', constant_values=0)   
        result += padded_matrix

    # trim edges
    result = result.T
    half_bins = int(np.ceil(r_full/(binsize*10)))
    cy, cx = result.shape[0]//2, result.shape[1]//2
    y0, y1 = cy - half_bins, cy + half_bins
    x0, x1 = cx - half_bins, cx + half_bins

    if y0 < 0 or y1 > result.shape[0] or x0 < 0 or x1 > result.shape[1]:
        raise ValueError(
           f"Requested r_full={r_full} A exceeds available map size {result.shape} "
            f"for binsize={binsize} nm. Reduce --radius_full or increase sampled box.")
    full_densmap = result[y0:y1, x0:x1]

    # Generate X, Y coordinates
    rows, cols = full_densmap.shape
    center_x = cols // 2
    center_y = rows // 2

    x_coords = (np.arange(cols) - center_x) * binsize * 10
    y_coords = (np.arange(rows) - center_y) * binsize * 10

    # Create a combined list of X, Y, density
    densmap_with_coords = []
    for i, y in enumerate(y_coords):
        for j, x in enumerate(x_coords):
            densmap_with_coords.append((x, y, full_densmap[i, j]))
    densmap_with_coords = np.array(densmap_with_coords)

    X = densmap_with_coords[:,0]
    Y = densmap_with_coords[:,1]
    Z = densmap_with_coords[:,2]
    
    if leaflet is not None:
        np.savetxt(os.path.join(outdir, f"{lipid}_full_densmap_{leaflet}_leaflet.dat"), full_densmap, delimiter="\t")
    else:
        np.savetxt(os.path.join(outdir, f"{lipid}_full_densmap.dat"), full_densmap, delimiter="\t")

    return full_densmap, X, Y, Z


def make_plot(densmap, protein, polygon, ticks, rfull, rzoom, binsize, outdir, lipid, \
              vmin, vmax, cmap_offset, cmap_center, cmap_label, cmap_log=False, face=False, \
              leaflet=None, interpolation="none", plot_occupancy=False, low_occupancy_grid=None):
    
    s_x, s_y = densmap.shape
    low_occupancy_overlay = None
    if plot_occupancy and low_occupancy_grid is not None:
        x_low, y_low = low_occupancy_grid
        low_occupancy_overlay = np.zeros(densmap.shape, dtype=float)
        low_occupancy_overlay[x_low, y_low] = 1.0
        low_occupancy_overlay = np.ma.masked_equal(low_occupancy_overlay, 0.0)

    fig = plt.figure(figsize=(5,4))
    ax = fig.add_subplot(111)
    if cmap_log:
        if vmin == 0 or vmax == 0:
            print("ERROR: vmin or vmax value (0) not compatible with logarithmic scale")
            sys.exit()
        p = [np.log(vmin), np.log(cmap_center-cmap_offset), np.log(cmap_center+cmap_offset), np.log(vmax)]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
    
        cmap = LinearSegmentedColormap.from_list('occupancy_base',
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, norm="log", interpolation=interpolation)
    else:
        cmap = LinearSegmentedColormap(
            'white_to_red',
            {
                'red': ((0.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
                'green': ((0.0, 1.0, 1.0), (1.0, 0.0, 0.0)),
                'blue': ((0.0, 1.0, 1.0), (1.0, 0.0, 0.0)),
            },
        )
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interpolation)
    if low_occupancy_overlay is not None:
        ax.imshow(
            low_occupancy_overlay,
            cmap=ListedColormap(["#666666"]),
            interpolation="none",
            zorder=2,
            alpha=0.75,
            vmin=0,
            vmax=1,
        )
        cbar = plt.colorbar(data)
        cbar.set_label(cmap_label)
        #cbar.ax.axhline(cmap_center, color='black', linestyle='-', linewidth=2)

    if protein:
        #fig2, ax2 = plt.subplots()
        # Transform polygon coordinates to match densmap
        #transformed_polygon = polygon.copy()
        #transformed_polygon[:, 0] = (polygon[:, 0]) - (s_x / 2)
        #transformed_polygon[:, 1] = (polygon[:, 1]) - (s_y / 2)
        #print(f"ShapeX: {s_x}, shapey: {s_y}")
        #ax2.plot(transformed_polygon[:, 0], transformed_polygon[:, 1], color="black")
        plt.plot(polygon[:, 0], polygon[:, 1], color="black")
        if face:
            ax.add_patch(matplotlib.patches.Polygon(polygon, facecolor="gray"))
        else:
            ax.add_patch(matplotlib.patches.Polygon(polygon, facecolor="none"))
        #plt.savefig(os.path.join(outdir, "POYLGON.png"),dpi=300)
        #plt.close(fig2)
    else:
        pore_radius = 50
        pore_circ1 = plt.Circle((0, 0), radius=pore_radius, facecolor="none", edgecolor="black")
        ax.add_artist(pore_circ1)
    plt.xlabel("x ($\AA$)")
    plt.ylabel("y ($\AA$)")
    plt.xlim([((-rfull/(binsize*10))+s_x/2), ((rfull/(binsize*10))+s_x/2)])
    plt.ylim([((-rfull/(binsize*10))+s_y/2), ((rfull/(binsize*10))+s_y/2)])
    plt.xticks([0, s_x/2, s_x], ticks)
    plt.yticks([0, s_y/2, s_y], ticks)
    if leaflet is not None:
        plt.savefig(os.path.join(outdir, f"densmap_{lipid}_{leaflet}_leaflet.png"),dpi=300)
    else:
        plt.savefig(os.path.join(outdir, f"densmap_{lipid}.png"),dpi=300)
    plt.clf()

    # zoomed
    fig = plt.figure(figsize=(4,4))
    ax = fig.add_subplot(111)
    if cmap_log:
        if vmin == 0 or vmax == 0:
            print("ERROR: vmin or vmax value (0) not compatible with logarithmic scale")
            sys.exit()
        p = [np.log(vmin), np.log(cmap_center-cmap_offset), np.log(cmap_center+cmap_offset), np.log(vmax)]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        cmap = LinearSegmentedColormap.from_list('map_white', 
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, norm="log", interpolation=interpolation)
        
    else:
        p = [vmin, cmap_center-cmap_offset, cmap_center+cmap_offset, vmax]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        #cmap = LinearSegmentedColormap.from_list('map_white', 
        #        list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        center_norm = (cmap_center - vmin) / (vmax - vmin)
        cmap = LinearSegmentedColormap(
            'white_to_red',
            {
                'red': ((0.0, 1.0, 1.0), (1.0, 1.0, 1.0)),
                'green': ((0.0, 1.0, 1.0), (1.0, 0.0, 0.0)),
                'blue': ((0.0, 1.0, 1.0), (1.0, 0.0, 0.0)),
            },
        )
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interpolation)
    if low_occupancy_overlay is not None:
        ax.imshow(
            low_occupancy_overlay,
            cmap=ListedColormap(["#666666"]),
            interpolation="none",
            zorder=2,
            alpha=0.75,
            vmin=0,
            vmax=1,
        )
    if protein:
        plt.plot(polygon[:, 0], polygon[:, 1], color="black")
        ax.add_patch(matplotlib.patches.Polygon(polygon, facecolor="none"))
    else:
        pore_radius = 50
        pore_circ1 = plt.Circle((0, 0), radius=pore_radius, facecolor="none", edgecolor="black")
        ax.add_artist(pore_circ1)
    plt.xlim([((-rzoom/(binsize*10))+s_x/2), ((rzoom/(binsize*10))+s_x/2)])
    plt.ylim([((-rzoom/(binsize*10))+s_y/2), ((rzoom/(binsize*10))+s_y/2)])
    plt.tick_params(
        which='both',
        bottom=False,
        left=False,
        labelbottom=False,
        labelleft=False)
    plt.axis("off")
    plt.tight_layout()
    if leaflet is not None:
        plt.savefig(os.path.join(outdir, f"densmap_{lipid}_{leaflet}_leaflet_zoom.png"),dpi=300)
    else:
        plt.savefig(os.path.join(outdir, "densmap_"+lipid+"_zoom.png"),dpi=300)
    plt.clf()

def make_diff_plot(x, y, z, protein, polygon, ticks, outdir, lipid, vmin, vmax, cmap_label):
    
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    cmap = plt.get_cmap("PRGn")

    xsize = max(ticks)*2 + 10
    ysize = max(ticks)*2 + 10
    
    fig = plt.figure(figsize=(5,4))
    
    ax = fig.add_subplot(111)
    data = plt.scatter(x, y, c=z, cmap="PRGn", marker="s", norm=norm)
    cbar = plt.colorbar(data)
    cbar.set_label(cmap_label)
    #cbar.ax.axhline(cmap_center, color='black', linestyle='-', linewidth=2)
    
    if protein:
        plt.plot(polygon[:, 0], polygon[:, 1], color="black")
        ax.add_patch(matplotlib.patches.Polygon(polygon, facecolor="none"))
    else:
        pore_radius = 50
        pore_circ1 = plt.Circle((0, 0), radius=pore_radius, facecolor="none", edgecolor="black")
        ax.add_artist(pore_circ1)

    plt.xlabel("x ($\AA$)")
    plt.ylabel("y ($\AA$)")
    plt.xlim([-(xsize/2), xsize/2])
    plt.ylim([-(ysize/2), ysize/2])
    plt.xticks(ticks)
    plt.yticks(ticks)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "diff_densmap_"+lipid+".png"))
    plt.savefig(os.path.join(outdir, "diff_densmap_"+lipid+".pdf"))
    plt.close(fig)


def make_circle_plot(densmap, protein, polygon, ticks, rfull, rzoom, binsize, outdir, lipid, \
                    vmin, vmax, cmap_offset, cmap_center, cmap_label, cmap_log=False, interpolation="gaussian", \
                    plot_occupancy=False, low_occupancy_grid=None, leaflet=None):

    s_x, s_y = densmap.shape
    low_occupancy_overlay = None
    if plot_occupancy and low_occupancy_grid is not None:
        x_low, y_low = low_occupancy_grid
        low_occupancy_overlay = np.zeros(densmap.shape, dtype=float)
        low_occupancy_overlay[x_low, y_low] = 1.0
        low_occupancy_overlay = np.ma.masked_equal(low_occupancy_overlay, 0.0)

    # PDF
    fig = plt.figure(figsize=(5,4))
    ax = fig.add_subplot(111)
    if cmap_log:
        if vmin == 0 or vmax == 0:
            print("ERROR: vmin or vmax value (0) not compatible with logarithmic scale")
            sys.exit()
        p = [np.log(vmin), np.log(cmap_center-cmap_offset), np.log(cmap_center+cmap_offset), np.log(vmax)]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        cmap = LinearSegmentedColormap.from_list('map_white', 
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, norm="log", interpolation=interpolation)
    
    else:
        p = [vmin, cmap_center-cmap_offset, cmap_center+cmap_offset, vmax]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        cmap = LinearSegmentedColormap.from_list('map_white', 
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interpolation)
    occupancy_image = None
    if low_occupancy_overlay is not None:
        occupancy_image = ax.imshow(
            low_occupancy_overlay,
            cmap=ListedColormap(["#666666"]),
            interpolation="none",
            zorder=2,
            alpha=0.75,
            vmin=0,
            vmax=1,
        )
    ax.add_artist(data)

    cbar = plt.colorbar(data)
    cbar.set_label(cmap_label)

    if protein:
        plt.plot(polygon[:, 0], polygon[:, 1], color="black")
        ax.add_patch(matplotlib.patches.Polygon(polygon, facecolor="none"))
    else:
        pore_radius = 50
        pore_circ1 = plt.Circle((s_x/2, s_y/2), radius=pore_radius/(binsize*10), facecolor="gray", edgecolor="black")
        ax.add_artist(pore_circ1)

    # circle
    circ = plt.Circle((s_x/2, s_y/2), radius=max(ticks)/(binsize*10), fill=False)
    ax.add_artist(circ)
    data.set_clip_path(circ)
    if occupancy_image is not None:
        occupancy_image.set_clip_path(circ)

    bg_circ1 = plt.Circle((s_x/2, s_y/2), radius=max(ticks)/(binsize*10), facecolor="gray", zorder=-10)
    ax.add_artist(bg_circ1)

    plt.xlabel("x ($\AA$)")
    plt.ylabel("y ($\AA$)")
    plt.xlim([((-rfull/(binsize*10))+s_x/2), ((rfull/(binsize*10))+s_x/2)])
    plt.ylim([((-rfull/(binsize*10))+s_y/2), ((rfull/(binsize*10))+s_y/2)])
    plt.axis("off")
    plt.tight_layout()
    if leaflet is not None:
        plt.savefig(os.path.join(outdir, f"densmap_{lipid}_circle_{leaflet}_leaflet.pdf"), transparent=True)
    else:
        plt.savefig(os.path.join(outdir, "densmap_"+lipid+"_circle.pdf"), transparent=True)
    plt.clf()

    # PNG
    fig = plt.figure(figsize=(4,4))
    ax = fig.add_subplot(111)
    if cmap_log:
        if vmin == 0 or vmax == 0:
            print("ERROR: vmin or vmax value (0) not compatible with logarithmic scale")
            sys.exit()
        p = [np.log(vmin), np.log(cmap_center-cmap_offset), np.log(cmap_center+cmap_offset), np.log(vmax)]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        cmap = LinearSegmentedColormap.from_list('map_white', 
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, norm="log", interpolation=interpolation)
    else:
        p = [vmin, cmap_center-cmap_offset, cmap_center+cmap_offset, vmax]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        cmap = LinearSegmentedColormap.from_list('map_white', 
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interpolation)
    occupancy_image = None
    if low_occupancy_overlay is not None:
        occupancy_image = ax.imshow(
            low_occupancy_overlay,
            cmap=ListedColormap(["#666666"]),
            interpolation="none",
            zorder=2,
            alpha=0.75,
            vmin=0,
            vmax=1,
        )
    ax.add_artist(data)

    if protein:
        plt.plot(polygon[:, 0], polygon[:, 1], color="black")
        ax.add_patch(matplotlib.patches.Polygon(polygon, facecolor="gray"))
    else:
        pore_radius = 50
        pore_circ1 = plt.Circle((s_x/2, s_y/2), radius=pore_radius/(binsize*10), facecolor="gray", edgecolor="black")
        ax.add_artist(pore_circ1)

    # circle
    circ = plt.Circle((s_x/2, s_y/2), radius=max(ticks)/(binsize*10), fill=False)
    ax.add_artist(circ)
    data.set_clip_path(circ)
    if occupancy_image is not None:
        occupancy_image.set_clip_path(circ)

    bg_circ1 = plt.Circle((s_x/2, s_y/2), radius=max(ticks)/(binsize*10), facecolor="gray", zorder=-10)
    ax.add_artist(bg_circ1)

    plt.xlim([((-rfull/(binsize*10))+s_x/2), ((rfull/(binsize*10))+s_x/2)])
    plt.ylim([((-rfull/(binsize*10))+s_y/2), ((rfull/(binsize*10))+s_y/2)])
    plt.tick_params(
        which='both',
        bottom=False,
        left=False,
        labelbottom=False,
        labelleft=False)
    plt.axis("off")
    plt.tight_layout()
    if leaflet is not None:
        plt.savefig(os.path.join(outdir, f"densmap_{lipid}_circle_{leaflet}_leaflet.png"), transparent=True)
    else:
        plt.savefig(os.path.join(outdir, "densmap_"+lipid+"_circle.png"), transparent=True)
    plt.clf()



    ##########################################
    ###### ZOOMED ############################
    ##########################################

    R = rzoom
    fig = plt.figure(figsize=(4,4))
    ax = fig.add_subplot(111)
    if cmap_log:
        if vmin == 0 or vmax == 0:
            print("ERROR: vmin or vmax value (0) not compatible with logarithmic scale")
            sys.exit()
        p = [np.log(vmin), np.log(cmap_center-cmap_offset), np.log(cmap_center+cmap_offset), np.log(vmax)]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        cmap = LinearSegmentedColormap.from_list('map_white', 
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, norm="log", interpolation=interpolation)
    else:
        p = [vmin, cmap_center-cmap_offset, cmap_center+cmap_offset, vmax]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        cmap = LinearSegmentedColormap.from_list('map_white', 
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interpolation)
    occupancy_image = None
    if low_occupancy_overlay is not None:
        occupancy_image = ax.imshow(
            low_occupancy_overlay,
            cmap=ListedColormap(["#666666"]),
            interpolation="none",
            zorder=2,
            alpha=0.75,
            vmin=0,
            vmax=1,
        )
    ax.add_artist(data)

    if protein:
        plt.plot(polygon[:, 0], polygon[:, 1], color="black")
        ax.add_patch(matplotlib.patches.Polygon(polygon, facecolor="gray"))
    else:
        pore_radius = 50
        pore_circ1 = plt.Circle((s_x/2, s_y/2), radius=pore_radius/(binsize*10), facecolor="gray", edgecolor="black")
        ax.add_artist(pore_circ1)

    # circle
    #circ = patches.Circle((0, 0), radius=max(ticks), facecolor="none")
    # circ = plt.Circle((x_av, y_av), radius=R, fill=False)
    circ = plt.Circle((s_x/2, s_y/2), radius=R/(binsize*10), fill=False)
    ax.add_artist(circ)
    data.set_clip_path(circ)
    if occupancy_image is not None:
        occupancy_image.set_clip_path(circ)

    bg_circ1 = plt.Circle((s_x/2, s_y/2), radius=R/(binsize*10), facecolor="gray", zorder=-10)
    ax.add_artist(bg_circ1)

    plt.xlim([((-rzoom/(binsize*10))+s_x/2), ((rzoom/(binsize*10))+s_x/2)])
    plt.ylim([((-rzoom/(binsize*10))+s_y/2), ((rzoom/(binsize*10))+s_y/2)])
    plt.tick_params(
        which='both',
        bottom=False,
        left=False,
        labelbottom=False,
        labelleft=False)
    plt.axis("off")
    plt.tight_layout()
    if leaflet is not None:
        plt.savefig(os.path.join(outdir, f"densmap_{lipid}_circle_zoom_{leaflet}_leaflet.pdf"), transparent=True)
    else:
        plt.savefig(os.path.join(outdir, "densmap_"+lipid+"_circle_zoom.pdf"), transparent=True)
    plt.clf()


    # PDF colorbar
    fig = plt.figure(figsize=(5,4))
    ax = fig.add_subplot(111)
    #ax.set_facecolor("gray")
    if cmap_log:
        if vmin == 0 or vmax == 0:
            print("ERROR: vmin or vmax value (0) not compatible with logarithmic scale")
            sys.exit()
        p = [np.log(vmin), np.log(cmap_center-cmap_offset), np.log(cmap_center+cmap_offset), np.log(vmax)]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        cmap = LinearSegmentedColormap.from_list('map_white', 
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, norm="log", interpolation=interpolation)
    else:
        p = [vmin, cmap_center-cmap_offset, cmap_center+cmap_offset, vmax]
        f = lambda x: np.interp(x, p, [0, 0.5, 0.5, 1])
        cmap = LinearSegmentedColormap.from_list('map_white', 
                list(zip(np.linspace(0,1), cm.PiYG(f(np.linspace(min(p), max(p)))))))
        data = plt.imshow(densmap, cmap=cmap, vmin=vmin, vmax=vmax, interpolation=interpolation)
    ax.add_artist(data)
    cbar = plt.colorbar(data)
    cbar.set_label(cmap_label)
    plt.xlim([((-rzoom/(binsize*10))+s_x/2), ((rzoom/(binsize*10))+s_x/2)])
    plt.ylim([((-rzoom/(binsize*10))+s_y/2), ((rzoom/(binsize*10))+s_y/2)])
    plt.axis("off")
    plt.tight_layout()
    if leaflet is not None:
        colorbar_name = f"colorbar_{lipid}_{leaflet}_leaflet"
    else:
        colorbar_name = f"colorbar_{lipid}"
    plt.savefig(os.path.join(outdir, f"{colorbar_name}.svg"))
    plt.savefig(os.path.join(outdir, f"{colorbar_name}.pdf"))
    plt.clf()

#def get_second_level_set(x, y, z, prot_polygon, outdir):
#    x = np.array(x)
#    y = np.array(y)
#    z = np.array(z)
#    
#    threshold = np.percentile(z, 25) # AAD
#    zrdf = z[z < threshold]
#    xrdf = x[z < threshold]
#    yrdf = y[z < threshold]
#    
#    # symmetrize 
#    rdf_pts = np.stack((xrdf, yrdf), axis=1)
#    rdf_sym_pts = np.stack((-xrdf, -yrdf), axis=1)
#    
#    all_pts = np.vstack((rdf_pts, rdf_sym_pts))
#    union = np.unique(all_pts, axis=0)
#
#    second_contour1 = []
#    second_contour2 = []
#    prepped = prep(prot_polygon)
#    for xi, yi in all_pts:
#        test_pt = Point(xi, yi)
#        if prepped.contains(test_pt):
#            if yi < 20 and yi > -23:
#                second_contour1.append((xi, yi))
#                second_contour2.append((-xi, -yi))
#
#    #second_contour = np.squeeze(np.unique(np.vstack((second_contour1, second_contour2)), axis=0))
#    second_contour = np.squeeze(np.array(second_contour1))
#    print(f"second contour shape: {second_contour.shape}")
#    
#    hull = ConcaveHull(second_contour, 3).calculate()
#    polygon_hull = Polygon(hull)
#    print(f"polygon_hull, {polygon_hull}")
#    x_hull, y_hull = polygon_hull.exterior.xy
#    x_prot, y_prot = prot_polygon.exterior.xy
#    
#    fig, ax = plt.subplots()
#    ax.plot(x_prot, y_prot, c='r')
#    ax.plot(x_hull, y_hull, c='blue')
#    ax.scatter(second_contour[:,0], second_contour[:,1])
#    plt.savefig(os.path.join(outdir, "second_polygon.png"))
#
#    return(polygon_hull)

def transform_polygon(polygon, rfull, binsize, densmap):
    s_x, s_y = densmap.shape
    x_min = ((-rfull / (binsize * 10)) + s_x / 2)
    x_max = ((rfull / (binsize * 10)) + s_x / 2)
    y_min = ((-rfull / (binsize * 10)) + s_y / 2)
    y_max = ((rfull / (binsize * 10)) + s_y / 2)

    x_orig = polygon[:,0]
    y_orig = polygon[:,1]

    x_new = (x_orig - x_min) / (x_max - x_min) * (rfull - (-rfull)) + (-rfull)
    y_new = (y_orig - y_min) / (y_max - y_min) * (rfull - (-rfull)) + (-rfull)

    transformed_polygon = np.stack((x_new, y_new)).T
    
    return(transformed_polygon)


def get_level_sets(polygon, lipid, outdir, D, N=20, leaflet=None):
    """
    Purpose:
        Draw concentric rings around a given protein contour.
    polygon, second_contour are both geometric objects.
    """
    
    polygon = Polygon(polygon)
    print(f"Protein area: {polygon.area}")

    # Draw offsets
    fig, ax = plt.subplots()
    x,y = polygon.exterior.xy
    ax.plot(x,y,'k-',label="original")
    rings = []
    areas = []
    prev = polygon
    for i in range(N):
        buf = prev.buffer(D, resolution=1000, join_style="round")
        # resolution=64 → circle approx has 64 segments per quadrant
        # join_style=2 → round joins; 1=miter, 3=bevel
        xb,yb = buf.exterior.xy
        # difference between the buffered polygon and previous polygon is the ring
        rings.append(buf.difference(prev))
        ax.plot(xb,yb,label=f"d={D}")
        prev = buf
    plt.legend()

    # Every data point inside protein is assigned to ring0
    ring0 = Polygon(polygon)
    rings.insert(0, ring0)
    for i, ring in enumerate(rings):
        polygon_area = ring.area
        print(f"Ring{i} area: {polygon_area} A^2")
        areas.append(polygon_area)

    # Save data and plots
    if leaflet is not None:
        np.save(os.path.join(outdir, f"{lipid}_area_list_{leaflet}_leaflet.npy"), areas)
    else:
        np.save(os.path.join(outdir, f"{lipid}_area_list_both_leaflet.npy"), areas)
    plt.close(fig)

    return rings

def point_assignment_test(xc, yc, densmap, polygon, outdir, D, N):

    polygon = Polygon(polygon)
    rings = []
    pts_in_ring = defaultdict(list)
    s_x, s_y = densmap.shape
    #polygon = affinity.translate(Polygon(polygon), xoff=-s_x/2, yoff=-s_y/2)

    prev = polygon
    # draw offsets
    for i in range(N):
        buf = prev.buffer(D, resolution=1000, join_style="round")
        # resolution=64 → circle approx has 64 segments per quadrant
        # join_style=2 → round joins; 1=miter, 3=bevel
        xb,yb = buf.exterior.xy

        # difference between the buffered polygon and previous polygon is the ring
        rings.append(buf.difference(prev))
        prev = buf

    ring0 = Polygon(polygon)
    rings.insert(0, ring0)

    prepped = [prep(r) for r in rings]
    for x, y in zip(xc, yc):
        pt = Point(x, y)
        for i, test_pt in enumerate(prepped):
            if test_pt.contains(pt):
                pts_in_ring[i].append(pt)
                break # only assign the point and density to the first matching ring
    
    # plotting
    cmap = cm.get_cmap('tab20', len(rings))
    fig, ax = plt.subplots()
    x0, y0 = polygon.exterior.xy
    ax.plot(x0,y0,'k-',label="original") # original polygon
    for i, ring in enumerate(rings):
        xr, yr = ring.exterior.xy
        ax.plot(xr,yr, color=cmap(i), label=f"ring{i+1}")

    for i in range(len(rings)):
        pts = pts_in_ring.get(i,[])
        if not pts: # empty
            continue
        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        ax.scatter(xs, ys,
                c=[cmap(i)]*len(xs),
                s=5,
                )

    plt.savefig(os.path.join(outdir, "polygon_and_pts.png"), dpi=300)
    plt.close(fig)
    return rings

def density_by_rings(rings, xc, yc, z, \
                     box_x, box_y, \
                     outdir, b, e, \
                     lipid, bulk_concentrations, N_total, \
                     total_frames, \
                     binsize, D, N=20, leaflet=None, valid_mask=None):
    
    """
    Per leaflet level calculation since ring is defined based on either upper protein shape or lower protein shape.
    Parameters:
    -----------------
    rings: list of shapely Polygon objects representing the rings around the protein (either upper or lower leaflet).
    xc: array of x coordinates of points.
    yc: array of y coordinates of points.
    z: array of lipid counts at grid (x, y).
    box_x: size of the box in the x direction.
    box_y: size of the box in the y direction.
    outdir: directory to save the output plots.
    lipid: name of the lipid species.
    binsize: size of the bins used in the density calculation.
    bulk_concentrations: dictionary containing bulk concentrations of lipids.
    D: distance increment for the rings.
    N: number of rings.
    leaflet: specify which leaflet to consider (optional).

    """
    prepped = [prep(r) for r in rings]
    pts_in_ring = defaultdict(list)
    den_in_ring = defaultdict(list)
    valid_cells_in_ring = defaultdict(int)

    if valid_mask is None:
        valid_mask = np.ones(len(z), dtype=bool)
    if len(valid_mask) != len(z):
        raise ValueError("Occupancy mask length does not match ring-density data")
    n_replicas = len(args.input_directories)

    for x, y, density, is_valid in zip(xc, yc, z, valid_mask):
        if not is_valid:
            continue
        pt = Point(x,y)
        for i, test_pt in enumerate(prepped): # enumerate over rings
            if test_pt.contains(pt):
                pts_in_ring[i].append(pt)
                den_in_ring[i].append(density)
                valid_cells_in_ring[i] += 1
                break # only assign the point and density to the first matching ring
    for idx, den_list in sorted(den_in_ring.items()):
        print(f"{len(den_list)} data points get assigned to ring{idx}")

    loc_den_list = []
    local_density_list = []
    
    area_list = []
    for i, ring in enumerate(rings):
        area = valid_cells_in_ring[i] * binsize**2
        ring_count = np.sum(den_in_ring[i])
        if leaflet is not None: # only look at one leaflet
            avg_den = ring_count / (area * total_frames) if area else np.nan
            box_area_nm2 = (box_x * box_y) / 100
            bulk_density = (
                bulk_concentrations[leaflet][lipid]
                * (N_total[leaflet] / n_replicas)
                / box_area_nm2
            )
            abs_den = avg_den / bulk_density
        else: #area from both leaflets
            print("Can't calculate average density without specifying a leaflet.")
            avg_den = None
            abs_den = None

        loc_den_list.append(avg_den)
        local_density_list.append(abs_den)
        area_list.append(area)
        tot_num = np.sum([(d * a) for d, a in zip(loc_den_list, area_list)])
        print(f"Valid area: {area} nm^2. Areal density is {avg_den}") 
    print(f"total lipids {tot_num}")

    if len(rings) != len(loc_den_list):
        raise Exception(f"Number of rings and entry in loc_den_list does not match\nSome of the rings may not have data.\nNumber of rings: {len(rings)}, number of entrys in average density: {len(loc_den_list)}. ")
    loc_den_arr = np.array(loc_den_list)
    local_density_arr = np.array(local_density_list)

    D_set = (np.arange(0, D*N, D)) / 10 # nm
    fig,ax = plt.subplots(figsize=(5,4))
    ax.plot(D_set, loc_den_arr, label=f"{lipid}")
    #ax.set_ylim(0, 0.5)
    #ytick = np.arange(0, 0.5, 0.025)
    #ax.set_yticks(ytick)
    ax.set_xlabel("Distance from protein (nm)")
    ax.set_ylabel("Aeral density (count/nm²)")
    ax.legend()
    plt.tight_layout()
    if leaflet is not None:
        np.save(os.path.join(outdir,f"{lipid}_density_by_ring_{leaflet}_leaflet.npy"), loc_den_list)
        plt.savefig(os.path.join(outdir, f"density_by_rings_{lipid}_{leaflet}_leaflet.png"), dpi=300)
    else:
        np.save(os.path.join(outdir,f"{lipid}_density_by_ring.npy"), loc_den_list)
        plt.savefig(os.path.join(outdir, f"density_by_rings_{lipid}.png"), dpi=300)
    plt.close(fig)
    return loc_den_arr, local_density_arr

def enrichment_by_ring(rings, xc, yc, z_lipid, z_total, bulk_concentration,
                       outdir, lipid, D, leaflet=None, valid_mask=None):
    print("Ring composition-enrichment analysis")
    prepped = [prep(r) for r in rings]
    lipid_counts_in_ring = defaultdict(list)
    total_counts_in_ring = defaultdict(list)

    if valid_mask is None:
        valid_mask = np.ones(len(z_total), dtype=bool)
    if not (len(z_lipid) == len(z_total) == len(valid_mask)):
        raise ValueError("Ring composition arrays and occupancy mask must have equal lengths")

    for x, y, lipid_count, total_count, is_valid in zip(
            xc, yc, z_lipid, z_total, valid_mask):
        if not is_valid or total_count <= 0:
            continue
        pt = Point(x,y)
        for i, test_pt in enumerate(prepped): # enumerate over rings
            if test_pt.contains(pt):
                lipid_counts_in_ring[i].append(lipid_count)
                total_counts_in_ring[i].append(total_count)
                break # only assign the point and density to the first matching ring

    composition_enrichment_list = []
    for idx in range(len(rings)):
        lipid_count = np.sum(lipid_counts_in_ring[idx])
        total_count = np.sum(total_counts_in_ring[idx])
        composition_enrichment = (
            lipid_count / total_count / bulk_concentration
            if total_count > 0 else np.nan
        )
        print(f"{len(total_counts_in_ring[idx])} valid data points get assigned to ring{idx}")
        print(composition_enrichment)
        composition_enrichment_list.append(composition_enrichment)
    composition_enrichment_arr = np.array(composition_enrichment_list)
    D_set = (np.arange(0, D*len(composition_enrichment_arr), D)) / 10 # nm

    fig,ax = plt.subplots(figsize=(5,4))
    ax.plot(D_set, composition_enrichment_arr, label=f"{lipid}")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Distance from protein (nm)")
    ax.set_ylabel("Composition enrichment relative to bulk")
    ax.legend()
    plt.tight_layout()
    if leaflet is not None:
        plt.savefig(os.path.join(outdir, f"zrel_enrichment_by_rings_{lipid}_{leaflet}_leaflet.pdf"))
        np.save(os.path.join(outdir, f"zrel_enrichment_by_ring_{lipid}_{leaflet}_leaflet.npy"), composition_enrichment_arr)
    else:
        plt.savefig(os.path.join(outdir, f"zrel_enrichment_by_rings_{lipid}.pdf"))
        np.save(os.path.join(outdir, f"zrel_enrichment_by_ring_{lipid}.npy"), composition_enrichment_arr)
    plt.close(fig)
    return composition_enrichment_arr


def get_occupancy_mask(z_dict, total_frames, threshold=0.1):
    grid_sum = np.sum(list(z_dict.values()), axis=0)
    if total_frames <= 0:
        raise ValueError("total_frames must be positive for occupancy masking")
    occupancy = grid_sum / total_frames
    return occupancy >= threshold, occupancy


def plot_occupancy(outdir, z_dict, total_frames, threshold=0.1, leaflet=None):
    valid_mask, occupancy = get_occupancy_mask(z_dict, total_frames, threshold)
    masked_grid = (~valid_mask).astype(int)
    
    colors = ["none", "gray"]
    cmap = ListedColormap(colors)
    plt.figure(figsize=(10, 5))
    plt.imshow(masked_grid, cmap=cmap, origin="lower") 
    plt.colorbar(label="Low-Occupancy Mask")
    plt.xlabel("X-axis")
    plt.ylabel("Y-axis")
    plt.savefig(os.path.join(outdir, f"low_occupancy_grids_leaflet_{leaflet}.png"), dpi=300)
    plt.close()
    np.save(os.path.join(outdir, f"occupancy_mask_leaflet_{leaflet}.npy"), valid_mask)
    np.save(os.path.join(outdir, f"occupancy_per_frame_leaflet_{leaflet}.npy"), occupancy)
    print(
        f"Occupancy threshold: {threshold} lipids/bin/frame; "
        f"masked {np.count_nonzero(~valid_mask)} of {valid_mask.size} bins."
    )
    return valid_mask

def relative_map(z_dict, z_summed, args, l_dict, tail_categories, D, N, b, e, densmap_binsize, bulk_concentrations, \
                 protein, outdir, polygon, leaflet=None, valid_mask=None):
    rel_dict = {}
    if leaflet is not None:
        leaf_conc = leaflet
    else:
        leaf_conc = "total"

    if valid_mask is None:
        valid_mask = np.ones(z_summed.shape, dtype=bool)
    if valid_mask.shape != z_summed.shape:
        raise ValueError("Occupancy mask shape does not match the density map")
    X_grid, Y_grid = np.where(~valid_mask)

    if args.group:
        group_dict = {}
        for l in (z_dict):
            # Normalize values by the total density per bin
            #Z_rel = z_dict[l]/z_summed # to avoid division by zero
            Z_rel = np.where(valid_mask, z_dict[l] / (z_summed + 1e-10), np.nan)
            print(Z_rel)

            # GROUP HEAD
            head = l_dict[l][-1][0]
            if not head in rel_dict:
                rel_dict.update({head: Z_rel})
                group_dict.update({head: [l]})
            else:
                rel_dict.update({head: rel_dict[head] + Z_rel})
                group_dict[head].append(l)

            # GROUP TAIL
            tail = l_dict[l][-1][1]
            if tail in tail_categories.keys():
                tail_cat = tail_categories[tail]
            elif tail > max(tail_categories.keys()):
                tail_cat = tail_categories[max(tail_categories.keys())]
            else:
                continue
            if not tail_cat in rel_dict:
                rel_dict.update({tail_cat: Z_rel})
                group_dict.update({tail_cat: [l]})
            else:
                rel_dict.update({tail_cat: rel_dict[tail_cat] + Z_rel})
                group_dict[tail_cat].append(l)

        if args.enrichment:
            enrich_dict = {}
            for g in rel_dict:
                print(g)
                enrich_dict.update({g: rel_dict[g]/np.sum([bulk_concentrations[leaf_conc][l] for l in group_dict[g]])})
                make_plot(enrich_dict[g], protein, polygon, [-args.radius_full,0,args.radius_full], args.radius_full, args.radius_zoom, \
                          densmap_binsize, outdir, g+"_enrich", 1/args.max_enrichment, args.max_enrichment, 0.0, 1, \
                            "Concentration enrichment", cmap_log=True, leaflet=leaflet, \
                                plot_occupancy=True, low_occupancy_grid=(X_grid, Y_grid)
                                )
                
                make_circle_plot(enrich_dict[g], protein, polygon, [-args.radius_full,0,args.radius_full], args.radius_full, \
                                 args.radius_zoom, densmap_binsize, outdir, g+"_enrich", 1/args.max_enrichment, args.max_enrichment, 0.0, 1, \
                                    "Concentration enrichment", cmap_log=True, \
                                        plot_occupancy=True, low_occupancy_grid=(X_grid, Y_grid)
                                        ) 

        else:
            enrich_dict = {}
            for g in rel_dict:
                if np.sum([bulk_concentrations[leaf_conc][l] for l in group_dict[g]])*2 < 1:
                    vmax=np.sum([bulk_concentrations[leaf_conc][l] for l in group_dict[g]])*2
                else:
                    vmax=1
                make_plot(rel_dict[g], protein, polygon, [-args.radius_full,0,args.radius_full], args.radius_full, args.radius_zoom, \
                          densmap_binsize, outdir, g+"_rel", 0, vmax, 0, np.sum([bulk_concentrations[leaf_conc][l] for l in group_dict[g]]), \
                            "Normalized number density", leaflet=leaflet)
                make_circle_plot(rel_dict[g], protein, polygon, [-args.radius_full,0,args.radius_full], args.radius_full, \
                                 args.radius_zoom, densmap_binsize, outdir, g+"_rel", 0, vmax, 0, \
                                    np.sum([bulk_concentrations[leaf_conc][l] for l in group_dict[g]]), "Normalized number density")
                # aa over sa enrichment:
                enrich_dict.update({'aa_over_sa': enrich_dict["AAD"] / enrich_dict["SA"]})
                make_plot(enrich_dict['aa_over_sa'], protein, polygon, [-args.radius_full,0,args.radius_full], args.radius_full, args.radius_zoom, \
                        densmap_binsize, outdir, "aa_over_sa_enrich", 1/args.max_enrichment, args.max_enrichment, 0.0, 1, \
                            "Concentration enrichment", cmap_log=True, leaflet=leaflet, plot_occupancy=True, low_occupancy_grid=(X_grid, Y_grid))
                make_circle_plot(enrich_dict['aa_over_sa'], protein, polygon, [-args.radius_full,0,args.radius_full], args.radius_full, \
                                args.radius_zoom, densmap_binsize, outdir, "aa_over_sa_enrich", 1/args.max_enrichment, args.max_enrichment, 0.0, 1, \
                                    "Concentration enrichment", cmap_log=True, plot_occupancy=True, low_occupancy_grid=(X_grid, Y_grid))
        print(group_dict)
    else:
        for l in z_dict:
            Z_rel = np.where(valid_mask, z_dict[l] / (z_summed + 1e-10), np.nan)
            rel_dict.update({l:Z_rel})
            if args.enrichment:
                enrich_dict = {}
                enrich_dict.update({l: rel_dict[l]/bulk_concentrations[leaf_conc][l]})
                np.savetxt(os.path.join(outdir, f"enrichement_densmap_{l}.dat"), enrich_dict[l])
                make_plot(enrich_dict[l], protein, polygon, [-args.radius_full,0,args.radius_full], args.radius_full, args.radius_zoom, \
                          densmap_binsize, outdir, l+"_enrich", 1/args.max_enrichment, args.max_enrichment, 0.0, 1, \
                            "Concentration enrichment", cmap_log=True, leaflet=leaflet,\
                                plot_occupancy=True, low_occupancy_grid=(X_grid, Y_grid))
                make_circle_plot(enrich_dict[l], protein, polygon, [-args.radius_full,0,args.radius_full], \
                    args.radius_full, args.radius_zoom, densmap_binsize, outdir, l+"_enrich", 1/args.max_enrichment, \
                        args.max_enrichment, 0.0, 1, "Concentration enrichment", cmap_log=True, \
                            plot_occupancy=True, low_occupancy_grid=(X_grid, Y_grid))
            else:
                if bulk_concentrations[leaf_conc][l]*2 < 1:
                    vmax=bulk_concentrations[leaf_conc][l]*2
                else:
                    vmax=1
                make_plot(Z_rel, protein, polygon, [-args.radius_full,0,args.radius_full], args.radius_full, args.radius_zoom, \
                          densmap_binsize, outdir, l+"rel", 0, vmax, 0, bulk_concentrations[leaf_conc][l], "Normalized number density", leaflet=leaflet)  
               

def relative_ring_profile(z_lipid, z_total, rings, lipid, outdir, D,
                          bulk_concentration, valid_mask, leaflet=None):
    rows, cols = z_lipid.shape
    x_coords = (np.arange(cols) - cols // 2) * densmap_binsize * 10
    y_coords = (np.arange(rows) - rows // 2) * densmap_binsize * 10
    X, Y = np.meshgrid(x_coords, y_coords)

    return enrichment_by_ring(
        rings,
        X.ravel(),
        Y.ravel(),
        z_lipid.ravel(),
        z_total.ravel(),
        bulk_concentration,
        outdir,
        lipid,
        D,
        leaflet=leaflet,
        valid_mask=valid_mask.ravel(),
    )


def plot_composition_enrichment(enrichment_profiles, outdir, D, leaflet):
    fig, ax = plt.subplots(figsize=(6, 4))

    for lipid, composition_enrichment in enrichment_profiles.items():
        distances = np.arange(len(composition_enrichment)) * D / 10
        ax.plot(distances, composition_enrichment, label=lipid)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Distance from protein (nm)")
    ax.set_ylabel("Composition enrichment relative to bulk")
    ax.legend()
    plt.tight_layout()
    np.savez(
        os.path.join(outdir, f"composition_enrichment_by_ring_{leaflet}_leaflet_all_lipids.npz"),
        **enrichment_profiles,
    )
    plt.savefig(
        os.path.join(outdir, f"composition_enrichment_by_ring_{leaflet}_leaflet_all_lipids.png"),
        dpi=300,
    )
    plt.close(fig)


def plot_local_density(density_profiles, outdir, D, leaflet):
    fig, ax = plt.subplots(figsize=(6, 4))

    for lipid, local_density in density_profiles.items():
        distances = np.arange(len(local_density)) * D / 10
        ax.plot(distances, local_density, label=lipid)

    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Distance from protein (nm)")
    ax.set_ylabel("Local density relative to bulk")
    ax.legend()
    plt.tight_layout()
    np.savez(
        os.path.join(outdir, f"local_density_by_ring_{leaflet}_leaflet_all_lipids.npz"),
        **density_profiles,
    )
    plt.savefig(
        os.path.join(outdir, f"local_density_by_ring_{leaflet}_leaflet_all_lipids.png"),
        dpi=300,
    )
    plt.close(fig)


def process_leaflet_or_bilayer(outdir, lipid_names, leaflet, split_leaflet_value, polygon_upper, polygon_lower):
    z_dict = {}
    z_list = []
    ring_list = []
    density_profiles = {}
    total_frames = None

    lipids_to_process = [
        lipid for lipid in lipid_names
        if leaflet is None or lipid in bulk_concentrations[leaflet]
    ]
    densmap_results, dynamic_bulk_concentrations, dynamic_leaflet_total = make_densmaps_one_pass(
        args.input_directories, args.gro, args.tpr, args.xtc, args.begin,
        args.end, lipids_to_process, l_dict, densmap_binsize, outdir, leaflet,
        split_leaflet=split_leaflet_value,
    )
    if leaflet is not None:
        assert dynamic_bulk_concentrations is not None and dynamic_leaflet_total is not None
        bulk_concentrations[leaflet] = dynamic_bulk_concentrations
        N_total[leaflet] = dynamic_leaflet_total * len(args.input_directories)

    for l in lipid_names:
        if leaflet is not None and l not in bulk_concentrations[leaflet]:
            print(f"Skipping {l}: absent from the {leaflet} leaflet.")
            continue

        if leaflet is None:
            polygon = polygon_lower if l in ("SAP2", "DIC8") else polygon_upper
        else:
            polygon = polygon_upper if leaflet == "upper" else polygon_lower

        print(f"Processing {l} in {leaflet if leaflet else 'bilayer'}...")
        datfile_list, tot_pt, total_frames = densmap_results[l]
        full_densmap, X, Y, Z = read_data(outdir, datfile_list, densmap_binsize, args.radius_full, l, leaflet)
        transformed_polygon = transform_polygon(polygon, args.radius_full, densmap_binsize, full_densmap)
        rings = get_level_sets(transformed_polygon, l, outdir, D, N, leaflet=leaflet)

        z_dict.update({l: full_densmap})
        z_list.append(full_densmap)
        ring_list.append(rings)

    return z_dict, z_list, ring_list, density_profiles, total_frames


def finish_density_analysis(z_dict, z_list, ring_list, total_frames, plot_polygon, leaflet=None):
    z_summed = np.sum(z_list, axis=0)
    valid_mask = plot_occupancy(outdir, z_dict, total_frames, leaflet=leaflet)
    x_low, y_low = np.where(~valid_mask)
    enrichment_profiles = {}

    for lipid, rings in zip(z_dict, ring_list):
        make_plot(
            z_dict[lipid], protein, plot_polygon,
            [-args.radius_full, 0, args.radius_full],
            args.radius_full, args.radius_zoom, densmap_binsize, outdir, lipid,
            0, np.max(z_dict[lipid]), 0, np.max(z_dict[lipid]) / 2,
            "Number of lipids per bin", leaflet=leaflet,
            plot_occupancy=True, low_occupancy_grid=(x_low, y_low),
        )
        rows, cols = z_dict[lipid].shape
        x_coords = (np.arange(cols) - cols // 2) * densmap_binsize * 10
        y_coords = (np.arange(rows) - rows // 2) * densmap_binsize * 10
        X, Y = np.meshgrid(x_coords, y_coords)
        bulk_leaflet = leaflet if leaflet is not None else "total"
        composition_enrichment = relative_ring_profile(
            z_dict[lipid],
            z_summed,
            rings,
            lipid,
            outdir,
            D,
            bulk_concentrations[bulk_leaflet][lipid],
            valid_mask,
            leaflet=leaflet,
        )
        enrichment_profiles[lipid] = composition_enrichment
        if leaflet is not None:
            _, local_density = density_by_rings(
                rings=rings, xc=X.ravel(), yc=Y.ravel(), z=z_dict[lipid].ravel(),
                box_x=box_x, box_y=box_y,
                outdir=outdir, b=args.begin, e=args.end,
                lipid=lipid, bulk_concentrations=bulk_concentrations,
                N_total=N_total, total_frames=total_frames,
                binsize=densmap_binsize, D=D, N=N + 1,
                leaflet=leaflet, valid_mask=valid_mask.ravel(),
            )
            density_profiles[lipid] = local_density

    if leaflet is not None:
        plot_composition_enrichment(enrichment_profiles, outdir, D, leaflet)
        plot_local_density(density_profiles, outdir, D, leaflet)

    relative_map(
        z_dict, z_summed, args, l_dict, tail_categories, D, N + 1,
        args.begin, args.end, densmap_binsize, bulk_concentrations,
        protein, outdir, plot_polygon, leaflet=leaflet, valid_mask=valid_mask,
    )
    make_plot(
        z_summed, protein, plot_polygon, [-args.radius_full, 0, args.radius_full],
        args.radius_full, args.radius_zoom, densmap_binsize, outdir, "summed",
        0, np.max(z_summed), 0, np.max(z_summed) / 2,
        "Number of lipids per bin", leaflet=leaflet,
        plot_occupancy=True, low_occupancy_grid=(x_low, y_low),
    )

##############################################################################
def _resolve_in_first_dir(path_like, first_dir):
    return path_like if os.path.isabs(path_like) else os.path.join(first_dir, path_like)

def main(argv=None):
    global D, N, args, box_x, box_y, bulk_concentrations, densmap_binsize
    global N_total, outdir, protein

    args = flags.parse_args(argv)
    indir = os.path.commonpath(args.input_directories)
    outdir = args.output_directory if args.output_directory else make_outdir(indir)
    os.makedirs(outdir, exist_ok=True)
    enable_run_logging(outdir, argv=argv)
    ref_dir = args.input_directories[0]
    gro_for_box = _resolve_in_first_dir(args.gro, ref_dir)
    xtc_paths_for_box = trajectory_paths(ref_dir, args.xtc)
    box_x = mda.Universe(gro_for_box, *xtc_paths_for_box).dimensions[0]
    box_y = mda.Universe(gro_for_box, *xtc_paths_for_box).dimensions[1]

    if args.diff:
        print(glob.glob(os.path.join(args.diff1, f"densmap_{args.diffl}_*.dat")))
        print(glob.glob(os.path.join(args.diff2, f"densmap_{args.diffl}_*.dat")))
    D = 4 # Distance between rings, in angstrom
    N = 14 # Number of rings
    densmap_binsize = 0.22 # nm

    indir, lipid_names, bulk_concentrations, N_total, protein = initiate(
        args.input_directories, args.top, args.gro, args.xtc,
        args.begin // args.dt, correction=args.correct_composition,
    )
    if args.histograms_only:
        leaflets_to_process = ["upper", "lower"] if args.split else [None]
        for leaflet in leaflets_to_process:
            lipids_to_process = [
                lipid for lipid in lipid_names
                if leaflet is None or lipid in bulk_concentrations[leaflet]
            ]
            results, dynamic_bulk_concentrations, dynamic_leaflet_total = make_densmaps_one_pass(
                args.input_directories, args.gro, args.tpr, args.xtc, args.begin,
                args.end, lipids_to_process, l_dict, densmap_binsize, outdir, leaflet,
                split_leaflet=args.split,
            )
            if leaflet is not None:
                assert dynamic_bulk_concentrations is not None and dynamic_leaflet_total is not None
                bulk_concentrations[leaflet] = dynamic_bulk_concentrations
                N_total[leaflet] = dynamic_leaflet_total * len(args.input_directories)
            total_frames = next(iter(results.values()))[2]
            print(f"Histogram-only {leaflet or 'bilayer'} run processed {total_frames} frames.")
        return

    frames_dir = select_frames(
        [args.ip], args.xtc, args.tpr, args.ndx, args.begin, args.end,
        args.df, args.dt, outdir,
    )
    prot_shape = protein_shape(
        frames_dir, vdw_radii, protein, outdir, densmap_binsize, args.radius_full,
    )
    polygon_upper = prot_shape["upper"]
    polygon_lower = prot_shape["lower"]

    np.save(os.path.join(outdir, "polygon_upper.npy"), polygon_upper)
    np.save(os.path.join(outdir, "polygon_lower.npy"), polygon_lower)
    leaflets = ["upper", "lower"]

    if args.split:
        print("Seperate leaflet.")
        for leaflet in leaflets:
            print(f"Doing analysis for {leaflet} leaflet......")
            z_dict, z_list, ring_list, density_profiles, total_frames = process_leaflet_or_bilayer(
                outdir, lipid_names, leaflet, True, polygon_upper, polygon_lower
            )
            finish_density_analysis(
                z_dict, z_list, ring_list, total_frames, prot_shape[leaflet], leaflet
            )
    else:
        print("No seperation of leaflets.")
        z_dict, z_list, ring_list, density_profiles, total_frames = process_leaflet_or_bilayer(
            outdir, lipid_names, None, False, polygon_upper, polygon_lower
        )
        plot_polygon = prot_shape["upper"] if "upper" in prot_shape else polygon_upper
        finish_density_analysis(
            z_dict, z_list, ring_list, total_frames, plot_polygon
        )
    print(f"Total frames processed: {total_frames}")


if __name__ == "__main__":
    main()
