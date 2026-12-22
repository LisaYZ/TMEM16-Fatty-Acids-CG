#############################################################################
###
### Adapted from Niek van Hilten @UCSF
### 
###
### INPUT:
### -p          atomistic protein structure pdb
### -lw         lipid type and abundance (e.g. POPC, or POPC:8 POPS:2) on lower leaflet
### -up         lipid type and abundance (e.g. POPC, or POPC:8 POPS:2) on upper leaflet
### -x -y -z    box dimensions for the membrane (if not specified, this will be estimated from protein size)
### -s          salt concentration (default is 0.15 M)
### -asym       lipid assymetry (number)
### -o          output folder
###
###
###
### DEPENDENCIES:
### insane3.py (must be in same folder as this script)      CITE: 10.1021/acs.jctc.5b00209
### martinize2 (use pip install vermouth)                   CITE: 10.48550/arXiv.2212.01191
### gromacs                                                 CITE: 10.1016/j.softx.2015.06.001
### pdb2pqr (use pip install pdb2pqr)                       CITE: 10.1002/pro.3280 
### memembed (https://github.com/timnugent/memembed)        CITE: 10.1186/1471-2105-14-276
### dssp (https://github.com/cmbi/dssp/releases/tag/3.1.4)  CITE: 10.1002/bip.360221211
### python modules argparse, subprocess, sys, os, shutil, glob, numpy
###
#############################################################################

import argparse
import subprocess
import sys
import os
import shutil
import glob
import shlex
import numpy as np
from pathlib import Path
from bonded_calcium import append_calcium, write_bonded_itp

# Load gromacs on the cluster
#os.system("source /etc/profile.d/modules.sh")
#os.system("module load gromacs/2020.6")
memembed = "/home/lisaz/PACKAGES/memembed/bin/memembed" # location of memembed binary
dssp = "/home/lisaz/PACKAGES/dssp-3.1.4/mkdssp" # location of dssp binary

def load_module_env(module_name):
    """Load an environment module into the current Python process."""
    def _modulecmd_python(*args):
        proc = subprocess.run(
            ["modulecmd", "python", *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "modulecmd failed: "
                + " ".join(args)
                + "\n"
                + (proc.stderr or proc.stdout).strip()
            )
        return proc.stdout

    try:
        pycode = _modulecmd_python("purge")
        exec(pycode, {"os": os, "__builtins__": __builtins__})

        pycode = _modulecmd_python("load", module_name)
        exec(pycode, {"os": os, "__builtins__": __builtins__})
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Failed to load module '{module_name}' into Python environment."
        ) from exc


gmx = 'gmx'

flags = argparse.ArgumentParser()
flags.add_argument("-p", "--protein_pdb", help="Protein PDB file", type=str)
flags.add_argument("-lw", "--lowlipid", help="Lipid type and relative abundance (lower leaflet) (e.g. POPC, or POPC:8 POPS:2)", nargs="+")
flags.add_argument("-up", "--uplipid", help="Lipid type and relative abundance (lower leaflet) (e.g. POPC, or POPC:8 POPS:2)", nargs="+")
flags.add_argument("-x", "--x", help="x-dimension. Will be estimated from protein size if not specified.", type=float, default=-1)
flags.add_argument("-y", "--y", help="y-dimension. Will be estimated from protein size if not specified.", type=float, default=-1)
flags.add_argument("-z", "--z", help="z-dimension. Will be estimated from protein size if not specified.", type=float, default=-1)
flags.add_argument("-s", "--salt", help="NaCl salt concentration (in mol/L). Default = 0.15.", type=float, default=0.15)
flags.add_argument("-asym", "--asymmetry", help="Lipid assymetry between membrane leaflets (absolute number)", type=int, default=0)
flags.add_argument("--align-grooves", help="Rotate the embedded protein in the XY plane so the GROOVE_ATOM CA-CA vector aligns with the box diagonal.", action="store_true")
flags.add_argument("-o", "--output", help="Output directory", type=str, required=True)
flags.add_argument('--calcium-mode', choices=('bonded', 'free'), default='free',
                   help='Bond Ca to acidic SC1 beads (POPC) or add independent ions (CYTO, default).')
args = flags.parse_args()
if args.calcium_mode == 'bonded' and not args.protein_pdb:
    flags.error('--calcium-mode bonded requires -p')
# Prefer the original Degrabo toolchain; allow a portable installation elsewhere.
if Path('/cm/shared/apps/gromacs/2020.6/bin/gmx').is_file() and shutil.which('modulecmd'):
    load_module_env('gromacs/2020.6')
    gmx = '/cm/shared/apps/gromacs/2020.6/bin/gmx'
subprocess.run([gmx, '--version'], check=True)
memembed = os.environ.get('MEMEMBED', memembed if Path(memembed).is_file() else 'memembed')
dssp = os.environ.get('DSSP', dssp if Path(dssp).is_file() else 'mkdssp')

# Based on khelashvili_symm_open.pdb
GROOVE_ATOM = [10566, 25177] # atom index
# amidpoint of TM4/6 groove

def get_ca_coordinates(pdb_file, atom_indices):
    coords = {}
    atom_indices = set(atom_indices)

    for line in open(pdb_file, "r"):
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue

        atom_nr = int(line[6:11].strip())
        if atom_nr not in atom_indices or atom_nr in coords:
            continue

        coords[atom_nr] = np.array([
            float(line[30:38].strip()),
            float(line[38:46].strip()),
            float(line[46:54].strip()),
        ])

    missing = [atom_nr for atom_nr in atom_indices if atom_nr not in coords]
    if missing:
        raise RuntimeError(f"Could not find atoms for atom indices: {missing} in {pdb_file}")

    return coords

def align_groove_vector_to_xy_diagonal(gmx, pdb_file, atom_indices, x, y):
    groove_coords = get_ca_coordinates(pdb_file, atom_indices)
    groove_vector = groove_coords[atom_indices[1]][:2] - groove_coords[atom_indices[0]][:2]

    if np.linalg.norm(groove_vector) == 0:
        raise RuntimeError("The groove CA-CA vector has zero XY length; cannot align it to the box diagonal.")

    diagonal_vector = np.array([x, y])
    rotation_angle_deg = np.degrees(
        np.arctan2(diagonal_vector[1], diagonal_vector[0])
        - np.arctan2(groove_vector[1], groove_vector[0])
    )

    rotated_pdb = pdb_file.replace(".pdb", "_ROTATED.pdb")
    proc = subprocess.run([
        gmx, "editconf",
        "-f", pdb_file,
        "-o", rotated_pdb,
        "-rotate", "0", "0", str(rotation_angle_deg),
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if proc.returncode != 0:
        raise RuntimeError(f"Failed to rotate groove vector onto XY diagonal for {pdb_file}")

    shutil.move(rotated_pdb, pdb_file)

def run_logged(command, log_file=None, input_text=None):
    proc = subprocess.run(command,
                          input=input_text,
                          stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,
                          text=True)

    if log_file:
        with open(log_file, "a") as logfile:
            logfile.write(f"$ {' '.join(command)}\n")
            logfile.write(f"returncode: {proc.returncode}\n")
            if proc.stdout:
                logfile.write("stdout:\n")
                logfile.write(proc.stdout)
                if not proc.stdout.endswith("\n"):
                    logfile.write("\n")
            if proc.stderr:
                logfile.write("stderr:\n")
                logfile.write(proc.stderr)
                if not proc.stderr.endswith("\n"):
                    logfile.write("\n")
            logfile.write("\n")

    if proc.returncode != 0:
        message = f"Command failed: {' '.join(command)}"
        if log_file:
            message += f"\nSee log: {log_file}"
        raise RuntimeError(message)

    return proc

def log_script_invocation(log_file):
    with open(log_file, "a") as logfile:
        logfile.write("$ " + " ".join(shlex.quote(arg) for arg in sys.argv) + "\n\n")

def initialize(outdir):
    script_path = str(Path(__file__).resolve().parent)
    print(script_path)
    cwd = os.getcwd()
    OUTDIR = os.path.join(cwd, outdir)

    if not os.path.exists(OUTDIR):
        os.makedirs(OUTDIR)

    params = Path(script_path).parent / 'simulation_parameters'
    files = Path(OUTDIR) / 'files'
    shutil.copytree(params / 'Martini_files/martini_v300', files / 'martini_v300')
    # genion requires a TPR. No dynamics are run.
    (files / 'ions.mdp').write_text('integrator = md\nnsteps = 0\ncontinuation = yes\n')

    # copy run_PROD_CG_degrabo.sh and submit_PROD_CG_degrabo.sh to the output directory
    #shutil.copy(os.path.join(script_path, "run_PROD_CG_degrabo.sh"), os.path.join(OUTDIR, "run_PROD_CG_degrabo.sh"))
    #shutil.copy(os.path.join(script_path, "submit_run_degrabo.sh"), os.path.join(OUTDIR, "submit_PROD_CG_degrabo.sh"))
    return cwd, script_path, OUTDIR

def predict_protein_orientation(memembed, cwd, protein_pdb, x, y, z, outdir, size_warning=True, align_grooves=False):
    protein_ndx = "protein.ndx"
    original_pdb = os.path.abspath(protein_pdb)
    protein_pdb = os.path.basename(protein_pdb)
    clean_pdb = protein_pdb.split(".")[0]+"_CLEAN.pdb"
    embed_pdb = protein_pdb.split(".")[0]+"_CLEAN_EMBED.pdb"
    centered_pdb = protein_pdb.split(".")[0]+"_CENTERED.pdb"  
    aligned_gro = protein_pdb.split(".")[0]+"_ALIGNED.gro"
    final_pdb = protein_pdb.split(".")[0]+"_FINAL.pdb"

    # clean-up structure
    if not os.path.exists(os.path.join(outdir, "temp")):
        os.makedirs(os.path.join(outdir, "temp"))
    os.chdir(os.path.join(outdir, "temp"))
    log_file = os.path.join(outdir, "system_setup.log")

    proc = subprocess.run([ "pdb2pqr",
                            "--ff", "CHARMM",
                            "--keep-chain",
                            original_pdb,
                            "pqr.pdb"], check=True)

    run_logged([gmx, "pdb2gmx",
                "-f", "pqr.pdb",
                "-o", "conf.pdb",
                "-ignh",
                "-ff", "charmm27",
                "-water", "tip3p"],
               log_file=log_file)

    run_logged([gmx, "editconf",
                "-f", "conf.pdb",
                "-o", os.path.join(outdir, clean_pdb),
                "-d", "3",
                "-c"],
               log_file=log_file)
    
    run_logged([gmx, "editconf",
                "-f", "conf.pdb",
                "-o", "conf.gro",
                "-d", "3",
                "-c"],
               log_file=log_file)

    if not os.path.isfile("conf.gro"):
        raise RuntimeError("GROMACS did not create conf.gro; see " + log_file)
    
    # prev_res_nr = -1000
    # chain_ids = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
    # c = -1
    # outfile = open("conf_fixed.pdb", "w")
    # for line in open("conf.pdb", "r"):
    #     if line.startswith("ATOM"):
    #         res_nr = int(line[22:26].strip())
    #         print(line)
    #         print(res_nr)
    #         if abs(res_nr - prev_res_nr) > 1:
    #             c += 1
    #         chain_id = chain_ids[c]
    #         line = line[:21]+chain_id+line[22:]
    #         print(line)
    #         prev_res_nr = res_nr
    #     outfile.write(line)
    # outfile.close()

    # get box dimensions
    print(x,y,z)
    for i, line in enumerate(open("conf.gro")):
        if line and i>1 and len(line.split()) == 3:
            if x == -1:
                x = float(line.split()[0])
            if y == -1:
                y = float(line.split()[1])
            if z == -1:
                z = float(line.split()[2])
            x = max([x, y])
            y = max([x, y])
            if x < min(float(line.split()[0]), float(line.split()[1]))  or y < min(float(line.split()[0]), float(line.split()[1])) or z < float(line.split()[2]):
                print("\n\nChosen box dimensions are too small. Please check your input.")
                print("Should at least be "+str(float(line.split()[0])) + "nm in x")
                print("Should at least be "+str(float(line.split()[1]))+" nm in y.")
                print("Should at least be "+str(float(line.split()[2]))+" nm in z.")
                if size_warning:
                    print("Exiting...")
                    sys.exit()
    print(x,y,z)

    os.chdir(outdir)
    #shutil.rmtree(os.path.join(outdir, "temp"), ignore_errors=True)

    # run memembed
    proc = subprocess.run([memembed, os.path.join(outdir, clean_pdb)], check=True)

    if align_grooves:
        align_groove_vector_to_xy_diagonal(
            gmx,
            os.path.join(outdir, embed_pdb),
            GROOVE_ATOM,
            x,
            y,
        )

    # make index file
    proc = subprocess.run([ gmx, "make_ndx",
                        "-f", os.path.join(outdir, embed_pdb),
                        "-o", os.path.join(outdir, protein_ndx)],
                        input="q\n", stdout=subprocess.PIPE, text=True)

    # run editconf to get centered pdb file
    proc = subprocess.run([ gmx, "editconf",
                        "-f", os.path.join(outdir, embed_pdb),
                        "-o", os.path.join(outdir, centered_pdb),
                        "-n", os.path.join(outdir, protein_ndx),
                       "-box", str(x), str(y), str(z),
                        "-c"],
                        input="Protein\nProtein\n", stdout=subprocess.PIPE, text=True)
    
    # align the files
    proc = subprocess.run([ gmx, "confrms",
                        "-f1", os.path.join(outdir, centered_pdb),
                        "-f2", os.path.join(outdir, embed_pdb),
                        "-o", os.path.join(outdir, aligned_gro),
                        "-one"],
                        input="C-alpha\nC-alpha\n", stdout=subprocess.PIPE, text=True)

    # get starting residue nr
    for i, line in enumerate(open(os.path.join(outdir, aligned_gro), "r")):
        if i == 2:
            start_nr = int(line[:5])
            break

    # write final pdb
    proc = subprocess.run([ gmx, "editconf",
                        "-f", os.path.join(outdir, aligned_gro),
                        "-o", os.path.join(outdir, final_pdb),
                        "-n", os.path.join(outdir, protein_ndx),
                        "-box", str(x), str(y), str(z),
                        "-label", "A", "-resnr", str(start_nr)],
                        input="Protein\nProtein\n", stdout=subprocess.PIPE, text=True)

    # calculate protein translation in z
    dum_z = []
    for line in open(os.path.join(outdir, aligned_gro), "r"):
        if line:
            if "DUM" in line:
                dum_z.append(float(line.split()[-4]))
    trans_z = z/2 - np.mean(dum_z)

    return os.path.join(outdir, clean_pdb), os.path.join(outdir, final_pdb), trans_z, x, y, z

def run_martinize(protein_pdb, x, y, z, outdir):   
    protein_cg_pdb = os.path.join(outdir, "protein_cg.pdb")
    protein_cg_gro = os.path.join(outdir, "protein_cg.gro")
    protein_cg_top = os.path.join(outdir, "protein_cg.top")

    proc = subprocess.run([ "martinize2",
                            "-f", protein_pdb,
                            "-ff", "martini3001",
                            "-x", protein_cg_pdb,
                            "-o", protein_cg_top,
                            "-elastic",
                            "-ef", "500",
                            "-eu", "1.0",
                            "-el", "0.5",
                            "-ea", "0",
                            "-ep", "0",
                            "-merge", "A", "-nt",
                            "-maxwarn", "100000",
                            "-dssp", dssp,
                            "-scfix"],
                            stdout=subprocess.PIPE, check=True)
    os.remove(protein_cg_top)

    for itp in glob.glob(r"./*.itp"):
        protein_itp = os.path.join(outdir, itp)
        shutil.move(itp, protein_itp)

    # run editconf to get centered gro
    proc = subprocess.run([ gmx, "editconf",
                        "-f", protein_cg_pdb,
                        "-o", protein_cg_gro,
                        "-box", str(x), str(y), str(z)],
                        stdout=subprocess.PIPE)
 
    return protein_cg_gro, protein_itp

def find_termini(protein_pdb, final_pdb, protein_itp, outdir):
    # By default, all termini are neutral (-NH2 or -COOH).
    # The actual termini of the protein chains are identified and charged

    res_list = []
    chain_id_list = []
    res_nr_list = []
    i_list = []
    termini = {}
    termini_ids = []
    
    i=0
    prev_chain_id = "CHAIN_ID"

    for line in open(protein_pdb, "r"): # original residue numbering
        if line and line.startswith("ATOM"):
            res = line[17:20]
            chain_id = line[21]
            res_nr = line[22:26].strip()
            if i > 0 and chain_id != prev_chain_id:
                termini[prev_chain_id] = [[res_list[0], res_nr_list[0], i_list[0]], [res_list[-1], res_nr_list[-1], i_list[-1]]]
                termini_ids += [i_list[0], i_list[-1]]

                res_list = [res]
                chain_id_list = [chain_id]
                res_nr_list = [res_nr]
                i_list = [i]
            else:
                res_list.append(res)
                chain_id_list.append(chain_id)
                res_nr_list.append(res_nr)
                i_list.append(i)
            prev_chain_id = chain_id
            i+=1
    termini[prev_chain_id] = [[res_list[0], res_nr_list[0], i_list[0]], [res_list[-1], res_nr_list[-1], i_list[-1]]]
    termini_ids += [i_list[0], i_list[-1]]

    j = 0
    termini_res_nrs = []
    for line in open(final_pdb, "r"): # renumbered
        if line and line.startswith("ATOM"):
            res = line[17:20]
            res_nr = line[22:26].strip()
            if j in termini_ids:
                termini_res_nrs.append(res_nr)
                print(res_nr, res)
            j+=1

    # recharge termini in CG protein
    term_counter = 0
    itp_name = os.path.join(outdir, "protein.itp")
    outfile = open(itp_name, "w")
    switch = False
    for line in open(protein_itp, "r"):
        if line:
            if "molecule_" in line and len(line.split()) == 2:
                line = "Protein\t1\n"
            if "[ atoms ]" in line:
                switch = True
                outfile.write(line)
                continue
            if switch:
                if line.startswith("["):
                    switch = False
                # try:
                #     res_nr = line.split()[2]
                #     atom_name = line.split()[4]
                #     if res_nr in termini_res_nrs and atom_name == "BB":
                #         atom_nr, bead_type, res_nr, res_type, atom_name, atom_nr2, charge = line.split()
                #         bead_type = "Q5"
                #         if term_counter % 2 == 0: # N-terminus (positive charge)
                #             charge = str(1.0)
                #         else:
                #             charge = str(-1.0)
                #         term_counter+=1
                #         line = " ".join([atom_nr, bead_type, res_nr, res_type, atom_name, atom_nr2, charge])+"\n"
                # except IndexError:
                #     pass
        outfile.write(line)
    outfile.close()

    return itp_name

def add_calcium(original_pdb, final_pdb, protein_gro, protein_itp, cwd, outdir):
    aligned_CA_gro = os.path.join(outdir, "aligned_CA.gro")

    # align the files
    proc = subprocess.run([ gmx, "confrms",
                        "-f1", os.path.join(outdir, final_pdb),
                        "-f2", os.path.join(cwd, original_pdb),
                        "-o", aligned_CA_gro,
                        "-one"],
                        input="C-alpha\nC-alpha\n", stdout=subprocess.PIPE, text=True, check=True)
    
    # find CA
    calcium_coords = []
    for i, line in enumerate(open(aligned_CA_gro, "r")):
        if line and i>1 and len(line.split())>3:
            resname = line[5:9].strip()
            if resname == "CA" or resname == "CAL":
                x = float(line[20:28])
                y = float(line[28:36])
                z = float(line[36:44])
                calcium_coords.append((x, y, z))

    if Path(original_pdb).name == 'Jia_et_al_2021_5oyb.pdb' and len(calcium_coords) != 4:
        raise ValueError('Expected four calcium ions in the aligned TMEM16A structure')
    print(f"Found {len(calcium_coords)} calcium ions in the aligned structure.")
    if args.calcium_mode == 'bonded':
        protein_gro = append_calcium(protein_gro, calcium_coords)
    return protein_gro, protein_itp, calcium_coords

def add_calcium_to_system(system_gro, system_top, calcium_coords):
    if not calcium_coords:
        return

    with open(system_gro, "r") as infile:
        lines = infile.readlines()

    atom_count = int(lines[1].strip())
    atom_lines = lines[2:-1]
    box_line = lines[-1]

    last_resnr = 0
    if atom_lines:
        last_resnr = int(atom_lines[-1][:5])

    new_atom_lines = []
    for idx, (x, y, z) in enumerate(calcium_coords, start=1):
        resnr = (last_resnr + idx) % 100000
        atomnr = (atom_count + idx) % 100000
        if resnr == 0:
            resnr = 100000
        if atomnr == 0:
            atomnr = 100000
        new_atom_lines.append(f"{resnr:5d}{'ION':<5}{'CA':>5}{atomnr:5d}{x:8.3f}{y:8.3f}{z:8.3f}\n")

    with open(system_gro, "w") as outfile:
        outfile.write(lines[0])
        outfile.write(f"{atom_count + len(calcium_coords):5d}\n")
        outfile.writelines(atom_lines)
        outfile.writelines(new_atom_lines)
        outfile.write(box_line)

    with open(system_top, "r") as infile:
        top_lines = infile.readlines()

    ca_added = False
    with open(system_top, "w") as outfile:
        for line in top_lines:
            outfile.write(line)
            if line.strip() == "[ molecules ]":
                ca_added = True

        if ca_added:
            if top_lines and top_lines[-1].strip() != "":
                outfile.write("\n")
            outfile.write(f"CA             {len(calcium_coords)}\n")

def write_system_index(tmp_ndx, system_ndx, lipid_list, acidic=None):
    lipid_line = "[ "+"_".join(lipid_list)+" ]"
    with open(system_ndx, "w") as outfile:
        for line in open(tmp_ndx, "r"):
            if lipid_line in line:
                line = "[ Lipid ]\n"
            if "W_" in line:
                line = "[ SOL ]\n"
            if acidic and line.strip() == '[ Protein ]':
                line = '[ Protein-noCA ]\n'
            elif acidic and line.strip() == '[ Protein_CA ]':
                line = '[ Protein ]\n'
            outfile.write(line)
        if acidic:
            outfile.write('[ acidic_SC ]\n')
            for start in range(0, len(acidic), 15):
                outfile.write(' '.join(map(str, acidic[start:start+15])) + '\n')

def setup_membrane_protein(script_path, outdir, x, y, z, llipid, ulipid, asym, salt, protein_gro, protein_itp, trans_z, calcium_coords=None):
    system_gro = os.path.join(outdir, "system.gro")
    system_top = os.path.join(outdir, "system.top")
    tmp_ndx = os.path.join(outdir, "tmp.ndx")
    system_ndx = os.path.join(outdir, "system.ndx")
    system_ndx_clean = os.path.join(outdir, "system_clean.ndx")
    log_file = os.path.join(outdir, "system_setup.log")

    llipid_comp = []
    ulipid_comp = []
    lipid_list = []
    lipid_ndx = ""
    for l in llipid:
        llipid_comp.append("-l")
        llipid_comp.append(l)
        lipid_ndx += "r "
        if ":" in l:
            lipid_ndx += l.split(":")[0]
            lipid_list.append(l.split(":")[0])
        else:
            lipid_ndx += l
            lipid_list.append(l)
        lipid_ndx += " | "

    for l in ulipid:
        ulipid_comp.append("-u")
        ulipid_comp.append(l)
        lipid_ndx += "r "
        if ":" in l:
            lipid_ndx += l.split(":")[0]
            lipid_list.append(l.split(":")[0])
        else:
            lipid_ndx += l
            lipid_list.append(l)
        lipid_ndx += " | "

    run_logged([ "python3", os.path.join(script_path, "insane3.py"),
                 "-f", protein_gro,
                 "-center", "-dm", str(trans_z),
                 "-x", str(x),
                 "-y", str(y),
                 "-z", str(z)]
                 + llipid_comp + 
                 ulipid_comp +
                 ["-asym", str(asym),
                 "-sol", "W",
                 "-salt", str(salt),
                 "-charge", str(0),
                 "-o", system_gro,
                 "-p", system_top],
                 log_file=log_file)

    # C.S. noticed a bug in the insane3.py script that makes
    # poorly formated system.gro files for lipid requests with SAP2_45
    # this script should fix the gro file
    print()
    print("===============================")
    run_logged(["bash", os.path.join(script_path, "fix_gro.sh"), system_gro], log_file=log_file)
    print("===============================")
    print()
    # remove the line of system_gro that are empty
    with open(system_gro, "r") as f:
        lines = f.readlines()
    while lines and lines[-1].strip() == "":
        lines.pop()
    with open(system_gro, "w") as f:
        f.writelines(lines)
    # update top file
    include =   "\n".join(["#include \"files/martini_v300/martini_v3.0.0.itp\"",
                            "#include \"files/martini_v300/martini_v3.0.0_ions_v1.itp\"",
                            "#include \"files/martini_v300/martini_v3.0.0_solvents_v1.itp\"",
                            "#include \"files/martini_v300/martini_v3.0.0_phospholipids_v1.itp\"",
                            "#include \"files/martini_v300/martini_v3.0_phosphoinositides_v1.0.itp\"",
                            "#include \"files/martini_v300/arachidonic_acid_v1.0.bartender.itp\"",
                            "#include \"files/martini_v300/stearic_acid_v1.0.bartender.itp\"", 
                            "#include \"files/martini_v300/martini_v3.0_plasmalogen.itp\"",
                            "#include \"files/martini_v300/martini_v3.0_sterols_v1.0.itp\"",
                            "#include \"files/martini_v300/martini_v3.0_SM.itp\"", 
                            "\n"])
    
    acidic = None
    if args.calcium_mode == 'bonded':
        protein_itp, acidic = write_bonded_itp(protein_itp, system_gro, len(calcium_coords))
    molnames = []

    include += "#include \""+os.path.basename(protein_itp)+"\"\n"
    switch=False
    for line in open(protein_itp, "r"):
        if line and "moleculetype" in line:
            switch=True
            continue
        if line and switch and len(line.split()) == 2:
            molnames.append(line.split()[0])
            switch=False
            break

    lines = ""
    for line in open(system_top, "r"):
        if line and line.startswith("Protein") and len(line.split()) == 2:
            for molname in molnames:
                lines += molname+"\t1\n"
            continue
        if line and not line.startswith("#include"):
            lines += line

    new_topfile = open(system_top, "w")
    new_topfile.write(include+lines)
    new_topfile.close()

    if args.calcium_mode == 'free':
        add_calcium_to_system(system_gro, system_top, calcium_coords)

    # make index file
    print(f"lipid selection: {lipid_ndx}")
    # lipids and solvents (separately)
    run_logged([ gmx, "make_ndx",
                 "-f", system_gro,
                 "-o", tmp_ndx, "-nobackup"],
                 log_file=log_file,
                 input_text=lipid_ndx + "\n" + 
                            " r W | r CL | r NA | r ION | r Ion\n" + 
                            "q\n")
    # neutralize system
    run_logged([ gmx, "grompp",
                 "-f", os.path.join(outdir, "files", "ions.mdp"),
                 "-c", system_gro,
                 "-p", system_top,
                 "-o", os.path.join(outdir, "ions.tpr")],
                 log_file=log_file)

    run_logged([ "python3", os.path.join(script_path, "clean_up_ndx.py"), tmp_ndx, tmp_ndx], log_file=log_file)
    run_logged([ gmx, "genion",
                 "-s", os.path.join(outdir, "ions.tpr"),
                 "-n", tmp_ndx,
                 "-p", system_top,
                 "-o", system_gro,
                 "-pname", "NA", "-nname", "CL",
                 "-neutral", "-nobackup"],
                 log_file=log_file,
                 input_text="W\n") # if multiple W are present, input "W" won't work

    # make index file
    run_logged([ gmx, "make_ndx",
                 "-f", system_gro,
                 "-o", tmp_ndx, "-nobackup"],
                 log_file=log_file,
                 input_text=lipid_ndx + "\n" + 
                            ('r W | r CL | r NA | r ION | r Ion\n"Protein" | r CA\nq\n'
                             if acidic else ' r W | r CL | r NA | r CA | r ION | r Ion\nq\n'))
    run_logged([ "python3", os.path.join(script_path, "clean_up_ndx.py"), tmp_ndx, system_ndx_clean], log_file=log_file)
    write_system_index(system_ndx_clean, system_ndx, lipid_list, acidic)

    os.remove(os.path.join(outdir, 'ions.tpr'))
    os.remove('mdout.mdp')


def setup_membrane(script_path, outdir, x, y, z, llipid, ulipid, asym, salt):
    os.chdir(outdir)
    if x < 6 or y < 6 or z < 6:
        print("\n\nChosen box dimensions are too small. Please check your input.")
        print("Should at least be 6 nm in x/y/z.")
        print("Exiting...")
        sys.exit()
    
    system_gro = os.path.join(outdir, "system.gro")
    system_top = os.path.join(outdir, "system.top")
    tmp_ndx = os.path.join(outdir, "tmp.ndx")
    system_ndx = os.path.join(outdir, "system.ndx")
    
    llipid_comp = []
    ulipid_comp = []
    lipid_list = []
    lipid_ndx = ""
    for l in llipid:
        llipid_comp.append("-l")
        llipid_comp.append(l)
        lipid_ndx += "r "
        if ":" in l:
            lipid_ndx += l.split(":")[0]
            lipid_list.append(l.split(":")[0])
        else:
            lipid_ndx += l
            lipid_list.append(l)
        lipid_ndx += " | "

    for l in ulipid:
        ulipid_comp.append("-u")
        ulipid_comp.append(l)
        lipid_ndx += "r "
        if ":" in l:
            lipid_ndx += l.split(":")[0]
            lipid_list.append(l.split(":")[0])
        else:
            lipid_ndx += l
            lipid_list.append(l)
        lipid_ndx += " | " 

    proc = subprocess.run([ "python3", os.path.join(script_path, "insane3.py"),
                            "-x", str(x),
                            "-y", str(y),
                            "-z", str(z)]
                            + llipid_comp +
                            ulipid_comp +
                            ["-asym", str(asym),
                            "-sol", "W",
                            "-salt", str(salt),
                            "-charge", str(0),
                            "-o", system_gro,
                            "-p", system_top],
                            stdout=subprocess.PIPE)
    # remove the line of system_gro that are empty
    with open(system_gro, "r") as f:
        lines = f.readlines()
    while lines and lines[-1].strip() == "":
        lines.pop()
    with open(system_gro, "w") as f:
        f.writelines(lines)
    # update top file
    include =   "\n".join(["#include \"files/martini_v300/martini_v3.0.0.itp\"",
                            "#include \"files/martini_v300/martini_v3.0.0_ions_v1.itp\"",
                            "#include \"files/martini_v300/martini_v3.0.0_solvents_v1.itp\"",
                            "#include \"files/martini_v300/martini_v3.0.0_phospholipids_v1.itp\"",
                            "#include \"files/martini_v300/martini_v3.0_phosphoinositides_v1.0.itp\"",
                            "#include \"files/martini_v300/arachidonic_acid_v1.0.bartender.itp\"",
                            "#include \"files/martini_v300/stearic_acid_v1.0.bartender.itp\"", 
                            "#include \"files/martini_v300/martini_v3.0_plasmalogen.itp\"",
                            "#include \"files/martini_v300/martini_v3.0_sterols_v1.0.itp\"",
                            "#include \"files/martini_v300/martini_v3.0_SM.itp\"", 

                            "\n"])
    

    lines = ""
    for line in open(system_top, "r"):
        if line and not line.startswith("#include"):
            lines += line
    new_topfile = open(system_top, "w")
    new_topfile.write(include+lines)
    new_topfile.close()

    # make index file
    proc = subprocess.run([ gmx, "make_ndx",
                        "-f", system_gro,
                        "-o", tmp_ndx, "-nobackup"],
                        input=lipid_ndx + "\n" +
                        " r W | r CL | r NA | r ION | r Ion\nq\n", stdout=subprocess.PIPE, text=True)

    # neutralize system
    proc = subprocess.run([ gmx, "grompp",
                        "-f", os.path.join(outdir, "files", "ions.mdp"),
                        "-c", system_gro,
                        "-p", system_top,
                        "-o", os.path.join(outdir, "ions.tpr")],
                        stdout=subprocess.PIPE, check=True)

    proc = subprocess.run([ gmx, "genion",
                        "-s", os.path.join(outdir, "ions.tpr"),
                        "-n", tmp_ndx,
                        "-p", system_top,
                        "-o", system_gro,
                        "-pname", "NA", "-nname", "CL",
                        "-neutral", "-nobackup"],
                        input="W\n", stdout=subprocess.PIPE, text=True, check=True)

    # make index file
    proc = subprocess.run([ gmx, "make_ndx",
                        "-f", system_gro,
                        "-o", tmp_ndx, "-nobackup"],
                        input=lipid_ndx + "\n" + 
                        " r W | r CL | r NA | r ION | r Ion\nq\n", stdout=subprocess.PIPE, text=True)

    lipid_line = "[ "+"_".join(lipid_list)+" ]"
    outfile = open(system_ndx, "w")
    for line in open(tmp_ndx, "r"):
        if lipid_line in line:
            line = "[ Lipid ]\n"
        if "W_" in line:
            line = "[ SOL ]\n"
        outfile.write(line)
    outfile.close()
    os.remove(os.path.join(outdir, 'ions.tpr'))
    os.remove('mdout.mdp')



cwd, script_path, OUTDIR = initialize(args.output)
log_script_invocation(os.path.join(OUTDIR, "system_setup.log"))
if args.protein_pdb:
    clean_pdb, protein_pdb, trans_z, x, y, z = predict_protein_orientation(memembed, cwd, args.protein_pdb, args.x, args.y, args.z, OUTDIR, size_warning=False, align_grooves=args.align_grooves)
    protein_gro, protein_itp = run_martinize(protein_pdb, x, y, z, OUTDIR)
    protein_itp = find_termini(clean_pdb, protein_pdb, protein_itp, OUTDIR)
    protein_gro, protein_itp, calcium_coords = add_calcium(args.protein_pdb, protein_pdb, protein_gro, protein_itp, cwd, OUTDIR)
    setup_membrane_protein(script_path, OUTDIR, x, y, z, args.lowlipid, args.uplipid, args.asymmetry, args.salt, protein_gro, protein_itp, trans_z, calcium_coords)
else:
    setup_membrane(script_path, OUTDIR, args.x, args.y, args.z, args.lowlipid, args.uplipid, args.asymmetry, args.salt)

print("\n\n\nDONE!")
print("OUTPUT WRITTEN TO: "+OUTDIR)
