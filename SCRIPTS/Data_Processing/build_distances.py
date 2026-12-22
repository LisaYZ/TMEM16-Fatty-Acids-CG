"""AA headgroup to protein residue distances in Å, saved as (time, AA, residue).

python build_distances.py CYTO SIMP --test
python build_distances.py SIMP
python build_distances.py CYTO --pip2 5 --replicate 1 2   # REP2 and REP3

Use alignedXY.pdb and alignedXY.xtc from each REP directory. No site or leaflet filter.
Valid existing matrices are skipped. The input must include the 20 µs endpoint.
"""
from pathlib import Path
import argparse
import shutil

import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.formats.libmdaxdr import XTCFile
from scipy.spatial import distance


OUTPUT_DIR = Path(__file__).resolve().parent
HOME = OUTPUT_DIR.parents[1]
SIMULATION_DIRS = {
    "CYTO": {
        0: "cyto+_AAD_5_percent",
        1: "cyto+_AAD_PIP2_1_percent",
        5: "cyto+_AAD_PIP2_5_percent",
    },
    "SIMP": {
        0: "POPC_AAD_5_percent_sim5OYB",
        1: "POPC_AAD_and_PIP2_5_percent_sim5OYB",
        5: "POPC_AAD_5_percent_PIP2_5_percent_sim5OYB",
    },
}
START_NS, STOP_NS = 1000, 20000
PROTOMER_LENGTH = 760


def representative_beads(universe):
    """One bead per residue, as in contact_map.py."""
    beads = []
    for bb in universe.select_atoms("name BB"):
        if bb.resname == "GLY":
            beads.append(bb)
        else:
            beads.append(bb.residue.atoms.select_atoms("name SC*")[-1])
    return mda.AtomGroup(beads)


def reference_indices(beads, memb, pip2):
    # The first 14 residues of protomer 2 are at the end in these topologies.
    shift = 14 if memb == "CYTO" or pip2 == 5 else 0
    n = PROTOMER_LENGTH
    if len(beads) != 2 * n or len(np.unique(beads.resindices)) != 2 * n:
        raise ValueError("Expected two 760-residue protomers")
    if not np.array_equal(beads.resnames[n:], np.roll(beads.resnames[:n], -shift)):
        raise ValueError(f"Unexpected protomer 2 numbering for {memb} {pip2}%")
    indices = np.arange(2 * n)
    indices[n:] = n + (indices[:n] + shift) % n
    return indices


def write_distances(xtc, universe, headgroups, beads, time_ns, output):
    # XTCFile reads raw nm without writing offset files in the simulation directory.
    shape = (len(time_ns), len(headgroups), len(beads))
    matrix = np.lib.format.open_memmap(output, mode="w+", dtype=np.float32, shape=shape)
    frame_index = 0
    previous = -np.inf
    with XTCFile(str(xtc), "r") as trajectory:
        for frame in trajectory:
            if not np.isfinite(frame.time) or frame.time < previous:
                raise ValueError(f"Invalid XTC time: {previous} -> {frame.time} ps")
            previous = frame.time
            if frame.time < START_NS * 1000:
                continue
            expected = (START_NS + frame_index) * 1000
            if frame.time != expected or len(frame.x) != len(universe.atoms):
                raise ValueError(f"Expected {expected} ps and {len(universe.atoms)} atoms, "
                                 f"got {frame.time} ps and {len(frame.x)} atoms")
            if frame.time == STOP_NS * 1000:
                break

            aa_positions = frame.x[headgroups.indices] * 10  # nm to Å
            bead_positions = frame.x[beads.indices] * 10
            matrix[frame_index] = distance.cdist(aa_positions, bead_positions, "euclidean")
            if not np.isfinite(matrix[frame_index]).all() or matrix[frame_index].min() <= 0:
                raise ValueError(f"Invalid distances at {frame.time} ps")
            frame_index += 1
            if frame_index % 5000 == 0:
                print(f"{frame_index}/{len(time_ns)} frames", flush=True)
        else:
            raise ValueError(f"Incomplete trajectory: last time {previous} ps, need {STOP_NS} ns")
    matrix.flush()


def build_distances(memb, pip2, replicate, test=False):
    simulation_dir = HOME / SIMULATION_DIRS[memb][pip2]
    replicate_dir = simulation_dir / f"REP{replicate + 1}"
    pdb = replicate_dir / "alignedXY.pdb"
    xtc = replicate_dir / "alignedXY.xtc"
    output_dir = OUTPUT_DIR / f"AA_all_residues_{memb}_20261220"
    name = f"{memb}_{pip2}pct_REP{replicate + 1}"
    output = output_dir / f"{name}.npy"
    meta = output_dir / f"{name}.meta.npz"

    source = xtc.stat()
    universe = mda.Universe(str(pdb))
    beads = representative_beads(universe)
    headgroups = universe.select_atoms("resname AAD and name COO")
    n_aa = len(universe.select_atoms("resname AAD").residues)
    if not n_aa or len(headgroups) != n_aa or len(np.unique(headgroups.resindices)) != n_aa:
        raise ValueError(f"{name}: expected one COO per AA")
    time_ns = np.arange(START_NS, STOP_NS, dtype=np.int32)
    shape = (len(time_ns), len(headgroups), len(beads))
    metadata = dict(
        time_ns=time_ns, AA_resid=headgroups.resids, AA_atom_index0=headgroups.indices,
        AA_resindex0=headgroups.resindices, protein_resid=beads.resids,
        protein_resindex0=beads.resindices, protein_resname=beads.resnames.astype("U8"),
        protein_bead=beads.names.astype("U8"), protein_atom_index0=beads.indices,
        protein_reference_index0=reference_indices(beads, memb, pip2),
        axis_order="time,AA,protein_residue", unit="angstrom", xtc_path=str(xtc),
        xtc_bytes=source.st_size, xtc_mtime_ns=source.st_mtime_ns,
        definition="Euclidean, alignedXY direct, no minimum image; AAD COO to last SC* or Gly BB; no leaflet filter",
    )

    if output.exists() or meta.exists():
        matrix = np.load(output, mmap_mode="r")
        if matrix.shape != shape or matrix.dtype != np.float32:
            raise ValueError(f"{output}: unexpected shape or dtype")
        with np.load(meta) as saved:
            for key, value in metadata.items():
                if not np.array_equal(saved[key], value):
                    raise ValueError(f"{name}: {key} changed; not overwriting existing files")
        print(f"{name}: already complete {shape}")
        return
    if test:
        print(f"{name}: not built, expected {shape} (input files found, duration not checked)")
        return

    print(f"{name}: calculating {shape}", flush=True)
    output_dir.mkdir(exist_ok=True)
    if shutil.disk_usage(output_dir).free < np.prod(shape) * 4 + 200 * 10**9:
        raise OSError("Not enough disk space to keep 200 GB free")
    # Keep unfinished matrices out of the notebook's *.npy list.
    partial = output.with_suffix(".partial")
    partial.touch(exist_ok=False)
    try:
        write_distances(xtc, universe, headgroups, beads, time_ns, partial)
        current = xtc.stat()
        if current.st_size != source.st_size or current.st_mtime_ns != source.st_mtime_ns:
            raise ValueError(f"{name}: trajectory changed during calculation")
        stream = meta.open("xb")
        try:
            with stream:
                np.savez(stream, **metadata)
            partial.rename(output)
        except BaseException:
            meta.unlink()
            raise
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    print(f"Saved {output.name} and {meta.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("membrane", nargs="+", type=str.upper, choices=SIMULATION_DIRS)
    parser.add_argument("--pip2", type=int, nargs="+", choices=(0, 1, 5), default=(0, 1, 5))
    parser.add_argument("--replicate", type=int, nargs="+", choices=(0, 1, 2), default=(0, 1, 2),
                        help="0-based replicate (REP1 = 0). Default: all three.")
    parser.add_argument("--test", action="store_true", help="Check inputs and existing metadata without writing")
    args = parser.parse_args()

    failed = []
    for memb in args.membrane:
        for pip2 in args.pip2:
            for replicate in args.replicate:
                try:
                    build_distances(memb, pip2, replicate, args.test)
                except (OSError, ValueError, KeyError) as error:
                    name = f"{memb}_{pip2}pct_REP{replicate + 1}"
                    print(f"{name}: {error}", flush=True)
                    failed.append(name)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
