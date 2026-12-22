"""Martini 3 calcium coordination used for the POPC systems (distances in nm)."""
from pathlib import Path
from math import dist


def append_calcium(protein_gro, coords):
    """Place Ca in the solute before INSANE so it moves with the protein."""
    if not coords:
        raise ValueError('Bonded mode requires calcium in the input structure')
    src = Path(protein_gro)
    lines = src.read_text().splitlines()
    n = int(lines[1])
    if len(lines) != n + 3:
        raise ValueError(f'Unexpected GRO atom count in {src}')
    lines[1] = str(n + len(coords))
    res = int(lines[-2][:5])
    for k, (x, y, z) in enumerate(coords, 1):
        lines.insert(-1, f'{res+k:5d}{"CA":<5}{"CA":>5}{n+k:5d}{x:8.3f}{y:8.3f}{z:8.3f}')
    out = src.with_name('protein_CA_cg.gro')
    out.write_text('\n'.join(lines) + '\n')
    return str(out)


def write_bonded_itp(protein_itp, system_gro, n_ca):
    """Use assembled coordinates to reproduce the archived 0.6 nm SC1 cutoff."""
    src = Path(protein_itp)
    lines = src.read_text().splitlines()
    start = lines.index('[ atoms ]') + 1
    stop = lines.index('[ bonds ]', start)
    atoms = [line.split(';')[0].split() for line in lines[start:stop]]
    atoms = [row for row in atoms if row and row[0].isdigit()]
    n = len(atoms)
    if not n_ca or [int(a[0]) for a in atoms] != list(range(1, n+1)):
        raise ValueError('Expected calcium and a single contiguous protein atom list')
    res = int(atoms[-1][2])
    acidic = [int(a[0]) for a in atoms if a[3] in ('ASP', 'GLU') and a[4] == 'SC1']
    gro = Path(system_gro).read_text().splitlines()[2:2+n+n_ca]
    if [l[10:15].strip() for l in gro] != [a[4] for a in atoms] + ['CA'] * n_ca:
        raise ValueError('Protein/ion bead order does not match the assembled GRO')

    def xyz(i):
        return tuple(float(gro[i-1][k:k+8]) for k in (20, 28, 36))

    ca_atoms, bonds = [], []
    for k in range(1, n_ca+1):
        i = n+k
        ca_atoms.append(f'{i} SD {res+k} CA CA {i} 2.0')
        # Historical pairdist values were reported to 0.001 nm.
        lengths = [(j, round(dist(xyz(i), xyz(j)), 3)) for j in acidic]
        nearby = [(j, length) for j, length in lengths if length <= 0.6]
        if not nearby:
            raise ValueError(f'No acidic SC1 within 0.6 nm of calcium {i}')
        bonds.extend(f'{i} {j} 1 {length} 100.0' for j, length in nearby)
    lines[stop+1:stop+1] = [';CA bonds', *bonds]
    lines[stop:stop] = [*ca_atoms, '']
    out = src.with_name('protein_CA.itp')
    out.write_text('\n'.join(lines) + '\n')
    return str(out), acidic
