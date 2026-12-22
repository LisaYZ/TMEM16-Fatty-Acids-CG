from pathlib import Path
import os
import numpy as np
import csv

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'Raw_Data'

DISTANCE_MATRIX_DIR = Path(__file__).resolve().parent
DISTANCE_MATRIX = {
    "Simple": [os.path.join(DISTANCE_MATRIX_DIR, "AA_all_residues_SIMP_20261220",  f"SIMP_{p}pct_REP{r}.npy") for p in (0, 1, 5) for r in range(1,4)],
    "Cyto+": [os.path.join(DISTANCE_MATRIX_DIR, "AA_all_residues_CYTO_20261220", f"CYTO_{p}pct_REP{r}.npy") for p in (0, 1, 5) for r in range(1,4)]
}
SITE_RESIDS = {
    "site 1": [432, 435, 439, 612, 616, 346, 350, 354, 1490, 1493, 1487, 421, 429]
,
    "site 2":  [163, 164, 162, 160, 159, 158, 183, 180, 586, 587]
,
    "site 3": [454, 629, 637, 690, 713]
}

def AA_number_per_site(cutoff):
    from tqdm import tqdm
    results = {}
    for k, path in (DISTANCE_MATRIX.items()):
        for i, d in tqdm(enumerate(path), desc=f"Processing {k}"):
            if not os.path.exists(d):
                print(f"File not found: {d}")
                continue
            dist = np.load(d)
            contact_map = dist < cutoff
            del dist

            with np.load(Path(d).with_suffix(".meta.npz")) as meta:
                col = np.argsort(meta["protein_reference_index0"])
            for site, indices in SITE_RESIDS.items():
                ref = np.array(indices)
                copies = col[np.stack([ref, (ref+760)%1520])]

                contacts = contact_map[:,:, copies]
                results[k, i, site] = {
                    "total_contacts": contacts.sum(),
                    "mean_AA": contacts.any(axis=3).sum(axis=1).mean()
                }
            del contacts, contact_map
    return results


results = {}
with (RAW / 'pip2_titration/PIP2_titration_results.csv').open() as stream:
    for row in csv.DictReader(stream):
        assert float(row['cutoff_A']) == 8
        i = (0, 1, 5).index(int(row['pip2_pct'])) * 3 + int(row['replica']) - 1
        results[row['membrane'], i, row['site']] = {
            'mean_AA': float(row['mean_AA']), 'total_contacts': int(row['total_contacts'])
        }
# To recompute instead, provide the original matrices and run: results = AA_number_per_site(cutoff=8)

for memb, paths in DISTANCE_MATRIX.items():
    summary = {}
    for metric in ('mean_AA', 'total_contacts'):
        site_names = SITE_RESIDS.keys()
        n_rep = 3
        n_pct = 3
        data = np.full((len(site_names), n_pct, n_rep), np.nan)
        for i, path in enumerate(paths):
            _, pct, rep = Path(path).stem.split("_")
            condition_index = ("0pct", "1pct", "5pct").index(pct)
            rep_index = int(rep.removeprefix("REP")) - 1

            for site_index, site_name in enumerate(site_names):
                if (memb, i, site_name) not in results:
                    if metric == 'mean_AA':
                        print('Missing result:', memb, pct, rep, site_name)
                    continue
                data[site_index, condition_index, rep_index] = results[memb, i, site_name][metric]

        for i in range(n_pct):
            samples = data[:,i,:]
            samples = samples[:,~np.isnan(samples).all(axis=0)]
            n = samples.shape[1]

            if n == 0:
                summary[f'{metric}_{i}_samples'] = samples
                continue

            mean = samples.mean(axis=1)
            error = samples.std(axis=1, ddof=1) if n>1 else None

            summary[f'{metric}_{i}_samples'] = samples
            summary[f'{metric}_{i}_mean'] = mean
            if n > 1:
                summary[f'{metric}_{i}_error'] = error
    np.savez_compressed(RAW / 'pip2_titration' / f'{memb}_competition_plot.npz',
                        site_names=list(site_names), **summary)
