"""Check prepared cases and write the dataset manifest used to fingerprint training splits.

Run after prepare_pnas_graphs.py. Every case folder under <dataset>/cases must hold
raw_manifest.json, raw_surface.npz and graphs_coarse.pt with a continuous, finite
preload -> hold -> settle trajectory. Contact labels must not appear in the graphs.

An existing manifest is kept unless --replace is given: replacing it changes the split
fingerprints recorded in checkpoints trained on the old manifest.

Example:
  python -B scripts/data/write_dataset_manifest.py --dataset data_files/PNAS_GPR_aligned_h9_aug_v1
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import torch

from pgr.data import pnas
from pgr.data.trajectory import load_sequences


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def check(dataset, parent):
    case = dataset / 'cases' / parent
    for name in ('raw_manifest.json', 'raw_surface.npz', 'graphs_coarse.pt'):
        if not (case / name).is_file():
            raise FileNotFoundError(f'{parent}: missing {name}')
    sequence = load_sequences(pnas, dataset, dict(test=[parent]), ['test'])['test'][0]  # Continuity and dt checks.
    graphs = sequence[1]
    with np.load(case / 'raw_surface.npz', allow_pickle=False) as raw:
        position = raw['position_m']
        if not np.isfinite(position).all():
            raise ValueError(f'{parent}: nonfinite FE positions')
        if not np.array_equal(raw['region_tip'] | raw['region_middle'], raw['body_id'] == 0):
            raise ValueError(f'{parent}: tip/middle regions must cover the PDMS underside')
        for graph in graphs:
            if not torch.isfinite(graph.x).all() or not torch.isfinite(graph.r_nxtstp).all():
                raise ValueError(f'{parent}: nonfinite graph')
            if not torch.equal(graph.r_nxtstp, torch.from_numpy(position[int(graph.raw_target)]).float()):
                raise ValueError(f'{parent}: graph target differs from the FE positions')
            keys = graph.keys() if callable(graph.keys) else graph.keys
            if any(key.lower().startswith(('cpress', 'cstatus', 'copen')) for key in keys):
                raise ValueError(f'{parent}: contact labels must not enter the graph')
    phases = [int(graph.phase_id) for graph in graphs]
    if phases[0] != 0 or phases != sorted(phases) or set(phases) != {0, 1, 2}:
        raise ValueError(f'{parent}: the trajectory must run preload -> hold -> settle')
    return dict(parent=parent, transitions=len(graphs), graph_sha256=sha256(case / 'graphs_coarse.pt'),
                raw_sha256=sha256(case / 'raw_surface.npz'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--replace', action='store_true', help='Overwrite an existing dataset_manifest.json.')
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    target = dataset / 'dataset_manifest.json'
    if target.exists() and not args.replace:
        parser.error(f'{target} exists. Use --replace only if no running training depends on it.')
    torch.set_num_threads(2)
    parents = sorted(p.name for p in (dataset / 'cases').iterdir() if p.is_dir())
    cases = []
    for parent in parents:
        cases.append(check(dataset, parent))
        print(f'checked {parent}: {cases[-1]["transitions"]} transitions', flush=True)
    target.write_text(json.dumps(dict(schema='pnas-dataset-manifest-v2', graph_columns=pnas.GRAPH_COLUMNS,
                                      units='m, N, physical-equivalent s', cases=cases), indent=2) + '\n', encoding='utf-8')
    print(f'wrote {target} ({len(cases)} cases)', flush=True)


if __name__ == '__main__':
    main()
