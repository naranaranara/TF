"""Fit the regional contact gap thresholds on out-of-fold PGR positions.

Every development parent is rolled out with the fold that held it out. The tip and middle
gap thresholds are chosen to minimise the equal-parent closed-node-fraction error against
FE contact on all of these out-of-fold predictions. predict_force.py uses the result.

Example:
  python -B scripts/fit_contact_thresholds.py --data data_files/PNAS_GPR_aligned_h9_aug_v1 --run runs/pgr --output runs/pgr/thresholds.json
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import torch

from pgr.data import pnas
from pgr.data.trajectory import load_sequences
from pgr.evaluation.contact_calibration import contact_mask, fit_thresholds, gpr_features
from pgr.pipeline import AREA, SEED, fe_contact, load_fold_model, read_folds, rollout
from pgr.training.runtime_utils import seed_all, write_json

GRID = np.round(np.arange(0, 0.6001, 0.005), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True, help='Output folder of train_pgr.py.')
    parser.add_argument('--folds-config', type=Path, default=ROOT / 'configs/folds_rf3.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--allow-smoke', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file.')
    torch.set_num_threads(2)
    folds, _ = read_folds(args.folds_config)
    samples, held_by = [], {}
    seed_all(SEED)
    for name, split in folds.items():
        sequences = load_sequences(pnas, args.data, dict(test=split['test']), ['test'])['test']
        network, stats, _ = load_fold_model(args.run, name, args.device, sequences[0][2], args.allow_smoke)
        for parent, graphs, radius in sequences:
            geometry, closed, fe_position = fe_contact(args.data, parent)
            samples.append(dict(parent=parent, geometry=geometry, position=rollout(network, graphs, stats, radius),
                                closed=closed, fe_position=fe_position))
            held_by[parent] = name
            print(f'rolled out {parent} with fold {name}', flush=True)
    parents = [s['parent'] for s in samples]
    fit = fit_thresholds([{k: s[k] for k in ('parent', 'geometry', 'position', 'closed')} for s in samples], parents, GRID)
    thresholds = fit['thresholds_um']
    rows = []
    for s in samples:
        predicted = gpr_features(s['geometry'], s['position'], contact_mask(s['geometry'], s['position'], thresholds))
        fe = gpr_features(s['geometry'], s['fe_position'], s['closed'])
        rows.append(dict(parent=s['parent'], fold=held_by[s['parent']], area_pct=100 * predicted[AREA],
                         fe_area_pct=100 * fe[AREA]))
    area_mae = float(np.mean([abs(r['area_pct'] - r['fe_area_pct']) for r in rows]))
    write_json(args.output, dict(thresholds_um=thresholds, grid_um=GRID.tolist(), fit_parents=parents,
                                 run=str(args.run), out_of_fold_area_mae_pp=area_mae, parents=rows,
                                 selection=fit['selection']))
    print(f'thresholds {thresholds}, out-of-fold area MAE {area_mae:.2f} pp -> {args.output}', flush=True)


if __name__ == '__main__':
    main()
