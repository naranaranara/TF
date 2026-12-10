"""Predict the four-tip pull-off force for one prepared case graph.

Rolls the case out with every fold of a trained PGR run (or only the folds that held it
out, if it is a development parent), extracts contact features with the fitted regional
thresholds, and scores them with GPR v4.1 fitted on the FE force table. The fold
predictions are combined by the median. If the case itself has rows in the force table,
those rows are left out of the GPR fit.

Example:
  python -B scripts/predict_force.py --graph data_files/PNAS_GPR_aligned_h9_aug_v1/cases/H10p6_P0p7_s10/graphs_coarse.pt --run runs/pgr --thresholds runs/pgr/thresholds.json --gpr-table GPR_v4.1_final/fixed_silicon_rf3_unified_v1/pnas_gpr_data.csv --speed 200 500 750
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd
import torch

from pgr.data import pnas
from pgr.evaluation.contact_calibration import contact_mask, gpr_features
from pgr.pipeline import AREA, SEED, design, fit_gpr, graph_geometry, load_fold_model, predict_force, read_folds, rollout
from pgr.training.runtime_utils import seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--graph', type=Path, required=True, help='graphs_coarse.pt of the case (preload -> hold -> settle).')
    parser.add_argument('--run', type=Path, required=True, help='Output folder of train_pgr.py.')
    parser.add_argument('--thresholds', type=Path, required=True, help='Output of fit_contact_thresholds.py.')
    parser.add_argument('--gpr-table', type=Path, required=True, help='FE force table (pnas_gpr_data.csv).')
    parser.add_argument('--speed', type=float, nargs='+', required=True, help='Retraction speeds in um/s.')
    parser.add_argument('--folds-config', type=Path, default=ROOT / 'configs/folds_rf3.json')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--allow-smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    graphs, metadata = pnas.load_case(args.graph)
    parent, radius = metadata['case_id'], float(metadata['collision_radius_m'])
    height, preload = design(graphs[0])
    geometry = graph_geometry(graphs[0])
    thresholds = json.loads(args.thresholds.read_text(encoding='utf-8'))['thresholds_um']
    folds, _ = read_folds(args.folds_config)
    held = [name for name, split in folds.items() if parent in split['test']]
    seen = [name for name, split in folds.items() if parent in split['train'] + split['valid']]
    names = held or [name for name in folds if name not in seen]
    if not names:
        raise ValueError(f'Every fold trained on {parent}.')
    gpr, _, _ = fit_gpr(args.gpr_table, exclude=[parent])
    seed_all(SEED)
    rows = {}
    for name in names:
        network, stats, _ = load_fold_model(args.run, name, args.device, radius, args.allow_smoke)
        position = rollout(network, graphs, stats, radius)
        features = gpr_features(geometry, position, contact_mask(geometry, position, thresholds))
        frame = pd.DataFrame([dict(features, tip_height_um=height, physical_retract_speed_um_s=speed) for speed in args.speed])
        force, branch = predict_force(gpr, frame)
        rows[name] = dict(features=features, force_uN=force.tolist(), branch=branch.tolist())
    area = float(np.median([row['features'][AREA] for row in rows.values()]))
    result = dict(parent=parent, height_um=height, preload_mN=preload, folds_used=names, thresholds_um=thresholds,
                  contact_area_pct=100 * area,
                  predictions=[dict(speed_um_s=speed, force_uN=float(np.median([row['force_uN'][i] for row in rows.values()])))
                               for i, speed in enumerate(args.speed)],
                  per_fold=rows)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
