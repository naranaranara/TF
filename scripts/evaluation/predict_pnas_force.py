"""Predict pull-off force with the R15+K1 settle contact correction and frozen FE GPR."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

import numpy as np

from pgr.force import DATASET, predict
from pgr.training.runtime_utils import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--case', help='Case in the prepared PNAS dataset.')
    source.add_argument('--graph', type=Path, help='Prepared PNAS graphs_coarse.pt for a new case.')
    parser.add_argument('--speed', type=float, nargs='+', required=True, help='Retraction speed in um/s.')
    parser.add_argument('--device', choices=('cuda:0', 'cpu'), default='cuda:0')
    parser.add_argument('--output', type=Path, help='Optional JSON output path.')
    args = parser.parse_args()
    if not np.isfinite(args.speed).all() or min(args.speed) <= 0:
        parser.error('Retraction speeds must be finite and positive.')
    if args.case and Path(args.case).name != args.case:
        parser.error('Provide a case ID or use --graph for a path.')
    graph_path = args.graph if args.graph else DATASET / 'cases' / args.case / 'graphs_coarse.pt'
    if args.output and args.output.exists():
        parser.error('Choose a new output path.')
    result = predict(graph_path, args.speed, args.device)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result if args.output is None else result['summary'], indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
