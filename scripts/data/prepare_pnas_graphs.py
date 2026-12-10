"""Build missing cached PNAS PF graphs from already extracted surface NPZ files."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
import torch
from pgr.data.preprocess import build

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--parents', nargs='+', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for parent in args.parents:
        if Path(parent).name != parent:
            parser.error('Each parent must be a case ID, not a path.')
        case = args.dataset/'cases'/parent
        build(case, mode='coarse', with_cache=True)
