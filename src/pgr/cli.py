"""PNAS PGR training, evaluation, and pull-off force inference commands."""
import argparse
import importlib
import sys
import runpy
from pgr._paths import ROOT

STAGES = {'train': 'pushforward', 'base': 'base', 'prg': 'prg', 'evaluate': 'evaluate'}
UTILITIES = {'continue': 'training.continuation', 'export': 'evaluation.export', 'diagnose': 'evaluation.contact'}
UTILITIES.update({'refiner-train':'training.refiner_trainer',
    'refiner-evaluate':'evaluation.refiner_cli','benchmark':'training.benchmark',
    'compare':'evaluation.comparison'})
SCRIPT_COMMANDS = {
    'random-pf':'training/run_pnas_random_pf.py',
    'r15':'training/train_pnas_r15_joint.py',
    'predict-force':'evaluation/predict_pnas_force.py',
    'refiner':'training/train_pnas_refiner.py',
    'contact':'evaluation/evaluate_pnas_contact_statistics.py',
    'status':'tools/pnas_training_status.py',
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=[*STAGES, *UTILITIES, *SCRIPT_COMMANDS], help='train: staged PF; r15: joint K1; contact: saved contact statistics')
    # Only parse the command here so --help and remaining flags reach its parser.
    command = parser.parse_args(argv[:1]).command
    forwarded = argv[1:]
    if any(flag == '--stage' or flag.startswith('--stage=') for flag in forwarded):
        parser.error('Choose the stage with the command: base, prg, train or evaluate.')
    if command in STAGES:
        module = importlib.import_module('pgr.training.trainer')
        return module.main(forwarded, stage=STAGES[command])
    original = sys.argv
    try:
        sys.argv = [original[0] + ' ' + command, *forwarded]
        if command in SCRIPT_COMMANDS:
            return runpy.run_path(str(ROOT/'scripts'/SCRIPT_COMMANDS[command]),run_name='__main__')
        module = importlib.import_module('pgr.' + UTILITIES[command])
        return module.main()
    finally:
        sys.argv = original
