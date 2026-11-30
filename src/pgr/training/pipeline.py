"""Run the authorized PNAS training stages sequentially and record their status."""
from pathlib import Path
import argparse
import datetime as dt
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / 'pipeline_status.json'
    if status_path.exists() or any((root / name).exists() for name in ('base', 'prg', 'pushforward')):
        raise FileExistsError('Use a new run directory.')
    state = {'started_at': dt.datetime.now().isoformat(), 'pid': os.getpid(),
             'output_root': str(root), 'device': args.device, 'completed_stages': [],
             'status': 'running', 'stage': None}

    def save():
        temp = status_path.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2), encoding='utf-8')
        temp.replace(status_path)

    def execute(name, command):
        state.update(stage=name, stage_started_at=dt.datetime.now().isoformat())
        save()
        print('START ' + name, flush=True)
        with (root / (name + '.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{name} failed with exit code {result.returncode}; see {root / (name + ".log")}')
        state['completed_stages'].append(name)
        save()
        print('DONE ' + name, flush=True)

    save()
    try:
        for stage, epochs, lr, strength in [('base', 50, '3e-4', '0'), ('prg', 25, '3e-4', '0.5'), ('pushforward', 50, '1e-5', '0.5')]:
            command = [sys.executable, '-u', str(HERE / 'scripts/pgr.py'), ('train' if stage=='pushforward' else stage), '--epochs', str(epochs), '--lr', lr,
                       '--lambda-prg', strength, '--batch-size', '2', '--seed', '11',
                       '--device', args.device, '--output-dir', str(root / stage)]
            if stage != 'base':
                previous = 'base' if stage == 'prg' else 'prg'
                command += ['--checkpoint', str(root / previous / 'best.pt')]
            execute(stage, command)
        # Test is inspected only after all three validation-selected stages finish.
        execute('test', [sys.executable, '-u', str(HERE / 'scripts/pgr.py'), 'evaluate', '--checkpoint', str(root / 'pushforward/best.pt'),
                        '--eval-partition', 'test', '--device', args.device,
                        '--output-dir', str(root / 'test')])
        execute('prediction_evaluation', [sys.executable, '-u', str(HERE / 'scripts/pgr.py'), 'export',
                                      '--run-root', str(root), '--device', args.device])
        state.update(status='complete', finished_at=dt.datetime.now().isoformat())
        save()
    except BaseException as exc:
        state.update(status='failed', error=str(exc), finished_at=dt.datetime.now().isoformat())
        save()
        raise


if __name__ == '__main__':
    main()

