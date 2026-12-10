"""Train the PGR for every fold: Base -> PRG -> L (joint GNN + K1 refiner).

Base   one-step coordinate model, 50 epochs (stage defaults of pgr.training.trainer).
PRG    Base + pair-gap terms, 25 epochs, from the Base best checkpoint.
L      joint GNN + K1 refiner with R15 detached prefixes, from the PRG best checkpoint:
       100 epochs, Adam lr 1e-5 with cosine decay to 1e-6, last epoch kept.

Each fold writes <output>/<fold>/{split.json, base/, prg/, best.pt, history.json}.
<output>/<fold>/best.pt is the fold's final PGR. Re-running the same command resumes.

Example:
  python -B scripts/train_pgr.py --data data_files/PNAS_GPR_aligned_h9_aug_v1 --output runs/pgr --folds A --device cuda:0
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import torch

from pgr.data import pnas
from pgr.data.trajectory import load_sequences, read_split
from pgr.evaluation.pnas import rollout_metrics
from pgr.pipeline import SEED, read_folds
from pgr.training import trainer
from pgr.training.r15_joint import ARCHITECTURE, build_joint, preflight, train_epoch
from pgr.training.runtime_utils import restore_rng, rng_payload, seed_all, write_json

L_EPOCHS = 100
L_LR = 1e-5
L_ETA_MIN = 1e-6
CHECKPOINT_EVERY = 10


def save(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def stage(name, data, split_path, folder, device, smoke, checkpoint=None):
    """Run a Base/PRG stage through the staged trainer unless it already finished."""
    output = folder / name
    if (output / 'best.pt').exists() and (output / 'training_report.json').exists():
        print(f'{name}: already complete ({output})', flush=True)
        return output / 'best.pt'
    if output.exists():
        raise FileExistsError(f'{output} exists but is incomplete; remove it to restart this stage.')
    argv = ['--root', str(data), '--split', str(split_path), '--output-dir', str(output),
            '--device', device, '--seed', str(SEED)]
    if checkpoint is not None:
        argv += ['--checkpoint', str(checkpoint)]
    if smoke:
        argv.append('--smoke')
    trainer.main(argv, stage=name)
    return output / 'best.pt'


def train_l(data, split_path, folder, source_path, device, smoke):
    """Joint GNN + K1 refiner from the PRG checkpoint; returns the final checkpoint path."""
    final_path = folder / 'best.pt'
    if final_path.exists():
        print(f'L: already complete ({final_path})', flush=True)
        return final_path
    split, fingerprint = read_split(data, split_path)
    source = torch.load(source_path, map_location='cpu', weights_only=True)
    if source['stage'] != 'prg':
        raise ValueError('L starts from a PRG checkpoint.')
    sequences = load_sequences(pnas, data, split, ['train', 'valid'])
    train, valid = sequences['train'], sequences['valid']
    epochs = 1 if smoke else L_EPOCHS
    if smoke:
        parent, graphs, radius = train[0]
        train = [(parent, graphs[:16], radius)]
        valid = [(p, g[:5], r) for p, g, r in valid[:1]]
    stats = [value.to(device) for value in source['stats']]
    radius = train[0][2]
    last_path = folder / 'last.pt'
    history = []
    if not last_path.exists():
        seed_all(SEED)
        write_json(folder / 'preflight.json', preflight(build_joint(source, stats, radius, device), source, train, stats, device))
    seed_all(SEED)
    model = build_joint(source, stats, radius, device)
    rng = random.Random(SEED)
    optimizer = torch.optim.Adam([dict(params=model.base.parameters(), lr=L_LR),
                                  dict(params=model.refiner.parameters(), lr=L_LR)], eps=1e-8, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=L_ETA_MIN)
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        restore_rng(saved, rng)
        history = saved['history']
        del saved
        print(f'L: resuming after epoch {len(history)}', flush=True)
    for epoch in range(len(history) + 1, epochs + 1):
        started = time.perf_counter()
        lr = optimizer.param_groups[0]['lr']
        training = train_epoch(model, optimizer, train, stats, rng)
        scheduler.step()
        value = rollout_metrics(pnas, model, valid, stats)['mean_position_error_um']
        if value is None or not math.isfinite(value) or not math.isfinite(training['loss']):
            raise FloatingPointError(f'Nonfinite train or validation metric at epoch {epoch}.')
        history.append(dict(epoch=epoch, lr=lr, train=training, validation_um=value,
                            elapsed_s=time.perf_counter() - started))
        if epoch % CHECKPOINT_EVERY == 0 or epoch == epochs:
            save(folder / f'epoch_{epoch:03d}.pt', dict(model=model.state_dict(), epoch=epoch))
        save(last_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), history=history, **rng_payload(rng)))
        print(f"L epoch {epoch}/{epochs}: loss {training['loss']:.5g}, validation rollout {value:.4f} um, "
              f"{history[-1]['elapsed_s']:.0f} s", flush=True)
    write_json(folder / 'history.json', history)
    final = {key: value.detach().to('cpu', copy=True) for key, value in model.state_dict().items()}
    save(final_path, dict(model=final, epoch=epochs, stats=source['stats'], params=source['params'], split=split,
                          data_fingerprint=fingerprint, stage='r15_joint_refiner', smoke_only=smoke,
                          architecture=ARCHITECTURE, validation_um=history[-1]['validation_um'],
                          checkpoint_selection='Last epoch (fixed in advance).'))
    return final_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, required=True, help='Prepared dataset folder (cases/, dataset_manifest.json).')
    parser.add_argument('--folds-config', type=Path, default=ROOT / 'configs/folds_rf3.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--folds', nargs='+', help='Train only these folds (one worker per fold runs them in parallel).')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true', help='Tiny run to check the wiring; never a usable model.')
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    folds, fixed_test = read_folds(args.folds_config)
    selected = args.folds or list(folds)
    if unknown := set(selected) - set(folds):
        parser.error(f'Unknown folds: {sorted(unknown)}')
    torch.set_num_threads(2)
    for name in selected:
        split = dict(schema='pnas-parent-split-v1', **folds[name])
        if set(fixed_test) & {p for part in split.values() if isinstance(part, list) for p in part}:
            raise ValueError(f'Fold {name} uses a fixed-test parent.')
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        split_path = folder / 'split.json'
        if split_path.exists():
            if json.loads(split_path.read_text(encoding='utf-8')) != split:
                raise ValueError(f'{split_path} differs from the fold configuration.')
        else:
            write_json(split_path, split)
        print(f'== fold {name}', flush=True)
        base = stage('base', data, split_path, folder, args.device, args.smoke)
        prg = stage('prg', data, split_path, folder, args.device, args.smoke, checkpoint=base)
        final = train_l(data, split_path, folder, prg, args.device, args.smoke)
        print(f'fold {name} finished: {final}', flush=True)


if __name__ == '__main__':
    main()
