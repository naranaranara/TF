"""Train PGR with --data and --output, or run train.py gpr --output <file.joblib>.

Base   one-step coordinate model, 50 epochs (stage defaults of pgr.train_stage).
PRG    Base + pair-gap terms, 25 epochs, from the Base best checkpoint.
L      joint GNN + K1 refiner with R15 detached prefixes, from the PRG best checkpoint:
       100 epochs, Adam lr 1e-5 with cosine decay to 1e-6, last epoch kept.

Each fold writes <output>/<fold>/{split.json, base/, prg/, best.pt, history.json}.
<output>/<fold>/best.pt is the fold's final PGR. Re-running resumes L from the most recent completed epoch.

Example:
  python -B main/train.py --data data_files/PNAS_dataset_v2 --output runs/pgr --folds A --device cuda:0
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "main/core"))

import torch

from pgr import (
    load_sequences,
    read_split,
    rollout_metrics,
    SEED,
    L_EPOCHS,
    read_folds,
    train_stage,
    ARCHITECTURE,
    build_joint,
    preflight,
    train_epoch,
    restore_rng,
    rng_payload,
    seed_all,
    write_json,
    digest,
)

L_LR = 1e-5
L_ETA_MIN = 1e-6


def save(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def stage(name, data, split_path, folder, device, smoke, checkpoint=None, *, seed=SEED):
    """Run a Base/PRG stage through the staged trainer unless it already finished."""
    output = folder / name
    if (output / 'best.pt').exists() and (output / 'training_report.json').exists():
        saved = torch.load(output / 'best.pt', map_location='cpu', weights_only=True)
        split, fingerprint = read_split(data, split_path)
        if (saved['config']['seed'] != seed or saved['smoke_only'] != smoke
                or saved['data_fingerprint'] != fingerprint or saved['split'] != split or saved['stage'] != name):
            raise ValueError(f'{output} has incompatible settings. Choose a separate output directory.')
        print(f'{name}: already complete ({output})', flush=True)
        return output / 'best.pt'
    if output.exists():
        raise FileExistsError(f'{output} exists but is incomplete; remove it to restart this stage.')
    train_stage(name, data, split_path, output, device, seed=seed, smoke=smoke, checkpoint=checkpoint)
    return output / 'best.pt'


def train_l(data, split_path, folder, source_path, device, smoke, *, seed=SEED):
    """Joint GNN + K1 refiner from the PRG checkpoint; returns the final checkpoint path."""
    final_path = folder / 'best.pt'
    epochs = 1 if smoke else L_EPOCHS
    split, fingerprint = read_split(data, split_path)
    if final_path.exists():
        saved = torch.load(final_path, map_location='cpu', weights_only=True)
        if saved.get('seed', SEED) != seed:
            raise ValueError('Completed L checkpoint has another seed.')
        if (saved['epoch'] != epochs or saved['smoke_only'] != smoke
                or saved['data_fingerprint'] != fingerprint or saved['split'] != split):
            raise ValueError("Completed L checkpoint has a different schedule.")
        print(f'L: already complete ({final_path})', flush=True)
        return final_path
    source = torch.load(source_path, map_location='cpu', weights_only=True)
    if source['stage'] != 'prg':
        raise ValueError('L starts from a PRG checkpoint.')
    if source['config']['seed'] != seed:
        raise ValueError('L and PRG must use the same seed.')
    if (source['data_fingerprint'] != fingerprint or source['split'] != split
            or source['smoke_only'] != smoke):
        raise ValueError('PRG checkpoint does not match this dataset, split or run type.')
    sequences = load_sequences(data, split, ['train', 'valid'])
    train, valid = sequences['train'], sequences['valid']
    if smoke:
        parent, graphs, radius = train[0]
        train = [(parent, graphs[:16], radius)]
        valid = [(p, g[:5], r) for p, g, r in valid[:1]]
    stats = [value.to(device) for value in source['stats']]
    radius = train[0][2]
    last_path = folder / 'last.pt'
    history = []
    if not last_path.exists():
        seed_all(seed)
        write_json(
            folder / 'preflight.json',
            preflight(build_joint(source, stats, radius, device), source, train, stats, device),
        )
    seed_all(seed)
    model = build_joint(source, stats, radius, device)
    rng = random.Random(seed)
    optimizer = torch.optim.Adam(
        [dict(params=model.base.parameters(), lr=L_LR), dict(params=model.refiner.parameters(), lr=L_LR)],
        eps=1e-8,
        weight_decay=0.0,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=L_ETA_MIN)
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        if saved['data_fingerprint'] != fingerprint or saved['scheduler']['T_max'] != epochs:
            raise ValueError('Cannot resume with changed data, split or schedule.')
        if saved.get('seed', SEED) != seed:
            raise ValueError('Cannot resume L with another seed.')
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
        value = rollout_metrics(model, valid, stats)['mean_position_error_um']
        if value is None or not math.isfinite(value) or not math.isfinite(training['loss']):
            raise FloatingPointError(f'Nonfinite train or validation metric at epoch {epoch}.')
        history.append(
            dict(
                epoch=epoch,
                lr=lr,
                train=training,
                validation_um=value,
                elapsed_s=time.perf_counter() - started,
            )
        )
        save(
            last_path,
            dict(
                model=model.state_dict(),
                seed=seed,
                data_fingerprint=fingerprint,
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                history=history,
                **rng_payload(rng),
            ),
        )
        print(
            f"L epoch {epoch}/{epochs}: loss {training['loss']:.5g}, validation rollout {value:.4f} um, "
            f"{history[-1]['elapsed_s']:.0f} s",
            flush=True,
        )
    write_json(folder / 'history.json', history)
    final = {key: value.detach().to('cpu', copy=True) for key, value in model.state_dict().items()}
    save(
        final_path,
        dict(
            model=final,
            seed=seed,
            epoch=epochs,
            stats=source['stats'],
            params=source['params'],
            split=split,
            data_fingerprint=fingerprint,
            stage='r15_joint_refiner',
            smoke_only=smoke,
            architecture=ARCHITECTURE,
            validation_um=history[-1]['validation_um'],
            checkpoint_selection='Last epoch (fixed in advance).',
        ),
    )
    return final_path


def train_gpr():
    """Fit the same two GPs used in evaluation, excluding the fixed test set."""
    import joblib
    import gpr as branch

    parser = argparse.ArgumentParser(prog="train.py gpr", description=train_gpr.__doc__)
    parser.add_argument("--data", type=Path, default=branch.TABLE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--surfaces", type=Path, default=branch.SURFACES)
    args = parser.parse_args(sys.argv[2:])
    if args.output.exists():
        parser.error("Choose a new model file.")
    frame = branch.load_train(args.data, verbose=False)
    model, boundary = branch.fit_split(frame, dataset=args.surfaces)
    payload = dict(
        model=model,
        force_model=branch.TIP_MODEL,
        boundary=boundary,
        table_sha256=digest(args.data),
        train_sample_ids=frame.sample_id.tolist(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, args.output)
    units = f"{model.threshold:.6f} mN/um"
    print(f"Fitted {len(frame)} samples, threshold {units}, saved {args.output}")


def main():
    if sys.argv[1:2] == ["gpr"]:
        return train_gpr()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--data', type=Path, required=True, help='Prepared dataset folder (cases/, dataset_manifest.json).'
    )
    parser.add_argument('--folds-config', type=Path, default=ROOT / 'main/core/config/folds_rf3_v2.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument(
        '--folds', nargs='+', help='Run these folds in sequence (default: all).'
    )
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=SEED, help='Seed for Base, PRG and L (default: 11).')
    parser.add_argument(
        '--smoke', action='store_true', help='Tiny run to check the wiring; never a usable model.'
    )
    args = parser.parse_args()
    data, output = args.data.resolve(), args.output.resolve()
    folds, fixed_test = read_folds(args.folds_config)
    selected = args.folds or list(folds)
    if unknown := set(selected) - set(folds):
        parser.error(f'Unknown folds: {sorted(unknown)}')
    torch.set_num_threads(2)
    for name in selected:
        split = dict(schema='pnas-parent-split-v1', **folds[name])
        split['rollout_end'] = 'hold'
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
        print(f'== fold {name}, seed {args.seed}', flush=True)
        base = stage('base', data, split_path, folder, args.device, args.smoke, seed=args.seed)
        prg = stage('prg', data, split_path, folder, args.device, args.smoke, checkpoint=base, seed=args.seed)
        final = train_l(data, split_path, folder, prg, args.device, args.smoke, seed=args.seed)
        print(f'fold {name} finished: {final}', flush=True)


if __name__ == '__main__':
    main()
