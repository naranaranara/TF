"""PNAS parent trajectories: Base -> PGR -> random pushforward.

Uses the dataset's SI/variable-dt adapter and this repository's backbone/loss.
Fine-tuning inherits validation-selected weights and train-only statistics.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

import pgr.models.gnn as backbone
from pgr._paths import ROOT as HERE
DEFAULT_ROOT = HERE / 'data_files/PNAS_GPR_aligned_v1'
PARAMS = (6, 4, 64, 64, 128, 3, 128, 3, 128, 3, 128, 3, 5, 128, 2, 3, 9, 64, 64, 128, 2, 4, 64, 128, 3, 128, 3, 64)
SCHEMA = 'pnas-staged-pgr-v1'


from pgr.data.trajectory import read_adapter, read_split, load_sequences, graph_list
from pgr.training.pushforward import pushforward_loss, update, train_epoch
from pgr.evaluation.pnas import one_step_metrics, rollout_metrics
from pgr.training.checkpoint import write_json, save_checkpoint, load_checkpoint
from pgr.losses.pgr import objective  # Historical refiner runtime imports this API.


def run(args, rollout_evaluator=None):
    evaluate_rollout = rollout_evaluator or rollout_metrics
    args.root = args.root.resolve()
    args.output_dir = args.output_dir.resolve()
    args.split = (args.split or args.root / 'splits/default.json').resolve()
    if args.output_dir.exists():
        raise FileExistsError(f'Use a new output directory: {args.output_dir}')
    adapter = read_adapter(args.root)
    split, fingerprint = read_split(args.root, args.split)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; choose a CUDA Python environment or --device cpu.')
    source = None
    if args.checkpoint:
        source = load_checkpoint(args.checkpoint, device='cpu')
        if source.get('schema') != SCHEMA or source.get('data_fingerprint') != fingerprint:
            raise ValueError('Checkpoint must come from this staged runner with the same dataset/split.')
        expected = {'prg': 'base', 'pushforward': 'prg'}.get(args.stage)
        if expected and source['stage'] != expected:
            raise ValueError(f'{args.stage} requires a {expected} checkpoint.')
        if source['smoke_only'] and not args.smoke:
            raise ValueError('Smoke checkpoints cannot initialize production training/evaluation.')
        if args.stage != 'evaluate' and source['config']['seed'] != args.seed:
            raise ValueError('Use the same seed as the preceding stage.')
    partitions = [args.eval_partition] if args.stage == 'evaluate' else ['train', 'valid']
    sequences = load_sequences(adapter, args.root, split, partitions)
    stats_cpu = source['stats'] if source else adapter.fit_stats(graph_list(sequences['train']))
    stats = [v.to(device) for v in stats_cpu]
    params = source['params'] if source else PARAMS
    radius = sequences[partitions[0]][0][2]
    network = backbone.create_model('proposed_gnn', params, stats, radius, device)
    if source:
        network.load_state_dict(source['model'], strict=True)
    args.output_dir.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(checkpoint_selection='validation full-rollout mean position error' if args.stage == 'pushforward' else 'validation one-step mean position error',
                  position_error='mean Euclidean node error; um', pushforward_depths=[0, 1, 2, 4],
                  pushforward_batch_size=1, stats_source='preceding checkpoint' if source else 'train parents only')
    write_json(args.output_dir / 'config.json', config)
    if args.stage == 'evaluate':
        report = {'partition': args.eval_partition, 'checkpoint': str(args.checkpoint.resolve()),
                  'smoke_only': args.smoke,
                  'one_step': one_step_metrics(adapter, network, sequences[args.eval_partition], stats, args.batch_size, args.smoke),
                  'rollout': rollout_metrics(adapter, network, sequences[args.eval_partition], stats, 5 if args.smoke else None)}
        write_json(args.output_dir / 'evaluation_report.json', report)
        print(json.dumps(report), flush=True)
        return report
    optimizer = torch.optim.Adam(network.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=args.adam_eps)
    rng = random.Random(args.seed)
    best, best_epoch = math.inf, None
    history = []
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        start_time = time.perf_counter()
        training = train_epoch(args, adapter, network, optimizer, sequences['train'], stats, rng)
        valid = one_step_metrics(adapter, network, sequences['valid'], stats, args.batch_size, args.smoke)
        closed = None
        selection = valid['mean_position_error_um']
        if args.stage == 'pushforward':
            closed = evaluate_rollout(adapter, network, sequences['valid'], stats, 5 if args.smoke else None)
            selection = closed['mean_position_error_um']
        row = {'epoch': epoch, 'train': training, 'valid_one_step': valid,
               'valid_rollout': closed, 'selection_value_um': selection, 'elapsed_s': time.perf_counter() - start_time}
        history.append(row)
        checkpoint = {'schema': SCHEMA, 'stage': args.stage, 'model': network.state_dict(),
                      'optimizer': optimizer.state_dict(), 'stats': [v.cpu() for v in stats],
                      'params': tuple(params), 'split': split, 'data_fingerprint': fingerprint,
                      'epoch': epoch, 'smoke_only': args.smoke, 'config': config, 'metrics': row}
        save_checkpoint(args.output_dir / 'last.pt', checkpoint)
        if selection is not None and math.isfinite(selection) and selection < best:
            best, best_epoch = selection, epoch
            save_checkpoint(args.output_dir / 'best.pt', checkpoint)
        with (args.output_dir / 'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        print(json.dumps({'stage': args.stage, 'epoch': epoch, 'loss': training['loss'],
                          'selection_um': selection, 'best_um': best if math.isfinite(best) else None,
                          'elapsed_s': row['elapsed_s'], 'q_counts': training['q_counts']}), flush=True)
    if best_epoch is None:
        raise RuntimeError('No finite validation checkpoint; inspect history.jsonl before continuing.')
    selected = load_checkpoint(args.output_dir / 'best.pt', device=device)
    network.load_state_dict(selected['model'])
    validation_rollout = evaluate_rollout(adapter, network, sequences['valid'], stats, 5 if args.smoke else None)
    report = {'stage': args.stage, 'smoke_only': args.smoke, 'best_epoch': best_epoch,
              'best_value_um': best, 'best_checkpoint': str(args.output_dir / 'best.pt'),
              'source_checkpoint': config['checkpoint'], 'test_used': False,
              'validation_rollout': validation_rollout, 'history': history}
    write_json(args.output_dir / 'training_report.json', report)
    print(f"{'SMOKE_ONLY' if args.smoke else 'TRAINING_FINISHED'} {args.output_dir / 'best.pt'}", flush=True)
    return report


def parser(stage=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--split', type=Path)
    if stage is None:
        p.add_argument('--stage', choices=('base', 'prg', 'pushforward', 'evaluate'), required=True)
    else:
        p.set_defaults(stage=stage)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int, default=2, help='Base/PGR and one-step validation; pushforward uses one window per update.')
    p.add_argument('--lr', type=float)
    p.add_argument('--weight-decay', type=float)
    p.add_argument('--adam-eps', type=float)
    p.add_argument('--grad-clip', type=float, default=2.)
    p.add_argument('--lambda-position', type=float, default=3.)
    p.add_argument('--lambda-prg', type=float)
    p.add_argument('--closing-weight', type=float, default=1.)
    p.add_argument('--q0-probability', type=float, default=.4)
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--smoke', action='store_true', help='One update per stage, five rollout steps; never a production checkpoint.')
    p.add_argument('--eval-partition', choices=('valid', 'test'), default='valid')
    return p


def main(argv=None, stage=None):
    p = parser(stage=stage)
    args = p.parse_args(argv)
    if args.stage != 'base' and args.checkpoint is None:
        p.error('--checkpoint is required for PGR, pushforward, and evaluation.')
    if args.stage == 'base' and args.checkpoint:
        p.error('Base starts from random weights; omit --checkpoint.')
    push = args.stage == 'pushforward'
    args.epochs = args.epochs if args.epochs is not None else (25 if args.stage == 'prg' else 50)
    args.lr = args.lr if args.lr is not None else (1e-5 if push else 3e-4)
    args.weight_decay = args.weight_decay if args.weight_decay is not None else (0. if push else 1e-6)
    args.adam_eps = args.adam_eps if args.adam_eps is not None else (1e-8 if push else 1e-6)
    args.lambda_prg = args.lambda_prg if args.lambda_prg is not None else (0. if args.stage == 'base' else .5)
    if args.stage == 'base' and args.lambda_prg != 0:
        p.error('Base must use --lambda-prg 0.')
    if args.stage in ('prg', 'pushforward') and args.lambda_prg <= 0:
        p.error('PGR stages require --lambda-prg > 0.')
    if args.epochs <= 0 or args.batch_size <= 0 or args.lr <= 0 or not 0 <= args.q0_probability <= 1:
        p.error('epochs, batch-size, lr must be positive; q0-probability must be in [0,1].')
    run(args)


if __name__ == '__main__':
    main()

