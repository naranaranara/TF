"""R15-G1 Refiner runtime, reproducible smoke training and numerical evaluation.

Full training is intentionally disabled in this implementation/smoke stage.
All runtime output belongs to the new experiment; baseline paths are read-only.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import pgr.training.trainer as training
import pgr.data.pnas as adapter
from pgr.models.refiner import BaseRefinerPredictor

from pgr.training.runtime_utils import CorrectionAccumulator, digest, gradient_summary, restore_rng, rng_payload, seed_all, write_csv, write_json
from pgr.evaluation.refiner import one_step_diagnostics, rollout_diagnostics
from pgr.training.pushforward import sample_windows, truncated_loss
from pgr.training.refiner_checkpoint import save_checkpoint

SCHEMA = 'pnas-r15-refiner-v1'








def verify_sources(experiment):
    provenance = json.loads((experiment / 'provenance.json').read_text())
    if not provenance.get('source_snapshot_frozen'):
        raise ValueError('Source snapshot must be sealed before formal tests/training.')
    snapshot = experiment / 'source_snapshot'
    if set(p.name for p in snapshot.glob('*.py')) != set(provenance['source_hashes']):
        raise ValueError('Snapshot file inventory changed.')
    for filename, expected in provenance['source_hashes'].items():
        if digest(snapshot / filename) != expected:
            raise ValueError('Snapshot changed: ' + filename)
    for filename, expected in provenance['wrapper_hashes'].items():
        if digest(experiment / 'code' / filename) != expected:
            raise ValueError('Execution wrapper changed: ' + filename)
    if digest(experiment / 'config.json') != provenance['config_sha256']:
        raise ValueError('Frozen experiment config changed.')
    if digest(experiment / 'split.json') != provenance['split_sha256']:
        raise ValueError('Frozen split changed.')
    return provenance


def validate_config(config):
    expected = dict(seed=11, q_values=[0,1,3,7,15], q0_probability=.4, grad_tail=1,
        lambda_position=3., lambda_prg=.5, closing_weight=1., grad_clip=2.,
        batch_size=2, pushforward_batch_size=1)
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError('R15-G1 contract changed: ' + key)
    a = config['architecture']
    for key, value in dict(latent_dim=64, mp_steps=2, node_dim=12, graph_dim=9,
                           output_dim=3, iterations=2, enabled=True,
                           shared_weights=True, zero_output_init=True).items():
        if a[key] != value:
            raise ValueError('REF_K2 contract changed: ' + key)
    if config['mode'] not in ('frozen_base', 'joint'):
        raise ValueError('Unknown training mode.')
    if config['base_lr'] <= 0 or config['refiner_lr'] <= 0:
        raise ValueError('Learning rates must be positive.')


    # Match the original algorithm; record CUDA nondeterminism rather than
    # silently substituting a different graph aggregation implementation.


def build_model(source, stats, radius, device, architecture, mode):
    base = training.backbone.create_model('proposed_gnn', source['params'], stats, radius, device)
    base.load_state_dict(source['model'], strict=True)
    if not all(torch.equal(v.detach().cpu(), source['model'][k]) for k,v in base.state_dict().items()):
        raise AssertionError('PGR Base weights differ after load.')
    return BaseRefinerPredictor(base, architecture, mode).to(device)


def initialize(experiment, mode_key='frozen', device='cuda:0', verify=True, partitions=('train','valid')):
    experiment = Path(experiment).resolve()
    provenance = verify_sources(experiment) if verify else json.loads((experiment/'provenance.json').read_text())
    config = json.loads((experiment/'config.json').read_text())['modes'][mode_key]
    validate_config(config)
    data_root = Path(config['data_root'])
    if verify:
        for filename, expected in provenance['dataset_files'].items():
            if digest(data_root / filename) != expected:
                raise ValueError('Dataset changed: ' + filename)
    if digest(config['parent_checkpoint']) != config['parent_sha256']:
        raise ValueError('Parent checkpoint changed.')
    split, fingerprint = training.read_split(data_root, experiment/'split.json')
    source = torch.load(config['parent_checkpoint'], map_location='cpu', weights_only=True)
    if source['schema'] != training.SCHEMA or source['stage'] != 'prg' or source['epoch'] != 20 or source['smoke_only']:
        raise ValueError('Expected original PGR epoch20 best, not an R15 checkpoint.')
    if source['data_fingerprint'] != fingerprint or source['config']['seed'] != config['seed']:
        raise ValueError('Parent split/seed differs.')
    seed_all(config['seed'])
    device = torch.device(device)
    stats = [v.to(device) for v in source['stats']]
    sequences = training.load_sequences(adapter, data_root, split, partitions)
    radius = sequences[partitions[0]][0][2]
    model = build_model(source, stats, radius, device, config['architecture'], config['mode'])
    return dict(experiment=experiment, provenance=provenance, config=config, split=split,
        fingerprint=fingerprint, source=source, stats=stats, sequences=sequences, model=model, device=device)


def make_optimizer(model, config):
    # Both named groups are kept even when Base is frozen (it receives no grads).
    return torch.optim.Adam([
        dict(params=model.base.parameters(), lr=config['base_lr'], name='base'),
        dict(params=model.refiner.parameters(), lr=config['refiner_lr'], name='refiner')],
        weight_decay=config['weight_decay'], eps=config['adam_eps'])














def checkpoint_payload(context, model, optimizer, window_rng, epoch, best, best_epoch, row, run_config):
    return dict(schema=SCHEMA, stage='pushforward_refiner', smoke_only=True,
        base_state_dict=model.base.state_dict(), refiner_state_dict=model.refiner.state_dict(),
        architecture=context['config']['architecture'], mode=model.mode_name,
        base_params=context['source']['params'], optimizer=optimizer.state_dict(),
        stats=[v.detach().cpu() for v in context['stats']],
        normalization_metadata=context['provenance'].get('normalization_metadata'), split=context['split'],
        data_fingerprint=context['fingerprint'], config=context['config'],
        run_config=run_config, provenance=context['provenance'],
        epoch=epoch, best_value_um=best, best_epoch=best_epoch, metrics=row, **rng_payload(window_rng))




def restore_checkpoint(context, path, optimizer=None, window_rng=None, run_config=None):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload['schema'] != SCHEMA or payload['config'] != context['config']:
        raise ValueError('Incompatible checkpoint configuration.')
    if payload['data_fingerprint'] != context['fingerprint'] or payload['provenance'] != context['provenance']:
        raise ValueError('Checkpoint data/source provenance differs.')
    if run_config is not None and payload['run_config'] != run_config:
        raise ValueError('Resume schedule changed.')
    context['model'].base.load_state_dict(payload['base_state_dict'], strict=True)
    context['model'].refiner.load_state_dict(payload['refiner_state_dict'], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload['optimizer'])
    if window_rng is not None:
        restore_rng(payload, window_rng)
    return payload


def run_smoke(experiment, device='cuda:0', epochs=1, resume=False):
    if epochs not in (1, 2):
        raise ValueError('This stage permits only 1-2 smoke epochs; full training is disabled.')
    context = initialize(experiment, 'frozen', device)
    exp, config, model = context['experiment'], context['config'], context['model']
    check = json.loads((exp/'tests/unit_test_report.json').read_text())
    gradient_checks = json.loads((exp/'tests/gradient_check.json').read_text())
    if check.get('source_snapshot_hash') != context['provenance']['source_snapshot_hash'] or gradient_checks.get('source_snapshot_hash') != context['provenance']['source_snapshot_hash']:
        raise RuntimeError('Test reports belong to a different source snapshot.')
    if check['failed'] or not gradient_checks['passed']:
        raise RuntimeError('Formal unit/gradient checks must pass before smoke training.')
    out = exp/'smoke/frozen'
    if (out/'checkpoints/last.pt').exists() and not resume:
        raise FileExistsError('Smoke output already exists; use explicit resume.')
    optimizer = make_optimizer(model, config)
    rng = random.Random(config['seed'])
    run_config = dict(smoke_only=True, epochs=epochs, device=str(context['device']),
        epoch_definition='all 476 windows across the 7 original training parents',
        full_validation=True, full_training_authorized=False)
    first, best, best_epoch = 1, math.inf, None
    history = []
    if resume:
        checkpoint = restore_checkpoint(context, out/'checkpoints/last.pt', optimizer, rng, run_config)
        first = checkpoint['epoch'] + 1
        best, best_epoch = checkpoint['best_value_um'], checkpoint['best_epoch']
        history = [r for r in json.loads((out/'training/history.json').read_text()) if r['epoch'] < first-1] if (out/'training/history.json').exists() else []
        history.append(checkpoint['metrics'])
    else:
        initial = rollout_diagnostics(model, context['sequences']['valid'], context['stats'])
        write_json(out/'evaluation/initial_validation.json', initial)
        write_json(out/'run_config.json', run_config)
    for epoch in range(first, epochs+1):
        started = time.perf_counter()
        model.train()
        windows = sample_windows(context['sequences']['train'], config['q_values'], rng, config['q0_probability'])
        accumulator = CorrectionAccumulator()
        model.diagnostic_sink = accumulator.add
        losses, grad_base, grad_refiner = [], [], []
        counts = Counter()
        for index, (case_index, start, q) in enumerate(windows, 1):
            case, graphs, radius = context['sequences']['train'][case_index]
            optimizer.zero_grad(set_to_none=True)
            loss = config['lambda_position'] * truncated_loss(adapter, model, graphs, start, q, radius,
                context['stats'], strength=config['lambda_prg'], closing_weight=config['closing_weight'],
                grad_tail=config['grad_tail'])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite terminal objective.')
            loss.backward()
            base_grad, ref_grad = gradient_summary(model.base), gradient_summary(model.refiner)
            if not base_grad['finite'] or not ref_grad['finite']:
                raise FloatingPointError('Nonfinite parameter gradient.')
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            grad_base.append(base_grad['norm']); grad_refiner.append(ref_grad['norm'])
            counts[q] += 1
            if index == 1 or index % 25 == 0 or index == len(windows):
                status = dict(state='frozen_smoke_training', epoch=epoch, epochs=epochs, update=index,
                    updates_per_epoch=len(windows), elapsed_s=time.perf_counter()-started,
                    current_case=case, current_start=start, current_q=q, full_training_started=False)
                write_json(exp/'status.json', status)
                print(json.dumps(status), flush=True)
        model.diagnostic_sink = None
        train_correction = accumulator.summary()
        one_step = one_step_diagnostics(model, context['sequences']['valid'], context['stats'], config['batch_size'])
        closed = rollout_diagnostics(model, context['sequences']['valid'], context['stats'])
        selection = closed['mean_position_error_um']
        improved = math.isfinite(selection) and selection < best
        if improved:
            best, best_epoch = selection, epoch
        row = dict(epoch=epoch, train=dict(loss=float(np.mean(losses)),optimizer_updates=len(losses),
            q_counts=dict(counts), source_order_sha256=hashlib.sha256(json.dumps([(i,s) for i,s,q in windows]).encode()).hexdigest(),
            q0_decisions_sha256=hashlib.sha256(json.dumps([(i,s,q==0) for i,s,q in windows]).encode()).hexdigest(),
            gradient_norm_base_mean=float(np.mean(grad_base)), gradient_norm_refiner_mean=float(np.mean(grad_refiner)),
            corrections=train_correction), valid_one_step=one_step, valid_rollout=closed,
            selection_value_um=selection, elapsed_s=time.perf_counter()-started)
        history.append(row)
        payload = checkpoint_payload(context, model, optimizer, rng, epoch, best, best_epoch, row, run_config)
        if improved:
            save_checkpoint(out/'checkpoints/best.pt', payload)
        save_checkpoint(out/'checkpoints/last.pt', payload)
        write_json(out/'training/history.json', history)
        write_csv(out/'training/history.csv',[dict(epoch=r['epoch'],loss=r['train']['loss'],
            updates=r['train']['optimizer_updates'],base_gradient_norm=r['train']['gradient_norm_base_mean'],
            refiner_gradient_norm=r['train']['gradient_norm_refiner_mean'],elapsed_s=r['elapsed_s']) for r in history])
        write_csv(out/'training/validation.csv',[dict(epoch=r['epoch'],
            y2_rollout_um=r['selection_value_um'],y0_on_refined_trajectory_um=r['valid_rollout']['y0_on_refined_trajectory_mean_um'],
            y2_one_step_um=r['valid_one_step']['mean_position_error_um']) for r in history])
        for case in closed['cases']:
            write_csv(out/'evaluation/valid'/case['case_id']/'per_step.csv',case['per_step'])
        write_json(out/'evaluation/validation.json',closed)
        print(json.dumps(dict(epoch=epoch,loss=row['train']['loss'],validation_um=selection,elapsed_s=row['elapsed_s'])),flush=True)
    # Check every Base tensor after training, not just absence of parameter grads.
    unchanged = all(torch.equal(v.cpu(),context['source']['model'][k]) for k,v in model.base.state_dict().items())
    if not unchanged:
        raise AssertionError('Frozen Base changed.')
    summary = dict(state='complete',smoke_only=True,mode='frozen_base',completed_epochs=epochs,
        best_epoch=best_epoch,best_validation_rollout_um=best,base_unchanged=unchanged,
        test_partition_used=False,full_training_started=False,checkpoint=str(out/'checkpoints/best.pt'),
        last_epoch=history[-1])
    write_json(exp/'tests/smoke_summary.json',summary)
    write_json(out/'training/training_report.json',summary)
    write_json(exp/'status.json',dict(state='smoke_complete_waiting_for_user',full_training_started=False,
        completed_smoke_epochs=epochs,best_validation_rollout_um=best))
    return summary


def evaluate_saved(experiment, checkpoint, device='cuda:0'):
    header = torch.load(checkpoint, map_location='cpu', weights_only=True)
    mode_key = 'frozen' if header['mode'] == 'frozen_base' else 'joint'
    context = initialize(experiment, mode_key, device, partitions=('valid',))
    payload = restore_checkpoint(context, checkpoint)
    report = rollout_diagnostics(context['model'], context['sequences']['valid'], context['stats'])
    report.update(checkpoint=str(checkpoint), epoch=payload['epoch'], smoke_only=payload['smoke_only'])
    return report


def cli(experiment):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true', required=True)
    p.add_argument('--epochs', type=int, choices=(1,2), default=1)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    run_smoke(experiment, args.device, args.epochs, args.resume)



