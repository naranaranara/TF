"""R15+K1 retraining conditions L and P on the RF3 A/B/C folds (contact-loss plan, 2026-11-30).

L: original R15+K1 loss, 100 epochs, cosine lr decay, last-epoch checkpoint.
P: L plus a near-Si-plane vertical gap term at contact-decision scale
   (sigma 0.05 um, band 1.0 um, Huber delta 2). Its weight is fixed per fold before
   training so that, on the initial model, plane term x weight equals the original
   objective over 64 calibration windows drawn with a separate RNG.

Everything else matches PNAS_R15_K1_RF3_contact_20261129_v1: the same Random PF PRG
start, splits, seed, optimizer, R15 prefix depths and data. Each fold runs as its own
worker (``--folds A --gpu 0``); the last worker to finish writes report.json.
Plan: docs/experiment_records/pgr_contact_loss_plan_20261130/README.md
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

if __name__ == '__main__' and '--gpu' in sys.argv[:-1]:
    os.environ['PNAS_R15_GPU'] = sys.argv[sys.argv.index('--gpu') + 1]
import compare_pnas_r15_contact as base  # noqa: E402  (sets CUDA_VISIBLE_DEVICES first)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pgr.data import pnas  # noqa: E402
from pgr.data.abaqus_contact import cstatus_mask  # noqa: E402
from pgr.data.trajectory import load_sequences  # noqa: E402
from pgr.evaluation.contact_calibration import gaps_and_footprint, reference_geometry  # noqa: E402
from pgr.evaluation.pnas import rollout_metrics  # noqa: E402
from pgr.training.pushforward import pushforward_terms  # noqa: E402
from pgr.training.r15_joint import ARCHITECTURE, build_joint, preflight, sample_windows, train_epoch  # noqa: E402
from pgr.training.refiner_experiment import save_weights  # noqa: E402
from pgr.training.runtime_utils import digest, restore_rng, rng_payload, seed_all, write_json  # noqa: E402

EPOCHS = 100
LR = 1e-5
ETA_MIN = 1e-6
CHECKPOINT_EVERY = 10
CALIBRATION_WINDOWS = 64
CALIBRATION_SEED = 1011
PLANE = dict(sigma_m=0.05e-6, band_m=1.0e-6, huber_delta=2.0, target_ratio=1.0)
CONDITIONS = {
    'L': dict(description='Original R15+K1 loss; 100 epochs, cosine lr, last-epoch checkpoint.', plane=None),
    'P': dict(description='L plus near-Si-plane vertical gap term (Huber, sigma 0.05 um, band 1.0 um).', plane=PLANE),
}
STATIC = ('reference_position_m', 'body_id', 'face', 'face_body_id', 'region_tip', 'region_middle')


def make_plan(condition, smoke, device):
    plan = base.make_plan(smoke, device)
    plan.update(
        study='pgr_contact_loss_plan_20261130', condition=condition,
        condition_description=CONDITIONS[condition]['description'],
        epochs=1 if smoke else EPOCHS,
        optimizer=dict(name='Adam', lr=LR, eps=1e-8, weight_decay=0.0, grad_clip=2.0),
        lr_schedule=dict(name='cosine', per='epoch', eta_min=ETA_MIN),
        plane_gap=None if CONDITIONS[condition]['plane'] is None else dict(
            PLANE, weight='calibrated per fold', calibration_windows=CALIBRATION_WINDOWS,
            calibration_seed=CALIBRATION_SEED),
        checkpoint_every_epochs=CHECKPOINT_EVERY,
        checkpoint_selection='Last epoch (fixed in advance). Validation metrics are recorded, not used for selection.',
        baseline_run='experiments/PNAS_R15_K1_RF3_contact_20261129_v1')
    for path in (Path(__file__).resolve(), base.ROOT / 'src/pgr/losses/pgr.py',
                 base.ROOT / 'src/pgr/evaluation/pnas.py'):
        plan['source_sha256'][str(path.relative_to(base.ROOT))] = digest(path)
    return plan


@torch.no_grad()
def calibrate_plane_weight(model, train, stats, plane_references):
    """Weight that makes plane term x weight equal the original objective on the initial model."""
    windows = sample_windows(train, random.Random(CALIBRATION_SEED))[:CALIBRATION_WINDOWS]
    model.eval()
    bases, terms = [], []
    for _, graphs, start, q, radius in windows:
        objective, term = pushforward_terms(pnas, model, graphs, start, q, radius, stats, .5, 1., PLANE,
                                            plane_references=plane_references)
        bases.append(objective)
        terms.append(term)
    mean_base = float(np.mean(torch.stack(bases).cpu().tolist()))
    mean_term = float(np.mean(torch.stack(terms).cpu().tolist()))
    if not (math.isfinite(mean_base) and math.isfinite(mean_term)) or mean_term <= 0:
        raise FloatingPointError('Plane-gap weight calibration failed.')
    return dict(PLANE, weight=PLANE['target_ratio'] * mean_base / mean_term, initial_base_objective=mean_base,
                initial_plane_term=mean_term, windows=len(windows))


def load_contact_references(sequences):
    """Load FE settle references once for the validation fold."""
    references = {}
    for parent, _, _ in sequences:
        with np.load(base.DATASET / 'cases' / parent / 'raw_surface.npz') as raw:
            geometry = reference_geometry({key: raw[key] for key in STATIC})
            closed = cstatus_mask(raw['cstatus'][-1], policy='normal_contact', required=geometry['body_id'] == 0)
            fe_gap, _ = gaps_and_footprint(geometry, raw['position_m'][-1])
        near_open_pdms = (geometry['body_id'] == 0) & ~closed & (fe_gap < 0.5)
        references[parent] = geometry, fe_gap, closed, near_open_pdms
    return references


def contact_metrics(position, reference):
    """Settle-endpoint validation diagnostics near the Si plane."""
    geometry, fe_gap, closed, near_open_pdms = reference
    predicted_gap, inside = gaps_and_footprint(geometry, position)
    edge = near_open_pdms & inside
    error = np.abs(predicted_gap - fe_gap)
    return dict(closed_abs_z_error_um=float(error[closed].mean()) if closed.any() else None,
                edge_abs_z_error_um=float(error[edge].mean()) if edge.any() else None,
                closed_gap_median_um=float(np.median(predicted_gap[closed])) if closed.any() else None,
                edge_below_005um_fraction=float((predicted_gap[edge] < 0.05).mean()) if edge.any() else None)


def train_fold(folder, fold_name, plan, status):
    fold = plan['folds'][fold_name]
    split, device = fold['split'], plan['device']
    source = torch.load(base.REFERENCE / fold_name / 'prg/best.pt', map_location='cpu', weights_only=True)
    sequences = load_sequences(pnas, base.DATASET, split, ['train', 'valid'])
    train, valid = sequences['train'], sequences['valid']
    if plan['smoke_only']:
        parent, graphs, radius = train[0]
        train = [(parent, graphs[:16], radius)]
    stats = [value.to(device) for value in source['stats']]
    radius = train[0][2]
    last_path = folder / 'last.pt'
    history = []
    plane = None
    plane_references = {} if plan['plane_gap'] is not None else None
    if not last_path.exists():
        status(phase='preflight')
        seed_all(base.SEED)
        write_json(folder / 'preflight.json', preflight(build_joint(source, stats, radius, device), source, train, stats, device))
        if plan['plane_gap'] is not None:
            status(phase='plane_weight_calibration')
            seed_all(base.SEED)
            plane = calibrate_plane_weight(build_joint(source, stats, radius, device), train, stats, plane_references)
            write_json(folder / 'plane_calibration.json', plane)
    elif plan['plane_gap'] is not None:
        plane = base.read(folder / 'plane_calibration.json')
    # Same seeding as the baseline runner, after calibration, so L and P see identical windows.
    seed_all(base.SEED)
    model = build_joint(source, stats, radius, device)
    rng = random.Random(base.SEED)
    optimizer = torch.optim.Adam([dict(params=model.base.parameters(), lr=LR),
                                  dict(params=model.refiner.parameters(), lr=LR)], eps=1e-8, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=plan['epochs'], eta_min=ETA_MIN)
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        restore_rng(saved, rng)
        history = saved['history']
        del saved
        if history:
            row = history[-1]
            status(epoch=row['epoch'], completed_epochs=len(history), last_loss=row['train']['loss'],
                   last_validation_um=row['validation_um'], epoch_elapsed_s=row['elapsed_s'])
    references = load_contact_references(valid) if len(history) < plan['epochs'] else {}
    for epoch in range(len(history) + 1, plan['epochs'] + 1):
        started = time.perf_counter()
        lr = optimizer.param_groups[0]['lr']
        status(phase='training', epoch=epoch, completed_epochs=epoch - 1, update=0, lr=lr)
        training = train_epoch(model, optimizer, train, stats, rng, status, plane, plane_references=plane_references)
        scheduler.step()
        status(phase='validation')
        validation_contact = {}

        def record_contact(parent, position):
            validation_contact[parent] = contact_metrics(position.numpy(), references[parent])

        value = rollout_metrics(pnas, model, valid, stats, on_endpoint=record_contact)['mean_position_error_um']
        if value is None or not math.isfinite(value) or not math.isfinite(training['loss']):
            raise FloatingPointError(f'Nonfinite train or validation metric in fold {fold_name}, epoch {epoch}.')
        row = dict(epoch=epoch, lr=lr, train=training, validation_um=value,
                   validation_contact=validation_contact, elapsed_s=time.perf_counter() - started)
        history.append(row)
        if epoch % CHECKPOINT_EVERY == 0 or epoch == plan['epochs']:
            save_weights(folder / f'epoch_{epoch:03d}.pt', dict(model=model.state_dict(), epoch=epoch))
        save_weights(last_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     scheduler=scheduler.state_dict(), history=history, **rng_payload(rng)))
        status(phase='epoch_complete', completed_epochs=epoch, last_loss=training['loss'],
               last_validation_um=value, epoch_elapsed_s=row['elapsed_s'])
    write_json(folder / 'history.json', history)
    final = {key: value.detach().to('cpu', copy=True) for key, value in model.state_dict().items()}
    save_weights(folder / 'best.pt', dict(
        model=final, epoch=plan['epochs'], stats=source['stats'], params=source['params'], split=split,
        data_fingerprint=fold['data_fingerprint'], stage='r15_joint_refiner', smoke_only=plan['smoke_only'],
        architecture=ARCHITECTURE, source_checkpoint_sha256=fold['prg_sha256'],
        validation_um=history[-1]['validation_um'], condition=plan['condition'], plane_gap=plane,
        checkpoint_selection=plan['checkpoint_selection']))
    return model.eval(), stats, plan['epochs']


def run(output, condition, smoke, device, folds=None):
    output = output.resolve()
    if output == base.REFERENCE or base.REFERENCE in output.parents:
        raise ValueError('Choose a separate output directory for this study.')
    output.mkdir(parents=True, exist_ok=True)
    suffix = '' if folds is None else '_' + ''.join(folds)
    state = dict(state='running', phase='checking_inputs', condition=condition, device=device, pid=os.getpid(),
                 smoke_only=smoke, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), completed_folds=[])

    def status(**updates):
        state.update(updates)
        write_json(output / f'status{suffix}.json', state)

    lock = output / f'run{suffix}.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        status()
        plan = make_plan(condition, smoke, device)
        selected = list(plan['folds']) if folds is None else list(folds)
        if not selected or any(name not in plan['folds'] for name in selected):
            raise ValueError(f'Unknown fold in {selected}; choose from {list(plan["folds"])}.')
        base.check_files(plan)
        base.write_plan_once(output / 'plan.json', plan)
        epochs = {}
        for name in selected:
            folder = output / name
            folder.mkdir(exist_ok=True)
            status(phase='loading_fold', fold=name, total_folds=len(selected), total_epochs=plan['epochs'],
                   completed_epochs=0, epoch=0, update=0, updates_per_epoch=None)
            model, stats, epochs[name] = train_fold(folder, name, plan, status)
            status(phase='settle_endpoint_scoring')
            fold_rows = base.compare_fold(name, plan, model, stats)
            write_json(folder / 'contact_results.json', dict(best_epoch=epochs[name],
                       summary=base.summarize(fold_rows), cases=fold_rows))
            status(phase='fold_complete', completed_folds=list(epochs))
            del model, stats
        summary = base.aggregate(output, plan, smoke)
        status(state='complete', phase='complete' if summary else 'waiting_for_other_folds', summary=summary)
        if summary:
            print(json.dumps(summary), flush=True)
    except Exception as exc:
        status(state='failed', error=repr(exc))
        raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--condition', choices=sorted(CONDITIONS), required=True)
    parser.add_argument('--smoke', action='store_true', help='Fold A, 16 transitions, 1 epoch.')
    parser.add_argument('--folds', nargs='+', help='Run only these folds; start one worker per fold for parallel runs.')
    parser.add_argument('--gpu', default='0', help='Physical GPU index for this worker.')
    args = parser.parse_args()
    run(args.output, args.condition, args.smoke, 'cuda:0', args.folds)
