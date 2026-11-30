"""Compare Random PF and R15+K1 on the same held-out PNAS development parents."""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

# Keep joint training and the saved CUDA RNG state on a single GPU. When run as a
# script, ``--gpu N`` picks which physical GPU that is (default 0); it must be set
# before torch initialises CUDA, so it is read from argv here. A runner that imports
# this module selects its GPU through PNAS_R15_GPU (set before the import).
_GPU = (sys.argv[sys.argv.index('--gpu') + 1] if __name__ == '__main__' and '--gpu' in sys.argv[:-1]
        else os.environ.get('PNAS_R15_GPU', '0'))
os.environ['CUDA_VISIBLE_DEVICES'] = _GPU

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from pgr.data import pnas
from pgr.data.abaqus_contact import cstatus_mask
from pgr.data.trajectory import load_sequences, read_split
from pgr.evaluation.contact_calibration import contact_mask, reference_geometry
from pgr.evaluation.contact_statistics import area_features
from pgr.evaluation.pnas import rollout_metrics
from pgr.training.r15_joint import ARCHITECTURE, Q_VALUES, build_joint, preflight, train_epoch
from pgr.training.refiner_experiment import save_weights
from pgr.training.runtime_utils import digest, restore_rng, rng_payload, seed_all, write_json

DATASET = ROOT / 'data_files/PNAS_GPR_aligned_h9_aug_v1'
REFERENCE = ROOT / 'experiments/PNAS_PGR_regional_RF3_20261129_v1'
GPR_CONFIG = ROOT / 'GPR_v4.1_final/gpr_config.json'
AREA_KEYS = dict(total='contact_fraction_reference_surface', tip='tip_contact_area_fraction',
                 base='base_contact_area_fraction')
SEED = 11


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def make_plan(smoke, device):
    reference = read(REFERENCE / 'plan.json')
    if reference['smoke_only'] or read(REFERENCE / 'status.json')['state'] != 'complete':
        raise ValueError('A completed Random PF comparison is required.')
    dev = reference['original_pgr_split']
    eligible = set(dev['train'] + dev['valid'])
    qa = {row['parent_id']: row for row in read(DATASET / 'dataset_status.json')['cases']}
    splits = reference['folds']
    all_held = [p for split in splits.values() for p in split['test']]
    if len(all_held) != 14 or len(set(all_held)) != 14 or not set(all_held) <= eligible:
        raise ValueError('Expected 14 distinct held-out development parents.')
    folds = {}
    epochs = reference['stages']['pushforward']['epochs']
    for name in ('A',) if smoke else splits:
        folder = REFERENCE / name
        split, fingerprint = read_split(DATASET, folder / 'split.json')
        if split != splits[name] or set(split['train'] + split['valid'] + split['test']) != eligible:
            raise ValueError(f'Unexpected partition in fold {name}.')
        prg_path, pf_path = folder / 'prg/best.pt', folder / 'pushforward/best.pt'
        prg = torch.load(prg_path, map_location='cpu', weights_only=True)
        pf = torch.load(pf_path, map_location='cpu', weights_only=True)
        for payload, stage in ((prg, 'prg'), (pf, 'pushforward')):
            if (payload['stage'] != stage or payload['smoke_only'] or payload['split'] != split
                    or payload['data_fingerprint'] != fingerprint):
                raise ValueError(f'Fold {name} {stage} checkpoint does not match its split.')
        if any(not torch.equal(a, b) for a, b in zip(prg['stats'], pf['stats'], strict=True)):
            raise ValueError(f'Normalization differs between arms in fold {name}.')
        features = read(folder / 'features.json')
        pf_hash = digest(pf_path)
        if features['checkpoint_sha256'] != pf_hash or set(features['parents']) != set(split['test']):
            raise ValueError(f'Saved Random PF features do not match fold {name}.')
        folds[name] = dict(split=split, data_fingerprint=fingerprint, prg_sha256=digest(prg_path),
                           pf_sha256=pf_hash, pf_features_sha256=digest(folder / 'features.json'),
                           prg_epoch=prg['epoch'], random_pf_epoch=pf['epoch'])
    parents = sorted({p for fold in folds.values() for part in ('train', 'valid', 'test')
                      for p in fold['split'][part]})
    graphs = {p: reference['graphs_sha256'][p] for p in parents}
    raw = {p: qa[p]['raw_sha256'] for fold in folds.values() for p in fold['split']['test']}
    sources = [Path(__file__), ROOT / 'src/pgr/training/r15_joint.py',
               ROOT / 'src/pgr/training/pushforward.py', ROOT / 'src/pgr/models/refiner.py',
               ROOT / 'src/pgr/evaluation/contact_calibration.py',
               ROOT / 'src/pgr/evaluation/contact_statistics.py', GPR_CONFIG]
    return dict(smoke_only=smoke, device=device, epochs=1 if smoke else epochs, seed=SEED,
                source_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
                architecture=ARCHITECTURE, prefix_depths=list(Q_VALUES), folds=folds,
                graphs_sha256=graphs, held_raw_sha256=raw, excluded_fixed_tests=dev['test'],
                threshold_rules=reference['contact_thresholds'], tip_area_cutoff=read(GPR_CONFIG)['tip_area_cutoff'],
                data=str(DATASET.relative_to(ROOT)), random_pf_reference=str(REFERENCE.relative_to(ROOT)),
                checkpoint_selection='Epoch 1 onward, minimum validation mean PDMS rollout position error.',
                area_definition='All three vertices closed, corner partition, initial underside denominator.',
                fe_contact_states=[1, 2])


def check_files(plan):
    for parent, expected in plan['graphs_sha256'].items():
        if digest(DATASET / 'cases' / parent / 'graphs_coarse.pt') != expected:
            raise ValueError(f'Changed graph for {parent}.')
    for parent, expected in plan['held_raw_sha256'].items():
        if digest(DATASET / 'cases' / parent / 'raw_surface.npz') != expected:
            raise ValueError(f'Changed FE reference for {parent}.')


def train_fold(folder, fold_name, plan, status):
    fold = plan['folds'][fold_name]
    split, device = fold['split'], plan['device']
    source = torch.load(REFERENCE / fold_name / 'prg/best.pt', map_location='cpu', weights_only=True)
    sequences = load_sequences(pnas, DATASET, split, ['train', 'valid'])
    train, valid = sequences['train'], sequences['valid']
    if plan['smoke_only']:
        parent, graphs, radius = train[0]
        train = [(parent, graphs[:16], radius)]
    stats = [value.to(device) for value in source['stats']]
    radius = train[0][2]
    last_path = folder / 'last.pt'
    history = []
    best_model, best_epoch, best_value = None, 0, math.inf
    if not last_path.exists():
        status(phase='preflight')
        seed_all(SEED)
        check = preflight(build_joint(source, stats, radius, device), source, train, stats, device)
        write_json(folder / 'preflight.json', check)
    seed_all(SEED)
    model = build_joint(source, stats, radius, device)
    rng = random.Random(SEED)
    optimizer = torch.optim.Adam([dict(params=model.base.parameters(), lr=1e-5),
                                  dict(params=model.refiner.parameters(), lr=1e-5)],
                                 eps=1e-8, weight_decay=0.)
    if last_path.exists():
        saved = torch.load(last_path, map_location='cpu', weights_only=True)
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved, rng)
        history, best_model = saved['history'], saved['best_model']
        best_epoch, best_value = saved['best_epoch'], saved['best_value_um']
        del saved
    for epoch in range(len(history) + 1, plan['epochs'] + 1):
        started = time.perf_counter()
        status(phase='training', epoch=epoch, completed_epochs=epoch - 1, update=0)
        training = train_epoch(model, optimizer, train, stats, rng, status)
        status(phase='validation')
        validation = rollout_metrics(pnas, model, valid, stats)
        value = validation['mean_position_error_um']
        if value is None or not math.isfinite(value) or not math.isfinite(training['loss']):
            raise FloatingPointError(f'Nonfinite train or validation metric in fold {fold_name}, epoch {epoch}.')
        if value < best_value:
            best_model = {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}
            best_epoch, best_value = epoch, value
        row = dict(epoch=epoch, train=training, validation_um=value,
                   elapsed_s=time.perf_counter() - started)
        history.append(row)
        save_weights(last_path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                     best_model=best_model, best_epoch=best_epoch, best_value_um=best_value,
                                     history=history, **rng_payload(rng)))
        status(phase='epoch_complete', completed_epochs=epoch, last_loss=training['loss'],
               last_validation_um=value, best_epoch=best_epoch, best_validation_um=best_value,
               epoch_elapsed_s=row['elapsed_s'])
    write_json(folder / 'history.json', history)
    save_weights(folder / 'best.pt', dict(model=best_model, epoch=best_epoch, stats=source['stats'],
                 params=source['params'], split=split, data_fingerprint=fold['data_fingerprint'],
                 stage='r15_joint_refiner', smoke_only=plan['smoke_only'], architecture=ARCHITECTURE,
                 source_checkpoint_sha256=fold['prg_sha256'], validation_um=best_value))
    model.load_state_dict(best_model, strict=True)
    return model.eval(), stats, best_epoch


@torch.inference_mode()
def compare_fold(name, plan, model, stats):
    fold = plan['folds'][name]
    baseline = read(REFERENCE / name / 'features.json')['parents']
    sequences = load_sequences(pnas, DATASET, fold['split'], ['test'])['test']
    rules = plan['threshold_rules']
    half = rules['half_threshold_condition']
    rows = []
    for parent, graphs, radius in sequences:
        saved = baseline[parent]
        level = graphs[0].graph_level
        height, preload = round(float(level[0]) * 1e6, 6), round(float(level[3]) * 4000, 6)
        thresholds = rules['base_threshold_um']
        if height == half['height_um'] and half['min_preload_mN'] <= preload <= half['max_preload_mN']:
            thresholds = half['threshold_um']
        if saved['steps'] != len(graphs) or thresholds != saved['contact_threshold_um']:
            raise ValueError(f'Random PF endpoint or contact rule differs for {parent}.')
        state = graphs[0].x.clone()
        for graph in graphs:
            state = pnas.advance_state(model, graph, state, stats, radius)
        if not torch.isfinite(state).all():
            raise FloatingPointError(f'Nonfinite rollout for {parent}.')
        pos = state[:, :3].cpu().numpy()
        with np.load(DATASET / 'cases' / parent / 'raw_surface.npz') as raw:
            np.testing.assert_array_equal(raw['node_labels'], graphs[0].node_labels.numpy())
            if int(graphs[-1].raw_target) != len(raw['position_m']) - 1:
                raise ValueError(f'Incorrect settle endpoint for {parent}.')
            truth = raw['position_m'][-1]
            np.testing.assert_allclose(truth, graphs[-1].r_nxtstp.numpy(), rtol=1e-6, atol=1e-11)
            geometry = reference_geometry(raw)
            pdms = geometry['body_id'] == 0
            fe_mask = cstatus_mask(raw['cstatus'][-1], policy='normal_contact', required=pdms)
        pred_mask = contact_mask(geometry, pos, thresholds)
        areas = dict(FE=area_features(geometry, truth, fe_mask)['all_closed'],
                     Random_PF={region: saved[key] for region, key in AREA_KEYS.items()},
                     R15_K1=area_features(geometry, pos, pred_mask)['all_closed'])
        branch = {arm: 'Tip' if values['total'] < plan['tip_area_cutoff'] else 'Collapse'
                  for arm, values in areas.items()}
        errors = {arm: {key: 100 * (areas[arm][key] - areas['FE'][key]) for key in AREA_KEYS}
                  for arm in ('Random_PF', 'R15_K1')}
        rows.append(dict(fold=name, parent=parent, height_um=height, preload_mN=preload,
                         thresholds_um=thresholds, steps=len(graphs), area_fractions=areas,
                         signed_area_error_pp=errors, branch=branch,
                         R15_K1_endpoint_position_mae_um=float(np.linalg.norm(pos-truth, axis=1)[pdms].mean()*1e6)))
    return rows


def summarize(rows):
    return {arm: dict(
        area_mae_pp={key: float(np.mean([abs(row['signed_area_error_pp'][arm][key]) for row in rows]))
                     for key in AREA_KEYS},
        branch_mismatches=sum(row['branch'][arm] != row['branch']['FE'] for row in rows),
        fe_tip_count=sum(row['branch']['FE'] == 'Tip' for row in rows),
        fe_tip_mismatches=sum(row['branch']['FE'] == 'Tip' and row['branch'][arm] != 'Tip' for row in rows),
    ) for arm in ('Random_PF', 'R15_K1')}


def write_plan_once(path, plan):
    """Write plan.json, or require an identical one; safe when fold workers start together."""
    if not path.exists():
        temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(plan, indent=2, allow_nan=False), encoding='utf-8')
        try:
            os.link(temporary, path)  # Atomic create; fails if another worker won the race.
        except FileExistsError:
            pass
        finally:
            temporary.unlink()
    if read(path) != plan:
        raise ValueError('Output directory is tied to a different run plan.')


def aggregate(output, plan, smoke):
    """Combine per-fold results into report.json once every fold has finished."""
    results = {name: output / name / 'contact_results.json' for name in plan['folds']}
    if not all(path.exists() for path in results.values()):
        return None
    rows, epochs = [], {}
    for name, path in results.items():
        record = read(path)
        rows.extend(record['cases'])
        epochs[name] = record['best_epoch']
    summary = summarize(rows)
    write_json(output / 'report.json', dict(smoke_only=smoke, parents=len(rows), summary=summary,
               best_epochs=epochs, cases=rows, fixed_test_scored=False, gpr_refitted=False))
    return summary


def run(output, smoke, device, folds=None):
    """Train and score folds. ``folds`` runs a subset so folds can run as parallel workers.

    Every fold reseeds at its start, so a fold's result does not depend on which
    other folds share its process. The last worker to finish writes report.json.
    """
    output = output.resolve()
    if output == REFERENCE or REFERENCE in output.parents:
        raise ValueError('Choose a separate output directory for this study.')
    output.mkdir(parents=True, exist_ok=True)
    suffix = '' if folds is None else '_' + ''.join(folds)
    state = dict(state='running', phase='checking_inputs', device=device, pid=os.getpid(), smoke_only=smoke,
                 gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), completed_folds=[])

    def status(**updates):
        state.update(updates)
        write_json(output / f'status{suffix}.json', state)

    # Exclusive creation protects checkpoints if this command is launched twice.
    lock = output / f'run{suffix}.lock'
    with lock.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        status()
        plan = make_plan(smoke, device)
        selected = list(plan['folds']) if folds is None else list(folds)
        if not selected or any(name not in plan['folds'] for name in selected):
            raise ValueError(f'Unknown fold in {selected}; choose from {list(plan["folds"])}.')
        check_files(plan)
        write_plan_once(output / 'plan.json', plan)
        epochs = {}
        for name in selected:
            folder = output / name
            folder.mkdir(exist_ok=True)
            status(phase='loading_fold', fold=name, total_folds=len(selected),
                   total_epochs=plan['epochs'], completed_epochs=0, epoch=0, update=0,
                   updates_per_epoch=None, best_epoch=None, best_validation_um=None)
            model, stats, epochs[name] = train_fold(folder, name, plan, status)
            status(phase='settle_endpoint_scoring')
            fold_rows = compare_fold(name, plan, model, stats)
            write_json(folder / 'contact_results.json', dict(best_epoch=epochs[name],
                       summary=summarize(fold_rows), cases=fold_rows))
            status(phase='fold_complete', completed_folds=list(epochs))
            del model, stats
        summary = aggregate(output, plan, smoke)
        if summary is None:
            status(state='complete', phase='waiting_for_other_folds')
        else:
            status(state='complete', phase='complete', parents=len(read(output / 'report.json')['cases']), summary=summary)
            print(json.dumps(summary), flush=True)
    except Exception as exc:
        status(state='failed', error=repr(exc))
        raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--folds', nargs='+', help='Run only these folds (e.g. A); start one worker per fold to run them in parallel.')
    parser.add_argument('--gpu', default='0', help='Physical GPU index for this worker (read before CUDA starts).')
    args = parser.parse_args()
    run(args.output, args.smoke, 'cuda:0', args.folds)
