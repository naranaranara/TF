"""Frozen-PF + preserved K2 refiner; unchanged Random PF objective and split."""
import datetime
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pgr.models.refiner import BaseRefinerPredictor
from pgr.data import pnas
from pgr.data.trajectory import read_split, load_sequences
from pgr.models.gnn import create_model
from pgr.training.pushforward import train_epoch, pushforward_loss, update
from pgr.evaluation.pnas import rollout_metrics, one_step_metrics
from pgr.evaluation.refiner_comparison import compare

ARCHITECTURE = dict(latent_dim=64, mp_steps=2, node_dim=12, graph_dim=9, output_dim=3,
                    iterations=2, enabled=True, shared_weights=True, zero_output_init=True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def save_weights(path, value):
    temporary = path.with_suffix('.tmp')
    torch.save(value, temporary); temporary.replace(path)


def build(source, stats, radius, device):
    base = create_model('proposed_gnn', source['params'], stats, radius, device)
    base.load_state_dict(source['model'], strict=True)
    model = BaseRefinerPredictor(base, ARCHITECTURE, mode='frozen_base').to(device)
    model.collect_diagnostics = False
    return model


def run(source_run, dataset, output, device='cuda:0', epochs=50):
    source_run, dataset, output = map(Path, (source_run, dataset, output))
    if (output/'status.json').exists(): raise FileExistsError('Existing run status; choose a fresh output.')
    state = dict(state='preparing', phase='guard', pid=os.getpid(), epochs=epochs, epoch=0,
        device=device, started_at=datetime.datetime.now().astimezone().isoformat(),
        test_used=False, mode='frozen_base', iterations=2)
    def status(**values):
        state.update(values); state['updated_at']=datetime.datetime.now().astimezone().isoformat()
        save_json(output/'status.json', state)
    try:
        status()
        audit = json.loads((source_run/'leakage_audit.json').read_text())
        if not audit['passed'] or audit['dataset_root'] != str(dataset):
            raise ValueError('Require the passed audit for this dataset.')
        split, fingerprint = read_split(dataset, source_run/'split.json')
        if split != audit['split'] or fingerprint != audit['data_fingerprint']:
            raise ValueError('Source audit fingerprint/split changed.')
        if digest(dataset/'dataset_manifest.json') != audit['dataset_manifest_sha256']:
            raise ValueError('Dataset seal changed.')
        if digest(dataset/'train_only_stats.pt') != audit['normalization_sha256']:
            raise ValueError('Normalization changed.')
        for parent in split['train']+split['valid']:
            if digest(dataset/'cases'/parent/'graphs_coarse.pt') != audit['case_hashes'][parent]['graph']:
                raise ValueError('Graph changed: '+parent)
        source_path = source_run/'pushforward/best.pt'; source_hash = digest(source_path)
        source = torch.load(source_path, weights_only=True, map_location='cpu')
        if (source['data_fingerprint'] != fingerprint or source['stage'] != 'pushforward'
            or source['smoke_only'] or source['split'] != split):
            raise ValueError('Require matching production PF checkpoint.')
        config = dict(seed=11, stage='pushforward', batch_size=2, smoke=False, lr=1e-5,
            weight_decay=0., adam_eps=1e-8, grad_clip=2., lambda_position=3., lambda_prg=.5,
            closing_weight=1., q0_probability=.4, epochs=epochs, architecture=ARCHITECTURE,
            source_checkpoint=str(source_path), source_checkpoint_sha256=source_hash,
            source_epoch=source['epoch'], data_fingerprint=fingerprint, mode='frozen_base',
            q_values=[0,1,2,4], checkpoint_selection='validation full self-fed rollout mean position error',
            baseline_is_epoch_zero=True, test_used=False)
        for key in ('lambda_position','lambda_prg','closing_weight','q0_probability'):
            if source['config'][key] != config[key]: raise ValueError('Baseline protocol differs: '+key)
        save_json(output/'config.json', config); save_json(output/'split.json', split)
        sequences = load_sequences(pnas, dataset, split, ['train','valid'])
        stats = [x.to(device) for x in source['stats']]; radius = sequences['train'][0][2]
        torch.set_num_threads(2)
        def reset():
            random.seed(11); np.random.seed(11); torch.manual_seed(11)
            return build(source, stats, radius, device)
        def frozen(model):
            if any(p.grad is not None or p.requires_grad for p in model.base.parameters()):
                raise AssertionError('Base received gradients or became trainable.')
            if any(not torch.equal(v.detach().cpu(), source['model'][k]) for k,v in model.base.state_dict().items()):
                raise AssertionError('Base weights changed.')
        # A real CUDA backward/optimizer check, discarded before production initialization.
        status(state='running', phase='preflight')
        model = reset(); model.eval()
        _, graphs, radius = sequences['train'][0]; graph = graphs[0]
        with torch.no_grad():
            expected = pnas.advance_state(model.base, graph, graph.x, stats, radius)
            actual = pnas.advance_state(model, graph, graph.x, stats, radius)
            zero_difference = float((expected[:,:3]-actual[:,:3]).abs().max())
            if not torch.allclose(actual[:,:3], expected[:,:3], atol=1e-10, rtol=1e-5):
                raise AssertionError('Zero-initialized refiner changed baseline prediction.')
            # Predictor invariance to targets/contact fields, including BC and velocity update.
            altered = graph.clone(); altered.r_nxtstp = graph.r_nxtstp+1000; altered.y = graph.y+1000
            altered.CPRESS = torch.ones(graph.num_nodes)*1e9
            invariant = pnas.advance_state(model, altered, graph.x, stats, radius)
            if not torch.allclose(actual[:,:3], invariant[:,:3], atol=1e-10, rtol=1e-5):
                raise AssertionError('Target/contact fields entered prediction.')
            if not torch.equal(actual[:,:3][~graph.free_dof_mask.to(device)], graph.prescribed_position_m.to(device)[~graph.free_dof_mask.to(device)]):
                raise AssertionError('Prescribed BC changed.')
        before = {k:v.detach().clone() for k,v in model.refiner.state_dict().items()}
        optimizer = torch.optim.Adam(model.refiner.parameters(), lr=config['lr'], eps=config['adam_eps'])
        optimizer.zero_grad(set_to_none=True)
        loss = config['lambda_position']*pushforward_loss(pnas, model, graphs, 0, 4, radius,
            stats, config['lambda_prg'], config['closing_weight'])
        update(model, optimizer, loss, config['grad_clip']); frozen(model)
        changed = [k for k,v in model.refiner.state_dict().items() if not torch.equal(v, before[k])]
        if not changed: raise AssertionError('No refiner weight updated.')
        save_json(output/'preflight.json', dict(passed=True, device=device, loss=float(loss.detach()),
            zero_initial_position_max_absolute_difference_m=zero_difference, target_invariance=True,
            prescribed_bc_exact=True, frozen_base_unchanged=True, updated_refiner_tensors=changed,
            initialization_discarded=True))
        del model, optimizer, loss, before, actual, expected, invariant
        model = reset(); frozen(model)
        optimizer = torch.optim.Adam(model.refiner.parameters(), lr=config['lr'], eps=config['adam_eps'])
        args = SimpleNamespace(**config); rng = random.Random(11)
        status(phase='baseline_validation')
        baseline = rollout_metrics(pnas, model.base, sequences['valid'], stats)
        best = baseline['mean_position_error_um']; best_epoch = 0
        if best is None or not math.isfinite(best): raise ValueError('Nonfinite baseline rollout.')
        save_json(output/'baseline_validation.json', baseline)
        def checkpoint(epoch, metrics):
            return dict(schema='pnas-frozen-pf-refiner-v1', stage='pushforward_refiner',
                model=model.state_dict(), stats=source['stats'], params=source['params'],
                architecture=ARCHITECTURE, split=split, data_fingerprint=fingerprint,
                source_checkpoint_sha256=source_hash, epoch=epoch, smoke_only=False,
                config=config, metrics=metrics, optimizer=optimizer.state_dict())
        save_weights(output/'best.pt', checkpoint(0, baseline))
        status(phase='training', baseline_validation_um=best, best_epoch=0, best_validation_um=best)
        history = []
        for epoch in range(1, epochs+1):
            start = time.perf_counter(); status(epoch=epoch, phase='training')
            training = train_epoch(args, pnas, model, optimizer, sequences['train'], stats, rng)
            frozen(model)
            if training['optimizer_updates'] != sum(len(g) for _,g,_ in sequences['train']):
                raise AssertionError('Unexpected PF window coverage.')
            status(phase='validation')
            valid = one_step_metrics(pnas, model, sequences['valid'], stats, 2)
            rollout = rollout_metrics(pnas, model, sequences['valid'], stats)
            value = rollout['mean_position_error_um']
            if value is None or not math.isfinite(value):
                raise FloatingPointError('Nonfinite full validation rollout; retain earlier selected checkpoint.')
            row = dict(epoch=epoch, train=training, valid_one_step=valid, valid_rollout=rollout,
                       selection_value_um=value, elapsed_s=time.perf_counter()-start)
            history.append(row)
            save_weights(output/'last.pt', checkpoint(epoch, row))
            if value < best:
                best, best_epoch = value, epoch
                save_weights(output/'best.pt', checkpoint(epoch, row))
            with (output/'history.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
            status(phase='epoch_complete', epoch=epoch, last_loss=training['loss'],
                last_validation_um=value, best_epoch=best_epoch, best_validation_um=best,
                elapsed_s=row['elapsed_s'], q_counts=training['q_counts'])
            print(json.dumps({k:v for k,v in state.items() if k not in ('started_at',)}), flush=True)
        status(phase='comparison')
        selected = torch.load(output/'best.pt', weights_only=True, map_location=device)
        model.load_state_dict(selected['model'], strict=True); frozen(model)
        comparison = compare(pnas, model.base, model, sequences['valid'], stats, output/'validation_comparison')
        if digest(source_path) != source_hash: raise ValueError('Source checkpoint changed during run.')
        save_json(output/'training_report.json', dict(test_used=False, frozen_base_unchanged=True,
            best_epoch=best_epoch, best_value_um=best, baseline_value_um=baseline['mean_position_error_um'],
            refiner_improved_selection=best_epoch > 0, epochs=epochs, comparison=comparison))
        status(state='complete', phase='complete', best_checkpoint=str(output/'best.pt'),
            comparison_report=str(output/'validation_comparison/report.json'),
            finished_at=datetime.datetime.now().astimezone().isoformat())
    except BaseException as exc:
        status(state='failed', error=repr(exc)); raise
