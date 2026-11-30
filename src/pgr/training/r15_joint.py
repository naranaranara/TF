"""R15 detached prefixes + terminal gradient, with joint K1 refinement."""
import datetime
import hashlib
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from pgr.models.refiner import BaseRefinerPredictor
from pgr.training.runtime_utils import rng_payload, gradient_summary
from pgr.data import pnas
from pgr.data.trajectory import read_split, load_sequences
from pgr.models.gnn import create_model
from pgr.training.pushforward import pushforward_loss, pushforward_terms, update
from pgr.training.refiner_experiment import digest, save_json, save_weights
from pgr.evaluation.pnas import rollout_metrics, one_step_metrics
from pgr.evaluation.refiner_comparison import compare

Q_VALUES = (0,1,3,7,15)
ARCHITECTURE = dict(latent_dim=64, mp_steps=2, node_dim=12, graph_dim=9, output_dim=3,
                    iterations=1, enabled=True, shared_weights=True, zero_output_init=True)
SCHEMA = 'pnas-r15-joint-k1-v1'


def build_joint(source, stats, radius, device, architecture=None):
    base = create_model('proposed_gnn', source['params'], stats, radius, device)
    base.load_state_dict(source['model'], strict=True)
    model = BaseRefinerPredictor(base, architecture or ARCHITECTURE, mode='joint').to(device)
    model.collect_diagnostics = False
    return model


def sample_windows(sequences, rng, q0_probability=.4):
    windows=[]
    for parent, graphs, radius in sequences:
        for start in range(len(graphs)):
            feasible=[q for q in Q_VALUES[1:] if start+q < len(graphs)]
            q=0 if rng.random() < q0_probability or not feasible else rng.choice(feasible)
            windows.append((parent,graphs,start,q,radius))
    rng.shuffle(windows)
    return windows


def train_epoch(model, optimizer, sequences, stats, rng, progress=None, plane=None, *, plane_references=None):
    """One R15 epoch. ``plane`` (dict with weight, sigma_m, band_m, huber_delta) adds the
    near-Si-plane gap term; without it the update is exactly the original R15+K1 loss."""
    model.train()
    losses, pending_losses, base_terms, plane_terms = [], [], [], []
    counts = {q: 0 for q in Q_VALUES}
    windows = sample_windows(sequences, rng)
    order_hash = hashlib.sha256(json.dumps([(parent, start, q) for parent, _, start, q, _ in windows]).encode()).hexdigest()
    for step, (_, graphs, start, q, radius) in enumerate(windows, 1):
        optimizer.zero_grad(set_to_none=True)
        if plane is None:
            loss = 3. * pushforward_loss(pnas, model, graphs, start, q, radius, stats, .5, 1.)
        else:
            base, term = pushforward_terms(pnas, model, graphs, start, q, radius, stats, .5, 1., plane,
                                           plane_references=plane_references)
            loss = 3. * (base + float(plane['weight']) * term)
            base_terms.append(base.detach())
            plane_terms.append(term.detach())
        update(model, optimizer, loss, 2.)
        pending_losses.append(loss.detach())
        counts[q] += 1
        if step == len(windows) or (progress and step % 100 == 0):
            losses.extend(torch.stack(pending_losses).cpu().tolist())
            pending_losses.clear()
            if progress:
                progress(update=step, updates_per_epoch=len(windows), running_loss=float(np.mean(losses)),
                         q_counts=counts.copy())
    result = dict(loss=float(np.mean(losses)), optimizer_updates=len(losses), q_counts=counts,
                  window_order_sha256=order_hash)
    if base_terms:
        result.update(base_objective=float(np.mean(torch.stack(base_terms).cpu().tolist())),
                      plane_term=float(np.mean(torch.stack(plane_terms).cpu().tolist())))
    return result


def preflight(model, source, sequences, stats, device):
    _,graphs,radius=sequences[0]; graph=graphs[0]
    for k,v in model.base.state_dict().items():
        if not torch.equal(v.cpu(),source['model'][k]): raise AssertionError('Wrong PGR initialization')
    with torch.no_grad():
        base=pnas.advance_state(model.base,graph,graph.x,stats,radius)
        initial=pnas.advance_state(model,graph,graph.x,stats,radius)
        if not torch.allclose(base[:,:3],initial[:,:3],atol=1e-10,rtol=1e-5):
            raise AssertionError('Initial refiner is not identity')
    before_base={k:v.detach().clone() for k,v in model.base.state_dict().items()}
    before_ref={k:v.detach().clone() for k,v in model.refiner.state_dict().items()}
    flags=[]
    class ObservedAdapter:
        @staticmethod
        def advance_state(*args):
            flags.append(torch.is_grad_enabled()); return pnas.advance_state(*args)
    optimizer=torch.optim.Adam([dict(params=model.base.parameters(),lr=1e-5),
        dict(params=model.refiner.parameters(),lr=1e-5)],eps=1e-8,weight_decay=0.)
    optimizer.zero_grad(set_to_none=True)
    loss=3.*pushforward_loss(ObservedAdapter,model,graphs,0,15,radius,stats,.5,1.)
    if not torch.isfinite(loss): raise FloatingPointError('Preflight loss')
    loss.backward()
    grad_base=gradient_summary(model.base); grad_refiner=gradient_summary(model.refiner)
    for g in (grad_base,grad_refiner):
        if not g['finite'] or g['norm'] <= 0: raise AssertionError('Missing finite joint gradients')
    torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True); optimizer.step()
    if flags != [False]*15+[True]: raise AssertionError('Wrong R15 physical gradient tail')
    if not any(not torch.equal(v,before_base[k]) for k,v in model.base.state_dict().items()):
        raise AssertionError('Base did not update')
    if not any(not torch.equal(v,before_ref[k]) for k,v in model.refiner.state_dict().items()):
        raise AssertionError('Refiner did not update')
    with torch.no_grad():
        prediction=pnas.advance_state(model,graph,graph.x,stats,radius)
        altered=graph.clone();altered.r_nxtstp=graph.r_nxtstp+1000;altered.y=graph.y+1000
        altered.CPRESS=torch.ones(graph.num_nodes)*1e9;altered.CSTATUS=torch.ones(graph.num_nodes)*2
        perturbed=pnas.advance_state(model,altered,graph.x,stats,radius)
        if not torch.allclose(prediction[:,:3],perturbed[:,:3],atol=1e-10,rtol=1e-5):
            raise AssertionError('Future labels entered joint prediction')
        free=graph.free_dof_mask.to(device);prescribed=graph.prescribed_position_m.to(device)
        if not torch.equal(prediction[:,:3][~free],prescribed[~free]): raise AssertionError('BC violation')
        velocity=(prediction[:,:3]-graph.x[:,:3].to(device))/float(graph.graph_level[1])
        velocity=torch.where(free,velocity,torch.zeros_like(velocity))
        if not torch.equal(velocity,prediction[:,3:6]): raise AssertionError('Velocity update changed')
    return dict(passed=True,device=str(device),q15_physical_steps=16,gradient_tail=1,
        base_gradient=grad_base,refiner_gradient=grad_refiner,base_updated=True,refiner_updated=True,
        target_invariance_after_update=True,prescribed_bc_exact=True,velocity_updated_once=True,
        initialization_discarded=True,loss=float(loss.detach()))


def run(project,source_run,reference_run,dataset,output,device='cuda:0',epochs=100):
    import os
    project,source_run,reference_run,dataset,output=map(Path,(project,source_run,reference_run,dataset,output))
    if (output/'status.json').exists(): raise FileExistsError('Existing run; choose a fresh output')
    state=dict(state='preparing',phase='guard',pid=os.getpid(),epochs=epochs,epoch=0,device=device,
        mode='joint',iterations=1,q_values=list(Q_VALUES),test_used=False,
        started_at=datetime.datetime.now().astimezone().isoformat())
    def status(**values):
        state.update(values);state['updated_at']=datetime.datetime.now().astimezone().isoformat()
        save_json(output/'status.json',state)
    try:
        status()
        split,fingerprint=read_split(dataset,source_run/'split.json')
        audit=json.loads((source_run/'leakage_audit.json').read_text())
        if not audit['passed'] or audit['dataset_root'] != str(dataset) or audit['split'] != split or audit['data_fingerprint'] != fingerprint:
            raise ValueError('Require a matching passed leakage audit')
        source_path=source_run/'prg/best.pt';source_hash=digest(source_path)
        pf_path=source_run/'pushforward/best.pt';pf_hash=digest(pf_path)
        ref_path=reference_run/'best.pt';ref_hash=digest(ref_path)
        def guard(graphs=False):
            if digest(dataset/'dataset_manifest.json') != audit['dataset_manifest_sha256'] or digest(dataset/'train_only_stats.pt') != audit['normalization_sha256']:
                raise ValueError('Dataset/normalization seal changed')
            if digest(source_path)!=source_hash or digest(pf_path)!=pf_hash or digest(ref_path)!=ref_hash:
                raise ValueError('A source/comparison checkpoint changed')
            if graphs:
                for parent in split['train']+split['valid']:
                    if digest(dataset/'cases'/parent/'graphs_coarse.pt') != audit['case_hashes'][parent]['graph']:
                        raise ValueError('Changed graph: '+parent)
        guard(graphs=True)
        source=torch.load(source_path,weights_only=True,map_location='cpu')
        if source['stage']!='prg' or source['smoke_only'] or source['data_fingerprint']!=fingerprint or source['split']!=split:
            raise ValueError('R15 must start from the matching production PGR checkpoint')
        sealed_stats=torch.load(dataset/'train_only_stats.pt',weights_only=True,map_location='cpu')
        if not all(torch.equal(a,b) for a,b in zip(source['stats'],sealed_stats)):
            raise ValueError('PGR normalization differs from sealed train-only statistics')
        config=dict(seed=11,epochs=epochs,architecture=ARCHITECTURE,mode='joint',q_values=list(Q_VALUES),
            q0_probability=.4,grad_tail=1,base_lr=1e-5,refiner_lr=1e-5,adam_eps=1e-8,weight_decay=0.,
            grad_clip=2.,lambda_position=3.,lambda_prg=.5,closing_weight=1.,pushforward_batch_size=1,
            source_checkpoint=str(source_path),source_checkpoint_sha256=source_hash,source_epoch=source['epoch'],
            source_run=str(source_run),reference_refiner_run=str(reference_run),data_fingerprint=fingerprint,
            checkpoint_selection='validation full self-fed rollout mean PDMS position error; parent mean',
            epoch_zero_candidate=True,test_used=False,
            comparison_scope='Changes PF horizon, refiner iterations, training mode and initialization versus frozen K2; not an isolated ablation.')
        save_json(output/'config.json',config);save_json(output/'split.json',split)
        sequences=load_sequences(pnas,dataset,split,['train','valid'])
        stats=[v.to(device) for v in source['stats']];radius=sequences['train'][0][2]
        def reset():
            random.seed(11);np.random.seed(11);torch.manual_seed(11);torch.set_num_threads(2)
            return build_joint(source,stats,radius,device)
        status(state='running',phase='preflight')
        model=reset();check=preflight(model,source,sequences['train'],stats,device)
        save_json(output/'preflight.json',check);del model
        model=reset();rng=random.Random(11)
        optimizer=torch.optim.Adam([dict(params=model.base.parameters(),lr=1e-5,name='base'),
            dict(params=model.refiner.parameters(),lr=1e-5,name='refiner')],eps=1e-8,weight_decay=0.)
        status(phase='initial_validation')
        initial=rollout_metrics(pnas,model,sequences['valid'],stats)
        best=initial['mean_position_error_um'];best_epoch=0
        if best is None or not math.isfinite(best): raise FloatingPointError('Initial rollout')
        save_json(output/'initial_validation.json',initial)
        def checkpoint(epoch,metrics):
            return dict(schema=SCHEMA,stage='r15_joint_refiner',model=model.state_dict(),optimizer=optimizer.state_dict(),
                stats=source['stats'],params=source['params'],architecture=ARCHITECTURE,split=split,
                data_fingerprint=fingerprint,source_checkpoint_sha256=source_hash,epoch=epoch,
                smoke_only=False,config=config,metrics=metrics,rng=rng_payload(rng),best_epoch=best_epoch,best_value_um=best)
        save_weights(output/'best.pt',checkpoint(0,initial))
        status(phase='training',initial_validation_um=best,best_epoch=0,best_validation_um=best)
        for epoch in range(1,epochs+1):
            guard();start=time.perf_counter()
            status(phase='training',epoch=epoch,update=0,updates_per_epoch=sum(len(g) for _,g,_ in sequences['train']))
            training=train_epoch(model,optimizer,sequences['train'],stats,rng,status)
            if training['optimizer_updates'] != 836: raise AssertionError('Unexpected train coverage')
            status(phase='validation')
            one_step=one_step_metrics(pnas,model,sequences['valid'],stats,2)
            rollout=rollout_metrics(pnas,model,sequences['valid'],stats)
            value=rollout['mean_position_error_um']
            if value is None or not math.isfinite(value): raise FloatingPointError('Nonfinite validation rollout')
            row=dict(epoch=epoch,train=training,valid_one_step=one_step,valid_rollout=rollout,
                selection_value_um=value,elapsed_s=time.perf_counter()-start)
            if value<best:
                best,best_epoch=value,epoch;save_weights(output/'best.pt',checkpoint(epoch,row))
            save_weights(output/'last.pt',checkpoint(epoch,row))
            with (output/'history.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,allow_nan=False)+'\n')
            status(phase='epoch_complete',completed_epochs=epoch,last_loss=training['loss'],last_validation_um=value,
                best_epoch=best_epoch,best_validation_um=best,elapsed_s=row['elapsed_s'])
            print(json.dumps(state),flush=True)
        guard(graphs=True);status(phase='comparison')
        selected=torch.load(output/'best.pt',weights_only=True,map_location=device)
        model.load_state_dict(selected['model'],strict=True)
        # Independent unchanged PF baseline, NOT the jointly updated Base submodule.
        pf=torch.load(pf_path,weights_only=True,map_location='cpu')
        if pf['data_fingerprint']!=fingerprint or pf['split']!=split or pf['smoke_only']:
            raise ValueError('Mismatched comparison PF')
        baseline=create_model('proposed_gnn',pf['params'],stats,radius,device)
        baseline.load_state_dict(pf['model'],strict=True)
        comparison=compare(pnas,baseline,model,sequences['valid'],stats,output/'validation_comparison')
        prior=json.loads((reference_run/'validation_comparison/report.json').read_text())
        if json.loads((reference_run/'config.json').read_text())['data_fingerprint']!=fingerprint:
            raise ValueError('Mismatched frozen K2 comparison')
        comparative=[]
        prior_cases={x['parent']:x for x in prior['cases']}
        for case in comparison['cases']:
            comparative.append(dict(parent=case['parent'],baseline_pf=case['results']['baseline_pf'],
                frozen_k2=prior_cases[case['parent']]['results']['refiner'],joint_r15_k1=case['results']['refiner']))
        save_json(output/'model_comparison.json',dict(partition='valid',test_used=False,cases=comparative,
            notes=['Frozen K2 metrics are from its saved evaluation; PF and joint K1 were replayed together.',config['comparison_scope']]))
        status(phase='train_only_contact_calibration')
        calibration_command=[sys.executable,'-u','-B',str(project/'scripts/training/calibrate_pnas_contact.py'),
            '--run',str(output),'--dataset',str(dataset),'--output',str(output/'contact_calibration_train12_v1'),
            '--device',str(device)]
        with (output/'contact_calibration.log').open('w',encoding='utf-8') as log:
            if subprocess.run(calibration_command,stdout=log,stderr=subprocess.STDOUT).returncode:
                raise RuntimeError('Final contact calibration failed; see contact_calibration.log')
        guard()
        calibration_report=json.loads((output/'contact_calibration_train12_v1/report.json').read_text())
        prior_contact=json.loads((reference_run/'contact_calibration_train12_v1/report.json').read_text())
        current_policy=calibration_report.get('reference_contact_policy','legacy_sticking')
        prior_policy=prior_contact.get('reference_contact_policy','legacy_sticking')
        save_json(output/'contact_model_comparison.json',dict(partition='valid',test_used=False,
            reference_policies=dict(frozen_k2=prior_policy,r15_joint_k1=current_policy),
            directly_comparable=current_policy==prior_policy,
            frozen_k2=prior_contact['valid'],r15_joint_k1=calibration_report['valid'],
            note='Each model uses train-only thresholds. Different reference policies are historical records only, not a direct performance ranking. No force scoring.'))
        save_json(output/'training_report.json',dict(epochs=epochs,best_epoch=best_epoch,best_value_um=best,
            initial_value_um=initial['mean_position_error_um'],test_used=False,comparison=comparative,
            contact_feature_errors=calibration_report['valid']))
        status(state='complete',phase='complete',best_checkpoint=str(output/'best.pt'),
            comparison_report=str(output/'model_comparison.json'),
            contact_report=str(output/'contact_calibration_train12_v1/report.json'),
            finished_at=datetime.datetime.now().astimezone().isoformat())
    except BaseException as exc:
        status(state='failed',error=repr(exc));raise
