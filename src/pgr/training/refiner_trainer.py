"""PNAS epoch loop; K belongs to architecture config."""
import argparse, json, random, math, shutil
from pathlib import Path
import torch
from pgr.training import refiner_checkpoint as checkpoints
from pgr.training.runtime_utils import seed_all, digest, write_json, prediction_diagnostics
from pgr.evaluation.refiner import evaluate
from pgr.path_compat import localize_paths
from pgr._paths import ROOT

def read_config(path):
    c = localize_paths(json.loads(Path(path).read_text(encoding='utf-8-sig')))
    k = c['architecture']['iterations']
    if type(k) is not int or k < 0: raise ValueError('iterations must be an integer >= 0')
    if c['dataset'] != 'PNAS': raise ValueError('Unsupported dataset')
    if c['mode']=='frozen_base':
        if k==0: raise ValueError('frozen_base requires iterations >= 1')
    elif c['mode'] != 'joint':
        raise ValueError('PNAS refiner supports joint or frozen_base modes')
    if c['grad_tail'] != 1 or c['lambda_position'] != 3 or c['closing_weight'] != 1:
        raise ValueError('Current common runner preserves grad_tail=1, position weight=3, closing weight=1')
    if c['q0_probability'] != .4: raise ValueError('Preserve original sampler probability .4')
    if c['epochs'] < 1 or c['base_lr'] <= 0 or c['refiner_lr'] <= 0 or c['grad_clip'] <= 0:
        raise ValueError('Invalid training schedule')
    if 0 not in c['q_values'] or any(type(q) is not int or q < 0 for q in c['q_values']):
        raise ValueError('q_values must include zero and nonnegative integers')
    for key in ('data_root','data_directory','parent_checkpoint','split_path'):
        if key in c:
            p=Path(c[key]); c[key]=str(p.resolve() if p.is_absolute() else (ROOT/p).resolve())
    return c

def initialize(c, device, directory):
    seed_all(c['seed'])
    from pgr.data import pnas
    import pgr.training.trainer as old
    from pgr.models.refiner import BaseRefinerPredictor
    if digest(c['parent_checkpoint']) != c['parent_sha256']: raise ValueError('Parent checksum differs')
    source=torch.load(c['parent_checkpoint'],map_location='cpu',weights_only=True)
    split,fingerprint=old.read_split(Path(c['data_root']),Path(c['split_path']))
    if source['data_fingerprint'] != fingerprint: raise ValueError('Parent split differs')
    device=torch.device(device); stats=[v.to(device) for v in source['stats']]
    seq=old.load_sequences(pnas,Path(c['data_root']),split,('train','valid'))
    base=old.backbone.create_model('proposed_gnn',source['params'],stats,seq['train'][0][2],device)
    base.load_state_dict(source['model'],strict=True)
    model=BaseRefinerPredictor(base,c['architecture'],c['mode']).to(device)
    return dict(config=c,model=model,stats=stats,sequences=seq,source=source,device=device)

def provenance(c):
    package=Path(__file__).resolve().parents[1]
    inputs=[Path(c['parent_checkpoint'])]
    inputs += [Path(c['split_path'])]
    inputs += sorted(Path(c['data_root']).rglob('*.pt'))
    inputs += [Path(c['data_root'])/'dataset_manifest.json']
    return dict(sources={str(p.relative_to(package)):digest(p) for p in sorted(package.rglob('*.py'))},
                inputs={str(p):digest(p) for p in inputs})

def windows(context,rng):
    from pgr.training.pushforward import sample_windows
    return sample_windows(context['sequences']['train'],context['config']['q_values'],rng,context['config']['q0_probability'])

def window_loss(context, case, start, q):
    # The epoch loop consumes loss only. Observers/sinks still force diagnostics.
    with prediction_diagnostics(context['model'], enabled=False):
        return _window_loss(context, case, start, q)

def _window_loss(context, case, start, q):
    from pgr.data import pnas
    from pgr.training.pushforward import truncated_loss
    c=context['config']; _,graphs,radius=context['sequences']['train'][case]
    return c['lambda_position']*truncated_loss(pnas,context['model'],graphs,start,q,radius,context['stats'],c['lambda_prg'],c['closing_weight'],c['grad_tail'])

def run(config_path, output, device, resume=False):
    c=read_config(config_path); out=Path(output).resolve()
    # Only fresh directories can begin a run; archives can never be resumed here.
    if resume:
        if not any((out/name).is_file() for name in ('pgr_refiner_run.json','contact_ai_run.json')): raise ValueError('Not a common-runner experiment')
        if json.loads((out/'config.json').read_text()) != c: raise ValueError('Resume config differs')
    else:
        out.mkdir(parents=True,exist_ok=False)
        write_json(out/'config.json',c)
        write_json(out/'pgr_refiner_run.json',dict(schema=checkpoints.SCHEMA))
        shutil.copytree(Path(__file__).resolve().parents[1],out/'source_snapshot/pgr',ignore=shutil.ignore_patterns('__pycache__'))
    context=initialize(c,device,out); model=context['model']
    proof=provenance(c)
    groups=[dict(params=model.base.parameters(),lr=c['base_lr'])]
    if model.refiner is not None: groups.append(dict(params=model.refiner.parameters(),lr=c['refiner_lr']))
    optimizer=torch.optim.Adam(groups,weight_decay=c['weight_decay'],eps=c['adam_eps'])
    unit='um'
    rng=random.Random(c['seed']); first=1; best=None; best_epoch=0
    if resume:
        p=checkpoints.load(out/'checkpoints/last.pt',context,optimizer,rng,proof)
        first=p['epoch']+1;best=p['best'];best_epoch=p['best_epoch']
        if best_epoch==p['epoch']:
            shutil.copy2(out/'checkpoints/last.pt',out/'checkpoints/best.pt')
    else:
        write_json(out/'provenance.json',proof)
        write_json(out/'evaluation/initial.json',evaluate(context))
    for epoch in range(first,c['epochs']+1):
        model.train(); total=0.; count=0
        for case,start,q in windows(context,rng):
            optimizer.zero_grad(set_to_none=True)
            loss=window_loss(context,case,start,q)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),c['grad_clip'],error_if_nonfinite=True)
            optimizer.step();total+=float(loss.detach());count+=1
        report=evaluate(context);score=report[f'mean_position_error_{unit}']
        if not math.isfinite(score): raise FloatingPointError('Nonfinite validation score')
        improved=best is None or score<best
        if improved:best,best_epoch=score,epoch
        row=dict(epoch=epoch,loss=total/count,optimizer_updates=count,**{f'validation_rollout_{unit}':score},best_epoch=best_epoch)
        write_json(out/f'training/epochs/{epoch:03d}.json',row)
        write_json(out/'evaluation/latest.json',report)
        checkpoints.save(out/'checkpoints/last.pt',context,optimizer,rng,epoch,best,best_epoch,proof)
        if improved:shutil.copy2(out/'checkpoints/last.pt',out/'checkpoints/best.pt')
        write_json(out/'status.json',row);print(json.dumps(row),flush=True)
    checkpoints.load(out/'checkpoints/best.pt',context,provenance=proof)
    write_json(out/'evaluation/best.json',evaluate(context))
    write_json(out/'status.json',dict(state='complete',epochs=c['epochs'],best_epoch=best_epoch,**{f'best_validation_rollout_{unit}':best}))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='cpu');p.add_argument('--resume',action='store_true')
    p.add_argument('--check-config',action='store_true',help='Validate configuration without loading data or starting training')
    a=p.parse_args()
    if a.check_config:print(json.dumps(read_config(a.config),indent=2));return
    run(a.config,a.output,a.device,a.resume)
