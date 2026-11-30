"""Bounded real-data performance probe; never starts a full training run."""
import argparse
import cProfile
import json
import pstats
import statistics
import tempfile
import time
from pathlib import Path
import torch
from pgr.training.refiner_trainer import read_config, initialize, window_loss
from pgr.evaluation.refiner import evaluate
from pgr._paths import ROOT

def measure(context, repeats=5, profile=False, loss_fn=window_loss, evaluate_fn=evaluate):
    model=context['model'];device=context['device']
    case=next(i for i,(_,graphs,_) in enumerate(context['sequences']['train']) if len(graphs)>15)
    def sync():
        if torch.device(device).type=='cuda':torch.cuda.synchronize(device)
    def update(q):
        model.train();model.zero_grad(set_to_none=True)
        loss=loss_fn(context,case,0,q);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),context['config']['grad_clip'],error_if_nonfinite=True)
        return loss
    timings={}
    for q in (0,3,15):
        for _ in range(2):update(q)
        elapsed=[]
        for _ in range(repeats):
            sync();start=time.perf_counter();update(q);sync();elapsed.append(time.perf_counter()-start)
        timings[str(q)]=dict(median_s=statistics.median(elapsed),samples_s=elapsed)
    sync();start=time.perf_counter();report=evaluate_fn(context);sync()
    result=dict(window_forward_backward_clip=timings,validation_s=time.perf_counter()-start,
                validation_mean_position_error_um=report['mean_position_error_um'])
    if profile:
        profiler=cProfile.Profile();sync();profiler.enable();update(15);sync();profiler.disable()
        stats=pstats.Stats(profiler)
        result['profile_top']=[dict(function=f'{key[0]}:{key[1]}:{key[2]}',calls=value[1],self_s=value[2],cumulative_s=value[3]) for key,value in sorted(stats.stats.items(),key=lambda item:item[1][3],reverse=True)[:20]]
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--label',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--datasets',nargs='+',choices=['pnas'],default=['pnas'])
    p.add_argument('--profile',action='store_true');a=p.parse_args()
    if a.repeats<1:raise ValueError('Positive repeats required')
    results={}
    for dataset,run in [('pnas','PNAS_GPR_R15_REF_K1_joint_seed11_20261123_v1')]:
        if dataset not in a.datasets: continue
        k=2
        c=read_config(ROOT/f'configs/{dataset}/r15_ref_k{k}.json')
        with tempfile.TemporaryDirectory() as directory:
            Path(directory,'config.json').write_text(json.dumps(c),encoding='utf-8')
            context=initialize(c,a.device,directory)
            payload=torch.load(ROOT/'experiments'/run/'best.pt',map_location=a.device,weights_only=True)
            context['model'].load_state_dict(payload['model'],strict=True)
            results[dataset]=measure(context,a.repeats,a.profile)
            print(json.dumps(dict(dataset=dataset,**results[dataset])),flush=True)
            del context,payload
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True)
    report=json.loads(output.read_text(encoding='utf-8')) if output.exists() else {}
    report[a.label]=dict(device=a.device,gpu=torch.cuda.get_device_name(a.device) if a.device.startswith('cuda') else None,
                         torch_version=torch.__version__,repeats=a.repeats,results=results)
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
