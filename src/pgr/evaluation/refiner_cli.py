"""Evaluate a new common-runner checkpoint using full validation trajectories."""
import argparse
from pathlib import Path
from pgr.training.refiner_trainer import read_config,initialize,provenance
from pgr.training.refiner_checkpoint import load
from pgr.evaluation.refiner import evaluate
from pgr.training.runtime_utils import write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',required=True);p.add_argument('--checkpoint',default='checkpoints/best.pt')
    p.add_argument('--output',required=True);p.add_argument('--device',default='cpu');a=p.parse_args()
    exp=Path(a.experiment).resolve();output=Path(a.output)
    if output.exists():raise FileExistsError(output)
    if not any((exp/name).is_file() for name in ('pgr_refiner_run.json','contact_ai_run.json')):raise ValueError('For archived checkpoints, use the archived evaluator listed in docs/RUNNING.md')
    c=read_config(exp/'config.json');context=initialize(c,a.device,exp)
    ck=Path(a.checkpoint);ck=ck if ck.is_absolute() else exp/ck
    payload=load(ck,context,provenance=provenance(c));report=evaluate(context)
    report.update(checkpoint=str(ck),epoch=payload['epoch'],dataset=c['dataset'],partition='valid')
    write_json(output,report)
