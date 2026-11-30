"""Durable, audited Base -> PGR -> Random PF orchestration."""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def run(project,dataset,output,device='cuda:0'):
    project=Path(project).resolve();dataset=Path(dataset).resolve();output=Path(output).resolve()
    audit=json.loads((output/'leakage_audit.json').read_text())
    if not audit.get('passed'):raise ValueError('Production fit requires a passed leakage audit.')
    seal=json.loads((dataset/'dataset_manifest.json').read_text())
    if audit['dataset_root']!=str(dataset):raise ValueError('Audit dataset differs.')
    for audit_key,seal_key in (('gpr_source_sha256','gpr_code_sha256'),('gpr_table_sha256','gpr_table_sha256')):
        if audit[audit_key]!=seal[seal_key]:raise ValueError('Frozen GPR seal differs: '+audit_key)
    if (output/'status.json').exists():raise FileExistsError('Run status already exists; use a fresh experiment.')
    lock=output/'run.lock'
    with lock.open('x') as stream:stream.write(str(os.getpid()))
    state=dict(state='preparing',pid=os.getpid(),device=device,seed=11,
        dataset_root=str(dataset),output_root=str(output),started_at=datetime.datetime.now().astimezone().isoformat(),
        completed_stages=[],test_used_for_fit_or_selection=False,refiner_enabled=False,
        collapse_scope='Full preload/hold/settle trajectory including the GPR endpoint; no retract',
        stages=[dict(stage='base',epochs=50),dict(stage='prg',epochs=25),dict(stage='pushforward',epochs=50)])
    def update(**kwargs):
        state.update(kwargs);state['updated_at']=datetime.datetime.now().astimezone().isoformat();save(output/'status.json',state)
    def guard():
        if digest(dataset/'dataset_manifest.json')!=audit['dataset_manifest_sha256']:
            raise ValueError('Dataset seal changed after leakage audit.')
        if digest(dataset/'train_only_stats.pt')!=audit['normalization_sha256']:
            raise ValueError('Normalization changed after leakage audit.')
        for parent in audit['split']['train']+audit['split']['valid']:
            if digest(dataset/'cases'/parent/'graphs_coarse.pt')!=audit['case_hashes'][parent]['graph']:
                raise ValueError('Training/validation graph changed: '+parent)
    child=None
    try:
        guard()
        snapshot=output/'source_snapshot/project'
        (snapshot/'src').mkdir(parents=True)
        for name in ('pgr',):
            shutil.copytree(project/'src'/name,snapshot/'src'/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        (snapshot/'scripts').mkdir()
        for name in ('pgr.py','evaluation/evaluate_pnas_collapse.py'):
            (snapshot/'scripts'/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(project/'scripts'/name,snapshot/'scripts'/name)
        save(output/'split.json',audit['split'])
        save(output/'source_sha256.json',{p.relative_to(snapshot).as_posix():digest(p) for p in snapshot.rglob('*.py')})
        runner=snapshot/'scripts/pgr.py'
        plan=[('base','base',50,'3e-4','0',None),('prg','prg',25,'3e-4','.5','base'),
              ('pushforward','train',50,'1e-5','.5','prg')]
        def execute(folder,command,epochs,lr,strength,parent,smoke):
            directory=(output/'gpu_preflight'/folder) if smoke else (output/folder)
            label=('preflight_' if smoke else '')+folder
            args=[sys.executable,'-u','-B',str(runner),command,'--root',str(dataset),
                  '--split',str(output/'split.json'),'--output-dir',str(directory),
                  '--device',device,'--epochs',str(epochs),'--lr',lr,'--lambda-prg',strength,
                  '--seed','11','--batch-size','2','--q0-probability','.4']
            if parent:args+=['--checkpoint',str(directory.parent/parent/'best.pt')]
            if smoke:args+=['--smoke']
            update(state='running',stage=label,epoch=0,requested_epochs=1 if smoke else epochs,
                   stage_started_at=datetime.datetime.now().astimezone().isoformat(),child_pid=None)
            print('START '+label,flush=True)
            nonlocal child
            with (output/(label+'.log')).open('w',encoding='utf-8') as log:
                child=subprocess.Popen(args,cwd=project,stdout=log,stderr=subprocess.STDOUT)
                update(child_pid=child.pid)
                last_epoch=0
                while child.poll() is None:
                    history=directory/'history.jsonl'
                    if history.exists():
                        lines=history.read_text(encoding='utf-8').splitlines()
                        if lines:
                            try:row=json.loads(lines[-1])
                            except json.JSONDecodeError:row=None
                            if row and row['epoch']!=last_epoch:
                                last_epoch=row['epoch']
                                update(epoch=last_epoch,latest_loss=row['train']['loss'],
                                       latest_validation_um=row['selection_value_um'],
                                       last_epoch_seconds=row['elapsed_s'],q_counts=row['train']['q_counts'])
                    time.sleep(5)
                if child.returncode:
                    raise RuntimeError('%s failed (exit %d); see %s.log' %(label,child.returncode,label))
            report=json.loads((directory/'training_report.json').read_text())
            if report['test_used'] or report['smoke_only']!=smoke:raise ValueError('Unexpected training scope.')
            update(epoch=len(report['history']),stage_best_epoch=report['best_epoch'],
                   stage_best_validation_um=report['best_value_um'],child_pid=None)
            state['completed_stages'].append(label);update()
            print('DONE '+label,flush=True)
        # Verify this machine's actual CUDA forward/backward/clip before the long fit.
        for entry in plan:execute(*entry,smoke=True)
        guard()
        for entry in plan:
            guard();execute(*entry,smoke=False)
        update(state='evaluating_validation',stage='collapse_validation',child_pid=None)
        args=[sys.executable,'-u','-B',str(snapshot/'scripts/evaluation/evaluate_pnas_collapse.py'),
              '--dataset',str(dataset),'--split',str(output/'split.json'),
              '--checkpoint',str(output/'pushforward/best.pt'),'--output',str(output/'validation_collapse'),
              '--device',device]
        with (output/'validation_collapse.log').open('w',encoding='utf-8') as log:
            child=subprocess.Popen(args,cwd=project,stdout=log,stderr=subprocess.STDOUT)
            update(child_pid=child.pid)
            if child.wait()!=0:raise RuntimeError('Validation collapse diagnostics failed; see log.')
        update(state='complete',stage='complete',child_pid=None,
               finished_at=datetime.datetime.now().astimezone().isoformat(),
               best_checkpoint=str(output/'pushforward/best.pt'),
               collapse_report=str(output/'validation_collapse/report.json'))
    except BaseException as exc:
        update(state='failed',error=repr(exc),child_pid=(child.pid if child and child.poll() is None else None))
        raise
    finally:
        if lock.exists():lock.unlink()
