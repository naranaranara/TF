"""Continue a completed PNAS pushforward run, changing only epoch count.

Restore the final model and Adam state, keep the previous validation best, and
record validation contact/middle F1 without using it for model selection.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import datetime as dt
import json
import random
import subprocess
import sys

import numpy as np
import torch

import pgr.training.trainer as training
from pgr.path_compat import localize_paths
from pgr.evaluation.contact import confusion, contact_masks

HERE = Path(__file__).resolve().parents[3]


def replay_window_rng(sequences, seed, epochs, q0_probability):
    """Reconstruct the original runner's Python RNG when legacy checkpoints lack it."""
    rng = random.Random(seed)
    lengths = [len(graphs) for _, graphs, _ in sequences]
    counts = None
    for _ in range(epochs):
        counts = {q: 0 for q in (0, 1, 2, 4)}
        for length in lengths:
            for start in range(length):
                feasible = [q for q in (1, 2, 4) if start + q < length]
                q = 0 if rng.random() < q0_probability or not feasible else rng.choice(feasible)
                counts[q] += 1
        order = list(range(sum(lengths)))
        rng.shuffle(order)
    return rng, counts


def load_pressure_labels(data_root, sequences):
    labels = {}
    for case, graphs, _ in sequences:
        with np.load(data_root / 'cases' / case / 'raw_surface.npz') as raw:
            indices = np.array([int(g.raw_target) for g in graphs])
            body = graphs[0].body_id.numpy()
            si = graphs[0].prescribed_position_m.numpy()[body == 1]
            labels[case] = {'pressure': raw['cpress_Pa'][indices][:, body == 0],
                            'body': body, 'low': si[:, :2].min(0), 'high': si[:, :2].max(0),
                            'plane': float(si[:, 2].mean()),
                            'middle': graphs[0].region_middle.numpy()[body == 0]}
    return labels


@torch.no_grad()
def validation_metrics(adapter, model, sequences, stats, labels, smoke):
    model.eval()
    cases = []
    totals = {name: np.zeros(4, dtype=np.int64) for name in ('contact', 'middle')}
    for case, graphs, radius in sequences:
        selected = graphs[:5] if smoke else graphs
        state = graphs[0].x.clone()
        positions, errors = [], []
        finite = True
        for graph in selected:
            state = adapter.advance_state(model, graph, state, stats, radius)
            if not torch.isfinite(state).all():
                finite = False
                break
            position = state[:, :3].cpu()
            positions.append(position.numpy())
            error = torch.linalg.vector_norm(position - graph.r_nxtstp, dim=-1)
            errors.append(float(error[graph.body_id == 0].mean()) * 1e6)
        info = labels[case]
        row = {'case_id': case, 'finite': finite, 'steps': len(errors),
               'mean_position_error_um': float(np.mean(errors)) if finite else None}
        if finite:
            position = np.stack(positions)
            prediction = contact_masks(position, info['body'], info['low'], info['high'], info['plane'], .1)
            pressure = info['pressure'][:len(selected)]
            truth, known = pressure > 1e-9, np.isfinite(pressure)
            for name, mask in [('contact', known), ('middle', known & info['middle'][None, :])]:
                scores = confusion(truth, prediction, mask)
                row[name] = scores
                totals[name] += [scores[k] for k in ('tp', 'fp', 'fn', 'tn')]
            pdms_position = position[:, info['body'] == 0]
            inside = ((pdms_position[:, :, :2] >= info['low'] - 1e-12) &
                      (pdms_position[:, :, :2] <= info['high'] + 1e-12)).all(-1)
            penetration = np.where(inside, np.maximum(info['plane'] - pdms_position[:, :, 2], 0), 0) * 1e6
            row['max_penetration_um'] = float(penetration.max())
        cases.append(row)
    complete = all(c['finite'] for c in cases)
    result = {'mean_position_error_um': float(np.mean([c['mean_position_error_um'] for c in cases])) if complete else None,
              'contact_tolerance_um': .1, 'cases': cases}
    for name, values in totals.items():
        tp, fp, fn, tn = (int(v) for v in values)
        result[name + '_micro_f1'] = 2*tp/(2*tp+fp+fn) if complete and 2*tp+fp+fn else None
        result[name + '_counts'] = dict(tp=tp, fp=fp, fn=fn, tn=tn)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--additional-epochs', type=int, default=50)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    if args.additional_epochs <= 0:
        p.error('additional-epochs must be positive.')
    source_root, root = args.source_run.resolve(), args.output_root.resolve()
    if (root/'pipeline_status.json').exists() or (root/'pushforward').exists():
        raise FileExistsError('Use a new output root.')
    old_last = source_root/'pushforward/last.pt'
    old_best = source_root/'pushforward/best.pt'
    last = torch.load(old_last, map_location='cpu', weights_only=True)
    best_source = torch.load(old_best, map_location='cpu', weights_only=True)
    for payload in (last, best_source):
        if payload.get('schema') != training.SCHEMA or payload['stage'] != 'pushforward' or payload['smoke_only']:
            raise ValueError('Expected completed, nonsmoke PNAS pushforward checkpoints.')
    config = localize_paths(dict(last['config']))
    data_root = Path(config['root'])
    split, fingerprint = training.read_split(data_root, Path(config['split']))
    if fingerprint != last['data_fingerprint'] or fingerprint != best_source['data_fingerprint']:
        raise ValueError('Dataset/split changed.')
    if any(not torch.equal(a,b) for a,b in zip(last['stats'], best_source['stats'])):
        raise ValueError('Best/final train statistics differ.')
    torch.set_num_threads(2)
    torch.manual_seed(int(config['seed']))
    adapter = training.read_adapter(data_root)
    sequences = training.load_sequences(adapter, data_root, split, ['train', 'valid'])
    labels = load_pressure_labels(data_root, sequences['valid'])
    stats = [v.to(args.device) for v in last['stats']]
    model = training.backbone.create_model('proposed_gnn', last['params'], stats, sequences['train'][0][2], args.device)
    cfg = SimpleNamespace(**config)
    cfg.smoke = args.smoke
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, eps=cfg.adam_eps)
    optimizer.load_state_dict(last['optimizer'])
    if 'window_rng_state' in last:
        rng = random.Random()
        rng.setstate(last['window_rng_state'])
        rng_protocol = 'restored saved pushforward window RNG'
    else:
        rng, replay_counts = replay_window_rng(sequences['train'], int(cfg.seed), int(last['epoch']), float(cfg.q0_probability))
        if replay_counts != last['metrics']['train']['q_counts']:
            raise ValueError('Legacy window RNG replay did not match the final epoch counts.')
        rng_protocol = 'replayed original epoch sampling/shuffling; final epoch q counts matched'
    start_epoch = int(last['epoch'])
    end_epoch = start_epoch + (1 if args.smoke else args.additional_epochs)
    config.update(checkpoint=str(old_last), output_dir=str(root/'pushforward'),
                  epochs=end_epoch, device=args.device, smoke=args.smoke,
                  additional_epochs=args.additional_epochs, continued_from_epoch=start_epoch,
                  optimizer_restored=True, window_rng_protocol=rng_protocol,
                  validation_contact_tolerance_um=.1, contact_f1_used_for_selection=False,
                  adaptive_test_note='The test parent was inspected in the preceding run; subsequent test scores are follow-up diagnostics, not a new independent test.')
    root.mkdir(parents=True, exist_ok=True)
    output = root/'pushforward'
    output.mkdir()
    status = {'status':'running', 'stage':'pushforward', 'source_run':str(source_root),
              'started_at':dt.datetime.now().isoformat(), 'from_epoch':start_epoch,
              'target_epoch':end_epoch, 'completed_additional_epochs':0, 'smoke_only':args.smoke}
    def save_status():
        temp=root/'pipeline_status.tmp'
        training.write_json(temp,status)
        temp.replace(root/'pipeline_status.json')
    save_status()
    training.write_json(output/'config.json',config)
    try:
        # Preserve the preceding best unless the same validation position metric improves.
        model.load_state_dict(best_source['model'])
        baseline = validation_metrics(adapter, model, sequences['valid'], stats, labels, args.smoke)
        best_value = baseline['mean_position_error_um']
        if best_value is None:
            raise ValueError('The preceding best has a nonfinite validation rollout.')
        best_epoch = int(best_source['epoch'])
        baseline_payload = dict(best_source)
        baseline_payload.update(smoke_only=args.smoke, continuation_config=config)
        torch.save(baseline_payload, output/'best.pt')
        training.write_json(output/'baseline_validation.json',baseline)
        model.load_state_dict(last['model'])
        if 'torch_rng_state' in last:
            torch.set_rng_state(last['torch_rng_state'])
        history=[]
        initial_optimizer_steps=sorted(set(int(v['step']) for v in optimizer.state.values() if 'step' in v))
        for epoch in range(start_epoch+1,end_epoch+1):
            train = training.train_epoch(cfg,adapter,model,optimizer,sequences['train'],stats,rng)
            valid_one = training.one_step_metrics(adapter,model,sequences['valid'],stats,cfg.batch_size,args.smoke)
            valid = validation_metrics(adapter,model,sequences['valid'],stats,labels,args.smoke)
            selected_value=valid['mean_position_error_um']
            row={'epoch':epoch,'train':train,'valid_one_step':valid_one,
                 'valid_rollout':valid,'selection_value_um':selected_value}
            history.append(row)
            checkpoint={'schema':training.SCHEMA,'stage':'pushforward','model':model.state_dict(),
                        'optimizer':optimizer.state_dict(),'stats':[v.cpu() for v in stats],
                        'params':tuple(last['params']),'split':split,'data_fingerprint':fingerprint,
                        'epoch':epoch,'smoke_only':args.smoke,'config':config,'metrics':row,
                        'window_rng_state':rng.getstate(),'torch_rng_state':torch.get_rng_state()}
            torch.save(checkpoint,output/'last.pt')
            if selected_value is not None and selected_value < best_value:
                best_value,best_epoch=selected_value,epoch
                torch.save(checkpoint,output/'best.pt')
            with (output/'history.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
            status.update(epoch=epoch,completed_additional_epochs=epoch-start_epoch,
                          best_epoch=best_epoch,best_validation_position_um=best_value,
                          latest_validation_contact_f1=valid['contact_micro_f1'],
                          latest_validation_middle_f1=valid['middle_micro_f1'])
            save_status()
            print(json.dumps(status),flush=True)
        selected=torch.load(output/'best.pt',map_location=args.device,weights_only=True)
        model.load_state_dict(selected['model'])
        final_validation=validation_metrics(adapter,model,sequences['valid'],stats,labels,args.smoke)
        report={'best_epoch':best_epoch,'best_value_um':best_value,'best_checkpoint':str(output/'best.pt'),
                'source_last_checkpoint':str(old_last),'source_best_checkpoint':str(old_best),
                'initial_optimizer_steps':initial_optimizer_steps,
                'completed_total_epochs':end_epoch,'additional_epochs_executed':len(history),
                'baseline_validation':baseline,'validation_rollout':final_validation,'history':history,
                'test_used_for_checkpoint_selection':False,'smoke_only':args.smoke}
        training.write_json(output/'training_report.json',report)
        if not args.smoke:
            training.write_json(root/'checkpoint_sources.json',
                                {stage:str(source_root/stage/'best.pt') for stage in ('base','prg')})
            def execute(name, command):
                status.update(stage=name)
                save_status()
                with (root/(name+'.log')).open('w',encoding='utf-8') as f:
                    subprocess.run(command,cwd=HERE,stdout=f,stderr=subprocess.STDOUT,check=True)
            execute('test',[sys.executable,'-u',str(HERE / 'scripts/pgr.py'), 'evaluate','--checkpoint',str(output/'best.pt'),
                            '--eval-partition','test','--device',args.device,'--output-dir',str(root/'test')])
            execute('prediction_evaluation',[sys.executable,'-u',str(HERE / 'scripts/pgr.py'), 'export',
                                          '--run-root',str(root),'--device',args.device])
            execute('contact_f1',[sys.executable,'-u',str(HERE / 'scripts/pgr.py'), 'diagnose',
                                  '--run-root',str(root)])
        status.update(status='complete',finished_at=dt.datetime.now().isoformat())
        save_status()
    except BaseException as exc:
        status.update(status='failed',error=str(exc),finished_at=dt.datetime.now().isoformat())
        save_status()
        raise


if __name__=='__main__':
    main()

