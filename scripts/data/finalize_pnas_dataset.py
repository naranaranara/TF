"""Validate an assembled GPR-aligned PNAS dataset and write training metadata."""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch
from pgr.data import pnas
from pgr.data.trajectory import load_sequences, graph_list
from pgr.data.reference_features import reference_features


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    content=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if path.exists() and path.read_text(encoding='utf-8')==content:
        return
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(content,encoding='utf-8')
    temporary.replace(path)


def finalize(dataset):
    torch.set_num_threads(2)
    protocol=json.loads((ROOT/'configs/pipeline/pnas_parent_split.json').read_text())
    with (dataset/'provenance/gpr_parent_contract.csv').open(encoding='utf-8-sig',newline='') as stream:
        expected={r['parent_id']:r for r in csv.DictReader(stream)}
    records=[];features=[]
    for parent in protocol['train']+protocol['test']:
        case=dataset/'cases'/parent
        row=dict(parent_id=parent,partition='development' if parent in protocol['train'] else 'test',
                 raw_ready=(case/'raw_surface.npz').is_file(),graphs_ready=(case/'graphs_coarse.pt').is_file())
        if not row['raw_ready']:
            row['status']='MISSING_SOURCE_NOT_FABRICATED';records.append(row);continue
        manifest=json.loads((case/'raw_manifest.json').read_text())
        if manifest['input_sha256']!=expected[parent]['source_input_sha256']:
            raise ValueError(parent+': INP SHA differs from frozen GPR source')
        with np.load(case/'raw_surface.npz',allow_pickle=False) as archive:
            # NPZ keys decompress on every access; cache the QA arrays once per case.
            a={k:archive[k] for k in ('reference_position_m','position_m','body_id','face',
                                     'face_body_id','region_tip','region_middle','cstatus')}
            if not np.isfinite(a['position_m']).all():raise ValueError(parent+': nonfinite positions')
            if not np.array_equal(a['region_tip']|a['region_middle'],a['body_id']==0):
                raise ValueError(parent+': underside region coverage mismatch')
            values=reference_features(a)
            comparisons={}
            for name in ('nontip_down_mean_um','contact_fraction_reference_surface',
                         'tip_closed_node_fraction','nontip_closed_node_fraction',
                         'reference_underside_area_um2','pdms_underside_node_count','tip_node_count','nontip_node_count'):
                delta=abs(values[name]-float(expected[parent][name]))
                tolerance=1e-5 if name=='reference_underside_area_um2' else 1e-6
                if delta>tolerance:raise ValueError('%s: GPR feature %s mismatch: %g' %(parent,name,delta))
                comparisons[name]=delta
            endpoint=manifest['frames'][-1]
            if endpoint['step_name']!=expected[parent]['parent_step']:
                raise ValueError(parent+': GPR endpoint step differs')
            if int(endpoint['frame_in_step'])!=int(expected[parent]['parent_frame']):
                raise ValueError(parent+': GPR endpoint frame differs')
            if abs(endpoint['step_time_numerical_s']-float(expected[parent]['parent_step_time_numerical_s']))>1e-9:
                raise ValueError(parent+': GPR endpoint step time differs')
            row.update(raw_frames=len(a['position_m']),nodes=len(a['body_id']),
                       endpoint_step=endpoint['step_name'],endpoint_frame=endpoint['frame_in_step'],
                       final_time_s=endpoint['time_physical_s'],gpr_feature_absolute_errors=comparisons,
                       raw_sha256=sha(case/'raw_surface.npz'),input_sha256=manifest['input_sha256'])
            features.append(dict(parent_id=parent,**values))
            if not row['graphs_ready']:raise ValueError(parent+': raw exists but graphs not built')
            graphs,payload=pnas.load_case(case/'graphs_coarse.pt')
            for g in graphs:
                if not torch.isfinite(g.x).all() or not torch.isfinite(g.r_nxtstp).all():
                    raise ValueError(parent+': nonfinite graph')
                if float(g.graph_level[1])<=0:raise ValueError(parent+': nonpositive dt')
                if not torch.equal(g.x[:,:3],torch.from_numpy(a['position_m'][int(g.raw_source)]).float()):
                    raise ValueError(parent+': source/raw alignment differs')
                if not torch.equal(g.r_nxtstp,torch.from_numpy(a['position_m'][int(g.raw_target)]).float()):
                    raise ValueError(parent+': target/raw alignment differs')
                if not hasattr(g,'node_projection_pair_gap'):raise ValueError(parent+': missing PF pair cache')
                if g.free_dof_mask[g.body_id==1].any():raise ValueError(parent+': silicon BC differs')
                if any(k.startswith(('cpress','cstatus','copen')) for k in (g.keys() if callable(g.keys) else g.keys)):
                    raise ValueError(parent+': contact truth must not enter graph fields')
            row.update(transitions=len(graphs),graph_sha256=sha(case/'graphs_coarse.pt'),status='READY')
        records.append(row)
        print('VALIDATED',parent,row['transitions'],'transitions',flush=True)
    missing_dev=[r['parent_id'] for r in records if r['partition']=='development' and r['status']!='READY']
    if missing_dev:raise ValueError('Development data incomplete: '+str(missing_dev))
    # Internal validation stays inside the same 14 GPR development parents.
    valid=['H10p6_P1p5_s10','H12p7_P1p5_s10']
    default=dict(schema='pnas-parent-split-v1',train=[p for p in protocol['train'] if p not in valid],
                 valid=valid,test=protocol['test'],
                 note='Initial PF development split inside GPR development pool; 12 train + 2 internal valid. Final all-14 fit is a separate frozen-schedule refit. Missing sealed test remains declared.')
    write(dataset/'splits/default.json',default)
    for held in protocol['train']:
        fold=dict(schema='pnas-parent-split-v1',train=[p for p in protocol['train'] if p!=held],valid=[held],test=protocol['test'],
                  note='LOPO development/selection split. Validation used to choose epochs is not an unbiased outer test score.')
        write(dataset/'splits/development_lopo'/(held+'.json'),fold)
    write(dataset/'splits/gpr_protocol.json',protocol)
    sequences=load_sequences(pnas,dataset,default,['train','valid'])
    stats=pnas.fit_stats(graph_list(sequences['train']))
    stats_path=dataset/'train_only_stats.pt'
    if stats_path.exists():
        previous=torch.load(stats_path,map_location='cpu',weights_only=True)
        if len(previous)!=len(stats) or any(not torch.equal(a,b) for a,b in zip(previous,stats)):
            raise ValueError('Training normalization changed; use a new dataset version.')
    else:
        torch.save(stats,stats_path)
    summary=dict(schema='pnas-gpr-aligned-dataset-v1',development_parents=protocol['train'],
                 fixed_test_parents=protocol['test'],cases=records,
                 training_data_ready=True,fixed_test_complete=all(r['status']=='READY' for r in records if r['partition']=='test'),
                 missing_test=[r['parent_id'] for r in records if r['partition']=='test' and r['status']!='READY'],
                 initial_training_split='splits/default.json',normalization_source=default['train'],
                 phase_contract='preload -> hard hold -> mass-reset settle; H11p46/P2p65 includes held-load settle extension matching GPR endpoint; no activation/retract',
                 graph_columns=pnas.GRAPH_COLUMNS,units='m, N, physical-equivalent s',
                 refiner_enabled=False,pf_depths=[0,1,2,4],q0_probability=.4,
                 gpr_code_sha256=sha(ROOT/'GPR_v4.1_final/gpr_v4_all_in_one.py'),
                 gpr_table_sha256=sha(ROOT/'GPR_v4.1_final/pnas_gpr_dataset_all.xlsx'))
    # Training fingerprints must remain valid when the pending sealed test arrives.
    # Seal only development content; keep changing test readiness in a separate file.
    training_manifest={k:v for k,v in summary.items() if k not in ('cases','fixed_test_complete','missing_test')}
    training_manifest['cases']=[r for r in records if r['partition']=='development']
    training_manifest['test_readiness_file']='dataset_status.json'
    training_manifest['quality_scope']='Schema/source/feature readiness; original physical/QC verdicts are not upgraded.'
    seal=dataset/'dataset_manifest.json'
    if seal.exists():
        if json.loads(seal.read_text())!=training_manifest:
            raise ValueError('Development seal changed. Use a new dataset version rather than invalidating running checkpoints.')
    else:
        write(seal,training_manifest)
    current_status=dict(summary,
        development_transitions=sum(r.get('transitions',0) for r in records if r['partition']=='development'),
        prepared_test_transitions=sum(r.get('transitions',0) for r in records if r['partition']=='test'),
        prepared_parents=sum(r['status']=='READY' for r in records))
    write(dataset/'dataset_status.json',current_status)
    write(dataset/'validation_report.json',dict(passed=True,validated_parents=len(features),
          checks='source INP hashes; exact endpoint step/frame; original GPR regional/area/contact features; graph/raw positions; cached pairs; BC; finite state; actual dt; trajectory continuity; train-only normalization',
          missing_test=summary['missing_test']))
    with (dataset/'provenance/gpr_reference_features_reproduced.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(features[0]));writer.writeheader();writer.writerows(features)
    # Row/velocity mapping contains no pull-off target, and is not a PGR input tensor.
    spec=importlib.util.spec_from_file_location('frozen_gpr',ROOT/'GPR_v4.1_final/gpr_v4_all_in_one.py')
    gpr=importlib.util.module_from_spec(spec);spec.loader.exec_module(gpr)
    table=gpr.load_tables(str(ROOT/'GPR_v4.1_final/pnas_gpr_dataset_all.xlsx'))
    table[['sample_id','split_group','physical_retract_speed_um_s']].to_csv(dataset/'provenance/gpr_row_mapping.csv',index=False)
    qa_cols=[c for c in ('sample_id','split_group','raw_verdict','user_approval_status') if c in table]
    table[qa_cols].to_csv(dataset/'provenance/gpr_source_quality.csv',index=False)
    print(json.dumps(dict(development_ready=len(protocol['train']),test_ready=sum(r['partition']=='test' and r['status']=='READY' for r in records),missing_test=summary['missing_test']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    finalize(parser.parse_args().dataset.resolve())
