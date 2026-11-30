"""Pre-fit leakage/causality audit against the frozen GPR parent protocol."""
import csv
import hashlib
import importlib.util
import json
import random
import re
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch
from pgr.data import pnas
from pgr.data.preprocess import indices_for_step
from pgr.data.trajectory import graph_list, load_sequences, read_split


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def canonical(parent):
    match=re.fullmatch(r'H([0-9p.]+)_P([0-9p.]+)_s([0-9]+)',parent)
    if not match:raise ValueError('Unexpected parent ID: '+parent)
    return (Decimal(match[1].replace('p','.')),Decimal(match[2].replace('p','.')),int(match[3]))


def audit(project,dataset):
    project=Path(project).resolve();dataset=Path(dataset).resolve()
    torch.set_num_threads(2)
    split,fingerprint=read_split(dataset,dataset/'splits/default.json')
    groups={part:set(split[part]) for part in ('train','valid','test')}
    for a,b in [('train','valid'),('train','test'),('valid','test')]:
        assert not groups[a]&groups[b],(a,b,'parent overlap')
        assert not {canonical(x) for x in groups[a]}&{canonical(x) for x in groups[b]},(a,b,'numeric parent alias')
    gpr_file=project/'GPR_v4.1_final/gpr_v4_all_in_one.py'
    spec=importlib.util.spec_from_file_location('frozen_gpr_leakage_audit',gpr_file)
    gpr=importlib.util.module_from_spec(spec);spec.loader.exec_module(gpr)
    table=project/'GPR_v4.1_final/pnas_gpr_dataset_all.xlsx'
    gpr_train=gpr.load_train(str(table),verbose=False)
    assert len(gpr_train)==40 and gpr_train['sample_id'].is_unique
    assert groups['train']|groups['valid']==set(gpr_train['split_group'])
    assert groups['test']==set(gpr.TEST_PARENTS)
    assert not set(gpr_train['split_group'])&groups['test']
    with (project/'GPR_v4.1_final/new_runs_inputs.csv').open(encoding='utf-8-sig',newline='') as stream:
        prospective={r['parent_id'] for r in csv.DictReader(stream)}
    assert not prospective&set.union(*groups.values())
    status=json.loads((dataset/'dataset_status.json').read_text())
    assert status['fixed_test_complete'] and status['missing_test']==[]
    dataset_seal=json.loads((dataset/'dataset_manifest.json').read_text())
    assert digest(gpr_file)==dataset_seal['gpr_code_sha256']
    assert digest(table)==dataset_seal['gpr_table_sha256']
    sealed={r['parent_id']:r for r in status['cases']}
    identities={part:{'raw':set(),'graph':set(),'input':set()} for part in groups}
    checks=[];hashes={};retained={};phases={};coverage={};qcounts={q:0 for q in (0,1,2,4)}
    rng=random.Random(11)
    for part in ('train','valid','test'):
        for parent in split[part]:
            folder=dataset/'cases'/parent
            row=sealed[parent]
            actual={'raw':digest(folder/'raw_surface.npz'),'graph':digest(folder/'graphs_coarse.pt')}
            assert actual['raw']==row['raw_sha256'] and actual['graph']==row['graph_sha256'],parent
            manifest=json.loads((folder/'raw_manifest.json').read_text())
            actual['input']=manifest['input_sha256']
            for key,value in actual.items():identities[part][key].add(value)
            hashes[parent]=actual
            with np.load(folder/'raw_surface.npz',allow_pickle=False) as archive:
                raw={k:archive[k] for k in ('position_m','velocity_odb_m_s','reference_position_m','free_dof_mask')}
            graphs,payload=pnas.load_case(folder/'graphs_coarse.pt')
            assert payload['case_id']==parent==manifest['config']['case_id']
            frames=manifest['frames'];pairs=[];priors=[];previous=None
            for phase in range(3):
                ids=[i for i,f in enumerate(frames) if f['step_id']==phase]
                selected=indices_for_step(ids,phase,'coarse')
                assert selected[0]==ids[0] and selected[-1]==ids[-1]
                for k,(src,dst) in enumerate(zip(selected[:-1],selected[1:])):
                    pairs.append((src,dst,phase));priors.append(selected[k-1] if k else previous)
                previous=selected[-2]
            assert len(graphs)==len(pairs)
            assert int(graphs[-1].raw_target)==len(frames)-1,parent
            phase_counts={i:0 for i in range(3)}
            cfg=manifest['config'];load=cfg['preload_total_mN']*1e-3/cfg['symmetry_factor']
            def applied(index):
                frame=frames[index]
                if frame['step_id']!=0:return -load
                u=np.clip(frame['step_time_numerical_s']/cfg['preload_ramp_numerical_s'],0,1)
                return -load*u**3*(10-15*u+6*u**2)
            for g,(src,dst,phase),prior in zip(graphs,pairs,priors):
                assert (int(g.raw_source),int(g.raw_target),int(g.phase_id))==(src,dst,phase)
                t=frames[src]['time_physical_s'];tn=frames[dst]['time_physical_s'];assert tn>t
                velocity=raw['velocity_odb_m_s'][src] if prior is None else (
                    raw['position_m'][src]-raw['position_m'][prior])/(t-frames[prior]['time_physical_s'])
                torch.testing.assert_close(g.x[:,:3],torch.from_numpy(raw['position_m'][src]).float(),rtol=0,atol=0)
                torch.testing.assert_close(g.x[:,3:6],torch.from_numpy(velocity).float(),rtol=0,atol=0)
                assert not bool(g.x[:,6:9].count_nonzero())
                expected=torch.tensor([cfg['tip_height_um']*1e-6,tn-t,t,load,applied(src),applied(dst)]+[int(phase==i) for i in range(3)],dtype=torch.float64)
                torch.testing.assert_close(g.graph_level,expected,rtol=0,atol=0)
                torch.testing.assert_close(g.prescribed_position_m,torch.from_numpy(raw['reference_position_m']).float(),rtol=0,atol=0)
                assert torch.equal(g.free_dof_mask,torch.from_numpy(raw['free_dof_mask']))
                torch.testing.assert_close(g.edge_index_world_space,pnas.cross_body_edges(raw['position_m'][src],g.body_id.numpy(),payload['collision_radius_m']),rtol=0,atol=0)
                keys=g.keys() if callable(g.keys) else g.keys
                assert not any(any(x in key.lower() for x in ('cpress','cstatus','copen','pull_off','rf3','collapse_fraction')) for key in keys)
                phase_counts[phase]+=1
            assert all(phase_counts.values())
            assert all(not any(s in f['step_name'].upper() for s in ('ACTIVAT','RETRACT')) for f in frames)
            phases[parent]=phase_counts
            if part=='train':
                terminals=set()
                for start in range(len(graphs)):
                    feasible=[q for q in (1,2,4) if start+q<len(graphs)]
                    q=0 if rng.random()<.4 or not feasible else rng.choice(feasible)
                    assert start+q<len(graphs)
                    qcounts[q]+=1;terminals.add(start+q)
                assert len(graphs)-1 in terminals
                coverage[parent]=dict(available_windows=len(graphs),last_transition_included=True,
                                      final_time_s=frames[-1]['time_physical_s'])
            if part!='test':retained[parent]=graphs
            print('LEAKAGE_AUDIT',part,parent,len(graphs),'causal transitions',flush=True)
    for a,b in [('train','valid'),('train','test'),('valid','test')]:
        for key in ('raw','graph','input'):assert not identities[a][key]&identities[b][key],(a,b,key,'duplicate source')
    training_graphs=[g for parent in split['train'] for g in retained[parent]]
    stats=pnas.fit_stats(training_graphs)
    saved=torch.load(dataset/'train_only_stats.pt',map_location='cpu',weights_only=True)
    assert len(saved)==len(stats) and all(torch.equal(a,b) for a,b in zip(saved,stats))
    # Runtime probe: labels/FE contact outputs cannot change prediction or pair geometry.
    from pgr.models.gnn import create_model
    from pgr.training.trainer import PARAMS
    torch.manual_seed(11)
    parent=split['valid'][0];g=retained[parent][-1]
    radius=float(g.collision_radius_m[0]);network=create_model('proposed_gnn',PARAMS,stats,radius,'cpu').eval()
    altered=g.clone();altered.r_nxtstp=g.r_nxtstp+1000;altered.y=g.y-1000
    altered.cstatus=torch.full((g.num_nodes,),2.);altered.cpress_Pa=torch.full((g.num_nodes,),1e20)
    altered.rf3=torch.tensor([1e20]);altered.target_pull_off_four_tip_mN=torch.tensor([1e20])
    with torch.no_grad():
        for predictor in ('one_step','self_fed'):
            if predictor=='one_step':
                a=pnas.predict_positions(network,Batch.from_data_list([g]),stats)
                b=pnas.predict_positions(network,Batch.from_data_list([altered]),stats)
            else:
                a=pnas.advance_state(network,g,g.x.clone(),stats,radius)
                b=pnas.advance_state(network,altered,g.x.clone(),stats,radius)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    from pgr.geometry import pair_cache
    original_pairs=pnas.build_physical_pair_cache(g,pair_cache)
    altered_pairs=pnas.build_physical_pair_cache(altered,pair_cache)
    for key in original_pairs:
        if torch.is_tensor(original_pairs[key]):
            torch.testing.assert_close(original_pairs[key],altered_pairs[key],rtol=0,atol=0,equal_nan=True)
    with (dataset/'provenance/gpr_reference_features_reproduced.csv').open(newline='') as stream:
        features={r['parent_id']:r for r in csv.DictReader(stream)}
    col=[p for p in split['train'] if float(features[p]['contact_fraction_reference_surface'])>=gpr.A_TIP]
    checks=['GPR train/test parent and numeric alias disjointness','all sibling speeds grouped by parent',
            'no raw/graph/source-INP duplicates across partitions','normalization recomputed from train 12 only',
            'all predictor state/velocity/conditions reconstructed from causal inputs',
            'world edges from current source positions; BC from initial reference',
            'no contact/force/final collapse features in graph inputs',
            'prediction unchanged after target/contact/force perturbation',
            'pair cache unchanged after target/contact/force perturbation',
            'PF windows stay in parent and include the final collapsed-state transition',
            'preload/hold/settle only; no activation/retract']
    return dict(schema='pnas-pretraining-leakage-audit-v1',passed=True,
        dataset_root=str(dataset),data_fingerprint=fingerprint,split=split,
        gpr_training_rows=len(gpr_train),gpr_development_parents=sorted(set(gpr_train['split_group'])),
        gpr_fixed_test_parents=sorted(gpr.TEST_PARENTS),prospective_test_not_used=sorted(prospective),
        checked_transitions=sum(sum(x.values()) for x in phases.values()),phase_counts=phases,
        train_windows_per_epoch=sum(qcounts.values()),probe_q_counts=qcounts,terminal_coverage=coverage,
        gpr_col_regime_train_parents=col,checks=checks,case_hashes=hashes,
        dataset_manifest_sha256=digest(dataset/'dataset_manifest.json'),
        normalization_sha256=digest(dataset/'train_only_stats.pt'),
        gpr_source_sha256=digest(gpr_file),gpr_table_sha256=digest(table),
        notes=['GPR development 14 = PGR train12 + internal valid2; fixed test3 is excluded from fitting.',
               'PGR internal-valid parents are in GPR development; their force errors are not held-out pipeline scores.',
               'The frozen GPR labels its fixed tests as previously seen; this is not untouched-test evidence.',
               'Identical geometry at different loads is allowed by the existing parent-based protocol; not a height-holdout claim.',
               'GPR col regime is a branch label, not a newly validated mechanical-collapse criterion.',
               'FE contact outputs were used only for source QA, not as network inputs.'])
