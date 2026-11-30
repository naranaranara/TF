"""Refit regional contact gap thresholds on out-of-fold R15+K1 settle positions.

The deployed thresholds (tip 0.07 um, middle 0.025 um) were fitted on PGR
predictions of its own training parents. This script replays each development
parent with the fold checkpoint that excluded it, then for every parent fits the
same regional node-fraction objective (``fit_thresholds``) on the other 13 OOF
parents only and scores area and frozen FE GPR force on the held parent.

``--run`` scores another R15+K1 run with the same A/B/C folds (e.g. the contact-loss
conditions L/P); ``--checkpoint epoch_050.pt`` scores a periodic checkpoint. The report
also records the success-criteria diagnostics of the contact-loss plan (gap bias of FE
contact nodes, near-plane z errors, endpoint position error) and the thresholds fitted
on all 14 parents, which are the ones a deployed pipeline would use.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np
import pandas as pd

from pgr import force
from pgr.data import pnas
from pgr.data.abaqus_contact import cstatus_mask
from pgr.data.trajectory import load_sequences
from pgr.evaluation.contact_calibration import contact_mask, fit_thresholds, gaps_and_footprint, gpr_features, reference_geometry
from sklearn.metrics import roc_auc_score
from pgr.training.runtime_utils import digest, seed_all, write_json

GRID = np.round(np.arange(0, 0.6001, 0.005), 4)
PIPELINE_REPORT = ROOT / 'experiments/PNAS_R15_K1_RF3_force_pipeline_validation_20261130_v1/report.json'
GPR_DATA = ROOT / 'GPR_v4.1_final/fixed_silicon_rf3_unified_v1/pnas_gpr_data.csv'
STATIC = ('reference_position_m', 'body_id', 'face', 'face_body_id', 'region_tip', 'region_middle')


def replay(device, run, checkpoint):
    plan = force.read(run / 'plan.json')
    baseline = run.resolve() == force.R15_RUN.resolve() and checkpoint == 'best.pt'
    gate = force.read(force.GATE_REPORT) if baseline else None
    cases, hashes = {}, {}
    seed_all(force.SEED)
    for name, fold in plan['folds'].items():
        sequences = load_sequences(pnas, force.DATASET, fold['split'], ['test'])['test']
        expected = gate['pgr_checkpoint_hashes'][name]['R15_K1'] if baseline else None
        hashes[name] = digest(run / name / checkpoint)
        network, stats = force.load_r15(name, expected, device, sequences[0][2], fold, run=run, filename=checkpoint)
        for parent, graphs, radius in sequences:
            position = force.rollout(network, graphs, stats, radius)
            with np.load(force.DATASET / 'cases' / parent / 'raw_surface.npz') as raw:
                geometry = reference_geometry({key: raw[key] for key in STATIC})
                truth = cstatus_mask(raw['cstatus'][-1], policy='normal_contact', required=geometry['body_id'] == 0)
                fe = raw['position_m'][-1]
            level = graphs[0].graph_level
            cases[parent] = dict(fold=name, geometry=geometry, position=position, fe=fe,
                                 truth=truth, height=round(float(level[0]) * 1e6, 6))
            print(f'Replayed {name} {parent}', flush=True)
    return cases, hashes


def diagnostics(case):
    """Gap bias of FE contact nodes and near-plane vertical errors at the settle endpoint (um)."""
    geometry, position, fe, closed = case['geometry'], case['position'], case['fe'], case['truth']
    gap, inside = gaps_and_footprint(geometry, position)
    fe_gap, _ = gaps_and_footprint(geometry, fe)
    pdms = geometry['body_id'] == 0
    edge = pdms & inside & ~closed & (fe_gap < 0.5)
    out = dict(endpoint_position_mae_um=float(np.linalg.norm(position - fe, axis=1)[pdms].mean() * 1e6),
               edge_abs_z_error_um=float(np.abs(gap - fe_gap)[edge].mean()) if edge.any() else None,
               edge_below_005um_fraction=float((gap[edge] < 0.05).mean()) if edge.any() else None)
    for region in ('tip', 'middle'):
        mask = geometry['region_' + region].astype(bool)
        hit = mask & closed
        out[f'{region}_closed_gap_median_um'] = float(np.median(gap[hit])) if hit.any() else None
        labels = closed[mask & inside]
        out[f'{region}_node_auc'] = (float(roc_auc_score(labels, -gap[mask & inside]))
                                     if 0 < labels.sum() < len(labels) else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda:0', 'cpu'), default='cuda:0')
    parser.add_argument('--run', type=Path, default=force.R15_RUN, help='R15+K1 run folder with A/B/C folds.')
    parser.add_argument('--checkpoint', default='best.pt', help='Checkpoint file inside each fold folder.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output folder.')
    cases, checkpoint_hashes = replay(args.device, args.run, args.checkpoint)
    gpr, _, _ = force.restore_gpr()
    data = pd.read_csv(GPR_DATA, encoding='utf-8-sig')
    current = {case['parent']: case['methods']['after'] for case in force.read(PIPELINE_REPORT)['cases']['development']}
    samples = {parent: dict(parent=parent, geometry=case['geometry'], position=case['position'], closed=case['truth'])
               for parent, case in cases.items()}
    rows = []
    for parent, case in cases.items():
        others = [other for other in cases if other != parent]
        fit = fit_thresholds([samples[other] for other in others], others, GRID)
        geometry = case['geometry']
        features = gpr_features(geometry, case['position'], contact_mask(geometry, case['position'], fit['thresholds_um']))
        reference = gpr_features(geometry, case['fe'], case['truth'])
        force_rows = data[data.split_group == parent].dropna(subset=['target_pull_off_four_tip_mN'])
        frame = pd.DataFrame([dict(features, tip_height_um=case['height'], physical_retract_speed_um_s=speed)
                              for speed in force_rows.physical_retract_speed_um_s])
        predicted = force.predict_force(gpr, frame)['prediction_uN'].to_numpy()
        observed = force_rows.target_pull_off_four_tip_mN.to_numpy() * 1000
        deployed_row = current[parent]
        rows.append(dict(
            parent=parent, fold=case['fold'], thresholds_um=fit['thresholds_um'],
            at_search_boundary={region: fit['selection'][region]['at_search_boundary'] for region in ('tip', 'middle')},
            fe_area_pct=100 * reference['contact_fraction_reference_surface'],
            oof_refit_area_pct=100 * features['contact_fraction_reference_surface'],
            deployed_area_pct=deployed_row['area_pct'],
            fe_tip_node_fraction=reference['tip_closed_node_fraction'],
            oof_refit_tip_node_fraction=features['tip_closed_node_fraction'],
            speeds=[dict(sample_id=sample, fe_uN=float(y), oof_refit_uN=float(p))
                    for sample, y, p in zip(force_rows.sample_id, observed, predicted)],
            oof_refit_force_mape_percent=float(np.mean(abs(predicted / observed - 1)) * 100),
            deployed_force_mape_percent=deployed_row['force_mape_percent'],
            diagnostics=diagnostics(case)))
    table = pd.DataFrame(rows)
    branch = lambda column: int(((table[column] >= 5) == (table.fe_area_pct >= 5)).sum())
    summary = {method: dict(
        area_mae_pp=float(abs(table[f'{method}_area_pct'] - table.fe_area_pct).mean()),
        branch_correct=branch(f'{method}_area_pct'),
        force_mape_percent_mean=float(table[f'{method}_force_mape_percent'].mean()),
        force_mape_percent_median=float(table[f'{method}_force_mape_percent'].median()))
        for method in ('deployed', 'oof_refit')}
    diag = pd.DataFrame([row['diagnostics'] for row in rows])
    summary['diagnostics'] = dict(
        endpoint_position_mae_um=float(diag.endpoint_position_mae_um.mean()),
        edge_abs_z_error_um=float(diag.edge_abs_z_error_um.mean()),
        edge_below_005um_fraction=float(diag.edge_below_005um_fraction.mean()),
        **{f'{region}_closed_gap_median_{stat}_um': float(getattr(diag[f'{region}_closed_gap_median_um'].dropna(), stat)(**kw))
           for region in ('tip', 'middle') for stat, kw in (('mean', {}), ('std', dict(ddof=0)))},
        **{f'{region}_node_auc_mean': float(diag[f'{region}_node_auc'].dropna().mean()) for region in ('tip', 'middle')})
    final_fit = fit_thresholds(list(samples.values()), list(samples), GRID)
    args.output.mkdir(parents=True)
    write_json(args.output / 'report.json', dict(
        question='Do regional gap thresholds fitted on out-of-fold PGR positions reduce area and force error?',
        deployed_rule='Train12 in-sample thresholds tip 0.07 / middle 0.025 um plus the 0.20 um settle gate.',
        oof_refit_rule='Same fit_thresholds objective and footprint, fitted per held parent on the other 13 OOF parents; no gate.',
        grid_um=[float(GRID.min()), float(GRID.max()), 0.005], parents=len(rows),
        frozen_gpr='Frozen FE-trained GPR from the validated pipeline.',
        run=str(args.run), checkpoint=args.checkpoint, checkpoint_sha256=checkpoint_hashes,
        deployment_thresholds_um=final_fit['thresholds_um'],
        note='deployed_* columns are the validated baseline pipeline, kept as a fixed reference for every run.',
        source_sha256={str(path.relative_to(ROOT)): digest(path) for path in (Path(__file__), PIPELINE_REPORT, GPR_DATA)},
        summary=summary, cases=rows))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
