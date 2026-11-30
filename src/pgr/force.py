"""Validated R15+K1 settle contact -> frozen FE GPR pull-off force pipeline.

Library form of ``scripts/evaluation/predict_pnas_force.py``. Behaviour matches the
validated pipeline (experiments/PNAS_R15_K1_RF3_force_pipeline_validation_20261130_v1):
fold checkpoints and the frozen GPR are hash-checked, settle contact uses the regional
gap rule plus the 0.20 um Collapse gate, and fold predictions are aggregated by median.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from pgr.data import pnas
from pgr.evaluation.contact_calibration import contact_mask, gpr_features, reference_geometry
from pgr.evaluation.contact_statistics import area_features
from pgr.training.r15_joint import build_joint
from pgr.training.runtime_utils import digest, seed_all

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / 'data_files/PNAS_GPR_aligned_h9_aug_v1'
R15_RUN = ROOT / 'experiments/PNAS_R15_K1_RF3_contact_20261129_v1'
PF_RUN = ROOT / 'experiments/PNAS_PGR_regional_RF3_20261129_v1'
GATE_REPORT = ROOT / 'experiments/PNAS_R15_K1_RF3_collapse_gate_06_20261129_v1/report.json'
BENCHMARK = ROOT / 'experiments/PNAS_GPR_randomPF_H9aug_seed11_20261128_v1/fixed_test_h8_h11_rf3_v1/report.json'
GPR_DIR = ROOT / 'GPR_v4.1_final'
GPR_STATE = GPR_DIR / 'fixed_silicon_rf3_unified_v1'
AREA = 'contact_fraction_reference_surface'
BASE_TOLERANCE_UM = 0.20
SEED = 11
STATIC_KEYS = ('reference_position_m', 'body_id', 'face', 'face_body_id', 'region_tip', 'region_middle')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _gpr_module():
    if str(GPR_DIR) not in sys.path:
        sys.path.insert(0, str(GPR_DIR))
    import gpr_model
    return gpr_model


def restore_gpr(benchmark=None):
    """Rebuild the frozen FE-trained SwitchGP from its saved numerical state."""
    gpr = _gpr_module()
    benchmark = read(BENCHMARK) if benchmark is None else benchmark
    paths = [GPR_STATE / name for name in ('gpr_parameters.json', 'gpr_numerical_state.npz')]
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in paths}
    if any(benchmark['checkpoint_and_config_sha256'][path] != sha for path, sha in hashes.items()):
        raise ValueError('Saved FE GPR differs from the fixed-test benchmark.')
    params = read(paths[0])
    for name, sha in params['source_sha256'].items():
        if digest(GPR_DIR / name) != sha:
            raise ValueError(f'Frozen FE GPR implementation changed: {name}')
    model = object.__new__(gpr.SwitchGP)
    model.sd_all = params['gapguard_sd_all']
    model.A_par = np.array(params['train_area_values'])
    with np.load(paths[1], allow_pickle=False) as state:
        for branch in ('col', 'tip'):
            info = params[branch]
            gp = object.__new__(gpr.GP)
            gp.mean = object.__new__(gpr.Mean)
            gp.mean.kind, gp.mean.p, gp.mean.v0 = branch, info['mean_parameters'], info['mean_v0']
            gp.X = state['X_train']
            gp.gm, gp.gs, gp.sf = info['residual_mean'], info['residual_std'], info['kernel_amplitude']
            for field in ('ell', 'L', 'alpha'):
                setattr(gp, field, state[f'{branch}_{field}'])
            setattr(model, branch, gp)
    return model, params, hashes


def predict_force(model, frame):
    """Frozen GPR prediction in uN for rows with contact features, height and speed."""
    x, m = _gpr_module().build_inputs(frame)
    force, sd, branch, guard = model.predict(x, m)
    return pd.DataFrame(dict(prediction_uN=1000 * force, log_sd=sd, branch=branch, gapguard=guard), index=frame.index)


def load_r15(name, expected_sha256, device, radius, definition=None, run=R15_RUN, filename='best.pt'):
    """Load one R15+K1 fold checkpoint in eval mode.

    ``expected_sha256=None`` skips the hash check (for new runs; record the digest instead).
    ``filename`` may name a periodic checkpoint (``epoch_050.pt``) holding only weights;
    its metadata then comes from the fold's best.pt.
    """
    path = Path(run) / name / filename
    if expected_sha256 is not None and digest(path) != expected_sha256:
        raise ValueError(f'Checkpoint for fold {name} does not match the validated calibration.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if 'stage' not in checkpoint:
        weights = checkpoint['model']
        checkpoint = torch.load(Path(run) / name / 'best.pt', map_location='cpu', weights_only=True)
        checkpoint['model'] = weights
    if (checkpoint['stage'] != 'r15_joint_refiner' or checkpoint['smoke_only']
            or (definition is not None and (checkpoint['split'] != definition['split']
                                            or checkpoint['data_fingerprint'] != definition['data_fingerprint']))):
        raise ValueError(f'Unexpected checkpoint metadata for fold {name}.')
    stats = [value.to(device) for value in checkpoint['stats']]
    base = {key.removeprefix('base.'): value for key, value in checkpoint['model'].items() if key.startswith('base.')}
    network = build_joint(dict(params=checkpoint['params'], model=base), stats, radius, device, checkpoint['architecture'])
    network.load_state_dict(checkpoint['model'], strict=True)
    return network.eval(), stats


@torch.inference_mode()
def rollout(network, graphs, stats, radius):
    """Self-fed rollout through preload, hold and settle; returns final node positions (m)."""
    state = graphs[0].x.clone()
    for graph in graphs:
        state = pnas.advance_state(network, graph, state, stats, radius)
    return state[:, :3].cpu().numpy()


def settle_features(geometry, position, height, preload, rules, gate):
    half = rules['half_threshold_condition']
    tolerances = rules['base_threshold_um']
    if height == half['height_um'] and half['min_preload_mN'] <= preload <= half['max_preload_mN']:
        tolerances = half['threshold_um']

    def extract(rule):
        mask = contact_mask(geometry, position, rule)
        features = gpr_features(geometry, position, mask)
        area = area_features(geometry, position, mask)['all_closed']
        return dict(**features, tip_contact_area_fraction=area['tip'], base_contact_area_fraction=area['base'])

    before = extract(tolerances)
    design = (np.array([height, preload]) - gate['scaler_mean']) / gate['scaler_scale']
    probability = float(expit(gate['intercept'] + design @ gate['coefficients']))
    applied = probability >= gate['collapse_probability_cutoff'] and before[AREA] < gate['low_area_cutoff']
    corrected_rule = dict(tolerances, middle=BASE_TOLERANCE_UM) if applied else tolerances
    after = extract(corrected_rule) if applied else before
    return before, after, dict(collapse_probability=probability, low_area_cutoff=gate['low_area_cutoff'],
                               applied=applied, original_gap_um=tolerances, settle_gap_um=corrected_rule)


def load_graphs(graph_path):
    """Load and validate a prepared preload/hold/settle case graph."""
    graphs, metadata = pnas.load_case(graph_path)
    parent = metadata['case_id']
    expected = read(PF_RUN / 'plan.json')['graphs_sha256']
    if parent in expected and digest(graph_path) != expected[parent]:
        raise ValueError(f'The prepared graph for {parent} differs from the assessed dataset.')
    if not graphs or int(graphs[-1].phase_id) != 2:
        raise ValueError('The graph must end at settle.')
    flags = [int(graph.phase_id) for graph in graphs]
    if flags[0] != 0 or flags != sorted(flags) or set(flags) != {0, 1, 2}:
        raise ValueError('The graph must follow preload, hold, and settle in order.')
    if any(not np.isfinite(float(graph.graph_level[1])) or float(graph.graph_level[1]) <= 0 for graph in graphs):
        raise ValueError('All physical time steps must be positive and finite.')
    first = graphs[0]
    height = round(float(first.graph_level[0]) * 1e6, 6)
    preload = round(float(first.graph_level[3]) * 4000, 6)
    if not np.isfinite([height, preload]).all() or height <= 0 or preload < 0:
        raise ValueError('Require a finite positive height and nonnegative preload.')
    if any(not torch.equal(graph.graph_level[[0, 3]], first.graph_level[[0, 3]]) for graph in graphs):
        raise ValueError('Height and target preload must be constant within the rollout.')
    geometry = reference_geometry({key: getattr(first, key).numpy() for key in STATIC_KEYS})
    return graphs, parent, height, preload, geometry, float(metadata['collision_radius_m'])


def predict(graph_path, speeds, device):
    gate_report = read(GATE_REPORT)
    plan = read(R15_RUN / 'plan.json')
    gpr, params, gpr_hashes = restore_gpr()
    if any(gate_report['source_sha256'].get(key) != value for key, value in gpr_hashes.items()):
        raise ValueError('The frozen FE GPR differs from the one used in the calibration comparison.')
    graphs, parent, height, preload, geometry, radius = load_graphs(graph_path)
    held_folds = [name for name, fold in plan['folds'].items() if parent in fold['split']['test']]
    final_gate = gate_report['fixed_test']['fit']['gate']
    folds = {}
    seed_all(SEED)
    for name in held_folds or plan['folds']:
        definition = plan['folds'][name]
        gate = gate_report['development']['fold_fits'][name]['gate'] if held_folds else final_gate
        if gate['collapse_probability_cutoff'] != 0.6:
            raise ValueError('Expected the validated 0.6 Collapse cutoff.')
        network, stats = load_r15(name, gate_report['pgr_checkpoint_hashes'][name]['R15_K1'], device, radius, definition)
        position = rollout(network, graphs, stats, radius)
        before, after, info = settle_features(geometry, position, height, preload, plan['threshold_rules'], gate)
        in_fit = parent in definition['split']['train'] + definition['split']['valid']
        folds[name] = dict(contact_gate=info, parent_used_in_checkpoint_fit=in_fit)
        for key, features in (('before', before), ('after', after)):
            frame = pd.DataFrame([dict(features, tip_height_um=height, physical_retract_speed_um_s=speed)
                                  for speed in speeds])
            folds[name][key] = dict(features=features, predictions=predict_force(gpr, frame).to_dict('records'))

    summary = {}
    for key in ('before', 'after'):
        area = float(np.median([fold[key]['features'][AREA] for fold in folds.values()]))
        forces = [dict(speed_um_s=speed, force_uN=float(np.median([
            fold[key]['predictions'][i]['prediction_uN'] for fold in folds.values()]))) for i, speed in enumerate(speeds)]
        branch = 'Tip' if area < plan['tip_area_cutoff'] else 'Collapse'
        summary[key] = dict(total_area_fraction=area, branch=branch, predictions=forces)
    return dict(parent=parent, height_um=height, preload_mN=preload, steps=len(graphs), device=device,
                force_definition=params['force_target_definition'], gate_report_sha256=digest(GATE_REPORT),
                aggregation='Median across eligible R15+K1 checkpoints.', summary=summary, folds=folds)
