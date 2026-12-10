"""Shared pieces of the PGR -> contact features -> GPR pull-off force pipeline."""
import sys
from pathlib import Path

import numpy as np
import torch

from pgr._paths import ROOT
from pgr.data import pnas
from pgr.data.abaqus_contact import cstatus_mask
from pgr.evaluation.contact_calibration import reference_geometry
from pgr.training.r15_joint import build_joint

STATIC_KEYS = ('reference_position_m', 'body_id', 'face', 'face_body_id', 'region_tip', 'region_middle')
AREA = 'contact_fraction_reference_surface'
GPR_DIR = ROOT / 'GPR_v4.1_final'
SEED = 11


def read_folds(path):
    import json
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    return config['folds'], config.get('fixed_test', [])


def load_fold_model(run, fold, device, radius, allow_smoke=False):
    """Load one trained fold (``<run>/<fold>/best.pt``) as an eval-mode joint K1 network."""
    checkpoint = torch.load(Path(run) / fold / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['stage'] != 'r15_joint_refiner':
        raise ValueError(f'{run}/{fold}/best.pt is not a joint K1 checkpoint.')
    if checkpoint['smoke_only'] and not allow_smoke:
        raise ValueError(f'{run}/{fold} is a smoke-test checkpoint.')
    stats = [value.to(device) for value in checkpoint['stats']]
    base = {key.removeprefix('base.'): value for key, value in checkpoint['model'].items() if key.startswith('base.')}
    network = build_joint(dict(params=checkpoint['params'], model=base), stats, radius, device, checkpoint['architecture'])
    network.load_state_dict(checkpoint['model'], strict=True)
    return network.eval(), stats, checkpoint


@torch.inference_mode()
def rollout(network, graphs, stats, radius):
    """Self-fed rollout through preload, hold and settle; final node positions in m."""
    state = graphs[0].x.clone()
    for graph in graphs:
        state = pnas.advance_state(network, graph, state, stats, radius)
    if not torch.isfinite(state).all():
        raise FloatingPointError('Nonfinite rollout.')
    return state[:, :3].cpu().numpy()


def graph_geometry(graph):
    return reference_geometry({key: getattr(graph, key).numpy() for key in STATIC_KEYS})


def design(graph):
    """Tip height (um) and target preload (mN) stored in the graph."""
    return round(float(graph.graph_level[0]) * 1e6, 6), round(float(graph.graph_level[3]) * 4000, 6)


def fe_contact(dataset, parent):
    """Reference geometry, FE normal-contact mask and FE final positions of a prepared case."""
    with np.load(Path(dataset) / 'cases' / parent / 'raw_surface.npz') as raw:
        geometry = reference_geometry({key: raw[key] for key in STATIC_KEYS})
        closed = cstatus_mask(raw['cstatus'][-1], policy='normal_contact', required=geometry['body_id'] == 0)
        return geometry, closed, raw['position_m'][-1]


def _gpr():
    if str(GPR_DIR) not in sys.path:
        sys.path.insert(0, str(GPR_DIR))
    import gpr_model
    import gpr_v4
    return gpr_model, gpr_v4


def fit_gpr(table, exclude=()):
    """Fit GPR v4.1 on the labelled rows of the force table (FE contact features), excluding parents."""
    gpr_model, gpr_v4 = _gpr()
    training = gpr_v4.load_train(table, verbose=False)
    x, y, groups, noise = gpr_model.build(training)
    m = gpr_model.M_of(training, x)
    keep = ~np.isin(groups, list(exclude))
    return gpr_model.SwitchGP(x[keep], m[keep], y[keep], noise[keep]), training, groups


def predict_force(model, frame):
    """GPR median pull-off force (uN) and branch for rows with contact features, height and speed."""
    gpr_model, _ = _gpr()
    x, m = gpr_model.build_inputs(frame)
    force, _, branch, _ = model.predict(x, m)
    return 1000 * force, branch
