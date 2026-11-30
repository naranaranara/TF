"""PNAS variable-length surface-trajectory loader and PGR bridge.

The original PGR repository is not edited. Use this adapter instead of its
fixed-block/toy-only loaders. No target frame is used to impose unknown motion.
"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch_geometric.data import Data

GRAPH_COLUMNS = [
    'tip_height_m', 'dt_physical_s', 'time_physical_s',
    'target_preload_one_tip_N', 'applied_load_current_N', 'applied_load_next_N',
    'is_preload', 'is_hold', 'is_mass_reset_settle',
]


class PNASData(Data):
    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == 'graph_level':
            return None
        return super().__cat_dim__(key, value, *args, **kwargs)

    def __inc__(self, key, value, *args, **kwargs):
        if key in ('node_labels', 'frame_ordinal', 'raw_source', 'raw_target', 'phase_id'):
            return 0
        return super().__inc__(key, value, *args, **kwargs)


def load_case(path):
    payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    if payload['schema'] != 'pnas-pgr-surface-v1':
        raise ValueError('Unsupported schema')
    if payload['graph_columns'] != GRAPH_COLUMNS:
        raise ValueError('Graph-level column contract mismatch')
    graphs = []
    for record in payload['records']:
        graph = PNASData(**payload['static'], **record)
        graph.case_id = payload['case_id']
        graph.num_nodes = graph.x.shape[0]
        graph.collision_radius_m = torch.tensor([payload['collision_radius_m']], dtype=torch.float64)
        graphs.append(graph)
    return graphs, payload


def load_split(root, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    seen = set()
    partitions = {}
    for split in ('train', 'valid', 'test'):
        names = manifest.get(split, [])
        if not names:
            raise ValueError('Need independent parent IDs in all splits; %s is empty.' % split)
        partitions[split] = []
        for name in names:
            if name in seen:
                raise ValueError('Parent leakage/duplicate ID: ' + name)
            seen.add(name)
            graphs, _ = load_case(Path(root) / 'cases' / name / 'graphs_coarse.pt')
            for graph in graphs:
                for partition in ('train', 'valid', 'test'):
                    setattr(graph, partition + '_mask', graph.target_mask.clone() if partition == split else torch.zeros_like(graph.target_mask))
            partitions[split].extend(graphs)
    return partitions


def fit_stats(train_graphs):
    """Call on TRAIN parents only. Never on held-out graphs."""
    output = []
    for values in (torch.cat([g.x for g in train_graphs]),
                   torch.cat([g.y for g in train_graphs]),
                   torch.stack([g.graph_level for g in train_graphs])):
        values = values.float()
        std = values.std(0, unbiased=False)
        std[std == 0] = 1
        output.extend([values.mean(0), std])
    return output




def build_physical_pair_cache(graph, pair_cache):
    """Reuse PGR's kernel with micrometre internal coordinates, return SI gaps.

The original kernel adds fixed 1e-12 terms to squared/fourth-power geometric
denominators. At micrometre lengths expressed in metres those terms dominate.
Only geometry arithmetic is rescaled; network inputs remain metres/seconds.
"""
    scale = 1e6
    work = graph.clone()
    work.x = graph.x.clone()
    work.x[:, :6] *= scale
    entry = pair_cache.build_pair_projection_for_graph(work, device=torch.device('cpu'), top_k=1,
        active_radius_alpha=0.5, active_radius_beta=0.0, geometry_mode='two_body',
        contact_geometry_mode='physical_surface', shell_thickness=0.0, dataset_key='PNAS_SURFACE')
    for key in ('gap', 'active_radius'):
        entry[key] = entry[key] / scale
    return entry


def position_loss(prediction, batch, stats):
    scale = stats[1][:3].to(prediction.device)
    mask = batch.free_dof_mask.to(prediction.device) & (batch.body_id.to(prediction.device) == 0)[:, None]
    error = (prediction - batch.r_nxtstp.to(prediction.device)) / scale
    return error[mask].square().mean()



from pgr.geometry.pnas import cross_body_edges
from pgr.inference import _predict_fields, predict_positions, advance_state, state_from_position
from pgr.evaluation.regional import regional_features
