"""Portable NPZ -> raw-unit PGR graphs with explicit variable-length records."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from pgr.data.pnas import GRAPH_COLUMNS, PNASData, cross_body_edges, build_physical_pair_cache


def indices_for_step(ids, phase, mode):
    if mode == 'all':
        return ids
    # Fixed phase/time-index policy, never informed by final contact labels.
    if phase == 0:
        chosen = list(range(len(ids)))
    elif phase == 1:
        chosen = list(range(0, min(21, len(ids)), 2)) + list(range(20, len(ids), 8))
    else:
        chosen = list(range(0, min(21, len(ids)), 2)) + list(range(20, len(ids), 10))
    return [ids[i] for i in sorted(set(chosen + [0, len(ids) - 1]))]


def build(case_path, mode='coarse', with_cache=True):
    case_path = Path(case_path)
    out = case_path / ('graphs_' + mode + '.pt')
    if out.exists():
        raise FileExistsError('Refusing overwrite: ' + str(out))
    manifest = json.loads((case_path / 'raw_manifest.json').read_text())
    a = np.load(case_path / 'raw_surface.npz', allow_pickle=False)
    cfg, frames = manifest['config'], manifest['frames']
    face, ref, body = a['face'], a['reference_position_m'], a['body_id']
    n = len(body)
    edge_pairs = set()
    for tri in face.T:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge_pairs.add((int(tri[i]), int(tri[j])))
            edge_pairs.add((int(tri[j]), int(tri[i])))
    edge = np.asarray(sorted(edge_pairs), dtype=np.int64).T
    count, _ = connected_components(coo_matrix((np.ones(edge.shape[1]), edge), shape=(n, n)), directed=False)
    if count != 2:
        raise ValueError('PGR two-body cache needs exactly two connected surfaces; got %d' % count)
    if np.any(body[edge[0]] != body[edge[1]]):
        raise ValueError('Mesh edges must not connect across the interface.')
    triangles = ref[face.T]
    face_area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    if np.min(face_area) <= 0:
        raise ValueError('Degenerate surface triangles')
    area = np.zeros(n)
    for corner in range(3):
        np.add.at(area, face[corner], face_area / 3)
    lengths = np.linalg.norm(ref[edge[0]] - ref[edge[1]], axis=1)
    radius = float(1.5 * max(np.percentile(lengths[body[edge[0]] == b], 90) for b in (0, 1)))
    static = {k: torch.from_numpy(a[k].copy()) for k in (
        'node_labels', 'body_id', 'face', 'face_body_id', 'free_dof_mask', 'region_tip', 'region_middle')}
    static.update(reference_position_m=torch.tensor(ref, dtype=torch.float32),
                  reference_vertex_area_m2=torch.tensor(area, dtype=torch.float32),
                  edge_index=torch.tensor(edge), prescribed_position_m=torch.tensor(ref, dtype=torch.float32))
    records, boundaries = [], []
    prev_unique = None
    phase_summary = []
    target_load = cfg['preload_total_mN'] * 1e-3 / cfg['symmetry_factor']

    def applied(raw):
        f = frames[raw]
        if f['step_id'] != 0:
            return -target_load
        fraction = np.clip(f['step_time_numerical_s'] / cfg['preload_ramp_numerical_s'], 0, 1)
        return -target_load * fraction ** 3 * (10 - 15 * fraction + 6 * fraction ** 2)

    if with_cache:
        from pgr.geometry import pair_cache
    for phase in range(3):
        ids = [i for i, f in enumerate(frames) if f['step_id'] == phase]
        selected = indices_for_step(ids, phase, mode)
        phase_summary.append({'phase': phase, 'raw_frames': len(ids), 'selected_frames': len(selected), 'transitions': len(selected) - 1})
        if phase:
            left, right = ids[0] - 1, ids[0]
            jump = float(np.max(np.abs(a['position_m'][left] - a['position_m'][right])))
            boundaries.append({'from_raw': left, 'to_raw': right, 'position_jump_m': jump})
            if jump > 1e-9:
                raise ValueError('Phase boundary position discontinuity exceeds 1 nm; inspect before rollout.')
        for k, (src, dst) in enumerate(zip(selected[:-1], selected[1:])):
            t, tn = frames[src]['time_physical_s'], frames[dst]['time_physical_s']
            dt = tn - t
            if dt <= 0:
                raise ValueError('Duplicate/non-monotone transition')
            position = a['position_m'][src]
            # Reconstructed velocity matches the deployed position-only rollout.
            if k:
                prior = selected[k - 1]
            else:
                prior = prev_unique
            if prior is None:
                velocity = a['velocity_odb_m_s'][src].copy()
            else:
                old_dt = t - frames[prior]['time_physical_s']
                if old_dt <= 0:
                    raise ValueError('Invalid secant velocity time')
                velocity = (position - a['position_m'][prior]) / old_dt
            phase_flags = [int(phase == i) for i in range(3)]
            graph_level = [cfg['tip_height_um'] * 1e-6, dt, t, target_load, applied(src), applied(dst)] + phase_flags
            mask = body == 0
            rec = dict(x=torch.tensor(np.concatenate([position, velocity, np.zeros_like(position)], axis=1), dtype=torch.float32),
                       y=torch.tensor(a['position_m'][dst] - position, dtype=torch.float32),
                       r_nxtstp=torch.tensor(a['position_m'][dst], dtype=torch.float32),
                       graph_level=torch.tensor(graph_level, dtype=torch.float64),
                       edge_index_world_space=cross_body_edges(position, body, radius),
                       target_mask=torch.tensor(mask), include_mask=torch.tensor(mask),
                       train_mask=torch.zeros(n, dtype=torch.bool), valid_mask=torch.zeros(n, dtype=torch.bool), test_mask=torch.zeros(n, dtype=torch.bool),
                       raw_source=torch.tensor([src]), raw_target=torch.tensor([dst]), phase_id=torch.tensor([phase]),
                       frame_ordinal=torch.tensor([len(records)]))
            if with_cache:
                graph = PNASData(**static, **rec)
                entry = build_physical_pair_cache(graph, pair_cache)
                pair_cache._attach_pair_tensors(graph, entry)
                keys = graph.keys() if callable(graph.keys) else graph.keys
                for key in keys:
                    if key.startswith('node_projection_pair_'):
                        rec[key] = graph[key]
            records.append(rec)
            if len(records) % 10 == 0:
                print('Built %d graphs' % len(records), flush=True)
        # Previous distinct sample, not the duplicate step-end/start timestamp.
        prev_unique = selected[-2]
    payload = {'schema': 'pnas-pgr-surface-v1', 'case_id': cfg['case_id'], 'graph_columns': GRAPH_COLUMNS,
               'static': static, 'records': records, 'collision_radius_m': radius,
               'units': 'm, N, physical-equivalent s', 'velocity_definition': 'backward secant on selected time grid; initial field V',
               'y_definition': 'raw next-position minus current-position; actual coordinate loss target is r_nxtstp',
               'split': 'PARENT_LEVEL_MANIFEST; see splits/default.json', 'sampling': mode, 'source_manifest': 'raw_manifest.json',
               'pair_cache': bool(with_cache), 'pair_geometry_internal_units': 'um; output gap/radius converted to m', 'phase_summary': phase_summary,
               'phase_boundaries': boundaries, 'region_contract': manifest['mesh']}
    torch.save(payload, out)
    report = {k: v for k, v in payload.items() if k not in ('static', 'records')}
    report.update(nodes=n, graphs=len(records), pdms_nodes=int((body == 0).sum()), silicon_nodes=int((body == 1).sum()),
                  triangles=face.shape[1], mesh_edges=edge.shape[1], file_bytes=out.stat().st_size)
    (case_path / ('build_' + mode + '.json')).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


