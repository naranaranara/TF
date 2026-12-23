"""PNAS surface graph rollout and contact prediction."""
from __future__ import annotations

from types import SimpleNamespace
import hashlib
import json
import math
import random
import re
import time
from collections.abc import Sequence
from copy import copy
from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter


GRAPH_COLUMNS = [
    'tip_height_m',
    'dt_physical_s',
    'time_physical_s',
    'target_preload_one_tip_N',
    'applied_load_current_N',
    'applied_load_next_N',
    'is_preload',
    'is_hold',
    'is_mass_reset_settle',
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


def fit_stats(train_graphs):
    output = []
    for values in (
        torch.cat([g.x for g in train_graphs]),
        torch.cat([g.y for g in train_graphs]),
        torch.stack([g.graph_level for g in train_graphs]),
    ):
        values = values.float()
        std = values.std(0, unbiased=False)
        std[std == 0] = 1
        output.extend([values.mean(0), std])
    return output


def build_physical_pair_cache(graph):
    scale = 1e6
    positions = (graph.x[:, :3] * scale).float().cpu()
    edges = graph.edge_index.long().cpu()
    entry = _build_two_body_node_to_face_pairs(
        positions=positions,
        faces=graph.face.long().cpu(),
        edge_index=edges,
        node_lchar=_node_local_characteristic_lengths(positions, edges),
        top_k=1,
        active_radius_alpha=0.5,
    )
    for key in ('gap', 'active_radius'):
        entry[key] = entry[key] / scale
    return entry


def read_split(root, split_path):
    split = json.loads(split_path.read_text(encoding='utf-8'))
    ids = [case for part in ('train', 'valid', 'test') for case in split[part]]
    if any(not split[p] for p in ('train', 'valid', 'test')) or len(ids) != len(set(ids)):
        raise ValueError('Each partition needs distinct parents; parent leakage is forbidden.')
    for case in ids:
        if Path(case).name != case or case in ('.', '..'):
            raise ValueError(f'Invalid parent ID: {case}')
    digest = hashlib.sha256((root / 'dataset_manifest.json').read_bytes())
    digest.update(json.dumps({p: split[p] for p in ('train', 'valid', 'test')}, sort_keys=True).encode())
    if split.get('rollout_end', 'settle') == 'hold':
        digest.update(b'rollout_end=hold')
    elif split.get('rollout_end', 'settle') != 'settle':
        raise ValueError('Unsupported rollout endpoint.')
    return split, digest.hexdigest()


def trajectory_for_split(graphs, split):
    if split.get('rollout_end', 'settle') == 'settle':
        return graphs
    phases = [int(g.phase_id) for g in graphs]
    if (split['rollout_end'] != 'hold' or phases != sorted(phases)
            or set(phases) not in ({0, 1}, {0, 1, 2})):
        raise ValueError('Expected Preload, Hold and optional Settle in order.')
    return graphs[:phases.index(2)] if 2 in phases else graphs


def load_sequences(root, split, partitions):
    result = {}
    for part in partitions:
        result[part] = []
        for case in split[part]:
            graphs, payload = load_case(root / 'cases' / case / 'graphs_coarse.pt')
            graphs = trajectory_for_split(graphs, split)
            if not graphs:
                raise ValueError(f'Empty trajectory: {case}')
            for i, g in enumerate(graphs):
                dt = float(g.graph_level[1])
                if not math.isfinite(dt) or dt <= 0:
                    raise ValueError(f'Nonpositive/nonfinite dt: {case}, transition {i}')
                if i + 1 < len(graphs):
                    nxt = graphs[i + 1]
                    if not torch.equal(g.r_nxtstp, nxt.x[:, :3]):
                        raise ValueError(f'Discontinuous trajectory: {case}, transition {i}')
                    actual_dt = float(nxt.graph_level[2] - g.graph_level[2])
                    if not math.isclose(actual_dt, dt, rel_tol=1e-4, abs_tol=1e-9):
                        raise ValueError(f'Time/dt mismatch: {case}, transition {i}')
            result[part].append((case, graphs, float(payload['collision_radius_m'])))
    return result


def graph_list(sequences):
    return [g for _, graphs, _ in sequences for g in graphs]


STATUS_NAMES = {0: 'not_in_contact', 1: 'slipping', 2: 'sticking', 3: 'bonded'}


def cstatus_mask(status, *, required=None):
    """Normal contact covers slipping and sticking at activation."""
    status = np.asarray(status, dtype=float)
    required = (
        np.ones(status.shape, dtype=bool)
        if required is None
        else np.broadcast_to(np.asarray(required, dtype=bool), status.shape)
    )
    valid = np.isfinite(status) & np.isin(status, tuple(STATUS_NAMES))
    if np.any(required & ~valid):
        raise ValueError('Missing or unknown CSTATUS on the required contact surface')
    return required & np.isin(status, (1, 2))


def cross_body_edges(position, body, radius, limit=32):
    position = np.asarray(position)
    body = np.asarray(body)
    pieces = []
    for src_body, dst_body in ((0, 1), (1, 0)):
        source, target = np.flatnonzero(body == src_body), np.flatnonzero(body == dst_body)
        tree = cKDTree(position[target])
        distances, local = tree.query(
            position[source], k=min(limit, len(target)), distance_upper_bound=radius
        )
        if local.ndim == 1:
            distances, local = distances[:, None], local[:, None]
        rows, cols = np.nonzero(np.isfinite(distances) & (local < len(target)))
        pieces.append(np.stack((source[rows], target[local[rows, cols]])))
    indices = np.concatenate(pieces, axis=1).astype(np.int64, copy=False)
    return torch.from_numpy(np.ascontiguousarray(indices))


def batched_world_edges(position, body, batch_ids, ptr, radii, edge_builder):
    coords = position.detach().cpu().numpy().copy()
    bodies = body.detach().cpu().numpy()
    ids = batch_ids.detach().cpu().numpy()
    boundaries = ptr.detach().cpu().numpy()
    radius_values = torch.as_tensor(radii).detach().cpu().reshape(-1).numpy()
    cases = len(boundaries) - 1
    if len(radius_values) != cases:
        raise ValueError('One physical collision radius is required per case.')
    if boundaries[0] != 0 or boundaries[-1] != len(coords):
        raise ValueError('Invalid PyG batch ptr.')
    if not np.isfinite(coords).all():
        raise FloatingPointError('Nonfinite connectivity coordinates.')
    pieces = []
    for case in range(cases):
        lo, hi = int(boundaries[case]), int(boundaries[case + 1])
        if not np.all(ids[lo:hi] == case):
            raise ValueError('Batch IDs and contiguous ptr disagree.')
        radius = float(radius_values[case])
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Invalid physical collision radius.')
        if not all(np.any(bodies[lo:hi] == b) for b in (0, 1)):
            continue
        local = edge_builder(coords[lo:hi], bodies[lo:hi], radius, limit=32)
        pieces.append(local + lo)
    edges = torch.cat(pieces, dim=1) if pieces else torch.empty((2, 0), dtype=torch.long)
    edges = edges.to(position.device)
    if edges.numel() and not torch.equal(
        batch_ids.to(edges.device)[edges[0]], batch_ids.to(edges.device)[edges[1]]
    ):
        raise AssertionError('Cross-case world edge detected.')
    return edges


def geometry_attributes(normalized_position, edge_index):
    relative = normalized_position[edge_index[0]] - normalized_position[edge_index[1]]
    distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
    return torch.cat((relative, distance), dim=-1)


_TWO_BODY_TOPOLOGY_CACHE: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}


def _node_local_characteristic_lengths(positions: torch.Tensor, edge_index: torch.Tensor,) -> np.ndarray:
    node_count = int(positions.shape[0])
    if node_count == 0:
        return np.zeros((0,), dtype=np.float32)
    edge_index_cpu = edge_index.long().detach().cpu()
    if edge_index_cpu.numel() == 0:
        return np.zeros((node_count,), dtype=np.float32)
    edge_mask = edge_index_cpu[0] < edge_index_cpu[1]
    if torch.any(edge_mask):
        edge_index_cpu = edge_index_cpu[:, edge_mask]
    positions_np = positions.detach().cpu().numpy().astype(np.float32, copy=False)
    edge_index_np = edge_index_cpu.numpy()
    src = edge_index_np[0].astype(np.int64, copy=False)
    dst = edge_index_np[1].astype(np.int64, copy=False)
    valid = (src >= 0) & (src < node_count) & (dst >= 0) & (dst < node_count)
    src, dst = src[valid], dst[valid]
    if src.size == 0:
        return np.zeros((node_count,), dtype=np.float32)
    distance = np.linalg.norm(positions_np[src] - positions_np[dst], axis=1).astype(np.float32)
    valid_distance = distance > 1.0e-12
    src, dst, distance = src[valid_distance], dst[valid_distance], distance[valid_distance]
    if distance.size == 0:
        return np.zeros((node_count,), dtype=np.float32)
    node_lchar = np.full((node_count,), float(np.median(distance)), dtype=np.float32)
    all_nodes = np.concatenate((src, dst))
    all_distances = np.concatenate((distance, distance))
    order = np.argsort(all_nodes, kind="mergesort")
    sorted_nodes, sorted_distances = all_nodes[order], all_distances[order]
    unique_nodes, starts, counts = np.unique(sorted_nodes, return_index=True, return_counts=True,)
    for node_id, start, count in zip(unique_nodes.tolist(), starts.tolist(), counts.tolist()):
        node_lchar[int(node_id)] = float(np.median(sorted_distances[start : start + count]))
    return node_lchar


def _empty_pair_tensors(node_count: int, top_k: int) -> Dict[str, torch.Tensor]:
    return {
        "opponent_offset": torch.zeros((node_count, top_k, 3), dtype=torch.long),
        "weight": torch.zeros((node_count, top_k, 3), dtype=torch.float32),
        "gap": torch.zeros((node_count, top_k), dtype=torch.float32),
        "normal": torch.zeros((node_count, top_k, 3), dtype=torch.float32),
        "active_radius": torch.zeros((node_count, top_k), dtype=torch.float32),
        "pair_type": torch.full((node_count, top_k), -1, dtype=torch.int8),
        "valid": torch.zeros((node_count, top_k), dtype=torch.bool),
    }


def _two_body_surface_topology(
    faces_np: np.ndarray, edge_index_np: np.ndarray, node_count: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.ascontiguousarray(faces_np).view(np.uint8))
    digest.update(np.ascontiguousarray(edge_index_np).view(np.uint8))
    key = digest.hexdigest()
    cached = _TWO_BODY_TOPOLOGY_CACHE.get(key)
    if cached is not None:
        return cached

    parent = np.arange(node_count, dtype=np.int64)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    def union(a: int, b: int) -> None:
        root_a, root_b = find(int(a)), find(int(b))
        if root_a != root_b:
            parent[root_b] = root_a

    for a, b in np.asarray(edge_index_np, dtype=np.int64).T.tolist():
        union(a, b)
    groups: dict[int, list[int]] = {}
    for node in range(node_count):
        groups.setdefault(find(node), []).append(node)
    components = sorted(groups.values(), key=len, reverse=True)
    if len(components) != 2:
        parent = np.arange(node_count, dtype=np.int64)
        for a, b, c in faces_np.tolist():
            union(a, b)
            union(b, c)
            union(c, a)
        surface_nodes = np.unique(faces_np.reshape(-1))
        groups = {}
        for node in surface_nodes.tolist():
            groups.setdefault(find(int(node)), []).append(int(node))
        components = sorted(groups.values(), key=len, reverse=True)
    if len(components) != 2:
        raise ValueError(f"PRG expects exactly two disconnected bodies, found {len(components)}.")

    component_nodes = [np.asarray(nodes, dtype=np.int64) for nodes in components]
    component_masks = []
    component_faces = []
    for nodes in component_nodes:
        mask = np.zeros(node_count, dtype=np.bool_)
        mask[nodes] = True
        component_masks.append(mask)
        component_faces.append(np.flatnonzero(mask[faces_np].all(axis=1)).astype(np.int64))
    if any(face_ids.size == 0 for face_ids in component_faces):
        raise ValueError("Each VG body must contain at least one surface triangle.")
    cached = (component_nodes, component_faces)
    _TWO_BODY_TOPOLOGY_CACHE[key] = cached
    return cached


def _point_triangle_topk_weights(
    points: torch.Tensor,
    triangles: torch.Tensor,
    *,
    top_k: int,
    allowed_faces: torch.Tensor | None = None,
    chunk_size: int | None = None,
    eps: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if points.numel() == 0 or triangles.numel() == 0:
        return (
            points.new_empty((0, 0)),
            torch.empty((0, 0), dtype=torch.long, device=points.device),
            points.new_empty((0, 0, 3)),
        )
    selected_k = min(int(top_k), int(triangles.shape[0]))
    if chunk_size is None:
        target_candidate_pairs = 1_000_000 if points.device.type == "cuda" else 250_000
        chunk_size = max(
            1, min(int(points.shape[0]), target_candidate_pairs // max(int(triangles.shape[0]), 1),),
        )
    else:
        chunk_size = max(int(chunk_size), 1)
    triangle = triangles.unsqueeze(0)
    a = triangle[:, :, 0, :]
    b = triangle[:, :, 1, :]
    c = triangle[:, :, 2, :]
    ab, ac, bc = b - a, c - a, c - b
    all_distance: list[torch.Tensor] = []
    all_face: list[torch.Tensor] = []
    all_weight: list[torch.Tensor] = []

    for start in range(0, int(points.shape[0]), int(chunk_size)):
        p = points[start : start + chunk_size].unsqueeze(1)
        ap, bp, cp = p - a, p - b, p - c
        d1 = (ab * ap).sum(dim=-1)
        d2 = (ac * ap).sum(dim=-1)
        d3 = (ab * bp).sum(dim=-1)
        d4 = (ac * bp).sum(dim=-1)
        d5 = (ab * cp).sum(dim=-1)
        d6 = (ac * cp).sum(dim=-1)
        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        denominator = va + vb + vc + float(eps)
        v_face = vb / denominator
        w_face = vc / denominator
        weights = torch.stack((1.0 - v_face - w_face, v_face, w_face), dim=-1)

        zeros = torch.zeros_like(d1)
        ones = torch.ones_like(d1)
        outside_a = (d1 <= 0.0) & (d2 <= 0.0)
        outside_b = (d3 >= 0.0) & (d4 <= d3)
        outside_c = (d6 >= 0.0) & (d5 <= d6)
        on_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        on_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        on_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
        edge_ab = d1 / (d1 - d3 + float(eps))
        edge_ac = d2 / (d2 - d6 + float(eps))
        edge_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6) + float(eps))
        replacements = (
            (outside_a, torch.stack((ones, zeros, zeros), dim=-1)),
            (outside_b, torch.stack((zeros, ones, zeros), dim=-1)),
            (on_ab, torch.stack((1.0 - edge_ab, edge_ab, zeros), dim=-1)),
            (outside_c, torch.stack((zeros, zeros, ones), dim=-1)),
            (on_ac, torch.stack((1.0 - edge_ac, zeros, edge_ac), dim=-1)),
            (on_bc, torch.stack((zeros, 1.0 - edge_bc, edge_bc), dim=-1)),
        )
        assigned = torch.zeros_like(d1, dtype=torch.bool)
        for mask, replacement in replacements:
            unassigned_mask = mask & ~assigned
            weights = torch.where(unassigned_mask.unsqueeze(-1), replacement, weights)
            assigned = assigned | unassigned_mask
        closest = (weights.unsqueeze(-1) * triangle).sum(dim=2)
        distance_sq = ((p - closest) ** 2).sum(dim=-1).clamp_min(0.0)
        if allowed_faces is not None:
            allowed = allowed_faces[start : start + int(p.shape[0])].to(
                device=distance_sq.device, dtype=torch.bool,
            )
            if allowed.shape != distance_sq.shape:
                raise ValueError("allowed_faces must have shape [number of points, number of triangles]")
            distance_sq = torch.where(allowed, distance_sq, torch.full_like(distance_sq, float("inf")),)
        best_distance_sq, best_face = torch.topk(
            distance_sq, k=selected_k, dim=1, largest=False, sorted=True,
        )
        gather = best_face.unsqueeze(-1).expand(-1, -1, 3)
        best_weight = torch.gather(weights, dim=1, index=gather)
        all_distance.append(torch.sqrt(best_distance_sq))
        all_face.append(best_face)
        all_weight.append(best_weight)
    return (
        torch.cat(all_distance, dim=0),
        torch.cat(all_face, dim=0),
        torch.cat(all_weight, dim=0),
    )


def _directional_normal_and_gap(
    direction: torch.Tensor, face_normal: torch.Tensor, weights: torch.Tensor, *, eps: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    direction_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    boundary_normal = direction / direction_norm.clamp_min(float(eps))
    interior = (weights > 1.0e-7).all(dim=-1, keepdim=True)
    normal = torch.where(interior, face_normal, boundary_normal)
    signed_gap = (direction * normal).sum(dim=-1)
    return normal, signed_gap


def _build_two_body_node_to_face_pairs(
    *,
    positions: torch.Tensor,
    faces: torch.Tensor,
    edge_index: torch.Tensor,
    node_lchar: np.ndarray,
    top_k: int,
    active_radius_alpha: float,
    eps: float = 1.0e-12,
) -> Dict[str, torch.Tensor]:
    node_count = int(positions.shape[0])
    output = _empty_pair_tensors(node_count, top_k)
    faces_np = faces.long().t().detach().cpu().numpy().astype(np.int64, copy=False)
    edge_index_np = edge_index.long().detach().cpu().numpy().astype(np.int64, copy=False)
    component_nodes, component_face_ids = _two_body_surface_topology(faces_np, edge_index_np, node_count,)
    surface_nodes = [
        np.unique(faces_np[face_ids].reshape(-1)).astype(np.int64) for face_ids in component_face_ids
    ]
    local_char = torch.as_tensor(node_lchar, device=positions.device, dtype=positions.dtype)

    for source_body, opponent_body in ((0, 1), (1, 0)):
        source = torch.as_tensor(surface_nodes[source_body], dtype=torch.long, device=positions.device,)
        opponent_face_ids = torch.as_tensor(
            component_face_ids[opponent_body], dtype=torch.long, device=positions.device,
        )
        opponent_faces = faces.long().t().to(positions.device)[opponent_face_ids]
        opponent_triangles = positions[opponent_faces]
        distance, face_local, weights = _point_triangle_topk_weights(
            positions[source], opponent_triangles, top_k=top_k,
        )
        selected_k = int(distance.shape[1])
        selected_faces = opponent_faces[face_local]
        closest = (positions[selected_faces] * weights.unsqueeze(-1)).sum(dim=2)
        source_position = positions[source, None, :]
        direction = source_position - closest
        triangle = positions[selected_faces]
        face_normal = torch.cross(
            triangle[:, :, 1] - triangle[:, :, 0], triangle[:, :, 2] - triangle[:, :, 0], dim=-1,
        )
        opponent_centroid = positions[
            torch.as_tensor(component_nodes[opponent_body], device=positions.device)
        ].mean(dim=0)
        source_centroid = positions[
            torch.as_tensor(component_nodes[source_body], device=positions.device)
        ].mean(dim=0)
        orientation_reference = source_centroid - opponent_centroid
        flip = (face_normal * orientation_reference).sum(dim=-1) < 0.0
        face_normal = torch.where(flip.unsqueeze(-1), -face_normal, face_normal)
        face_normal = face_normal / torch.linalg.vector_norm(face_normal, dim=-1, keepdim=True,).clamp_min(
            float(eps)
        )
        normal, signed_gap = _directional_normal_and_gap(direction, face_normal, weights, eps=eps,)
        physical_gap = signed_gap
        active_radius = (float(active_radius_alpha) * local_char[source, None]).clamp_min(0.0)
        valid = (
            torch.isfinite(physical_gap)
            & torch.isfinite(weights).all(dim=-1)
            & torch.isfinite(normal).all(dim=-1)
            & (torch.linalg.vector_norm(normal, dim=-1) > float(eps))
        )

        source_cpu = source.detach().cpu()
        slots = slice(0, selected_k)
        output["opponent_offset"][source_cpu, slots] = (selected_faces - source[:, None, None]).detach().cpu()
        output["weight"][source_cpu, slots] = weights.detach().cpu()
        output["gap"][source_cpu, slots] = physical_gap.detach().cpu()
        output["normal"][source_cpu, slots] = normal.detach().cpu()
        output["active_radius"][source_cpu, slots] = active_radius.detach().cpu()
        output["pair_type"][source_cpu, slots] = 0
        output["valid"][source_cpu, slots] = valid.detach().cpu()
    return output


def _attach_pair_tensors(graph, entry: Mapping[str, object]) -> None:
    graph_device = graph.x.device if hasattr(graph, "x") else torch.device("cpu")
    graph.node_projection_pair_opponent_offset = entry["opponent_offset"].to(
        device=graph_device, dtype=torch.long,
    )
    graph.node_projection_pair_weight = entry["weight"].to(device=graph_device, dtype=torch.float32,)
    graph.node_projection_pair_gap = entry["gap"].to(device=graph_device, dtype=torch.float32,)
    graph.node_projection_pair_normal = entry["normal"].to(device=graph_device, dtype=torch.float32,)
    graph.node_projection_pair_active_radius = entry["active_radius"].to(
        device=graph_device, dtype=torch.float32,
    )
    graph.node_projection_pair_type = entry["pair_type"].to(device=graph_device, dtype=torch.int8,)
    graph.node_projection_pair_valid = entry["valid"].to(device=graph_device, dtype=torch.bool,)


def indices_for_step(ids, phase, mode):
    if mode == 'all':
        return ids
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
    face_area = (
        np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        / 2
    )
    if np.min(face_area) <= 0:
        raise ValueError('Degenerate surface triangles')
    area = np.zeros(n)
    for corner in range(3):
        np.add.at(area, face[corner], face_area / 3)
    lengths = np.linalg.norm(ref[edge[0]] - ref[edge[1]], axis=1)
    radius = float(1.5 * max(np.percentile(lengths[body[edge[0]] == b], 90) for b in (0, 1)))
    static = {
        k: torch.from_numpy(a[k].copy())
        for k in (
            'node_labels',
            'body_id',
            'face',
            'face_body_id',
            'free_dof_mask',
            'region_tip',
            'region_middle',
        )
    }
    static.update(
        reference_position_m=torch.tensor(ref, dtype=torch.float32),
        reference_vertex_area_m2=torch.tensor(area, dtype=torch.float32),
        edge_index=torch.tensor(edge),
        prescribed_position_m=torch.tensor(ref, dtype=torch.float32),
    )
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

    for phase in range(3):
        ids = [i for i, f in enumerate(frames) if f['step_id'] == phase]
        selected = indices_for_step(ids, phase, mode)
        phase_summary.append(
            {
                'phase': phase,
                'raw_frames': len(ids),
                'selected_frames': len(selected),
                'transitions': len(selected) - 1,
            }
        )
        if phase:
            left, right = ids[0] - 1, ids[0]
            jump = float(np.max(np.abs(a['position_m'][left] - a['position_m'][right])))
            boundaries.append({'from_raw': left, 'to_raw': right, 'position_jump_m': jump})
            if jump > 1e-9:
                raise ValueError(
                    'Phase boundary position discontinuity exceeds 1 nm; inspect before rollout.'
                )
        for k, (src, dst) in enumerate(zip(selected[:-1], selected[1:])):
            t, tn = frames[src]['time_physical_s'], frames[dst]['time_physical_s']
            dt = tn - t
            if dt <= 0:
                raise ValueError('Duplicate/non-monotone transition')
            position = a['position_m'][src]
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
            graph_level = [
                cfg['tip_height_um'] * 1e-6,
                dt,
                t,
                target_load,
                applied(src),
                applied(dst),
            ] + phase_flags
            mask = body == 0
            rec = dict(
                x=torch.tensor(
                    np.concatenate([position, velocity, np.zeros_like(position)], axis=1), dtype=torch.float32
                ),
                y=torch.tensor(a['position_m'][dst] - position, dtype=torch.float32),
                r_nxtstp=torch.tensor(a['position_m'][dst], dtype=torch.float32),
                graph_level=torch.tensor(graph_level, dtype=torch.float64),
                edge_index_world_space=cross_body_edges(position, body, radius),
                target_mask=torch.tensor(mask),
                include_mask=torch.tensor(mask),
                train_mask=torch.zeros(n, dtype=torch.bool),
                valid_mask=torch.zeros(n, dtype=torch.bool),
                test_mask=torch.zeros(n, dtype=torch.bool),
                raw_source=torch.tensor([src]),
                raw_target=torch.tensor([dst]),
                phase_id=torch.tensor([phase]),
                frame_ordinal=torch.tensor([len(records)]),
            )
            if with_cache:
                graph = PNASData(**static, **rec)
                entry = build_physical_pair_cache(graph)
                _attach_pair_tensors(graph, entry)
                keys = graph.keys() if callable(graph.keys) else graph.keys
                for key in keys:
                    if key.startswith('node_projection_pair_'):
                        rec[key] = graph[key]
            records.append(rec)
            if len(records) % 10 == 0:
                print('Built %d graphs' % len(records), flush=True)
        prev_unique = selected[-2]
    payload = {
        'schema': 'pnas-pgr-surface-v1',
        'case_id': cfg['case_id'],
        'graph_columns': GRAPH_COLUMNS,
        'static': static,
        'records': records,
        'collision_radius_m': radius,
        'units': 'm, N, physical-equivalent s',
        'velocity_definition': 'backward secant on selected time grid; initial field V',
        'y_definition': 'raw next-position minus current-position; actual coordinate loss target is r_nxtstp',
        'split': 'PARENT_LEVEL_MANIFEST',
        'sampling': mode,
        'source_manifest': 'raw_manifest.json',
        'pair_cache': bool(with_cache),
        'pair_geometry_internal_units': 'um; output gap/radius converted to m',
        'phase_summary': phase_summary,
        'phase_boundaries': boundaries,
        'region_contract': manifest['mesh'],
    }
    torch.save(payload, out)
    report = {k: v for k, v in payload.items() if k not in ('static', 'records')}
    report.update(
        nodes=n,
        graphs=len(records),
        pdms_nodes=int((body == 0).sum()),
        silicon_nodes=int((body == 1).sum()),
        triangles=face.shape[1],
        mesh_edges=edge.shape[1],
        file_bytes=out.stat().st_size,
    )
    (case_path / ('build_' + mode + '.json')).write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


class SimpleMLP(torch.nn.Module):
    def __init__(self, input_width, hidden_width, hidden_depth, output_width):
        super().__init__()
        self.hidden_depth = hidden_depth
        self.lin_first = torch.nn.Linear(input_width, hidden_width, dtype=torch.float32)
        if hidden_depth > 1:
            self.lin_between = torch.nn.ModuleList(
                [
                    torch.nn.Linear(hidden_width, hidden_width, dtype=torch.float32)
                    for i in range(hidden_depth - 1)
                ]
            )
        self.lin_last = torch.nn.Linear(hidden_width, output_width, dtype=torch.float32)

        self.ActFunc = torch.nn.ReLU()

    def forward(self, x):
        x = self.lin_first(x)
        x = self.ActFunc(x)
        if self.hidden_depth > 1:
            for layer in self.lin_between:
                skip = x
                x = layer(x)
                x = torch.add(self.ActFunc(x), skip)
        x = self.lin_last(x)
        return x


class Processor(MessagePassing):
    def __init__(
        self,
        NodalEmbedDim,
        EdgeEmbedDim,
        EdgeEmbedDim_WldSp,
        MLP_Phi_Width,
        MLP_Phi_Depth,
        MLP_Phi_Width_WldSp,
        MLP_Phi_Depth_WldSp,
        MLP_Gamma_Width,
        MLP_Gamma_Depth,
        MessageDim,
        MessageDim_WldSp,
    ):
        super().__init__(aggr='add', flow='source_to_target')
        self.phiNN = SimpleMLP(2 * NodalEmbedDim + EdgeEmbedDim, MLP_Phi_Width, MLP_Phi_Depth, MessageDim)
        self.phiNN_WldSp = SimpleMLP(
            2 * NodalEmbedDim + EdgeEmbedDim_WldSp, MLP_Phi_Width_WldSp, MLP_Phi_Depth_WldSp, MessageDim_WldSp
        )
        self.gammaNN_New = SimpleMLP(
            NodalEmbedDim + MessageDim + MessageDim_WldSp, MLP_Gamma_Width, MLP_Gamma_Depth, NodalEmbedDim
        )
        self.Message_ij = None
        self.MessageWldSp_ij = None

    def forward(
        self,
        x,
        edge_feature_ji,
        edge_feature_ij,
        edge_index,
        edge_feature_ji_WrldSp,
        edge_feature_ij_WrldSp,
        edge_index_WrldSp,
    ):
        Msg_ij, MsgWldSp_ij = self.messageNew(
            NodalFeatures=x,
            EdgeIndex=edge_index,
            EdgeIndexWldSp=edge_index_WrldSp,
            EdgeFeatures_ij=edge_feature_ij,
            EdgeFeatures_ji=edge_feature_ji,
            EdgeFeatures_ij_WldSp=edge_feature_ij_WrldSp,
            EdgeFeatures_ji_WldSp=edge_feature_ji_WrldSp,
        )

        edge_feature_ij = torch.add(edge_feature_ij, Msg_ij)
        edge_feature_ji = torch.add(edge_feature_ji, Msg_ij, alpha=-1)
        edge_feature_ij_WrldSp = torch.add(edge_feature_ij_WrldSp, MsgWldSp_ij)
        edge_feature_ji_WrldSp = torch.add(edge_feature_ji_WrldSp, MsgWldSp_ij, alpha=-1)

        AggrMsg_MshSp, AggrMsg_WldSp = self.aggregateNew(
            EdgeIndex_MshSp=edge_index,
            EdgeIndex_WldSp=edge_index_WrldSp,
            Src_Msg_ij=Msg_ij,
            Src_MsgWldSp_ij=MsgWldSp_ij,
            x_size0=x.size(0),
        )

        x = self.updateNew(x=x, AggrMsgMshSp=AggrMsg_MshSp, AggrMsgWldSp=AggrMsg_WldSp)

        return x, edge_feature_ij, edge_feature_ji, edge_feature_ij_WrldSp, edge_feature_ji_WrldSp

    def messageNew(
        self,
        NodalFeatures,
        EdgeIndex,
        EdgeIndexWldSp,
        EdgeFeatures_ij,
        EdgeFeatures_ji,
        EdgeFeatures_ij_WldSp,
        EdgeFeatures_ji_WldSp,
    ):

        NodalFeatures_i_MshSp = NodalFeatures[EdgeIndex[0, :], :]
        NodalFeatures_j_MshSp = NodalFeatures[EdgeIndex[1, :], :]
        NodalFeatures_i_WldSp = NodalFeatures[EdgeIndexWldSp[0, :], :]
        NodalFeatures_j_WldSp = NodalFeatures[EdgeIndexWldSp[1, :], :]

        input_phi_ji_MshSp = torch.cat((NodalFeatures_i_MshSp, NodalFeatures_j_MshSp, EdgeFeatures_ij), dim=1)
        input_phi_ij_MshSp = torch.cat((NodalFeatures_j_MshSp, NodalFeatures_i_MshSp, EdgeFeatures_ji), dim=1)
        input_phi_ji_WldSp = torch.cat(
            (NodalFeatures_i_WldSp, NodalFeatures_j_WldSp, EdgeFeatures_ij_WldSp), dim=1
        )
        input_phi_ij_WldSp = torch.cat(
            (NodalFeatures_j_WldSp, NodalFeatures_i_WldSp, EdgeFeatures_ji_WldSp), dim=1
        )

        message_ji_hat_MshSp = self.phiNN(input_phi_ji_MshSp)
        message_ij_hat_MshSp = self.phiNN(input_phi_ij_MshSp)
        message_ji_hat_WldSp = self.phiNN_WldSp(input_phi_ji_WldSp)
        message_ij_hat_WldSp = self.phiNN_WldSp(input_phi_ij_WldSp)

        Message_ij = torch.mul(torch.add(message_ij_hat_MshSp, message_ji_hat_MshSp, alpha=-1), 0.5)
        MessageWldSp_ij = torch.mul(torch.add(message_ij_hat_WldSp, message_ji_hat_WldSp, alpha=-1), 0.5)

        return Message_ij, MessageWldSp_ij

    def aggregateNew(self, EdgeIndex_MshSp, EdgeIndex_WldSp, Src_Msg_ij, Src_MsgWldSp_ij, x_size0):
        AggregatedMsg_MshSp = scatter(
            src=Src_Msg_ij, index=EdgeIndex_MshSp[1], dim=0, dim_size=x_size0, reduce='sum'
        )
        AggregatedMsg_WldSp = scatter(
            src=Src_MsgWldSp_ij, index=EdgeIndex_WldSp[1], dim=0, dim_size=x_size0, reduce='sum'
        )

        return AggregatedMsg_MshSp, AggregatedMsg_WldSp

    def updateNew(self, x, AggrMsgMshSp, AggrMsgWldSp):
        input_gamma = torch.cat((x, AggrMsgMshSp, AggrMsgWldSp), dim=1)

        updated_nodal_feature = self.gammaNN_New(input_gamma)

        return updated_nodal_feature


class GNN(torch.nn.Module):
    def __init__(
        self, NetArchParam, TrainStats, CollRadius,
    ):
        super().__init__()

        assert len(NetArchParam) == 28
        NodalFeatDim = NetArchParam[0]
        EdgeFeatDim = NetArchParam[1]
        NodalEmbedDim = NetArchParam[2]
        EdgeEmbedDim = NetArchParam[3]
        MLP_NodalEnc_Width = NetArchParam[4]
        MLP_NodalEnc_Depth = NetArchParam[5]
        MLP_EdgeEnc_Width = NetArchParam[6]
        MLP_EdgeEnc_Depth = NetArchParam[7]
        MLP_Phi_Width = NetArchParam[8]
        MLP_Phi_Depth = NetArchParam[9]
        MLP_Gamma_Width = NetArchParam[10]
        MLP_Gamma_Depth = NetArchParam[11]
        MsgPassRounds = NetArchParam[12]
        MLP_Dec_Width = NetArchParam[13]
        MLP_Dec_Depth = NetArchParam[14]
        NumOutputs = NetArchParam[15]
        GraphFeatDim = NetArchParam[16]
        MessageDim = NetArchParam[17]
        GraphEmbedDim = NetArchParam[18]
        MLP_GraphEnc_Width = NetArchParam[19]
        MLP_GraphEnc_Depth = NetArchParam[20]
        EdgeFeatDim_WldSp = NetArchParam[21]
        EdgeEmbedDim_WldSp = NetArchParam[22]
        MLP_EdgeEnc_Width_WldSp = NetArchParam[23]
        MLP_EdgeEnc_Depth_WldSp = NetArchParam[24]
        MLP_Phi_Width_WldSp = NetArchParam[25]
        MLP_Phi_Depth_WldSp = NetArchParam[26]
        MessageDim_WldSp = NetArchParam[27]
        self.NetArchParam = NetArchParam
        self.TrainStats = TrainStats
        self.NumOutputs = NumOutputs
        self.MsgPassRounds = MsgPassRounds
        self.CollisionRadius = CollRadius

        self.encode_nodal = SimpleMLP(NodalFeatDim, MLP_NodalEnc_Width, MLP_NodalEnc_Depth, NodalEmbedDim)
        self.encode_edge = SimpleMLP(EdgeFeatDim, MLP_EdgeEnc_Width, MLP_EdgeEnc_Depth, EdgeEmbedDim)
        self.encode_edge_WS = SimpleMLP(
            EdgeFeatDim_WldSp, MLP_EdgeEnc_Width_WldSp, MLP_EdgeEnc_Depth_WldSp, EdgeEmbedDim_WldSp
        )
        self.encode_graph_level = SimpleMLP(
            GraphFeatDim, MLP_GraphEnc_Width, MLP_GraphEnc_Depth, GraphEmbedDim
        )
        self.processors = torch.nn.ModuleList(
            [
                Processor(
                    NodalEmbedDim,
                    EdgeEmbedDim,
                    EdgeEmbedDim_WldSp,
                    MLP_Phi_Width,
                    MLP_Phi_Depth,
                    MLP_Phi_Width_WldSp,
                    MLP_Phi_Depth_WldSp,
                    MLP_Gamma_Width,
                    MLP_Gamma_Depth,
                    MessageDim,
                    MessageDim_WldSp,
                )
                for i in range(MsgPassRounds)
            ]
        )
        self.decoders = torch.nn.ModuleList(
            [SimpleMLP(NodalEmbedDim, MLP_Dec_Width, MLP_Dec_Depth, 1) for i in range(NumOutputs)]
        )


    def forward(self, x, edge_index, graph_level, edge_index_WS):


        disp_ji = x[edge_index[0, :], 0:3] - x[edge_index[1, :], 0:3]
        dist_ji = torch.linalg.vector_norm(disp_ji, ord=2, dim=1, keepdim=True)
        edge_feature_ji = torch.cat((disp_ji, dist_ji), dim=1)
        edge_feature_ij = torch.cat((torch.mul(-1, disp_ji), dist_ji), dim=1)

        disp_ji_WS = x[edge_index_WS[0, :], 0:3] - x[edge_index_WS[1, :], 0:3]
        dist_ji_WS = torch.linalg.vector_norm(disp_ji_WS, ord=2, dim=1, keepdim=True)
        edge_feature_ji_WS = torch.cat((disp_ji_WS, dist_ji_WS), dim=1)
        edge_feature_ij_WS = torch.cat((torch.mul(-1, disp_ji_WS), dist_ji_WS), dim=1)


        x = self.encode_nodal(x)

        edge_feature_ji = self.encode_edge(edge_feature_ji)
        edge_feature_ij = self.encode_edge(edge_feature_ij)
        edge_feature_ji_WS = self.encode_edge_WS(edge_feature_ji_WS)
        edge_feature_ij_WS = self.encode_edge_WS(edge_feature_ij_WS)

        graph_level_enc = self.encode_graph_level(graph_level)


        for MsgPassIteration in range(self.MsgPassRounds):
            x, edge_feature_ij, edge_feature_ji, edge_feature_ij_WS, edge_feature_ji_WS = self.processors[
                MsgPassIteration
            ](
                x=x,
                edge_index=edge_index,
                edge_feature_ji=edge_feature_ji,
                edge_feature_ij=edge_feature_ij,
                edge_index_WrldSp=edge_index_WS,
                edge_feature_ji_WrldSp=edge_feature_ji_WS,
                edge_feature_ij_WrldSp=edge_feature_ij_WS,
            )

        x = torch.mul(x, graph_level_enc)
        x = torch.cat((self.decoders[0](x), self.decoders[1](x), self.decoders[2](x)), 1)

        return x

def create_model(net_arch_param: Sequence, train_stats, collision_radius, device) -> nn.Module:
    radius = torch.as_tensor(collision_radius, dtype=torch.float32, device=device).reshape(1)
    return GNN(tuple(net_arch_param), train_stats, radius).to(device)


def mlp(input_dim, latent_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, output_dim))


class RefinerProcessor(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mesh_message = mlp(3 * width, width, width)
        self.world_message = mlp(3 * width, width, width)
        self.node_update = mlp(3 * width, width, width)
        self.mesh_norm = nn.LayerNorm(width)
        self.world_norm = nn.LayerNorm(width)
        self.node_norm = nn.LayerNorm(width)

    def forward(self, nodes, mesh, world, mesh_index, world_index):
        mesh = self.mesh_norm(
            mesh + self.mesh_message(torch.cat((nodes[mesh_index[0]], nodes[mesh_index[1]], mesh), -1))
        )
        world = self.world_norm(
            world + self.world_message(torch.cat((nodes[world_index[0]], nodes[world_index[1]], world), -1))
        )
        mesh_sum = torch.zeros_like(nodes).index_add(0, mesh_index[1], mesh)
        world_sum = torch.zeros_like(nodes).index_add(0, world_index[1], world)
        nodes = self.node_norm(nodes + self.node_update(torch.cat((nodes, mesh_sum, world_sum), -1)))
        return nodes, mesh, world


class IterativeRefiner(nn.Module):
    def __init__(self, latent_dim=64, mp_steps=2, node_dim=12, graph_dim=9, output_dim=3):
        super().__init__()
        self.node_encoder = mlp(node_dim, latent_dim, latent_dim)
        self.condition_encoder = mlp(graph_dim, latent_dim, latent_dim)
        self.mesh_encoder = mlp(4, latent_dim, latent_dim)
        self.world_encoder = mlp(4, latent_dim, latent_dim)
        self.processors = nn.ModuleList([RefinerProcessor(latent_dim) for _ in range(mp_steps)])
        self.decoder = mlp(latent_dim, latent_dim, output_dim)
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, node_features, graph_norm, normalized_candidate, mesh_index, world_index):
        mesh_geometry = geometry_attributes(normalized_candidate, mesh_index)
        world_geometry = geometry_attributes(normalized_candidate, world_index)
        nodes = self.node_encoder(node_features) + self.condition_encoder(graph_norm)
        mesh = self.mesh_encoder(mesh_geometry)
        world = self.world_encoder(world_geometry)
        for processor in self.processors:
            nodes, mesh, world = processor(nodes, mesh, world, mesh_index, world_index)
        return self.decoder(nodes)


class BaseRefinerPredictor(nn.Module):
    is_base_refiner_predictor = True

    def __init__(self, base, architecture):
        super().__init__()
        self.base = base
        self.architecture = dict(architecture)
        self.iterations = int(architecture['iterations'])
        self.enabled = bool(architecture.get('enabled', True))
        if self.iterations < 0:
            raise ValueError('Negative refinement count.')
        self.refiner = IterativeRefiner(
            **{k: architecture[k] for k in ('latent_dim', 'mp_steps', 'node_dim', 'graph_dim', 'output_dim')}
        )

    def forward(self, *args, **kwargs):
        return self.base(*args, **kwargs)

    def refine_positions(
        self,
        y0,
        state,
        stats,
        graph_norm,
        mesh_index,
        body,
        batch_ids,
        ptr,
        radii,
        free_mask,
        prescribed,
        edge_builder,
    ):
        xt, vt = state[:, :3], state[:, 3:6]
        sigma = stats[1][:3]
        velocity_norm = (vt - stats[0][3:6]) / stats[1][3:6]
        base_displacement = (y0 - xt) / sigma
        count = self.iterations if self.enabled else 0
        world = (
            batched_world_edges(y0, body, batch_ids, ptr, radii, edge_builder)
            if count
            else torch.empty((2, 0), dtype=torch.long, device=y0.device)
        )
        candidate = y0
        for _ in range(count):
            normalized = (candidate - stats[0][:3]) / sigma
            features = torch.cat((normalized, velocity_norm, (candidate - xt) / sigma, base_displacement), -1)
            residual = self.refiner(features, graph_norm, normalized, mesh_index, world)
            next_candidate = torch.where(free_mask, candidate + sigma * residual, prescribed)
            candidate = next_candidate
        if not torch.isfinite(candidate).all():
            raise FloatingPointError('Nonfinite refined position.')
        return candidate


def _predict_fields(
    model,
    state,
    stats,
    conditions,
    mesh_index,
    world_index,
    free_mask,
    prescribed,
    body,
    batch_ids,
    ptr,
    radii,
):
    device = next(model.parameters()).device
    stats = [value.to(device) for value in stats]
    x = state.to(device)
    graph = conditions.to(device=device, dtype=torch.float32).reshape(-1, len(GRAPH_COLUMNS))
    ids = batch_ids.to(device)
    graph_norm = ((graph - stats[4]) / stats[5])[ids]
    x_norm = (x - stats[0]) / stats[1]
    mesh = mesh_index.to(device)
    output = model(x_norm[:, :6], mesh, graph_norm, world_index.to(device))
    position = x[:, :3] + output * stats[1][:3]
    free = free_mask.to(device)
    prescribed = prescribed.to(device)
    position = torch.where(free, position, prescribed)
    if getattr(model, 'is_base_refiner_predictor', False):
        position = model.refine_positions(
            position,
            x,
            stats,
            graph_norm,
            mesh,
            body.to(device),
            ids,
            ptr,
            radii,
            free,
            prescribed,
            cross_body_edges,
        )
    return position


def predict_positions(model, batch, stats):
    return _predict_fields(
        model,
        batch.x,
        stats,
        batch.graph_level,
        batch.edge_index,
        batch.edge_index_world_space,
        batch.free_dof_mask,
        batch.prescribed_position_m,
        batch.body_id,
        batch.batch,
        batch.ptr,
        getattr(batch, 'collision_radius_m', None),
    )


def advance_state(model, graph, current_state, stats, radius):
    world = cross_body_edges(current_state[:, :3].detach().cpu().numpy(), graph.body_id.cpu().numpy(), radius)
    nodes = current_state.shape[0]
    position = _predict_fields(
        model,
        current_state,
        stats,
        graph.graph_level,
        graph.edge_index,
        world,
        graph.free_dof_mask,
        graph.prescribed_position_m,
        graph.body_id,
        torch.zeros(nodes, dtype=torch.long),
        torch.tensor([0, nodes]),
        torch.tensor([radius], dtype=torch.float64),
    )
    return state_from_position(position, current_state, float(graph.graph_level[1]), graph.free_dof_mask)


def state_from_position(position, current_state, dt, free_dof_mask):
    if dt <= 0:
        raise ValueError('Non-positive transition dt')
    velocity = (position - current_state[:, :3].to(position.device)) / dt
    velocity = torch.where(free_dof_mask.to(position.device), velocity, torch.zeros_like(velocity))
    return torch.cat([position, velocity, torch.zeros_like(position)], dim=1)


def regional_features(graph, predicted_position):
    p = predicted_position.detach().cpu()
    reference = graph.reference_position_m.cpu()
    weights = graph.reference_vertex_area_m2.cpu()
    rigid = graph.body_id.cpu() == 1
    substrate_motion = (p[rigid, 2] - reference[rigid, 2]).mean()
    values = {}
    for region in ('tip', 'middle'):
        mask = getattr(graph, 'region_' + region).cpu()
        displacement = p[:, 2] - reference[:, 2] - substrate_motion
        values['u_' + region + '_relative_silicon_m'] = float(
            (displacement[mask] * weights[mask]).sum() / weights[mask].sum()
        )
    values['delta_u_tip_middle_m'] = (
        values['u_tip_relative_silicon_m'] - values['u_middle_relative_silicon_m']
    )
    return values


@torch.no_grad()
def one_step_metrics(network, sequences, stats, batch_size, smoke=False):
    network.eval()
    total, count = 0.0, 0
    for batch in DataLoader(graph_list(sequences), batch_size=batch_size):
        batch = batch.to(next(network.parameters()).device)
        prediction = predict_positions(network, batch, stats)
        errors = torch.linalg.vector_norm(prediction - batch.r_nxtstp, dim=-1)[batch.body_id == 0]
        if not torch.isfinite(errors).all():
            raise FloatingPointError('Nonfinite validation prediction.')
        total += float(errors.sum())
        count += errors.numel()
        if smoke:
            break
    return {'mean_position_error_um': total / count * 1e6, 'node_count': count}


@torch.no_grad()
def rollout_metrics(network, sequences, stats, max_steps=None):
    network.eval()
    cases = []
    for case_id, graphs, radius in sequences:
        selected = graphs if max_steps is None else graphs[:max_steps]
        state = graphs[0].x.clone()
        errors = []
        finite = True
        for graph in selected:
            state = advance_state(network, graph, state, stats, radius)
            if not torch.isfinite(state).all():
                finite = False
                break
            position = state[:, :3].cpu()
            error = torch.linalg.vector_norm(position - graph.r_nxtstp, dim=-1)
            errors.append(float(error[graph.body_id == 0].mean()) * 1e6)
        row = {
            'case_id': case_id,
            'finite': finite,
            'steps': len(errors),
            'full_trajectory': finite and len(errors) == len(graphs),
            'per_step_position_error_um': errors,
            'mean_position_error_um': float(np.mean(errors)) if finite else None,
            'final_position_error_um': errors[-1] if finite else None,
        }
        if finite:
            row['predicted_regional_features_m'] = regional_features(selected[-1], state[:, :3])
            row['reference_regional_features_m'] = regional_features(selected[-1], selected[-1].r_nxtstp)
        cases.append(row)
    mean = (
        float(np.mean([c['mean_position_error_um'] for c in cases]))
        if all(c['finite'] for c in cases)
        else None
    )
    return {'mean_position_error_um': mean, 'cases': cases}


EPS = 1.0e-12


def offset_shell_score(
    gap: torch.Tensor, active_radius: torch.Tensor, valid: torch.Tensor, eps: float = EPS,
) -> torch.Tensor:
    s = (gap / (active_radius + eps)).clamp(0.0, 1.0)
    score = 1.0 - 3.0 * s.square() + 2.0 * s.square() * s
    return torch.where(valid, score, torch.zeros_like(score)).detach()


def pair_relative_prg_loss(
    *,
    pred_position: torch.Tensor,
    target_position: torch.Tensor,
    current_position: torch.Tensor,
    position_std: torch.Tensor,
    node_mask: torch.Tensor,
    pair_opponent_offset: torch.Tensor,
    pair_weight: torch.Tensor,
    pair_gap: torch.Tensor,
    pair_normal: torch.Tensor,
    pair_active_radius: torch.Tensor,
    pair_valid: torch.Tensor,
    lambda_prg: float,
    closing_weight: float,
    eps: float = EPS,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    base_per_node = ((pred_position - target_position) / position_std).square().mean(dim=-1)
    if not bool(torch.any(node_mask)):
        zero_loss = pred_position.sum() * 0.0
        return (
            zero_loss,
            {
                "base_position_loss": zero_loss.detach(),
                "pair_gap_penalty": zero_loss.detach(),
                "closing_penalty": zero_loss.detach(),
                "pair_penalty_ratio": zero_loss.detach(),
                "active_pair_fraction": zero_loss.detach(),
                "relative_gap_mae": zero_loss.detach(),
                "excess_closing_mean": zero_loss.detach(),
            },
        )
    base_loss = base_per_node[node_mask].mean()
    zero = torch.zeros((), device=pred_position.device)
    metrics = {
        "base_position_loss": base_loss.detach(),
        "pair_gap_penalty": zero,
        "closing_penalty": zero,
        "pair_penalty_ratio": zero,
        "active_pair_fraction": zero,
        "relative_gap_mae": zero,
        "excess_closing_mean": zero,
    }
    if float(lambda_prg) <= 0.0:
        return base_loss, metrics

    device = pred_position.device
    dtype = pred_position.dtype
    node_count = int(pred_position.shape[0])
    offsets = pair_opponent_offset.to(device=device, dtype=torch.long)
    weights = pair_weight.to(device=device, dtype=dtype).detach()
    gap = pair_gap.to(device=device, dtype=dtype).detach()
    normal = pair_normal.to(device=device, dtype=dtype)
    radius = pair_active_radius.to(device=device, dtype=dtype).detach()
    valid = pair_valid.to(device=device, dtype=torch.bool)
    if gap.ndim != 2 or offsets.shape != (*gap.shape, 3):
        raise ValueError("Pair cache must contain gap [N,K] and offset [N,K,3].")

    source = torch.arange(node_count, device=device).view(-1, 1, 1)
    opponents = source + offsets
    support = weights.abs() > 1.0e-7
    support_ok = (~support) | ((opponents >= 0) & (opponents < node_count))
    normal_norm = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    valid = (
        valid
        & node_mask[:, None]
        & torch.isfinite(gap)
        & torch.isfinite(radius)
        & (radius > eps)
        & torch.isfinite(normal_norm.squeeze(-1))
        & (normal_norm.squeeze(-1) > eps)
        & torch.isfinite(weights).all(dim=-1)
        & support_ok.all(dim=-1)
    )
    unit_normal = (normal / normal_norm.clamp_min(eps)).detach()
    score = offset_shell_score(gap, radius, valid, eps=eps)
    active = valid & (score > 0)
    valid_count = valid.float().sum().clamp_min(1.0)
    metrics["active_pair_fraction"] = (active.float().sum() / valid_count).detach()
    if not bool(torch.any(active)):
        return base_loss, metrics

    active_source, active_slot = torch.nonzero(active, as_tuple=True)
    active_offsets = offsets[active_source, active_slot]
    active_weights = weights[active_source, active_slot]
    active_opponents = active_source[:, None] + active_offsets
    active_normal = unit_normal[active_source, active_slot]
    active_score = score[active_source, active_slot]

    pred_displacement = pred_position - current_position
    target_displacement = target_position - current_position
    pred_opponent = (pred_displacement[active_opponents] * active_weights.unsqueeze(-1)).sum(dim=1)
    target_opponent = (target_displacement[active_opponents] * active_weights.unsqueeze(-1)).sum(dim=1)
    pred_relative = pred_displacement[active_source] - pred_opponent
    target_relative = target_displacement[active_source] - target_opponent
    cached_gap = gap[active_source, active_slot]
    pred_gap = cached_gap + (pred_relative * active_normal).sum(dim=-1)
    target_gap = cached_gap + (target_relative * active_normal).sum(dim=-1)

    normal_std = torch.sqrt(((active_normal * position_std) ** 2).sum(dim=-1))
    pair_std = normal_std * torch.sqrt(1.0 + active_weights.square().sum(dim=-1))
    pair_std = pair_std.clamp_min(eps)
    gap_error = (pred_gap - target_gap) / pair_std
    excess = torch.relu(target_gap - pred_gap)
    closing_error = excess / pair_std
    gap_penalty = active_score * gap_error.square() / float(pred_position.shape[-1])
    closing_penalty = active_score * closing_error.square() / float(pred_position.shape[-1])

    pair_count = torch.zeros(node_count, device=device, dtype=dtype).scatter_add(
        0, active_source, torch.ones_like(gap_penalty)
    )
    gap_sum = torch.zeros(node_count, device=device, dtype=dtype).scatter_add(0, active_source, gap_penalty)
    closing_sum = torch.zeros(node_count, device=device, dtype=dtype).scatter_add(
        0, active_source, closing_penalty
    )
    denominator = pair_count.clamp_min(1.0)
    gap_per_node = gap_sum / denominator
    closing_per_node = closing_sum / denominator
    combined = gap_per_node + float(closing_weight) * closing_per_node
    loss = (base_per_node[node_mask] + float(lambda_prg) * combined[node_mask]).mean()

    gap_mean = gap_per_node[node_mask].mean()
    closing_mean = closing_per_node[node_mask].mean()
    combined_mean = gap_mean + float(closing_weight) * closing_mean
    metrics.update(
        {
            "pair_gap_penalty": gap_mean.detach(),
            "closing_penalty": closing_mean.detach(),
            "pair_penalty_ratio": (float(lambda_prg) * combined_mean / base_loss.clamp_min(eps)).detach(),
            "relative_gap_mae": torch.abs(pred_gap - target_gap).mean().detach(),
            "excess_closing_mean": excess.mean().detach(),
        }
    )
    return loss, metrics


def objective(prediction, anchor, stats, strength, closing_weight=1.0):
    return pair_relative_prg_loss(
        pred_position=prediction,
        target_position=anchor.r_nxtstp,
        current_position=anchor.x[:, :3],
        position_std=stats[1][:3],
        node_mask=anchor.body_id == 0,
        pair_opponent_offset=anchor.node_projection_pair_opponent_offset,
        pair_weight=anchor.node_projection_pair_weight,
        pair_gap=anchor.node_projection_pair_gap,
        pair_normal=anchor.node_projection_pair_normal,
        pair_active_radius=anchor.node_projection_pair_active_radius,
        pair_valid=anchor.node_projection_pair_valid,
        lambda_prg=strength,
        closing_weight=closing_weight,
    )


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def gradient_summary(module):
    squared = 0.0
    present = nonzero = 0
    finite = True
    for p in module.parameters():
        if p.grad is not None:
            present += 1
            finite = finite and bool(torch.isfinite(p.grad).all())
            nonzero += int(bool(torch.count_nonzero(p.grad)))
            squared += float(p.grad.detach().double().square().sum())
    return dict(norm=math.sqrt(squared), tensors_with_grad=present, tensors_nonzero=nonzero, finite=finite)


def rng_payload(window_rng):
    numpy_state = np.random.get_state()
    return dict(
        window_rng_state=window_rng.getstate(),
        python_rng_state=random.getstate(),
        numpy_rng_state=dict(
            name=numpy_state[0],
            keys=numpy_state[1].tolist(),
            position=numpy_state[2],
            has_gauss=numpy_state[3],
            cached_gaussian=numpy_state[4],
        ),
        torch_rng_state=torch.get_rng_state(),
        cuda_rng_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(checkpoint, window_rng):
    window_rng.setstate(checkpoint['window_rng_state'])
    random.setstate(checkpoint['python_rng_state'])
    n = checkpoint['numpy_rng_state']
    np.random.set_state(
        (
            n['name'],
            np.asarray(n['keys'], dtype=np.uint32),
            n['position'],
            n['has_gauss'],
            n['cached_gaussian'],
        )
    )
    torch.set_rng_state(checkpoint['torch_rng_state'].cpu())
    if checkpoint['cuda_rng_states']:
        torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint['cuda_rng_states']])


def save_checkpoint(path, payload):
    torch.save(payload, path)


def load_checkpoint(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def _loss_anchor(graph, device):
    return copy(graph).to(
        device,
        'x',
        'r_nxtstp',
        'body_id',
        'node_projection_pair_opponent_offset',
        'node_projection_pair_weight',
        'node_projection_pair_gap',
        'node_projection_pair_normal',
        'node_projection_pair_active_radius',
        'node_projection_pair_valid',
    )


def pushforward_loss(step, network, graphs, start, q, radius, stats, strength, closing_weight):
    if start < 0 or q < 0 or start + q >= len(graphs):
        raise IndexError('Pushforward window crosses the end of its parent.')
    state = graphs[start].x.clone()
    with torch.no_grad():
        for offset in range(q):
            state = step(network, graphs[start + offset], state, stats, radius).detach()
            if not torch.isfinite(state).all():
                raise FloatingPointError('Nonfinite pushforward state.')
    final_graph = graphs[start + q]
    next_state = step(network, final_graph, state, stats, radius)
    anchor = _loss_anchor(final_graph, next_state.device)
    return objective(next_state[:, :3], anchor, stats, strength, closing_weight)[0]


def update(network, optimizer, loss, clip):
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite training loss.')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()


def train_step_epoch(args, network, optimizer, sequences, stats):
    network.train()
    losses = []
    device = next(network.parameters()).device
    loader = DataLoader(graph_list(sequences), batch_size=args.batch_size, shuffle=True)
    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = predict_positions(network, batch, stats)
        loss = (
            args.lambda_position
            * objective(prediction, batch, stats, args.lambda_prg, args.closing_weight)[0]
        )
        update(network, optimizer, loss, args.grad_clip)
        losses.append(float(loss.detach()))
        if args.smoke:
            break
    return {'loss': float(np.mean(losses)), 'optimizer_updates': len(losses)}


PARAMS = (
    6,
    4,
    64,
    64,
    128,
    3,
    128,
    3,
    128,
    3,
    128,
    3,
    5,
    128,
    2,
    3,
    9,
    64,
    64,
    128,
    2,
    4,
    64,
    128,
    3,
    128,
    3,
    64,
)
SCHEMA = 'pnas-staged-pgr-v1'


def train_stage(stage, root, split_path, output_dir, device, *, seed, smoke, checkpoint=None):
    """Base learns node motion. PRG adds the pair-gap loss to the same architecture."""
    if stage not in ("base", "prg") or (stage == "prg") != (checkpoint is not None):
        raise ValueError("Base starts from scratch and PRG requires a Base checkpoint.")
    args = SimpleNamespace(
        stage=stage, root=root.resolve(), split=split_path.resolve(), output_dir=output_dir.resolve(),
        device=device, checkpoint=checkpoint, seed=seed, smoke=smoke,
        epochs=25 if stage == "prg" else 50, batch_size=2, lr=3e-4, weight_decay=1e-6,
        adam_eps=1e-6, grad_clip=2.0, lambda_position=3.0,
        lambda_prg=0.5 if stage == "prg" else 0.0, closing_weight=1.0,
    )
    if args.output_dir.exists():
        raise FileExistsError(f'Use a new output directory: {args.output_dir}')
    split, fingerprint = read_split(args.root, args.split)
    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; choose a CUDA Python environment or --device cpu.')
    source = None
    if args.checkpoint:
        source = load_checkpoint(args.checkpoint, device='cpu')
        if source.get('schema') != SCHEMA or source.get('data_fingerprint') != fingerprint:
            raise ValueError('Checkpoint must come from this staged runner with the same dataset/split.')
        expected = 'base'
        if expected and source['stage'] != expected:
            raise ValueError(f'{args.stage} requires a {expected} checkpoint.')
        if source['smoke_only'] and not args.smoke:
            raise ValueError('Smoke checkpoints cannot initialize production training/evaluation.')
        if source['config']['seed'] != args.seed:
            raise ValueError('Use the same seed as the preceding stage.')
    partitions = ['train', 'valid']
    sequences = load_sequences(args.root, split, partitions)
    stats_cpu = source['stats'] if source else fit_stats(graph_list(sequences['train']))
    stats = [v.to(device) for v in stats_cpu]
    params = source['params'] if source else PARAMS
    radius = sequences[partitions[0]][0][2]
    network = create_model(params, stats, radius, device)
    if source:
        network.load_state_dict(source['model'], strict=True)
    args.output_dir.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        checkpoint_selection='validation one-step mean position error',
        position_error='mean Euclidean node error; um',
        stats_source='preceding checkpoint' if source else 'train parents only',
    )
    write_json(args.output_dir / 'config.json', config)
    optimizer = torch.optim.Adam(
        network.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=args.adam_eps
    )
    best, best_epoch = math.inf, None
    history = []
    for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
        start_time = time.perf_counter()
        training = train_step_epoch(args, network, optimizer, sequences['train'], stats)
        valid = one_step_metrics(network, sequences['valid'], stats, args.batch_size, args.smoke)
        selection = valid['mean_position_error_um']
        row = {
            'epoch': epoch,
            'train': training,
            'valid_one_step': valid,
            'selection_value_um': selection,
            'elapsed_s': time.perf_counter() - start_time,
        }
        history.append(row)
        checkpoint = {
            'schema': SCHEMA,
            'stage': args.stage,
            'model': network.state_dict(),
            'optimizer': optimizer.state_dict(),
            'stats': [v.cpu() for v in stats],
            'params': tuple(params),
            'split': split,
            'data_fingerprint': fingerprint,
            'epoch': epoch,
            'smoke_only': args.smoke,
            'config': config,
            'metrics': row,
        }
        save_checkpoint(args.output_dir / 'last.pt', checkpoint)
        if selection is not None and math.isfinite(selection) and selection < best:
            best, best_epoch = selection, epoch
            save_checkpoint(args.output_dir / 'best.pt', checkpoint)
        with (args.output_dir / 'history.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
        print(
            json.dumps(
                {
                    'stage': args.stage,
                    'epoch': epoch,
                    'loss': training['loss'],
                    'selection_um': selection,
                    'best_um': best if math.isfinite(best) else None,
                    'elapsed_s': row['elapsed_s'],
                }
            ),
            flush=True,
        )
    if best_epoch is None:
        raise RuntimeError('No finite validation checkpoint; inspect history.jsonl before continuing.')
    selected = load_checkpoint(args.output_dir / 'best.pt', device=device)
    network.load_state_dict(selected['model'])
    validation_rollout = rollout_metrics(network, sequences['valid'], stats, 5 if args.smoke else None)
    report = {
        'stage': args.stage,
        'smoke_only': args.smoke,
        'best_epoch': best_epoch,
        'best_value_um': best,
        'best_checkpoint': str(args.output_dir / 'best.pt'),
        'source_checkpoint': config['checkpoint'],
        'test_used': False,
        'validation_rollout': validation_rollout,
        'history': history,
    }
    write_json(args.output_dir / 'training_report.json', report)
    print(f"{'SMOKE_ONLY' if args.smoke else 'TRAINING_FINISHED'} {args.output_dir / 'best.pt'}", flush=True)
    return report


Q_VALUES = (0, 1, 3, 7, 15)
ARCHITECTURE = dict(
    latent_dim=64,
    mp_steps=2,
    node_dim=12,
    graph_dim=9,
    output_dim=3,
    iterations=1,
    enabled=True,
    shared_weights=True,
    zero_output_init=True,
)


def build_joint(source, stats, radius, device, architecture=None):
    base = create_model(source['params'], stats, radius, device)
    base.load_state_dict(source['model'], strict=True)
    model = BaseRefinerPredictor(base, architecture or ARCHITECTURE).to(device)
    return model


def sample_windows(sequences, rng, q0_probability=0.4):
    windows = []
    for parent, graphs, radius in sequences:
        for start in range(len(graphs)):
            feasible = [q for q in Q_VALUES[1:] if start + q < len(graphs)]
            q = 0 if rng.random() < q0_probability or not feasible else rng.choice(feasible)
            windows.append((parent, graphs, start, q, radius))
    rng.shuffle(windows)
    return windows


def train_epoch(model, optimizer, sequences, stats, rng):
    model.train()
    pending_losses = []
    counts = {q: 0 for q in Q_VALUES}
    windows = sample_windows(sequences, rng)
    order_hash = hashlib.sha256(
        json.dumps([(parent, start, q) for parent, _, start, q, _ in windows]).encode()
    ).hexdigest()
    for _, graphs, start, q, radius in windows:
        optimizer.zero_grad(set_to_none=True)
        loss = 3.0 * pushforward_loss(advance_state, model, graphs, start, q, radius, stats, 0.5, 1.0)
        update(model, optimizer, loss, 2.0)
        pending_losses.append(loss.detach())
        counts[q] += 1
    losses = torch.stack(pending_losses).cpu().tolist()
    return dict(
        loss=float(np.mean(losses)),
        optimizer_updates=len(losses),
        q_counts=counts,
        window_order_sha256=order_hash,
    )


def preflight(model, source, sequences, stats, device):
    _, graphs, radius = sequences[0]
    graph = graphs[0]
    for k, v in model.base.state_dict().items():
        if not torch.equal(v.cpu(), source['model'][k]):
            raise AssertionError('Wrong PGR initialization')
    with torch.no_grad():
        base = advance_state(model.base, graph, graph.x, stats, radius)
        initial = advance_state(model, graph, graph.x, stats, radius)
        if not torch.allclose(base[:, :3], initial[:, :3], atol=1e-10, rtol=1e-5):
            raise AssertionError('Initial refiner is not identity')
    before_base = {k: v.detach().clone() for k, v in model.base.state_dict().items()}
    before_ref = {k: v.detach().clone() for k, v in model.refiner.state_dict().items()}
    flags = []

    def observed_step(*args):
        flags.append(torch.is_grad_enabled())
        return advance_state(*args)

    optimizer = torch.optim.Adam(
        [dict(params=model.base.parameters(), lr=1e-5), dict(params=model.refiner.parameters(), lr=1e-5)],
        eps=1e-8,
        weight_decay=0.0,
    )
    optimizer.zero_grad(set_to_none=True)
    loss = 3.0 * pushforward_loss(observed_step, model, graphs, 0, 15, radius, stats, 0.5, 1.0)
    if not torch.isfinite(loss):
        raise FloatingPointError('Preflight loss')
    loss.backward()
    grad_base = gradient_summary(model.base)
    grad_refiner = gradient_summary(model.refiner)
    for g in (grad_base, grad_refiner):
        if not g['finite'] or g['norm'] <= 0:
            raise AssertionError('Missing finite joint gradients')
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
    optimizer.step()
    if flags != [False] * 15 + [True]:
        raise AssertionError('Wrong R15 physical gradient tail')
    if not any(not torch.equal(v, before_base[k]) for k, v in model.base.state_dict().items()):
        raise AssertionError('Base did not update')
    if not any(not torch.equal(v, before_ref[k]) for k, v in model.refiner.state_dict().items()):
        raise AssertionError('Refiner did not update')
    with torch.no_grad():
        prediction = advance_state(model, graph, graph.x, stats, radius)
        altered = graph.clone()
        altered.r_nxtstp = graph.r_nxtstp + 1000
        altered.y = graph.y + 1000
        altered.CPRESS = torch.ones(graph.num_nodes) * 1e9
        altered.CSTATUS = torch.ones(graph.num_nodes) * 2
        perturbed = advance_state(model, altered, graph.x, stats, radius)
        if not torch.allclose(prediction[:, :3], perturbed[:, :3], atol=1e-10, rtol=1e-5):
            raise AssertionError('Future labels entered joint prediction')
        free = graph.free_dof_mask.to(device)
        prescribed = graph.prescribed_position_m.to(device)
        if not torch.equal(prediction[:, :3][~free], prescribed[~free]):
            raise AssertionError('BC violation')
        velocity = (prediction[:, :3] - graph.x[:, :3].to(device)) / float(graph.graph_level[1])
        velocity = torch.where(free, velocity, torch.zeros_like(velocity))
        if not torch.equal(velocity, prediction[:, 3:6]):
            raise AssertionError('Velocity update changed')
    return dict(
        passed=True,
        device=str(device),
        q15_physical_steps=16,
        gradient_tail=1,
        base_gradient=grad_base,
        refiner_gradient=grad_refiner,
        base_updated=True,
        refiner_updated=True,
        target_invariance_after_update=True,
        prescribed_bc_exact=True,
        velocity_updated_once=True,
        initialization_discarded=True,
        loss=float(loss.detach()),
    )


REGIONS = ('tip', 'middle')


def reference_geometry(source):
    result = {key: np.array(source[key], copy=True) for key in STATIC_KEYS}
    reference = result['reference_position_m']
    si = result['body_id'] == 1
    surface = reference[si]
    if not len(surface) or np.ptp(surface[:, 2]) > 1e-12:
        raise ValueError('Require stationary planar silicon geometry.')
    result['plane_z'] = float(surface[:, 2].mean())
    result['low_xy'] = surface[:, :2].min(0)
    result['high_xy'] = surface[:, :2].max(0)
    triangles = reference[result['face'].T]
    area = (
        np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        / 2
    )
    si_area = area[result['face_body_id'] == 1].sum()
    if not np.isclose(si_area, np.prod(result['high_xy'] - result['low_xy']), rtol=1e-6, atol=1e-24):
        raise ValueError('Si mesh must cover its full rectangular footprint.')
    result['reference_face_area_m2'] = area
    weights = np.zeros(len(reference))
    for corner in range(3):
        np.add.at(weights, result['face'][corner], area / 3)
    result['reference_vertex_area_m2'] = weights
    pdms = result['body_id'] == 0
    tip, middle = (result['region_' + r].astype(bool) for r in REGIONS)
    if np.any(tip & middle) or not np.array_equal(tip | middle, pdms):
        raise ValueError('Tip and middle must partition the PDMS underside.')
    return result


def gaps_and_footprint(geometry, position):
    position = np.asarray(position)
    if position.shape != geometry['reference_position_m'].shape or not np.isfinite(position).all():
        raise ValueError('Require finite positions matching the reference node order.')
    si = geometry['body_id'] == 1
    if not np.allclose(position[si], geometry['reference_position_m'][si], rtol=0, atol=1e-10):
        raise ValueError('Si moved: fixed-plane contact rule is not applicable.')
    inside = (
        (position[:, :2] >= geometry['low_xy'] - 1e-12) & (position[:, :2] <= geometry['high_xy'] + 1e-12)
    ).all(1)
    inside &= geometry['body_id'] == 0
    return (position[:, 2] - geometry['plane_z']) * 1e6, inside


def tip_collapse_fraction(geometry, position):
    """Fractional loss of apex-to-bottom relief, relative to the undeformed mesh."""
    ref = geometry["reference_position_m"]
    position = np.asarray(position)
    if position.shape != ref.shape or not np.isfinite(position).all():
        raise ValueError("Expected finite positions in the reference node order.")
    tip = geometry["region_tip"].astype(bool)
    middle = geometry["region_middle"].astype(bool)
    if not tip.any() or not middle.any():
        raise ValueError("Need both tip and middle nodes.")
    apex = tip & (ref[:, 2] <= ref[tip, 2].min() + 1e-10)
    weights = geometry["reference_vertex_area_m2"]
    down = ref[:, 2].astype(float) - position[:, 2]
    def relief(values):
        return np.average(values[middle], weights=weights[middle]) - np.average(values[apex], weights=weights[apex])

    height = relief(ref[:, 2])
    if height <= 0:
        raise ValueError("Expected a positive mesh relief.")
    return float(relief(down) / height)


def vertical_motion_um(geometry, position):
    reference = geometry['reference_position_m']
    si = geometry['body_id'] == 1
    motion = (position[si, 2] - reference[si, 2]).mean()
    return -(position[:, 2] - reference[:, 2] - motion) * 1e6


def middle_down_um(geometry, position):
    middle = geometry['region_middle'].astype(bool)
    down = vertical_motion_um(geometry, position)
    return float(np.average(down[middle], weights=geometry['reference_vertex_area_m2'][middle]))


def gpr_features(geometry, position, closed):
    faces = geometry['face'].T
    weights = geometry['reference_vertex_area_m2']
    pdms_faces = faces[geometry['face_body_id'] == 0]
    triangles = position[pdms_faces]
    area = (
        np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        / 2
    )
    denominator = geometry['reference_face_area_m2'][geometry['face_body_id'] == 0].sum()
    result = dict(
        contact_fraction_reference_surface=float(
            area[np.asarray(closed)[pdms_faces].all(1)].sum() / denominator
        )
    )
    down = vertical_motion_um(geometry, position)
    for region, name in (('tip', 'tip'), ('middle', 'nontip')):
        mask = geometry['region_' + region].astype(bool)
        result[name + '_closed_node_fraction'] = float(np.asarray(closed)[mask].mean())
        result[name + '_down_mean_um'] = float(np.average(down[mask], weights=weights[mask]))
    return result


GAP_LEVELS_UM = (0.025, 0.05, 0.1, 0.2, 0.5)
NEIGHBOURS = 16
READOUT_PARAMS = dict(
    max_iter=300,
    learning_rate=0.05,
    max_leaf_nodes=15,
    min_samples_leaf=200,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=11,
)
PROBABILITY_CUTOFF = 0.5


def parent_design(parent):
    height, preload = re.match(r"H(\d+p\d+)_P(\d+p\d+)", parent).groups()
    return float(height.replace("p", ".")), float(preload.replace("p", "."))


def node_features(geometry, position, height, preload):
    gap, inside = gaps_and_footprint(geometry, position)
    index = np.flatnonzero(geometry["body_id"] == 0)
    g = gap[index]
    tip = geometry["region_tip"].astype(bool)[index]
    reference = geometry["reference_position_m"][index] * 1e6
    radial = np.linalg.norm(reference[:, :2] - reference[tip, :2].mean(0), axis=1)
    elevation = reference[:, 2] - geometry["plane_z"] * 1e6
    displacement = position[index] * 1e6 - reference
    _, neighbours = cKDTree(reference).query(reference, k=NEIGHBOURS + 1)
    near = g[neighbours[:, 1:]]
    local = [
        g,
        inside[index],
        tip,
        radial,
        elevation,
        *displacement.T,
        near.min(1),
        near.mean(1),
        near.std(1),
        np.median(near, 1),
        *[(near <= level).mean(1) for level in GAP_LEVELS_UM],
    ]
    unclosed = gpr_features(geometry, position, np.zeros(len(gap), bool))
    whole = [
        height,
        preload,
        *[(g[tip] <= v).mean() for v in GAP_LEVELS_UM],
        *[(g[~tip] <= v).mean() for v in GAP_LEVELS_UM],
        unclosed["nontip_down_mean_um"],
        unclosed["tip_down_mean_um"],
    ]
    columns = local + [np.full(len(index), value) for value in whole]
    return index, np.column_stack(columns).astype(np.float32)


STATIC_KEYS = ('reference_position_m', 'body_id', 'face', 'face_body_id', 'region_tip', 'region_middle')
AREA = 'contact_fraction_reference_surface'
SEED = 11
L_EPOCHS = 100


def read_folds(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    return config['folds'], config.get('fixed_test', [])


def load_fold_model(run, fold, device, radius, *, checkpoint=None):
    if checkpoint is None:
        checkpoint = torch.load(Path(run) / fold / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['stage'] != 'r15_joint_refiner':
        raise ValueError(f'{run}/{fold}/best.pt is not a joint K1 checkpoint.')
    if checkpoint['smoke_only'] or checkpoint['epoch'] != L_EPOCHS or checkpoint['split'].get('rollout_end') != 'hold':
        raise ValueError('Expected a final 100-epoch Hold checkpoint.')

    stats = [value.to(device) for value in checkpoint['stats']]
    base = {
        key.removeprefix('base.'): value
        for key, value in checkpoint['model'].items()
        if key.startswith('base.')
    }
    network = build_joint(
        dict(params=checkpoint['params'], model=base), stats, radius, device, checkpoint['architecture']
    )
    network.load_state_dict(checkpoint['model'], strict=True)
    return network.eval(), stats


@torch.inference_mode()
def rollout(network, graphs, stats, radius):
    graphs = trajectory_for_split(graphs, {'rollout_end': 'hold'})
    state = graphs[0].x.clone()
    for graph in graphs:
        state = advance_state(network, graph, state, stats, radius)
    if not torch.isfinite(state).all():
        raise FloatingPointError('Nonfinite rollout.')
    return state[:, :3].cpu().numpy()


def graph_geometry(graph):
    return reference_geometry({key: getattr(graph, key).numpy() for key in STATIC_KEYS})


def design(graph):
    return round(float(graph.graph_level[0]) * 1e6, 6), round(float(graph.graph_level[3]) * 4000, 6)


def fe_contact(dataset, parent):
    with np.load(Path(dataset) / 'cases' / parent / 'raw_surface.npz') as raw:
        geometry = reference_geometry({key: raw[key] for key in STATIC_KEYS})
        closed = cstatus_mask(raw['cstatus'][-1], required=geometry['body_id'] == 0)
        return geometry, closed, raw['position_m'][-1]
