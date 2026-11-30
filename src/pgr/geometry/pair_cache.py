"""Frozen vertex-face pair-cache construction for tuned PRG."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch
from torch_geometric.data import Data




def attach_pair_cache(
    dataset: Sequence[Data],
    cache_path: str | Path,
) -> dict[str, Any]:
    path = Path(cache_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing pair cache: {path}")
    payload = torch.load(path, map_location="cpu")
    request = dict(payload.get("meta", {})).get("request", {})
    schema_version = int(request.get("schema_version", -1))
    if schema_version not in LEGACY_PAIR_CACHE_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported PRG pair cache schema at {path}: "
            f"{schema_version}. Rebuild it with `run.py cache --force`."
        )
    entries = payload.get("entries", [])
    for entry in entries:
        graph = dataset[int(entry["graph_index"])]
        graph.node_projection_pair_opponent_offset = (
            entry["opponent_offset"].long()
        )
        graph.node_projection_pair_weight = entry["weight"].float()
        graph.node_projection_pair_gap = entry["gap"].float()
        graph.node_projection_pair_normal = entry["normal"].float()
        graph.node_projection_pair_active_radius = (
            entry["active_radius"].float()
        )
        graph.node_projection_pair_type = entry["pair_type"].long()
        graph.node_projection_pair_valid = entry["valid"].bool()
    return {
        "path": str(path.resolve()),
        "schema_version": schema_version,
        "entry_count": len(entries),
        "attached": len(entries),
        "summary": payload.get("summary", {}),
        "request": request,
    }


# =============================================================================
# SELF-CONTAINED PRG PAIR-CACHE BUILDER
# Only the final node-to-face projection path is retained here.
# =============================================================================

# Frozen vertex-face cache contract used by PRG.
PAIR_PROJECTION_CACHE_SCHEMA_VERSION = 5
LEGACY_PAIR_PROJECTION_CACHE_SCHEMA_VERSION = 5
LEGACY_PAIR_CACHE_SCHEMA_VERSIONS = (3, 4, 5)
PAIR_TYPE_VF = 0

PAIR_RELATIVE_LINEAR_MOTION_MODE = "pair_relative_closing"
PAIR_RELATIVE_BOUNDED_MOTION_MODE = "pair_relative_closing_bounded_tanh"
PAIR_MOTION_MODES = (
    "node_inward",
    PAIR_RELATIVE_LINEAR_MOTION_MODE,
    PAIR_RELATIVE_BOUNDED_MOTION_MODE,
)
PAIR_GEOMETRY_MODES = ("two_body", "self_contact")
CONTACT_GEOMETRY_MODES = (
    "midsurface",
    "source_shell_offset",
    "physical_surface",
)
PAIR_PROJECTION_BACKEND = (
    "two_body_directional_node_to_face_v3_shell_surface"
)
SELF_CONTACT_PAIR_PROJECTION_BACKEND = (
    "nonlocal_self_contact_node_to_face_v1"
)
_TWO_BODY_TOPOLOGY_CACHE: dict[
    str, tuple[list[np.ndarray], list[np.ndarray]]
] = {}
_SELF_CONTACT_TOPOLOGY_CACHE: dict[str, np.ndarray] = {}


def _current_positions(
    graph: Data,
    device: torch.device,
    positions_override: torch.Tensor | None = None,
) -> torch.Tensor:
    if positions_override is not None:
        return positions_override.float().to(device)
    return graph.x.float().to(device)[:, 0:3]


def _current_velocities(graph: Data, device: torch.device) -> torch.Tensor:
    return graph.x.float().to(device)[:, 3:6]


def _graph_delta_t_value(graph: Data) -> float:
    graph_level = graph.graph_level.float().reshape(-1)
    if graph_level.numel() >= 2:
        return float(graph_level[1].item())
    if graph_level.numel() == 1:
        return float(graph_level[0].item())
    return 0.0


def _node_local_characteristic_lengths(
    positions: torch.Tensor,
    edge_index: torch.Tensor,
) -> np.ndarray:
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
    unique_nodes, starts, counts = np.unique(
        sorted_nodes,
        return_index=True,
        return_counts=True,
    )
    for node_id, start, count in zip(unique_nodes.tolist(), starts.tolist(), counts.tolist()):
        node_lchar[int(node_id)] = float(np.median(sorted_distances[start : start + count]))
    return node_lchar
# FINAL PRG PATH: closest-point interpolation and compact pair extraction
# =============================================================================


def _uses_pair_relative_closing(motion_mode: str) -> bool:
    return motion_mode in {
        PAIR_RELATIVE_LINEAR_MOTION_MODE,
        PAIR_RELATIVE_BOUNDED_MOTION_MODE,
    }


def _active_radius_from_closing_torch(
    *,
    base_radius: torch.Tensor,
    closing_velocity: torch.Tensor,
    delta_t: float,
    beta: float,
    motion_mode: str,
    eps: float = 1.0e-12,
) -> torch.Tensor:
    closing_distance = closing_velocity * max(float(delta_t), 0.0)
    if motion_mode == PAIR_RELATIVE_BOUNDED_MOTION_MODE:
        scale = base_radius.clamp_min(float(eps))
        bounded_margin = (
            float(beta)
            * base_radius
            * torch.tanh(closing_distance / scale)
        )
        return base_radius + bounded_margin
    return base_radius + float(beta) * closing_distance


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
    faces_np: np.ndarray,
    edge_index_np: np.ndarray,
    node_count: int,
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
        # Some volume graphs omit interior edges from edge_index. Surface face
        # adjacency is the fallback used by the established VG evaluator.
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
        raise ValueError(
            f"PRG expects exactly two disconnected bodies, found {len(components)}."
        )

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
    """Return exact closest-triangle distances, ids, and barycentric weights."""

    if points.numel() == 0 or triangles.numel() == 0:
        return (
            points.new_empty((0, 0)),
            torch.empty((0, 0), dtype=torch.long, device=points.device),
            points.new_empty((0, 0, 3)),
        )
    selected_k = min(int(top_k), int(triangles.shape[0]))
    if chunk_size is None:
        target_candidate_pairs = (
            1_000_000 if points.device.type == "cuda" else 250_000
        )
        chunk_size = max(
            1,
            min(
                int(points.shape[0]),
                target_candidate_pairs // max(int(triangles.shape[0]), 1),
            ),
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
                device=distance_sq.device,
                dtype=torch.bool,
            )
            if allowed.shape != distance_sq.shape:
                raise ValueError(
                    "allowed_faces must have shape [number of points, number of triangles]"
                )
            distance_sq = torch.where(
                allowed,
                distance_sq,
                torch.full_like(distance_sq, float("inf")),
            )
        best_distance_sq, best_face = torch.topk(
            distance_sq,
            k=selected_k,
            dim=1,
            largest=False,
            sorted=True,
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
    direction: torch.Tensor,
    face_normal: torch.Tensor,
    weights: torch.Tensor,
    *,
    eps: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use face normals in triangle interiors and distance normals on boundaries."""

    direction_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    boundary_normal = direction / direction_norm.clamp_min(float(eps))
    interior = (weights > 1.0e-7).all(dim=-1, keepdim=True)
    normal = torch.where(interior, face_normal, boundary_normal)
    signed_gap = (direction * normal).sum(dim=-1)
    return normal, signed_gap


def _build_two_body_node_to_face_pairs(
    *,
    positions: torch.Tensor,
    velocities: torch.Tensor,
    faces: torch.Tensor,
    edge_index: torch.Tensor,
    node_lchar: np.ndarray,
    delta_t: float,
    top_k: int,
    active_radius_alpha: float,
    active_radius_beta: float,
    motion_mode: str,
    source_surface_offset: torch.Tensor,
    eps: float = 1.0e-12,
) -> Dict[str, torch.Tensor]:
    node_count = int(positions.shape[0])
    if source_surface_offset.shape != (node_count,):
        raise ValueError(
            "source_surface_offset must have shape [num_nodes], got "
            f"{tuple(source_surface_offset.shape)}"
        )
    source_surface_offset = source_surface_offset.to(
        device=positions.device, dtype=positions.dtype
    )
    output = _empty_pair_tensors(node_count, top_k)
    faces_np = faces.long().t().detach().cpu().numpy().astype(np.int64, copy=False)
    edge_index_np = edge_index.long().detach().cpu().numpy().astype(np.int64, copy=False)
    component_nodes, component_face_ids = _two_body_surface_topology(
        faces_np,
        edge_index_np,
        node_count,
    )
    surface_nodes = [
        np.unique(faces_np[face_ids].reshape(-1)).astype(np.int64)
        for face_ids in component_face_ids
    ]
    local_char = torch.as_tensor(node_lchar, device=positions.device, dtype=positions.dtype)

    for source_body, opponent_body in ((0, 1), (1, 0)):
        source = torch.as_tensor(
            surface_nodes[source_body],
            dtype=torch.long,
            device=positions.device,
        )
        opponent_face_ids = torch.as_tensor(
            component_face_ids[opponent_body],
            dtype=torch.long,
            device=positions.device,
        )
        opponent_faces = faces.long().t().to(positions.device)[opponent_face_ids]
        opponent_triangles = positions[opponent_faces]
        distance, face_local, weights = _point_triangle_topk_weights(
            positions[source],
            opponent_triangles,
            top_k=top_k,
        )
        selected_k = int(distance.shape[1])
        selected_faces = opponent_faces[face_local]
        closest = (positions[selected_faces] * weights.unsqueeze(-1)).sum(dim=2)
        source_position = positions[source, None, :]
        direction = source_position - closest
        triangle = positions[selected_faces]
        face_normal = torch.cross(
            triangle[:, :, 1] - triangle[:, :, 0],
            triangle[:, :, 2] - triangle[:, :, 0],
            dim=-1,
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
        face_normal = face_normal / torch.linalg.vector_norm(
            face_normal,
            dim=-1,
            keepdim=True,
        ).clamp_min(float(eps))
        normal, signed_gap = _directional_normal_and_gap(
            direction,
            face_normal,
            weights,
            eps=eps,
        )
        source_offset = source_surface_offset[source, None]
        physical_gap = signed_gap - source_offset

        opponent_velocity = (velocities[selected_faces] * weights.unsqueeze(-1)).sum(dim=2)
        if _uses_pair_relative_closing(motion_mode):
            velocity = velocities[source, None, :] - opponent_velocity
        else:
            velocity = velocities[source, None, :].expand_as(opponent_velocity)
        closing_velocity = torch.relu(-(velocity * normal).sum(dim=-1))
        base_radius = (
            float(active_radius_alpha) * local_char[source, None]
        ).clamp_min(0.0)
        active_radius = _active_radius_from_closing_torch(
            base_radius=base_radius,
            closing_velocity=closing_velocity,
            delta_t=delta_t,
            beta=active_radius_beta,
            motion_mode=motion_mode,
            eps=eps,
        )
        valid = (
            torch.isfinite(physical_gap)
            & torch.isfinite(weights).all(dim=-1)
            & torch.isfinite(normal).all(dim=-1)
            & (torch.linalg.vector_norm(normal, dim=-1) > float(eps))
        )

        source_cpu = source.detach().cpu()
        slots = slice(0, selected_k)
        output["opponent_offset"][source_cpu, slots] = (
            selected_faces - source[:, None, None]
        ).detach().cpu()
        output["weight"][source_cpu, slots] = weights.detach().cpu()
        output["gap"][source_cpu, slots] = physical_gap.detach().cpu()
        output["normal"][source_cpu, slots] = normal.detach().cpu()
        output["active_radius"][source_cpu, slots] = active_radius.detach().cpu()
        output["pair_type"][source_cpu, slots] = 0
        output["valid"][source_cpu, slots] = valid.detach().cpu()
    return output


def _self_contact_allowed_face_mask(
    faces_np: np.ndarray,
    edge_index_np: np.ndarray,
    node_count: int,
    exclusion_hops: int,
) -> np.ndarray:
    """Return faces allowed as nonlocal self-contact opponents for each node."""

    if exclusion_hops < 0:
        raise ValueError("self-contact exclusion hops must be non-negative")
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.ascontiguousarray(faces_np).view(np.uint8))
    digest.update(np.ascontiguousarray(edge_index_np).view(np.uint8))
    digest.update(str(int(exclusion_hops)).encode("ascii"))
    key = digest.hexdigest()
    cached = _SELF_CONTACT_TOPOLOGY_CACHE.get(key)
    if cached is not None:
        return cached

    neighbours: list[set[int]] = [set() for _ in range(node_count)]
    for a, b in np.asarray(edge_index_np, dtype=np.int64).T.tolist():
        if 0 <= int(a) < node_count and 0 <= int(b) < node_count:
            neighbours[int(a)].add(int(b))
            neighbours[int(b)].add(int(a))
    for a, b, c in np.asarray(faces_np, dtype=np.int64).tolist():
        for left, right in ((a, b), (b, c), (c, a)):
            neighbours[int(left)].add(int(right))
            neighbours[int(right)].add(int(left))

    node_faces: list[set[int]] = [set() for _ in range(node_count)]
    for face_id, face in enumerate(np.asarray(faces_np, dtype=np.int64).tolist()):
        for node in face:
            node_faces[int(node)].add(int(face_id))

    allowed = np.ones((node_count, int(faces_np.shape[0])), dtype=np.bool_)
    for source in range(node_count):
        visited = {source}
        frontier = {source}
        for _ in range(int(exclusion_hops)):
            next_frontier: set[int] = set()
            for node in frontier:
                next_frontier.update(neighbours[node])
            next_frontier.difference_update(visited)
            if not next_frontier:
                break
            visited.update(next_frontier)
            frontier = next_frontier
        excluded_faces: set[int] = set()
        for node in visited:
            excluded_faces.update(node_faces[node])
        if excluded_faces:
            allowed[source, np.fromiter(excluded_faces, dtype=np.int64)] = False

    _SELF_CONTACT_TOPOLOGY_CACHE[key] = allowed
    return allowed


def _build_self_contact_node_to_face_pairs(
    *,
    positions: torch.Tensor,
    velocities: torch.Tensor,
    faces: torch.Tensor,
    edge_index: torch.Tensor,
    node_lchar: np.ndarray,
    delta_t: float,
    top_k: int,
    active_radius_alpha: float,
    active_radius_beta: float,
    motion_mode: str,
    exclusion_hops: int,
    eps: float = 1.0e-12,
) -> Dict[str, torch.Tensor]:
    """Build nonlocal node-to-face pairs within one connected deformable surface."""

    node_count = int(positions.shape[0])
    output = _empty_pair_tensors(node_count, top_k)
    faces_nx3 = faces.long().t().to(positions.device)
    faces_np = faces_nx3.detach().cpu().numpy().astype(np.int64, copy=False)
    edge_index_np = edge_index.long().detach().cpu().numpy().astype(np.int64, copy=False)
    surface_nodes_np = np.unique(faces_np.reshape(-1)).astype(np.int64)
    if surface_nodes_np.size == 0:
        return output

    allowed_np = _self_contact_allowed_face_mask(
        faces_np,
        edge_index_np,
        node_count,
        int(exclusion_hops),
    )
    source = torch.as_tensor(surface_nodes_np, dtype=torch.long, device=positions.device)
    allowed = torch.as_tensor(
        allowed_np[surface_nodes_np],
        dtype=torch.bool,
        device=positions.device,
    )
    if torch.any(allowed.sum(dim=1) < int(top_k)):
        raise ValueError(
            "Self-contact topology exclusion leaves fewer opponent faces than top_k "
            f"for at least one node (hops={exclusion_hops}, K={top_k})."
        )

    opponent_triangles = positions[faces_nx3]
    distance, face_ids, weights = _point_triangle_topk_weights(
        positions[source],
        opponent_triangles,
        top_k=top_k,
        allowed_faces=allowed,
    )
    selected_k = int(distance.shape[1])
    selected_faces = faces_nx3[face_ids]
    closest = (positions[selected_faces] * weights.unsqueeze(-1)).sum(dim=2)
    direction = positions[source, None, :] - closest
    triangle = positions[selected_faces]
    face_normal = torch.cross(
        triangle[:, :, 1] - triangle[:, :, 0],
        triangle[:, :, 2] - triangle[:, :, 0],
        dim=-1,
    )
    face_normal = face_normal / torch.linalg.vector_norm(
        face_normal,
        dim=-1,
        keepdim=True,
    ).clamp_min(float(eps))
    flip = (face_normal * direction).sum(dim=-1) < 0.0
    face_normal = torch.where(flip.unsqueeze(-1), -face_normal, face_normal)
    normal, signed_gap = _directional_normal_and_gap(
        direction,
        face_normal,
        weights,
        eps=eps,
    )

    opponent_velocity = (velocities[selected_faces] * weights.unsqueeze(-1)).sum(dim=2)
    if _uses_pair_relative_closing(motion_mode):
        velocity = velocities[source, None, :] - opponent_velocity
    else:
        velocity = velocities[source, None, :].expand_as(opponent_velocity)
    closing_velocity = torch.relu(-(velocity * normal).sum(dim=-1))
    local_char = torch.as_tensor(node_lchar, device=positions.device, dtype=positions.dtype)
    base_radius = (
        float(active_radius_alpha) * local_char[source, None]
    ).clamp_min(0.0)
    active_radius = _active_radius_from_closing_torch(
        base_radius=base_radius,
        closing_velocity=closing_velocity,
        delta_t=delta_t,
        beta=active_radius_beta,
        motion_mode=motion_mode,
        eps=eps,
    )
    selected_allowed = torch.gather(allowed, dim=1, index=face_ids)
    valid = (
        selected_allowed
        & torch.isfinite(distance)
        & torch.isfinite(signed_gap)
        & torch.isfinite(weights).all(dim=-1)
        & torch.isfinite(normal).all(dim=-1)
        & (torch.linalg.vector_norm(normal, dim=-1) > float(eps))
    )

    source_cpu = source.detach().cpu()
    slots = slice(0, selected_k)
    output["opponent_offset"][source_cpu, slots] = (
        selected_faces - source[:, None, None]
    ).detach().cpu()
    output["weight"][source_cpu, slots] = weights.detach().cpu()
    output["gap"][source_cpu, slots] = signed_gap.detach().cpu()
    output["normal"][source_cpu, slots] = normal.detach().cpu()
    output["active_radius"][source_cpu, slots] = active_radius.detach().cpu()
    output["pair_type"][source_cpu, slots] = 0
    output["valid"][source_cpu, slots] = valid.detach().cpu()
    return output


def _source_surface_offsets(
    graph: object,
    *,
    node_count: int,
    device: torch.device,
    dtype: torch.dtype,
    contact_geometry_mode: str,
    shell_thickness: float,
    shell_body_id: int | None,
) -> torch.Tensor:
    """Return the half-thickness removed from each directional source gap."""

    if contact_geometry_mode not in CONTACT_GEOMETRY_MODES:
        raise ValueError(
            f"Unsupported contact geometry mode: {contact_geometry_mode}"
        )
    offsets = torch.zeros(node_count, device=device, dtype=dtype)
    if contact_geometry_mode != "source_shell_offset":
        return offsets
    if float(shell_thickness) <= 0.0:
        raise ValueError(
            "source_shell_offset requires a strictly positive shell_thickness"
        )

    half_thickness = 0.5 * float(shell_thickness)
    if shell_body_id is None:
        offsets.fill_(half_thickness)
        return offsets

    if not hasattr(graph, "body_id"):
        raise ValueError(
            "shell_body_id was specified but the graph has no body_id tensor"
        )
    body_id = torch.as_tensor(
        graph.body_id, device=device, dtype=torch.long
    ).reshape(-1)
    if body_id.numel() != node_count:
        raise ValueError(
            f"body_id has {body_id.numel()} entries for {node_count} nodes"
        )
    offsets[body_id == int(shell_body_id)] = half_thickness
    return offsets


def build_pair_projection_for_graph(
    graph,
    *,
    device: torch.device,
    top_k: int = 4,
    active_radius_alpha: float = 0.25,
    active_radius_beta: float = 1.0,
    topology_filter: str = "one_ring",
    motion_mode: str = "node_inward",
    geometry_mode: str = "two_body",
    self_contact_exclusion_hops: int = 6,
    contact_geometry_mode: str = "midsurface",
    shell_thickness: float = 0.0,
    shell_body_id: int | None = None,
    dataset_key: str | None = None,
    positions_override: torch.Tensor | None = None,
    velocities_override: torch.Tensor | None = None,
) -> Dict[str, object]:
    if top_k <= 0:
        raise ValueError("pair projection top_k must be positive")
    if motion_mode not in PAIR_MOTION_MODES:
        raise ValueError(f"Unsupported pair projection motion mode: {motion_mode}")
    if geometry_mode not in PAIR_GEOMETRY_MODES:
        raise ValueError(f"Unsupported pair projection geometry mode: {geometry_mode}")
    if contact_geometry_mode not in CONTACT_GEOMETRY_MODES:
        raise ValueError(f"Unsupported contact geometry mode: {contact_geometry_mode}")

    device = torch.device(device)
    positions = _current_positions(graph, device, positions_override=positions_override)
    velocities = (
        velocities_override.float().to(device)
        if velocities_override is not None
        else _current_velocities(graph, device)
    )
    node_count = int(positions.shape[0])
    positions_cpu = positions.detach().cpu().float()
    node_lchar = _node_local_characteristic_lengths(positions_cpu, graph.edge_index.long())
    delta_t = max(float(_graph_delta_t_value(graph)), 0.0)
    source_surface_offset = _source_surface_offsets(
        graph,
        node_count=node_count,
        device=device,
        dtype=positions.dtype,
        contact_geometry_mode=contact_geometry_mode,
        shell_thickness=shell_thickness,
        shell_body_id=shell_body_id,
    )
    common_kwargs = {
        "positions": positions,
        "velocities": velocities,
        "faces": graph.face.long(),
        "edge_index": graph.edge_index.long(),
        "node_lchar": node_lchar,
        "delta_t": delta_t,
        "top_k": top_k,
        "active_radius_alpha": active_radius_alpha,
        "active_radius_beta": active_radius_beta,
        "motion_mode": motion_mode,
    }
    if geometry_mode == "self_contact":
        pair_tensors = _build_self_contact_node_to_face_pairs(
            **common_kwargs,
            exclusion_hops=int(self_contact_exclusion_hops),
        )
        projection_backend = SELF_CONTACT_PAIR_PROJECTION_BACKEND
    else:
        pair_tensors = _build_two_body_node_to_face_pairs(
            **common_kwargs,
            source_surface_offset=source_surface_offset,
        )
        projection_backend = PAIR_PROJECTION_BACKEND
    valid = pair_tensors["valid"]
    active = valid & (pair_tensors["gap"] < pair_tensors["active_radius"])
    return {
        **pair_tensors,
        "stats": {
            "node_count": node_count,
            "backend": projection_backend,
            "geometry_mode": geometry_mode,
            "contact_geometry_mode": contact_geometry_mode,
            "shell_thickness": float(shell_thickness),
            "shell_body_id": shell_body_id,
            "max_source_surface_offset": float(source_surface_offset.max().item()),
            "self_contact_exclusion_hops": int(self_contact_exclusion_hops),
            "valid_pair_count": int(valid.sum().item()),
            "active_pair_count": int(active.sum().item()),
            "active_source_count": int(torch.any(active, dim=1).sum().item()),
        },
    }


# =============================================================================
# PRG PATH: minimal cache serialization and dataset attachment
# =============================================================================


def pair_projection_cache_request(
    *,
    dataset_name: str,
    dataset_fingerprint: Mapping[str, object],
    graph_indices: Sequence[int],
    top_k: int,
    active_radius_alpha: float,
    active_radius_beta: float,
    topology_filter: str,
    motion_mode: str,
    geometry_mode: str = "two_body",
    self_contact_exclusion_hops: int = 6,
    contact_geometry_mode: str = "midsurface",
    shell_thickness: float = 0.0,
    shell_body_id: int | None = None,
) -> Dict[str, object]:
    if geometry_mode not in PAIR_GEOMETRY_MODES:
        raise ValueError(f"Unsupported pair projection geometry mode: {geometry_mode}")
    if contact_geometry_mode not in CONTACT_GEOMETRY_MODES:
        raise ValueError(f"Unsupported contact geometry mode: {contact_geometry_mode}")
    projection_backend = (
        SELF_CONTACT_PAIR_PROJECTION_BACKEND
        if geometry_mode == "self_contact"
        else PAIR_PROJECTION_BACKEND
    )
    return {
        "schema_version": LEGACY_PAIR_PROJECTION_CACHE_SCHEMA_VERSION,
        "dataset_name": str(dataset_name),
        "dataset_fingerprint": dict(dataset_fingerprint),
        "graph_indices": [int(idx) for idx in graph_indices],
        "top_k": int(top_k),
        "active_radius_alpha": float(active_radius_alpha),
        "active_radius_beta": float(active_radius_beta),
        "topology_filter": str(topology_filter),
        "motion_mode": str(motion_mode),
        "geometry_mode": str(geometry_mode),
        "contact_geometry_mode": str(contact_geometry_mode),
        "shell_thickness": float(shell_thickness),
        "shell_body_id": None if shell_body_id is None else int(shell_body_id),
        "self_contact_exclusion_hops": int(self_contact_exclusion_hops),
        "projection_backend": projection_backend,
    }


def pair_projection_cache_matches(
    payload: Mapping[str, object],
    request: Mapping[str, object],
) -> bool:
    """Compare current PRG fields while accepting old explicit false flags."""
    stored = dict(payload.get("meta", {})).get("request", {})
    stored = dict(stored)
    expected = dict(request)
    stored = {
        key: value
        for key, value in stored.items()
        if not str(key).startswith("include_")
    }
    expected = {
        key: value
        for key, value in expected.items()
        if not str(key).startswith("include_")
    }
    return stored == expected


def build_pair_projection_cache(
    dataset: Sequence[object],
    *,
    request: Mapping[str, object],
    device: torch.device,
    progress_every: int = 25,
) -> Dict[str, object]:
    started = time.perf_counter()
    entries: list[Dict[str, object]] = []
    graph_indices = [int(idx) for idx in request["graph_indices"]]
    valid_pairs = active_pairs = active_sources = 0
    for ordinal, graph_index in enumerate(graph_indices, start=1):
        projection = build_pair_projection_for_graph(
            dataset[graph_index],
            device=device,
            top_k=int(request["top_k"]),
            active_radius_alpha=float(request["active_radius_alpha"]),
            active_radius_beta=float(request["active_radius_beta"]),
            topology_filter=str(request["topology_filter"]),
            motion_mode=str(request["motion_mode"]),
            geometry_mode=str(request.get("geometry_mode", "two_body")),
            self_contact_exclusion_hops=int(
                request.get("self_contact_exclusion_hops", 6)
            ),
            contact_geometry_mode=str(
                request.get("contact_geometry_mode", "midsurface")
            ),
            shell_thickness=float(request.get("shell_thickness", 0.0)),
            shell_body_id=request.get("shell_body_id"),
            dataset_key=str(request["dataset_name"]),
        )
        stats = projection.pop("stats")
        valid_pairs += int(stats["valid_pair_count"])
        active_pairs += int(stats["active_pair_count"])
        active_sources += int(stats["active_source_count"])
        entries.append({"graph_index": graph_index, **projection})
        if progress_every > 0 and (ordinal == 1 or ordinal % progress_every == 0 or ordinal == len(graph_indices)):
            print(
                f"pair_projection cache: {ordinal}/{len(graph_indices)} graphs "
                f"({time.perf_counter() - started:.1f}s elapsed)",
                flush=True,
            )
    elapsed = time.perf_counter() - started
    return {
        "meta": {
            "request": dict(request),
            "created_at_unix": time.time(),
        },
        "entries": entries,
        "summary": {
            "graph_count": len(entries),
            "valid_pair_count": valid_pairs,
            "active_pair_count": active_pairs,
            "active_source_count": active_sources,
            "build_s": elapsed,
        },
    }


def _attach_pair_tensors(graph, entry: Mapping[str, object]) -> None:
    graph_device = graph.x.device if hasattr(graph, "x") else torch.device("cpu")
    graph.node_projection_pair_opponent_offset = entry["opponent_offset"].to(
        device=graph_device,
        dtype=torch.long,
    )
    graph.node_projection_pair_weight = entry["weight"].to(
        device=graph_device,
        dtype=torch.float32,
    )
    graph.node_projection_pair_gap = entry["gap"].to(
        device=graph_device,
        dtype=torch.float32,
    )
    graph.node_projection_pair_normal = entry["normal"].to(
        device=graph_device,
        dtype=torch.float32,
    )
    graph.node_projection_pair_active_radius = entry["active_radius"].to(
        device=graph_device,
        dtype=torch.float32,
    )
    graph.node_projection_pair_type = entry["pair_type"].to(
        device=graph_device,
        dtype=torch.int8,
    )
    graph.node_projection_pair_valid = entry["valid"].to(
        device=graph_device,
        dtype=torch.bool,
    )


def save_pair_projection_cache(
    payload: Mapping[str, object],
    cache_path: str | os.PathLike[str],
    summary_path: str | os.PathLike[str] | None = None,
) -> None:
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(payload), cache_path)
    if summary_path is not None:
        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(
                {
                    "meta": payload.get("meta", {}),
                    "summary": {
                        **dict(payload.get("summary", {})),
                        "cache_bytes": int(cache_path.stat().st_size),
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def load_pair_projection_cache(cache_path: str | os.PathLike[str]) -> Dict[str, object]:
    return torch.load(cache_path, map_location=torch.device("cpu"))






def derive_static_alpha_cache(
    source_path: str | Path,
    destination_path: str | Path,
    *,
    alpha: float,
) -> dict[str, Any]:
    """Reuse frozen pairs/normals and rescale only r=alpha*h for beta=0."""
    source_path, destination_path = Path(source_path), Path(destination_path)
    payload = load_pair_projection_cache(source_path)
    request = dict(payload.get("meta", {}).get("request", {}))
    source_alpha = float(request.get("active_radius_alpha", 0.0))
    source_beta = float(request.get("active_radius_beta", 0.0))
    if source_alpha <= 0.0 or source_beta != 0.0:
        raise ValueError("Static alpha derivation requires source alpha>0 and beta=0.")
    scale = float(alpha) / source_alpha
    valid_pairs = active_pairs = active_sources = 0
    for entry in payload.get("entries", []):
        entry["active_radius"] = entry["active_radius"].float() * scale
        valid = entry["valid"].bool()
        active = valid & (entry["gap"].float() < entry["active_radius"])
        valid_pairs += int(valid.sum().item())
        active_pairs += int(active.sum().item())
        active_sources += int(torch.any(active, dim=1).sum().item())
    request["active_radius_alpha"] = float(alpha)
    payload["meta"]["request"] = request
    payload["meta"]["derived_from"] = str(source_path.resolve())
    payload["summary"].update({
        "valid_pair_count": valid_pairs,
        "active_pair_count": active_pairs,
        "active_source_count": active_sources,
        "build_s": 0.0,
        "derivation": "static_active_radius_rescale",
    })
    summary_path = destination_path.with_name(destination_path.stem + "_summary.json")
    save_pair_projection_cache(payload, destination_path, summary_path)
    return {
        "status": "derived",
        "path": str(destination_path.resolve()),
        "summary_path": str(summary_path.resolve()),
        "summary": payload.get("summary", {}),
    }

