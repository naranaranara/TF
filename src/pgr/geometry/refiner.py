"""Case-isolated discrete neighbors and differentiable edge geometry."""
from __future__ import annotations
import numpy as np
import torch


def batched_world_edges(position, body, batch_ids, ptr, radii, edge_builder):
    """Only the connectivity COPY leaves autograd; position remains connected."""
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
    if edges.numel() and not torch.equal(batch_ids.to(edges.device)[edges[0]], batch_ids.to(edges.device)[edges[1]]):
        raise AssertionError('Cross-case world edge detected.')
    return edges


def geometry_attributes(normalized_position, edge_index):
    """Torch-only [relative vector, distance], recomputed for each candidate."""
    relative = normalized_position[edge_index[0]] - normalized_position[edge_index[1]]
    distance = torch.linalg.vector_norm(relative, dim=-1, keepdim=True)
    return torch.cat((relative, distance), dim=-1)
