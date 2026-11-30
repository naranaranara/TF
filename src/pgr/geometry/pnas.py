"""PNAS current-position cross-body radius graph; original neighbor order."""
import numpy as np
import torch
from scipy.spatial import cKDTree


def cross_body_edges(position, body, radius, limit=32):
    """CPU neighbor backend, avoiding a torch-cluster installation requirement.

Always rebuild from CURRENT positions in rollout, not stored reference edges.
"""
    position = np.asarray(position)
    body = np.asarray(body)
    pieces = []
    for src_body, dst_body in ((0, 1), (1, 0)):
        source, target = np.flatnonzero(body == src_body), np.flatnonzero(body == dst_body)
        tree = cKDTree(position[target])
        distances, local = tree.query(position[source], k=min(limit, len(target)), distance_upper_bound=radius)
        if local.ndim == 1:
            distances, local = distances[:, None], local[:, None]
        rows, cols = np.nonzero(np.isfinite(distances) & (local < len(target)))
        pieces.append(np.stack((source[rows], target[local[rows, cols]])))
    # Keep cKDTree neighbor order exactly; avoid one Python tuple per edge.
    indices = np.concatenate(pieces, axis=1).astype(np.int64, copy=False)
    return torch.from_numpy(np.ascontiguousarray(indices))
