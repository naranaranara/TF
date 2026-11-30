"""PNAS one-step and full self-fed rollout metrics; no PDE refiner required."""
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from pgr.data.trajectory import graph_list


@torch.no_grad()
def one_step_metrics(adapter, network, sequences, stats, batch_size, smoke=False):
    network.eval()
    total, count = 0., 0
    for batch in DataLoader(graph_list(sequences), batch_size=batch_size):
        batch = batch.to(next(network.parameters()).device)
        prediction = adapter.predict_positions(network, batch, stats)
        errors = torch.linalg.vector_norm(prediction - batch.r_nxtstp, dim=-1)[batch.body_id == 0]
        if not torch.isfinite(errors).all():
            raise FloatingPointError('Nonfinite validation prediction.')
        total += float(errors.sum())
        count += errors.numel()
        if smoke:
            break
    return {'mean_position_error_um': total / count * 1e6, 'node_count': count}


@torch.no_grad()
def rollout_metrics(adapter, network, sequences, stats, max_steps=None, *, on_endpoint=None):
    """Score each rollout; optionally pass its finite endpoint positions on CPU to a callback."""
    network.eval()
    cases = []
    for case_id, graphs, radius in sequences:
        selected = graphs if max_steps is None else graphs[:max_steps]
        state = graphs[0].x.clone()
        errors = []
        finite = True
        for graph in selected:
            state = adapter.advance_state(network, graph, state, stats, radius)
            if not torch.isfinite(state).all():
                finite = False
                break
            position = state[:, :3].cpu()
            error = torch.linalg.vector_norm(position - graph.r_nxtstp, dim=-1)
            errors.append(float(error[graph.body_id == 0].mean()) * 1e6)
        row = {'case_id': case_id, 'finite': finite, 'steps': len(errors),
               'full_trajectory': finite and len(errors) == len(graphs),
               'per_step_position_error_um': errors,
               'mean_position_error_um': float(np.mean(errors)) if finite else None,
               'final_position_error_um': errors[-1] if finite else None}
        if finite:
            row['predicted_regional_features_m'] = adapter.regional_features(selected[-1], state[:, :3])
            row['reference_regional_features_m'] = adapter.regional_features(selected[-1], selected[-1].r_nxtstp)
            if on_endpoint is not None:
                on_endpoint(case_id, position)
        cases.append(row)
    mean = float(np.mean([c['mean_position_error_um'] for c in cases])) if all(c['finite'] for c in cases) else None
    return {'mean_position_error_um': mean, 'cases': cases}
