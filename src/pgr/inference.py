"""PNAS one-step prediction and physical-dt state update; targets are not inputs."""
import torch


def _predict_fields(model, state, stats, conditions, mesh_index, world_index,
                    free_mask, prescribed, body, batch_ids, ptr, radii):
    """Predict from input-only fields, shared by batched and single-step calls."""
    from pgr.data.pnas import GRAPH_COLUMNS
    from pgr.geometry.pnas import cross_body_edges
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
        position = model.refine_positions(position, x, stats, graph_norm, graph,
            mesh, body.to(device), ids, ptr, radii, free, prescribed, cross_body_edges)
    return position


def predict_positions(model, batch, stats):
    """PGR forward plus exact known BC; targets never enter the predictor."""
    return _predict_fields(model, batch.x, stats, batch.graph_level,
        batch.edge_index, batch.edge_index_world_space, batch.free_dof_mask,
        batch.prescribed_position_m, batch.body_id, batch.batch, batch.ptr,
        getattr(batch, 'collision_radius_m', None))


def advance_state(model, graph, current_state, stats, radius):
    """One physical step without cloning/collating unused graph and loss fields."""
    from pgr.geometry.pnas import cross_body_edges
    world = cross_body_edges(current_state[:, :3].detach().cpu().numpy(),
                             graph.body_id.cpu().numpy(), radius)
    nodes = current_state.shape[0]
    position = _predict_fields(model, current_state, stats, graph.graph_level,
        graph.edge_index, world, graph.free_dof_mask, graph.prescribed_position_m,
        graph.body_id, torch.zeros(nodes, dtype=torch.long),
        torch.tensor([0, nodes]), torch.tensor([radius], dtype=torch.float64))
    return state_from_position(position, current_state, float(graph.graph_level[1]), graph.free_dof_mask)


def state_from_position(position, current_state, dt, free_dof_mask):
    """Original physical velocity update, called once after final Y2."""
    if dt <= 0:
        raise ValueError('Non-positive transition dt')
    velocity = (position - current_state[:, :3].to(position.device)) / dt
    velocity = torch.where(free_dof_mask.to(position.device), velocity, torch.zeros_like(velocity))
    return torch.cat([position, velocity, torch.zeros_like(position)], dim=1)
