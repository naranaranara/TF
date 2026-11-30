"""Shared within-step coordinate refinement; no physical clock/state update."""
from __future__ import annotations
import torch
from torch import nn
from pgr.geometry.refiner import batched_world_edges, geometry_attributes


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
        mesh = self.mesh_norm(mesh + self.mesh_message(torch.cat((nodes[mesh_index[0]], nodes[mesh_index[1]], mesh), -1)))
        world = self.world_norm(world + self.world_message(torch.cat((nodes[world_index[0]], nodes[world_index[1]], world), -1)))
        mesh_sum = torch.zeros_like(nodes).index_add(0, mesh_index[1], mesh)
        world_sum = torch.zeros_like(nodes).index_add(0, world_index[1], world)
        nodes = self.node_norm(nodes + self.node_update(torch.cat((nodes, mesh_sum, world_sum), -1)))
        return nodes, mesh, world


class IterativeRefiner(nn.Module):
    """12 node + 9 condition features; two 64-wide message-passing blocks."""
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
        return self.decoder(nodes), mesh_geometry, world_geometry


class BaseRefinerPredictor(nn.Module):
    """Base increment interface plus shared refinement within one transition.

    observer is a test hook. Default diagnostics contain detached tensors only.
    """
    is_base_refiner_predictor = True

    def __init__(self, base, architecture, mode='joint'):
        super().__init__()
        self.base = base
        self.architecture = dict(architecture)
        self.iterations = int(architecture['iterations'])
        self.enabled = bool(architecture.get('enabled', True))
        if self.iterations < 0:
            raise ValueError('Negative refinement count.')
        self.refiner = IterativeRefiner(**{k: architecture[k] for k in ('latent_dim', 'mp_steps', 'node_dim', 'graph_dim', 'output_dim')})
        self.collect_diagnostics = True
        self.observer = None
        self.diagnostic_sink = None
        self.last_prediction = None
        self.mode_name = None
        self.set_training_mode(mode)

    def set_training_mode(self, mode):
        if mode not in ('frozen_base', 'joint'):
            raise ValueError(mode)
        self.mode_name = mode
        for p in self.base.parameters():
            p.requires_grad_(mode == 'joint')
            p.grad = None
        for p in self.refiner.parameters():
            p.requires_grad_(True)

    def forward(self, *args, **kwargs):
        return self.base(*args, **kwargs)

    def refine_positions(self, y0, state, stats, graph_norm, raw_conditions,
                         mesh_index, body, batch_ids, ptr, radii, free_mask,
                         prescribed, edge_builder):
        # Predictor-only arguments: no target or PGR cache can be passed here.
        xt, vt = state[:, :3], state[:, 3:6]
        sigma = stats[1][:3]
        velocity_norm = (vt - stats[0][3:6]) / stats[1][3:6]
        base_displacement = (y0 - xt) / sigma
        count = self.iterations if self.enabled else 0
        world = batched_world_edges(y0, body, batch_ids, ptr, radii, edge_builder) if count else torch.empty((2, 0), dtype=torch.long, device=y0.device)
        candidate = y0
        record = self.collect_diagnostics or self.observer is not None or self.diagnostic_sink is not None
        candidates = [y0] if record else None
        corrections = [] if record else None
        
        for iteration in range(count):
            normalized = (candidate - stats[0][:3]) / sigma
            features = torch.cat((normalized, velocity_norm, (candidate - xt) / sigma, base_displacement), -1)
            residual, mesh_attr, world_attr = self.refiner(features, graph_norm, normalized, mesh_index, world)
            next_candidate = torch.where(free_mask, candidate + sigma * residual, prescribed)
            if self.observer is not None:
                self.observer('iteration', dict(iteration=iteration, module=self.refiner,
                    y0=y0, candidate=candidate, next_candidate=next_candidate,
                    xt=xt, vt=vt, state=state, conditions=raw_conditions,
                    graph_norm=graph_norm, features=features, world_index=world,
                    mesh_attributes=mesh_attr, world_attributes=world_attr))
            if record:
                corrections.append(next_candidate - candidate)
                candidates.append(next_candidate)
            candidate = next_candidate
        if not torch.isfinite(candidate).all():
            raise FloatingPointError('Nonfinite refined position.')
        if not record:
            self.last_prediction = None
            return candidate
        pdms = body == 0
        with torch.no_grad():
            norms = [torch.linalg.vector_norm(c[pdms], dim=-1).detach().cpu() * 1e6 for c in corrections]
            violation = max((float((y[~free_mask] - prescribed[~free_mask]).abs().max()) if (~free_mask).any() else 0.) for y in candidates)
        self.last_prediction = dict(y0=y0.detach(), y2=candidate.detach(), correction_norms_um=norms,
            bc_max_error_m=violation, world_edge_count=int(world.shape[1]),
            cross_case_edges=int((batch_ids[world[0]] != batch_ids[world[1]]).sum()) if world.numel() else 0,
            connectivity_builds=int(count > 0), iterations=count)
        if self.diagnostic_sink is not None:
            self.diagnostic_sink(self.last_prediction)
        if self.observer is not None:
            self.observer('prediction', dict(y0=y0, y2=candidate, candidates=candidates, world_index=world, state=state))
        return candidate
