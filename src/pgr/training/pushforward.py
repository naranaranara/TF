"""Original PNAS random PF: detached prefix and one terminal gradient step."""
from copy import copy

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from pgr.data.trajectory import graph_list
from pgr.losses.pgr import objective, plane_gap_from_reference, prepare_plane_gap


def _loss_anchor(graph, device):
    # Shallow-copy the attribute mapping; transfer only read-only loss inputs.
    return copy(graph).to(device, 'x', 'r_nxtstp', 'body_id', 'node_projection_pair_opponent_offset',
                          'node_projection_pair_weight', 'node_projection_pair_gap',
                          'node_projection_pair_normal', 'node_projection_pair_active_radius',
                          'node_projection_pair_valid')


def pushforward_terms(adapter, network, graphs, start, q, radius, stats, strength, closing_weight, plane=None,
                      *, plane_references=None):
    """Return (original objective, plane-gap term or None) for one pushforward window.

    ``plane`` = dict(sigma_m, band_m, huber_delta) enables the near-Si-plane term;
    its weight is applied by the caller (see ``pushforward_loss``).
    ``plane_references`` optionally caches target geometry for the lifetime of a loaded fold.
    """
    if start < 0 or q < 0 or start + q >= len(graphs):
        raise IndexError('Pushforward window crosses the end of its parent.')
    state = graphs[start].x.clone()
    with torch.no_grad():
        for offset in range(q):
            state = adapter.advance_state(network, graphs[start + offset], state, stats, radius).detach()
            if not torch.isfinite(state).all():
                raise FloatingPointError('Nonfinite pushforward state.')
    final_graph = graphs[start + q]
    next_state = adapter.advance_state(network, final_graph, state, stats, radius)
    anchor = _loss_anchor(final_graph, next_state.device)
    base = objective(next_state[:, :3], anchor, stats, strength, closing_weight)[0]
    if plane is None:
        return base, None
    if plane_references is None:
        reference = prepare_plane_gap(anchor.r_nxtstp, anchor.body_id)
    else:
        key = id(final_graph)
        if key not in plane_references:
            plane_references[key] = prepare_plane_gap(anchor.r_nxtstp, anchor.body_id)
        reference = plane_references[key]
    term, _ = plane_gap_from_reference(next_state[:, :3], reference, plane['sigma_m'],
                                       plane['band_m'], plane.get('huber_delta', 2.0))
    return base, term


def pushforward_loss(adapter, network, graphs, start, q, radius, stats, strength, closing_weight, plane=None):
    """Original PF objective; with ``plane`` (incl. ``weight``) adds weight x plane-gap term."""
    base, term = pushforward_terms(adapter, network, graphs, start, q, radius, stats, strength, closing_weight, plane)
    return base if term is None else base + float(plane['weight']) * term


def update(network, optimizer, loss, clip):
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite training loss.')
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), clip, error_if_nonfinite=True)
    optimizer.step()


def train_epoch(args, adapter, network, optimizer, sequences, stats, rng):
    network.train()
    losses, counts = [], {q: 0 for q in (0, 1, 2, 4)}
    device = next(network.parameters()).device
    if args.stage != 'pushforward':
        loader = DataLoader(graph_list(sequences), batch_size=args.batch_size, shuffle=True)
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = adapter.predict_positions(network, batch, stats)
            loss = args.lambda_position * objective(prediction, batch, stats, args.lambda_prg, args.closing_weight)[0]
            update(network, optimizer, loss, args.grad_clip)
            losses.append(float(loss.detach()))
            if args.smoke:
                break
    else:
        windows = []
        for _, graphs, radius in sequences:
            for start in range(len(graphs)):
                feasible = [q for q in (1, 2, 4) if start + q < len(graphs)]
                q = 0 if rng.random() < args.q0_probability or not feasible else rng.choice(feasible)
                windows.append((graphs, start, q, radius))
        rng.shuffle(windows)
        if args.smoke:
            _, graphs, radius = sequences[0]
            windows = [(graphs, 0, min(4, len(graphs) - 1), radius)]
        for graphs, start, q, radius in windows:
            optimizer.zero_grad(set_to_none=True)
            loss = args.lambda_position * pushforward_loss(adapter, network, graphs, start, q, radius, stats, args.lambda_prg, args.closing_weight)
            update(network, optimizer, loss, args.grad_clip)
            losses.append(float(loss.detach()))
            counts[q] += 1
    return {'loss': float(np.mean(losses)), 'optimizer_updates': len(losses), 'q_counts': counts}


# General terminal-gradient PF utilities used by the refiner runner.
def truncated_loss(adapter, network, graphs, start, q, radius, stats,
                   strength=.5, closing_weight=1., grad_tail=1):
    """q prefix steps + one terminal prediction; terminal loss only.

    The prefix outside the last grad_tail transitions is fully detached.
    Differentiation includes self-fed positions AND finite-difference velocity.
    Neighbor indices retain the original discrete/detached rebuilding rule.
    """
    if start<0 or q<0 or start+q>=len(graphs):
        raise IndexError('Pushforward window crosses the end of its parent.')
    if grad_tail<1: raise ValueError('grad_tail must be positive')
    state=graphs[start].x.clone()
    prefix=max(0,q+1-grad_tail)
    with torch.no_grad():
        for offset in range(prefix):
            state=adapter.advance_state(network,graphs[start+offset],state,stats,radius).detach()
            if not torch.isfinite(state).all(): raise FloatingPointError('Nonfinite detached state')
    state=state.detach()
    for offset in range(prefix,q+1):
        state=adapter.advance_state(network,graphs[start+offset],state,stats,radius)
        if not torch.isfinite(state).all(): raise FloatingPointError('Nonfinite differentiable state')
    anchor=_loss_anchor(graphs[start+q],state.device)
    return objective(state[:,:3],anchor,stats,strength,closing_weight)[0]


def sample_windows(sequences, depths, rng, q0_probability=.4, feasible_first=False):
    """Exact original random()/choice()/shuffle() algorithm; only depths vary."""
    windows=[]
    for case_index,(_,graphs,_) in enumerate(sequences):
        for start in range(len(graphs)):
            feasible=[q for q in depths if q>0 and start+q<len(graphs)]
            # AV/VG skip the random draw when no positive depth is feasible.
            zero=(not feasible or rng.random()<q0_probability) if feasible_first else (rng.random()<q0_probability or not feasible)
            q=0 if zero else rng.choice(feasible)
            windows.append((case_index,start,q))
    rng.shuffle(windows)
    return windows

