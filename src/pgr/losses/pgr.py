"""Original coordinate, pair-gap and excess-closing PGR objectives."""
from __future__ import annotations
import torch
EPS = 1.0e-12


def offset_shell_score(
    gap: torch.Tensor,
    active_radius: torch.Tensor,
    valid: torch.Tensor,
    mode: str = "smoothstep",
    eps: float = EPS,
) -> torch.Tensor:
    if mode == "linear":
        score = (1.0 - gap / active_radius.clamp_min(eps)).clamp(0.0, 1.0)
    elif mode == "smoothstep":
        s = (gap / (active_radius + eps)).clamp(0.0, 1.0)
        score = 1.0 - 3.0 * s.square() + 2.0 * s.square() * s
    else:
        raise ValueError(f"Unsupported offset-shell score: {mode}")
    return torch.where(valid, score, torch.zeros_like(score)).detach()


def normalized_position_mse(
    pred_position: torch.Tensor,
    target_position: torch.Tensor,
    position_std: torch.Tensor,
    node_mask: torch.Tensor,
    contact_near_mask: torch.Tensor | None = None,
    contact_near_weight: float = 0.0,
) -> torch.Tensor:
    per_node = ((pred_position - target_position) / position_std).square().mean(dim=-1)
    selected = per_node[node_mask]
    if contact_near_weight > 0.0 and contact_near_mask is not None:
        near = contact_near_mask.reshape(-1).to(selected.device)[node_mask].float()
        weights = 1.0 + float(contact_near_weight) * near
        return (weights * selected).sum() / weights.sum().clamp_min(EPS)
    return selected.mean()


def proximity_weighted_coordinate_loss(
    *,
    pred_position: torch.Tensor,
    target_position: torch.Tensor,
    position_std: torch.Tensor,
    node_mask: torch.Tensor,
    pair_gap: torch.Tensor,
    pair_active_radius: torch.Tensor,
    pair_valid: torch.Tensor,
    lambda_near: float,
    score_mode: str = "smoothstep",
    eps: float = EPS,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Coordinate control using the cached static shell score only.

    This objective deliberately does not read opponent indices, barycentric
    weights, or normals. It tests whether near-contact coordinate reweighting
    alone explains the benefit of pair-relative supervision.
    """
    per_node = ((pred_position - target_position) / position_std).square().mean(dim=-1)
    if not bool(torch.any(node_mask)):
        zero = pred_position.sum() * 0.0
        return zero, {
            "base_position_loss": zero.detach(),
            "proximity_coordinate_penalty": zero.detach(),
            "proximity_penalty_ratio": zero.detach(),
            "active_pair_fraction": zero.detach(),
            "pair_gap_penalty": zero.detach(),
            "closing_penalty": zero.detach(),
            "relative_gap_mae": zero.detach(),
            "excess_closing_mean": zero.detach(),
        }
    gap = pair_gap.to(device=pred_position.device, dtype=pred_position.dtype).detach()
    radius = pair_active_radius.to(device=pred_position.device, dtype=pred_position.dtype).detach()
    valid = pair_valid.to(device=pred_position.device, dtype=torch.bool).detach()
    valid = valid & torch.isfinite(gap) & torch.isfinite(radius) & (radius > eps)
    score = offset_shell_score(gap, radius, valid, mode=score_mode, eps=eps)
    node_score = score.max(dim=1).values if score.ndim == 2 else score.reshape(-1)
    selected = per_node[node_mask]
    selected_score = node_score[node_mask]
    base_loss = selected.mean()
    near_loss = (selected_score * selected).mean()
    loss = base_loss + float(lambda_near) * near_loss
    zero = torch.zeros((), device=pred_position.device)
    return loss, {
        "base_position_loss": base_loss.detach(),
        "proximity_coordinate_penalty": near_loss.detach(),
        "proximity_penalty_ratio": (
            float(lambda_near) * near_loss / base_loss.clamp_min(eps)
        ).detach(),
        "active_pair_fraction": (selected_score > 0).float().mean().detach(),
        "pair_gap_penalty": zero,
        "closing_penalty": zero,
        "relative_gap_mae": zero,
        "excess_closing_mean": zero,
    }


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
    score_mode: str = "smoothstep",
    eps: float = EPS,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Coordinate MSE plus cached pair-gap and one-sided excess-closing terms."""
    base_per_node = ((pred_position - target_position) / position_std).square().mean(dim=-1)
    if not bool(torch.any(node_mask)):
        zero_loss = pred_position.sum() * 0.0
        return zero_loss, {
            "base_position_loss": zero_loss.detach(),
            "pair_gap_penalty": zero_loss.detach(),
            "closing_penalty": zero_loss.detach(),
            "pair_penalty_ratio": zero_loss.detach(),
            "active_pair_fraction": zero_loss.detach(),
            "relative_gap_mae": zero_loss.detach(),
            "excess_closing_mean": zero_loss.detach(),
        }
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
    score = offset_shell_score(gap, radius, valid, mode=score_mode, eps=eps)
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
    gap_sum = torch.zeros(node_count, device=device, dtype=dtype).scatter_add(
        0, active_source, gap_penalty
    )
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
    metrics.update({
        "pair_gap_penalty": gap_mean.detach(),
        "closing_penalty": closing_mean.detach(),
        "pair_penalty_ratio": (
            float(lambda_prg) * combined_mean / base_loss.clamp_min(eps)
        ).detach(),
        "relative_gap_mae": torch.abs(pred_gap - target_gap).mean().detach(),
        "excess_closing_mean": excess.mean().detach(),
    })
    return loss, metrics


def objective(prediction, anchor, stats, strength, closing_weight=1.):
    """Both frozen cache and loss anchor belong to reference transition t+q.

    The predictor uses self-fed state during pushforward. Cached geometry keeps
    its original reference anchor, matching experiment_rollout_train.py.
    """
    return pair_relative_prg_loss(
        pred_position=prediction, target_position=anchor.r_nxtstp,
        current_position=anchor.x[:, :3], position_std=stats[1][:3],
        node_mask=anchor.body_id == 0,
        pair_opponent_offset=anchor.node_projection_pair_opponent_offset,
        pair_weight=anchor.node_projection_pair_weight,
        pair_gap=anchor.node_projection_pair_gap,
        pair_normal=anchor.node_projection_pair_normal,
        pair_active_radius=anchor.node_projection_pair_active_radius,
        pair_valid=anchor.node_projection_pair_valid,
        lambda_prg=strength, closing_weight=closing_weight, score_mode='smoothstep')


@torch.no_grad()
def prepare_plane_gap(target_position, body_id):
    """Prepare reference geometry shared by every window ending at this frame."""
    silicon = target_position[body_id == 1]
    if silicon.shape[0] == 0:
        return None
    plane_z = silicon[:, 2].contiguous().mean()
    silicon_xy = silicon[:, :2].contiguous()
    low_xy = silicon_xy.min(dim=0).values
    high_xy = silicon_xy.max(dim=0).values
    target_xy = target_position[:, :2]
    target_z = target_position[:, 2].detach().contiguous()
    inside = ((target_xy >= low_xy) & (target_xy <= high_xy)).all(dim=1)
    return plane_z, target_z, target_z - plane_z, (body_id == 0) & inside


def plane_gap_from_reference(pred_position, reference, sigma_m, band_m, huber_delta=2.0, eps=EPS):
    """Use the cached reference while selecting near-plane nodes from this prediction."""
    if reference is None:
        return pred_position.sum() * 0.0, 0
    plane_z, target_z, target_gap, pdms_inside = reference
    pred_z = pred_position[:, 2]
    pred_gap = pred_z.detach() - plane_z
    selected = pdms_inside & (torch.minimum(target_gap, pred_gap) < band_m)
    indices = selected.nonzero(as_tuple=True)[0]
    count = indices.numel()
    if count == 0:
        return pred_position.sum() * 0.0, 0
    error = (pred_z[indices] - target_z[indices]) / max(float(sigma_m), eps)
    return torch.nn.functional.huber_loss(error, torch.zeros_like(error), delta=float(huber_delta)), count


def plane_gap_loss(pred_position, target_position, body_id, sigma_m, band_m, huber_delta=2.0, eps=EPS):
    """Mean Huber z error over PDMS nodes inside the target Si footprint whose
    predicted or target gap is below the band. Return loss and selected count.
    """
    return plane_gap_from_reference(pred_position, prepare_plane_gap(target_position, body_id),
                                    sigma_m, band_m, huber_delta, eps)
