import torch
import numpy as np
from torch_geometric.loader import DataLoader
from pgr.data import pnas as adapter
import pgr.training.trainer as training
from pgr.training.runtime_utils import CorrectionAccumulator

@torch.no_grad()
def rollout_diagnostics(model, sequences, stats, max_steps=None):
    model.eval()
    accumulator = CorrectionAccumulator()
    previous_sink = model.diagnostic_sink
    model.diagnostic_sink = accumulator.add
    cases = []
    try:
        for case_id, graphs, radius in sequences:
            state = graphs[0].x.clone()
            rows = []
            for step, graph in enumerate(graphs[:max_steps] if max_steps else graphs, 1):
                state = adapter.advance_state(model, graph, state, stats, radius)
                info = model.last_prediction
                mask = graph.body_id == 0
                truth = graph.r_nxtstp
                error0 = torch.linalg.vector_norm(info['y0'].cpu()-truth, dim=-1)[mask]
                error2 = torch.linalg.vector_norm(state[:, :3].cpu()-truth, dim=-1)[mask]
                if not torch.isfinite(state).all():
                    raise FloatingPointError('Nonfinite validation state.')
                rows.append(dict(step=step, time_s=float(graph.graph_level[2]+graph.graph_level[1]),
                    y0_on_refined_trajectory_um=float(error0.mean())*1e6,
                    y2_position_error_um=float(error2.mean())*1e6,
                    correction_1_mean_um=float(info['correction_norms_um'][0].mean()) if len(info['correction_norms_um']) > 0 else None,
                    correction_2_mean_um=float(info['correction_norms_um'][1].mean()) if len(info['correction_norms_um']) > 1 else None,
                    world_edges=info['world_edge_count'], cross_case_edges=info['cross_case_edges'],
                    bc_max_error_m=info['bc_max_error_m']))
            cases.append(dict(case_id=case_id, steps=len(rows), full_trajectory=len(rows)==len(graphs),
                mean_position_error_um=float(np.mean([r['y2_position_error_um'] for r in rows])),
                final_position_error_um=rows[-1]['y2_position_error_um'],
                y0_on_refined_trajectory_mean_um=float(np.mean([r['y0_on_refined_trajectory_um'] for r in rows])),
                per_step=rows))
    finally:
        model.diagnostic_sink = previous_sink
    return dict(mean_position_error_um=float(np.mean([c['mean_position_error_um'] for c in cases])),
        y0_on_refined_trajectory_mean_um=float(np.mean([c['y0_on_refined_trajectory_mean_um'] for c in cases])),
        diagnostic_note='Y0 and Y2 share the refined self-fed input; Y0 is not an independent Base-only rollout.',
        cases=cases, corrections=accumulator.summary())


@torch.no_grad()
def one_step_diagnostics(model, sequences, stats, batch_size=2, max_batches=None):
    model.eval()
    total0 = total2 = 0.
    count = 0
    accumulator = CorrectionAccumulator()
    previous_sink = model.diagnostic_sink
    model.diagnostic_sink = accumulator.add
    try:
        for index, batch in enumerate(DataLoader(training.graph_list(sequences), batch_size=batch_size), 1):
            prediction = adapter.predict_positions(model, batch, stats)
            target = batch.r_nxtstp.to(prediction.device)
            mask = batch.body_id.to(prediction.device) == 0
            total0 += float(torch.linalg.vector_norm(model.last_prediction['y0']-target, dim=-1)[mask].sum())
            total2 += float(torch.linalg.vector_norm(prediction-target, dim=-1)[mask].sum())
            count += int(mask.sum())
            if max_batches and index >= max_batches:
                break
    finally:
        model.diagnostic_sink = previous_sink
    return dict(y0_mean_position_error_um=total0/count*1e6, mean_position_error_um=total2/count*1e6,
        node_count=count, corrections=accumulator.summary())


def evaluate(context):
    return rollout_diagnostics(context["model"], context["sequences"]["valid"], context["stats"])
