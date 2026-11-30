"""Evaluate one-step and closed-loop predictions; save numerical arrays and metrics."""
from pathlib import Path
import argparse
import json

import numpy as np
import torch
from torch_geometric.data import Batch

import pgr.training.trainer as training



@torch.no_grad()
def predictions(adapter, network, graphs, radius, stats):
    initial = graphs[0].x.clone()
    state = initial
    rollout = [initial[:, :3].numpy().copy()]
    one_step = []
    failed = False
    for graph in graphs:
        batch = Batch.from_data_list([graph])
        one_step.append(adapter.predict_positions(network, batch, stats).cpu().numpy())
        if failed:
            rollout.append(np.full_like(rollout[0], np.nan))
            continue
        state = adapter.advance_state(network, graph, state, stats, radius)
        if not torch.isfinite(state).all():
            failed = True
            rollout.append(np.full_like(rollout[0], np.nan))
        else:
            rollout.append(state[:, :3].cpu().numpy())
    return np.stack(rollout), np.stack(one_step)








def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=training.DEFAULT_ROOT)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(2)
    adapter = training.read_adapter(args.root)
    split, fingerprint = training.read_split(args.root, args.root / 'splits/default.json')
    sequences = training.load_sequences(adapter, args.root, split, ['test'])['test']
    destination = args.run_root / 'prediction_preview'
    destination.mkdir(parents=True, exist_ok=False)
    report = {}
    checkpoint_paths = {stage: args.run_root / stage / 'best.pt' for stage in ('base', 'prg', 'pushforward')}
    source_index = args.run_root / 'checkpoint_sources.json'
    if source_index.exists():
        for stage, location in json.loads(source_index.read_text(encoding='utf-8')).items():
            path = Path(location)
            checkpoint_paths[stage] = path if path.is_absolute() else args.run_root / path
    for case, graphs, radius in sequences:
        initial = graphs[0].x[:, :3].numpy()
        reference = np.stack([initial] + [g.r_nxtstp.numpy() for g in graphs])
        times = np.array([float(graphs[0].graph_level[2])] +
                         [float(g.graph_level[2] + g.graph_level[1]) for g in graphs])
        pdms = graphs[0].body_id.numpy() == 0
        summary = {}
        for stage in ('base', 'prg', 'pushforward'):
            checkpoint = torch.load(checkpoint_paths[stage], map_location='cpu', weights_only=True)
            if checkpoint['smoke_only'] or checkpoint['data_fingerprint'] != fingerprint:
                raise ValueError('Expected trained checkpoints for this data split.')
            stats = [x.to(args.device) for x in checkpoint['stats']]
            network = training.backbone.create_model('proposed_gnn', checkpoint['params'], stats, radius, args.device)
            network.load_state_dict(checkpoint['model'])
            network.eval()
            rollout, one_step = predictions(adapter, network, graphs, radius, stats)
            error = np.linalg.norm(rollout[1:] - reference[1:], axis=-1)[:, pdms].mean(axis=1) * 1e6
            one_error = np.linalg.norm(one_step - reference[1:], axis=-1)[:, pdms].mean(axis=1) * 1e6
            finite = bool(np.isfinite(error).all())
            summary[stage] = {'checkpoint_epoch': checkpoint['epoch'],
                              'one_step_mean_position_error_um': float(one_error.mean()),
                              'full_rollout_finite': finite,
                              'rollout_mean_position_error_um': float(error.mean()) if finite else None,
                              'rollout_final_position_error_um': float(error[-1]) if finite else None}
            np.savez_compressed(destination / f'{case}_{stage}.npz',
                                time_s=times, reference_position_m=reference,
                                rollout_position_m=rollout, one_step_position_m=one_step,
                                body_id=graphs[0].body_id.numpy(), face=graphs[0].face.numpy(),
                                rollout_position_error_um=error, one_step_position_error_um=one_error)
            del network
        report[case] = summary
    training.write_json(destination / 'prediction_summary.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()

