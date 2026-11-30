"""Validation-only matched FE/PF/refiner rollout and Si overlap comparison."""
import json
import numpy as np
import torch


@torch.no_grad()
def compare(adapter, base, refined, sequences, stats, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.tri as tri
    output.mkdir(exist_ok=False)
    fig, axes = plt.subplots(len(sequences), 3, figsize=(15, 3.5*len(sequences)), squeeze=False, layout='constrained')
    cases = []
    base.eval(); refined.eval()
    for row, (parent, graphs, radius) in enumerate(sequences):
        g = graphs[0]
        body = g.body_id.numpy(); si = body == 1; pdms = body == 0
        reference = g.reference_position_m.numpy(); surface = reference[si]
        if np.ptp(surface[:, 2]) > 1e-10:
            raise ValueError('Overlap comparison requires planar Si.')
        plane = surface[:, 2].mean()
        mapping = np.full(len(body), -1); mapping[si] = np.arange(si.sum())
        face = g.face.numpy().T; face = face[np.all(si[face], axis=1)]
        finder = tri.Triangulation(surface[:, 0], surface[:, 1], mapping[face]).get_trifinder()
        times = [float(x.graph_level[2]+x.graph_level[1])*1000 for x in graphs]
        per_model = {}; arrays = dict(time_ms=times, node_labels=g.node_labels.numpy(), body_id=body,
                                     face=g.face.numpy(), reference_position_m=reference)
        for name, network in (('fe', None), ('baseline_pf', base), ('refiner', refined)):
            state = g.x.clone(); depths = []; errors = []; middle = []; tips = []
            for graph in graphs:
                if network is None:
                    position = graph.r_nxtstp
                else:
                    state = adapter.advance_state(network, graph, state, stats, radius)
                    position = state[:, :3].detach().cpu()
                points = position.numpy()
                if not np.isfinite(points).all():
                    raise FloatingPointError(parent+' '+name+' nonfinite rollout')
                if np.abs(points[si]-surface).max() > 1e-10:
                    raise ValueError('Si moved during rollout.')
                inside = finder(points[pdms, 0], points[pdms, 1]) >= 0
                depth = np.where(inside, np.maximum(plane-points[pdms, 2], 0)*1e6, 0)
                depths.append(depth)
                errors.append(float(torch.linalg.vector_norm(position-graph.r_nxtstp, dim=-1)[graph.body_id == 0].mean())*1e6)
                features = adapter.regional_features(graph, position)
                middle.append(-features['u_middle_relative_silicon_m']*1e6)
                tips.append(-features['u_tip_relative_silicon_m']*1e6)
            depths = np.array(depths)
            per_model[name] = dict(mean_position_error_um=float(np.mean(errors)),
                final_position_error_um=errors[-1], maximum_overlap_um=float(depths.max()),
                final_maximum_overlap_um=float(depths[-1].max()),
                maximum_node_fraction_over_0p1um=float((depths > .1).mean(1).max()),
                final_node_fraction_over_0p1um=float((depths[-1] > .1).mean()),
                final_nodes_over_0p1um=int((depths[-1] > .1).sum()),
                final_middle_down_um=middle[-1], final_tip_down_um=tips[-1])
            arrays.update({name+'_depth_um': depths, name+'_position_error_um': errors,
                           name+'_middle_down_um': middle, name+'_final_position_m': points})
            for col, (values, ylabel) in enumerate(((middle, 'Middle downward displacement (um)'),
                (depths.max(1), 'Maximum overlap (um)'), ((depths > .1).mean(1)*100, 'Nodes deeper than 0.1 um (%)'))):
                axes[row, col].plot(times, values, label=name)
                axes[row, col].set(xlabel='Physical-equivalent time (ms)', ylabel=ylabel, title=parent)
        for ax in axes[row]: ax.legend(); ax.grid(alpha=.25)
        np.savez_compressed(output/(parent+'.npz'), **arrays)
        cases.append(dict(parent=parent, steps=len(graphs), pdms_node_count=int(pdms.sum()), results=per_model))
    fig.savefig(output/'comparison.png', dpi=170); plt.close(fig)
    report = dict(partition='valid', test_used=False,
        overlap_definition='Positive depth below stationary planar Si within its actual triangle footprint; node fractions are not contact area.',
        checkpoint_selection='Full validation rollout mean position error, including unchanged baseline as epoch 0; overlap is diagnostic only.',
        cases=cases)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    return report
