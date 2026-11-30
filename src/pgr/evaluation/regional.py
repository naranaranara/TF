"""Fixed reference-region features from predicted PNAS positions."""


def regional_features(graph, predicted_position):
    """Hold-end features from PREDICTED positions and reference geometry only.

Neither RF3 nor Abaqus final displacement/contact area enters these features.
Regions are fixed on initial geometry. Returned values are in metres.
"""
    p = predicted_position.detach().cpu()
    reference = graph.reference_position_m.cpu()
    weights = graph.reference_vertex_area_m2.cpu()
    rigid = graph.body_id.cpu() == 1
    substrate_motion = (p[rigid, 2] - reference[rigid, 2]).mean()
    values = {}
    for region in ('tip', 'middle'):
        mask = getattr(graph, 'region_' + region).cpu()
        displacement = p[:, 2] - reference[:, 2] - substrate_motion
        values['u_' + region + '_relative_silicon_m'] = float((displacement[mask] * weights[mask]).sum() / weights[mask].sum())
    values['delta_u_tip_middle_m'] = values['u_tip_relative_silicon_m'] - values['u_middle_relative_silicon_m']
    return values
