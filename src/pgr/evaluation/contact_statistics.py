"""Canonical PNAS contact metrics against unmodified Abaqus closed states."""
import numpy as np

from pgr.data.abaqus_contact import cstatus_mask
from pgr.evaluation.contact import confusion
from pgr.evaluation.contact_calibration import reference_geometry, contact_mask, gpr_features

CONTACT_POLICY = 'normal_contact'


def area_features(geometry, position, closed):
    """Calculate area fractions by triangle and corner ownership."""
    pdms = geometry['face_body_id'] == 0
    faces = geometry['face'].T[pdms]
    triangles = position[faces]
    area = (np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1) / 2).astype(np.float64)
    denominator = geometry['reference_face_area_m2'][pdms].sum()
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError('Invalid reference area')
    corner_closed = closed[faces]
    corner_tip = geometry['region_tip'][faces].astype(bool)
    all_closed = corner_closed.all(axis=1)
    features = {}
    for method, contribution in (
        ('all_closed', np.broadcast_to(all_closed[:, None], faces.shape)),
        ('occupancy', corner_closed),
    ):
        # Fixed corner ownership also partitions mixed-region triangles.
        weighted = (area / (3 * denominator))[:, None] * contribution
        tip = float(weighted[corner_tip].sum())
        base = float(weighted[~corner_tip].sum())
        features[method] = dict(total=tip + base, tip=tip, base=base)
    return features


def endpoint_statistics(raw, predicted_position, thresholds_um):
    """FE labels are scoring-only; predictor mask uses coordinates and fixed thresholds."""
    g = reference_geometry(raw)
    fe = raw['position_m'][-1]
    truth = cstatus_mask(raw['cstatus'][-1], policy=CONTACT_POLICY, required=g['body_id']==0)
    predicted_mask = contact_mask(g, predicted_position, thresholds_um)
    reference = gpr_features(g, fe, truth)
    predicted = gpr_features(g, predicted_position, predicted_mask)
    reference.pop('contact_fraction_reference_surface')
    predicted.pop('contact_fraction_reference_surface')
    reference_occupancy = area_features(g, fe, truth)['occupancy']
    predicted_occupancy = area_features(g, predicted_position, predicted_mask)['occupancy']
    for features, occupancy in ((reference, reference_occupancy), (predicted, predicted_occupancy)):
        features['contact_occupancy_fraction_reference_surface'] = occupancy['total']
        features['regional_contact_occupancy_fraction_reference_surface'] = {
            region: occupancy[region] for region in ('tip', 'base')}
    classification = {r:confusion(truth,predicted_mask,g['region_'+r].astype(bool)) for r in ('tip','middle')}
    return dict(schema='pnas-contact-statistics-v3', reference_contact_policy=CONTACT_POLICY,
        area_aggregation='area_weighted_nodal_occupancy',
        reference_states=[1,2], reference_features=reference, predicted_features=predicted,
        contact_occupancy_error_pp=100*(predicted_occupancy['total']-reference_occupancy['total']),
        regional_contact_occupancy_error_pp={region:100*(predicted_occupancy[region]-reference_occupancy[region])
                                             for region in ('tip','base')},
        regional_node_fraction_error_pp={name:100*(predicted[name+'_closed_node_fraction']-reference[name+'_closed_node_fraction'])
                                         for name in ('tip','nontip')},
        regional_displacement_error_um={name:predicted[name+'_down_mean_um']-reference[name+'_down_mean_um']
                                        for name in ('tip','nontip')},
        region_contact_classification=classification,
        prediction_thresholds_um=dict(thresholds_um),
        definitions=dict(area='Sum deformed PDMS triangle area times the fraction of closed vertices / initial underside area.',
            regional_area='Each closed corner contributes one third of its deformed triangle area to its initial Tip or Base region, using the same total reference denominator.',
            tip_nontip='Unweighted contact NODE fractions in fixed initial tip and middle regions; not physical area fractions.',
            errors='Signed prediction minus FE; fraction errors in percentage points, displacement errors in um.',
            prediction='Coordinate gap with explicit fixed tolerance and finite Si footprint; not solver CSTATUS.',
            cpress='Secondary QC only; positive pressure is not the primary contact label.'),
        frozen_gpr_feature_compatible=False)
